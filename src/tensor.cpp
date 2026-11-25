/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tensor.hpp"
#include "logging.hpp"
#include "resource_desc.hpp"
#include "utils.hpp"
#include "vulkan_debug_utils.hpp"

#include "vgf-utils/memory_map.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace mlsdk::scenariorunner {
namespace {
constexpr vk::TensorTilingARM resolveTiling(const Tiling tiling) {
    switch (tiling) {
    case Tiling::Linear:
        return vk::TensorTilingARM::eLinear;
    case Tiling::Optimal:
    case Tiling::Unknown:
        return vk::TensorTilingARM::eOptimal;
    default:
        throw std::runtime_error("Unknown tiling");
    }
}

#ifdef VK_ARM_tensors2
std::vector<int64_t> tensorScaleShape(const std::vector<int64_t> &shape, const BlockScalingInfo &scaling) {
    auto result = shape;
    if (scaling.blockShape.empty() || scaling.blockShape.size() > shape.size()) {
        throw std::runtime_error("Block shape must be nonempty and fit the tensor rank");
    }
    if (std::any_of(result.begin(), result.end(), [](int64_t dimension) { return dimension <= 0; })) {
        throw std::runtime_error("Block-scaled tensors require positive tensor dimensions");
    }
    const auto offset = shape.size() - scaling.blockShape.size();
    for (size_t i = 0; i < scaling.blockShape.size(); ++i) {
        const auto block = scaling.blockShape[i];
        if (block == 0 || result[offset + i] % block != 0) {
            throw std::runtime_error("Tensor dimensions must be divisible by positive block dimensions");
        }
        result[offset + i] /= block;
    }
    return result;
}

struct ScaledValueFileLayout {
    std::vector<int64_t> shape;
    vk::Format format;
};

ScaledValueFileLayout scaledValueFileLayout(std::vector<int64_t> shape, vk::Format format) {
    uint32_t valuesPerGroup = 1;
    uint32_t bytesPerGroup = 1;
    switch (format) {
    case vk::Format::eR8SfloatFpencodingFloat8E4M3ARM:
    case vk::Format::eR8SfloatFpencodingFloat8E5M2ARM:
        return {std::move(shape), format};
    case vk::Format::eR8SfloatFpencodingMxint8ARM:
        return {std::move(shape), vk::Format::eR8Uint};
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat4E2M1ARM:
        valuesPerGroup = 2;
        break;
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E2M3ARM:
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E3M2ARM:
        valuesPerGroup = 4;
        bytesPerGroup = 3;
        break;
    default:
        throw std::runtime_error("Unsupported block-scaled value file format");
    }

    if (shape.empty() || shape.back() <= 0 || shape.back() % valuesPerGroup != 0) {
        throw std::runtime_error("Tensor value shape must contain whole packed value groups");
    }
    shape.back() = shape.back() / valuesPerGroup * bytesPerGroup;
    return {std::move(shape), vk::Format::eR8Uint};
}

uint64_t scaledValueSize(const std::vector<int64_t> &shape, vk::Format format) {
    if (format != vk::Format::eR8SfloatFpencodingFloat8E4M3ARM &&
        format != vk::Format::eR8SfloatFpencodingFloat8E5M2ARM) {
        throw std::runtime_error("Block-scaled tensor execution supports FP8 values");
    }
    uint64_t size = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 || static_cast<uint64_t>(dimension) > std::numeric_limits<uint64_t>::max() / size) {
            throw std::runtime_error("Invalid block-scaled tensor size");
        }
        size *= static_cast<uint64_t>(dimension);
    }
    return size;
}
#endif

TensorData readTensorFile(const std::filesystem::path &path, vk::Format format) {
    const MemoryMap mapped = mapFile(path);
    if (mapped.size() < 10) {
        throw std::runtime_error("Truncated tensor NumPy header");
    }
    const auto *bytes = static_cast<const unsigned char *>(mapped.data());
    const size_t prefixSize = bytes[6] == 1 ? 10 : 12;
    if (mapped.size() < prefixSize) {
        throw std::runtime_error("Truncated tensor NumPy header");
    }
    uint32_t headerLength = 0;
    if (bytes[6] == 1) {
        uint16_t length = 0;
        std::memcpy(&length, bytes + 8, sizeof(length));
        headerLength = length;
    } else {
        std::memcpy(&headerLength, bytes + 8, sizeof(headerLength));
    }
    if (headerLength > mapped.size() - prefixSize) {
        throw std::runtime_error("Truncated tensor NumPy header");
    }
    const auto parsed = vgfutils::numpy::parse(mapped);
    const auto expectedSize = elementSizeFromVkFormat(format) * totalElementsFromShape(parsed.shape);
    if (mapped.size() - prefixSize - headerLength != expectedSize || parsed.size() != expectedSize) {
        throw std::runtime_error("Tensor NumPy payload length does not match the tensor");
    }
    TensorData tensorData;
    tensorData.shape = parsed.shape;
    tensorData.data.resize(parsed.size());
    std::memcpy(tensorData.data.data(), parsed.ptr, tensorData.data.size());
    return tensorData;
}

void writeStagingData(const ResourceMemoryManager &memory, uint64_t offset, uint64_t allocationSize, const void *data,
                      size_t size) {
    void *mapped = memory.mapStagingBufferMemory(offset, allocationSize);
    std::memcpy(mapped, data, size);
    memory.unmapStagingBufferMemory();
}

std::vector<std::byte> readStagingData(const ResourceMemoryManager &memory, uint64_t offset, uint64_t allocationSize,
                                       uint64_t size) {
    const auto *mapped = static_cast<const std::byte *>(memory.mapStagingBufferMemory(offset, allocationSize));
    const ScopeExit<void()> unmap([&] { memory.unmapStagingBufferMemory(); });
    return {mapped, mapped + size};
}

void copyTensor(const Context &ctx, vk::TensorARM source, vk::TensorARM destination, uint32_t rank) {
    auto pool = ctx.device().createCommandPool({{}, ctx.familyQueueIdx()});
    auto commands = ctx.device().allocateCommandBuffers({*pool, vk::CommandBufferLevel::ePrimary, 1});
    auto &command = commands.front();
    command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    const auto access = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
    const vk::MemoryBarrier2 barrier{vk::PipelineStageFlagBits2::eAllCommands, access,
                                     vk::PipelineStageFlagBits2::eAllCommands, access};
    command.pipelineBarrier2(vk::DependencyInfo({}, barrier));
    const vk::TensorCopyARM region{rank};
    command.copyTensorARM({source, destination, 1, &region});
    command.pipelineBarrier2(vk::DependencyInfo({}, barrier));
    command.end();
    auto fence = ctx.device().createFence({});
    ctx.device().getQueue(ctx.familyQueueIdx(), 0).submit(vk::SubmitInfo({}, {}, *command), *fence);
    if (ctx.device().waitForFences({*fence}, true, WAIT_FOR_FENCE_TIMEOUT) != vk::Result::eSuccess) {
        throw std::runtime_error("Error while waiting for tensor copy fence.");
    }
}
} // namespace

#ifdef VK_ARM_tensors2
BlockScaledTensorDescription::BlockScaledTensorDescription(const std::vector<int64_t> &shape, vk::Format format,
                                                           const BlockScalingInfo &scaling, vk::TensorTilingARM tiling,
                                                           vk::TensorUsageFlagsARM usage) {
    if (scaling.blockShape != std::vector<uint32_t>{32}) {
        throw std::runtime_error("Block-scaled tensor execution requires block shape [32]");
    }
    if (scaling.format != vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM) {
        throw std::runtime_error("Block-scaled tensor execution requires E8M0 scales");
    }
    if (tiling != vk::TensorTilingARM::eLinear) {
        throw std::runtime_error("Block-scaled tensor execution requires linear tiling");
    }
    scaleShape = tensorScaleShape(shape, scaling);
    static_cast<void>(scaledValueSize(shape, format));
    planes[0] =
        vk::TensorDescriptionARM(tiling, format, static_cast<uint32_t>(shape.size()), shape.data(), nullptr, usage);
    planes[1] = vk::TensorDescriptionARM(tiling, scaling.format, static_cast<uint32_t>(scaleShape.size()),
                                         scaleShape.data(), nullptr, usage);
}

vk::BlockScaledTensorDescriptionARM BlockScaledTensorDescription::description() const {
    static constexpr std::array types{vk::TensorPlaneARM::eValues, vk::TensorPlaneARM::eScales};
    return {vk::TensorBlockScalingSchemeARM::ePlanarOcpMicroscaling, 2, types.data(), planes.data()};
}
#endif

Tensor::Tensor(TensorInfo tensorInfo)
    : _debugName(std::move(tensorInfo.debugName)), _shape(std::move(tensorInfo.shape)), _dataType(tensorInfo.format),
      _tiling(resolveTiling(tensorInfo.tiling)), _memoryOffset(tensorInfo.memoryOffset),
      _descriptorBufferCaptureReplay(tensorInfo.descriptorBufferCaptureReplay)
#ifdef VK_ARM_tensors2
      ,
      _blockScaling(std::move(tensorInfo.blockScaling))
#endif
{
#ifdef VK_ARM_tensors2
    if (_blockScaling) {
        if (tensorInfo.tiling == Tiling::Unknown) {
            _tiling = vk::TensorTilingARM::eLinear;
        }
        if (tensorInfo.sparsityDimension != -1 || _descriptorBufferCaptureReplay) {
            throw std::runtime_error("Block-scaled tensors require dense storage without capture replay");
        }
        return;
    }
#endif
    rejectUnsupportedMXFPFormats(_dataType);
}

void Tensor::setup(const Context &ctx, std::shared_ptr<ResourceMemoryManager> memoryManager) {
    _memoryManager = std::move(memoryManager);
#ifdef VK_ARM_tensors2
    if (_blockScaling && _memoryManager->isShared()) {
        throw std::runtime_error("Block-scaled tensor aliasing is not supported");
    }
    if (_blockScaling && !ctx._optionals.tensor_block_scaled) {
        throw std::runtime_error("Block-scaled tensors require VK_ARM_tensors2 and tensorBlockScaled");
    }
#endif

    // implicitly convert rank=[] to rank=[1]
    if (_shape.empty()) {
        _shape.push_back(1);
        _rankConverted = true;
    }

    // Create tensor
    _usageFlags = vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eTransferSrc |
                  vk::TensorUsageFlagBitsARM::eTransferDst;
    if (ctx._optionals.data_graph) {
        _usageFlags |= vk::TensorUsageFlagBitsARM::eDataGraph;
    }

    if (_memoryManager->hasImageMetadata() && _tiling == vk::TensorTilingARM::eOptimal) {
        _usageFlags |= vk::TensorUsageFlagBitsARM::eImageAliasing;
    }

    auto rank = static_cast<uint32_t>(_shape.size());

    if (_memoryManager->hasImageMetadata() && _tiling != vk::TensorTilingARM::eOptimal) {
        /*
          The extension to the spec does not support rank 4 tensors aliasing 2D images. Rank 4 tensor is associated with
          a 3D image. The image type check was added to avoid faults for 2D images due to this spec requirement:
              VkTensorDescriptionARM::pStrides[dimensionCount-4] must be equal to VkSubresourceLayout::depthPitch
              if VkTensorDescriptionARM::dimensionCount is greater than 3.

          For the 2D image dim0 stride is set as an image allocated memory size. Specifically not as a data size as
          it needs to account for a row pitch.
        */
        auto pushStride = [&](uint64_t stride) {
            if (stride > static_cast<uint64_t>(INT64_MAX)) {
                throw std::runtime_error("Value out of range for stride: " + std::to_string(stride));
            }
            _strides.push_back(static_cast<int64_t>(stride));
        };

        // setting pStrides[dimensionCount-4]
        if (rank > 3 && _memoryManager->getImageType() == vk::ImageType::e3D) {
            pushStride(_memoryManager->getSubResourceDepthPitch());
        } else if (rank > 3 && _memoryManager->getImageType() == vk::ImageType::e2D) {
            pushStride(_memoryManager->getMemSize());
        }
        // setting pStrides[dimensionCount-3]
        if (rank > 2) {
            pushStride(_memoryManager->getSubResourceRowPitch());
        }
        // setting pStrides[dimensionCount-2] and pStrides[dimensionCount-1]
        if (rank > 1) {
            const auto numComponents = numComponentsFromVkFormat(_memoryManager->getFormat());
            if (numComponents != _shape.back()) {
                throw std::runtime_error(
                    "Aliased tensor innermost dimension: " + std::to_string(_shape.back()) +
                    ", must match number of components of image: " + std::to_string(numComponents));
            }

            const uint64_t elementSize{elementSizeFromVkFormat(_dataType)};
            pushStride(elementSize * numComponents);
            pushStride(elementSize);
        }
    }

    int64_t *stridesPtr = _strides.data();
    if (_strides.empty()) {
        stridesPtr = nullptr;
    }

    vk::TensorDescriptionARM description(_tiling, _dataType, rank, _shape.data(), stridesPtr, _usageFlags);

    vk::TensorCreateFlagsARM flags{};
    if (_descriptorBufferCaptureReplay) {
        flags |= vk::TensorCreateFlagBitsARM::eDescriptorBufferCaptureReplay;
    }

    vk::TensorCreateInfoARM createInfo(flags, &description, vk::SharingMode::eExclusive);
#ifdef VK_ARM_tensors2
    vk::BlockScaledTensorDescriptionARM scaledDescription;
    if (_blockScaling) {
        _blockScaledDescription.emplace(_shape, _dataType, *_blockScaling, _tiling, _usageFlags);
        scaledDescription = blockScaledDescription();
        createInfo.pDescription = nullptr;
        createInfo.pNext = &scaledDescription;
    }
#endif
    _tensor = vk::raii::TensorARM(ctx.device(), createInfo);

    trySetVkRaiiObjectDebugName(ctx, _tensor, _debugName);

    vk::TensorMemoryRequirementsInfoARM memInfo(*_tensor);
#ifdef VK_ARM_tensors2
    vk::TensorPlaneInfoARM planeInfo(0);
    if (_blockScaling) {
        memInfo.pNext = &planeInfo;
    }
#endif
    vk::MemoryRequirements2 memreqs = ctx.device().getTensorMemoryRequirementsARM(memInfo);

    if (_usageFlags & vk::TensorUsageFlagBitsARM::eImageAliasing) {
        const auto mask = memreqs.memoryRequirements.alignment - 1;
        _memoryManager->updateMemSize(checkedAdd(_memoryManager->getMemSize(), mask) & ~mask);
    }
    _size = memreqs.memoryRequirements.size;
    _memoryManager->updateMemSize(memreqs.memoryRequirements.size + _memoryManager->getSubresourceOffset() +
                                  _memoryOffset);
    _memoryManager->updateMemType(memreqs.memoryRequirements.memoryTypeBits);
#ifdef VK_ARM_tensors2
    if (_blockScaling) {
        planeInfo.planeIndex = 1;
        const auto scaleRequirements = ctx.device().getTensorMemoryRequirementsARM(memInfo).memoryRequirements;
        _scaleSize = scaleRequirements.size;
        if (_size < dataSize() || _scaleSize < totalElementsFromShape(_blockScaledDescription->scaleShape)) {
            throw std::runtime_error("Tensor plane memory requirements are smaller than the logical payload");
        }
        _scaleMemoryManager = std::make_shared<ResourceMemoryManager>();
        _scaleMemoryManager->updateMemSize(_scaleSize);
        _scaleMemoryManager->updateMemType(scaleRequirements.memoryTypeBits);
    }
#endif
}

const vk::TensorARM &Tensor::tensor() const { return *_tensor; }

const vk::TensorViewARM &Tensor::tensorView() const { return *_tensorView; }

uint64_t Tensor::dataSize() const {
#ifdef VK_ARM_tensors2
    if (_blockScaling) {
        return scaledValueSize(_shape, _dataType);
    }
#endif
    return elementSizeFromVkFormat(_dataType) * totalElementsFromShape(_shape);
}

vk::Format Tensor::dataType() const { return _dataType; }

const std::vector<int64_t> &Tensor::dimStrides() const { return _strides; }

const std::vector<int64_t> &Tensor::shape() const { return _shape; }

vk::TensorTilingARM Tensor::tiling() const { return _tiling; }

void Tensor::allocateMemory(const Context &ctx) {
    // Allocate memory
    if (!_memoryManager->isInitalized()) {
        _memoryManager->allocateDeviceMemory(ctx, vk::MemoryPropertyFlagBits::eDeviceLocal);
    }

    // Bind tensor to memory
    vk::BindTensorMemoryInfoARM bindInfo(*_tensor, *_memoryManager->getDeviceMemory(),
                                         _memoryManager->getSubresourceOffset() + _memoryOffset);
#ifdef VK_ARM_tensors2
    if (_blockScaling) {
        _scaleMemoryManager->allocateDeviceMemory(ctx, vk::MemoryPropertyFlagBits::eDeviceLocal);
        const std::array selectors{vk::TensorPlaneInfoARM(0), vk::TensorPlaneInfoARM(1)};
        bindInfo.pNext = selectors.data();
        vk::BindTensorMemoryInfoARM scaleBinding(*_tensor, *_scaleMemoryManager->getDeviceMemory(), 0, &selectors[1]);
        const std::array bindings{bindInfo, scaleBinding};
        ctx.device().bindTensorMemoryARM(bindings);
    } else
#endif
    {
        ctx.device().bindTensorMemoryARM(vk::ArrayProxy<vk::BindTensorMemoryInfoARM>(bindInfo));
    }

    // Create tensor view
    _tensorView = vk::raii::TensorViewARM(ctx.device(), {vk::TensorViewCreateFlagsARM(), *_tensor, _dataType});

    trySetVkRaiiObjectDebugName(ctx, _tensorView, _debugName + " view (default)");
}

void Tensor::fill(const void *data, size_t size) const {
    if (size < _size) {
        mlsdk::logging::warning("Tensor data size " + std::to_string(size) +
                                " is different from allocated memory size " + std::to_string(_size));
    } else if (size > _size) {
        throw std::runtime_error("Allocated Tensor memory is less than data size: " + std::to_string(_size) + " vs " +
                                 std::to_string(size));
    }
    const auto stagingOffset = _memoryManager->getSubresourceOffset() + _memoryOffset;
    writeStagingData(*_memoryManager, stagingOffset, _size, data, size);
}

void Tensor::fillZero() const {
    const auto stagingOffset = _memoryManager->getSubresourceOffset() + _memoryOffset;
    void *pStagingMemory = _memoryManager->mapStagingBufferMemory(stagingOffset, _size);
    std::memset(pStagingMemory, 0, _size);
    _memoryManager->unmapStagingBufferMemory();
}

void Tensor::validateUpload(const TensorDataView &data) const {
    // Validate shape; allow 0-d input when rank was converted to [1]
    bool shapesMatch = (data.shape == _shape) || (_rankConverted && data.shape.empty());
    if (!shapesMatch) {
        throw std::runtime_error("Tensor::upload: provided shape does not match tensor shape");
    }

    if (data.format.has_value() && data.format.value() != _dataType) {
        throw std::runtime_error("Tensor::upload: provided format does not match tensor format");
    }

    const uint64_t expectedSize = dataSize();
    if (data.size != expectedSize) {
        throw std::runtime_error("Tensor::upload: size does not match logical data size");
    }
#ifdef VK_ARM_tensors2
    if (_blockScaling.has_value() != data.blockScaling.has_value() ||
        (_blockScaling && (_blockScaling->blockShape != data.blockScaling->blockShape ||
                           _blockScaling->format != data.blockScaling->format))) {
        throw std::runtime_error("Tensor::upload: block scaling metadata does not match tensor");
    }
    if (_blockScaling) {
        if (!data.data) {
            throw std::runtime_error("Tensor::upload: missing value payload");
        }
        const auto scaleSize = totalElementsFromShape(tensorScaleShape(_shape, *_blockScaling));
        if (data.scales.size != scaleSize || !data.scales.data) {
            throw std::runtime_error("Tensor::upload: missing or incorrectly sized scale payload");
        }
    } else
#endif
        if (data.scales.size != 0) {
        throw std::runtime_error("Tensor::upload: ordinary tensors do not have a scale payload");
    }
}

void Tensor::upload(const Context &ctx, const TensorDataView &data) const {
    validateUpload(data);
    if (_tiling == vk::TensorTilingARM::eOptimal) {
        Tensor staging(TensorInfo{_debugName + " staging", _shape, _dataType, -1, false, Tiling::Linear});
        staging.setup(ctx);
        staging.allocateMemory(ctx);
        staging.uploadLinearData(ctx, data.data, data.size);
        copyTensor(ctx, staging.tensor(), tensor(), static_cast<uint32_t>(_shape.size()));
        return;
    }

    uploadLinearData(ctx, data.data, data.size);
#ifdef VK_ARM_tensors2
    if (_blockScaling) {
        writeStagingData(*_scaleMemoryManager, 0, _scaleSize, data.scales.data, data.scales.size);
        _scaleMemoryManager->uploadData(ctx, 0, _scaleSize);
    }
#endif
}

void Tensor::uploadLinearData(const Context &ctx, const void *data, size_t size) const {
    fill(data, size);
    _memoryManager->uploadData(ctx, _memoryManager->getSubresourceOffset() + _memoryOffset, _size);
}

TensorData Tensor::download(const Context &ctx) const {
    TensorData tensorData;
    tensorData.data = getTensorData(ctx);
    if (!_rankConverted) {
        tensorData.shape = _shape;
    }
    tensorData.format = _dataType;
#ifdef VK_ARM_tensors2
    tensorData.blockScaling = _blockScaling;
    if (_blockScaling) {
        _scaleMemoryManager->downloadData(ctx, 0, _scaleSize);
        tensorData.scales = readStagingData(*_scaleMemoryManager, 0, _scaleSize,
                                            totalElementsFromShape(tensorScaleShape(_shape, *_blockScaling)));
    }
#endif
    return tensorData;
}

std::vector<std::byte> Tensor::getTensorData(const Context &ctx) const {
    if (_tiling == vk::TensorTilingARM::eOptimal) {
        Tensor staging(TensorInfo{_debugName + " staging", _shape, _dataType, -1, false, Tiling::Linear});
        staging.setup(ctx);
        staging.allocateMemory(ctx);
        copyTensor(ctx, tensor(), staging.tensor(), static_cast<uint32_t>(_shape.size()));
        return staging.getLinearTensorData(ctx);
    }

    return getLinearTensorData(ctx);
}

std::vector<std::byte> Tensor::getLinearTensorData(const Context &ctx) const {
    const auto offset = _memoryManager->getSubresourceOffset() + _memoryOffset;
    _memoryManager->downloadData(ctx, offset, _size);
    const auto dSize = dataSize();

    std::vector<std::byte> out;
    // If padded/tiled (_size != dataSize) *and* a 4D tensor with strides,
    //    walk element-by-element using those strides to lay out the data correctly
    if (_size != dSize && _shape.size() == _strides.size() && _shape.size() == 4) {
        const auto *mapped = static_cast<const std::byte *>(_memoryManager->mapStagingBufferMemory(offset, _size));
        const ScopeExit<void()> unmap([&] { _memoryManager->unmapStagingBufferMemory(); });
        out.reserve(dSize);
        const int64_t elementSize{elementSizeFromVkFormat(dataType())};
        for (int64_t a = 0; a < _shape[0]; ++a) {
            for (int64_t b = 0; b < _shape[1]; ++b) {
                for (int64_t c = 0; c < _shape[2]; ++c) {
                    for (int64_t d = 0; d < _shape[3]; ++d) {
                        for (int64_t e = 0; e < elementSize; ++e) {
                            int64_t dataIdx =
                                (a * _strides[0]) + (b * _strides[1]) + (c * _strides[2]) + (d * _strides[3]) + e;
                            out.push_back(mapped[dataIdx]);
                        }
                    }
                }
            }
        }
    } else {
        if (_size != dSize) {
            mlsdk::logging::warning("Tensor data size " + std::to_string(dSize) +
                                    " is different from allocated memory size " + std::to_string(_size));
        }

        out = readStagingData(*_memoryManager, offset, _size, dSize);
    }

    return out;
}

void Tensor::store(const Context &ctx, const std::string &filename,
                   const std::optional<std::filesystem::path> &scales) const {
    const auto tensorData = download(ctx);
    writeTensorFiles(tensorData, filename, scales);
}

const std::string &Tensor::debugName() const { return _debugName; }

TensorData loadTensorData(const TensorDesc &desc) {
    const auto format = getVkFormatFromString(desc.format);
    const std::optional<std::filesystem::path> values{desc.src};
    std::optional<std::filesystem::path> scales;
    bool checkShape = !desc.dims.empty();
    auto valueFileShape = desc.dims;
    auto valueFileFormat = format;
#ifdef VK_ARM_tensors2
    scales = desc.blockScaling ? desc.blockScaling->src : std::nullopt;
    const auto scaling = desc.blockScaling ? std::optional{desc.blockScaling->info} : std::nullopt;
    if (scales.has_value() != (scaling.has_value() && values.has_value())) {
        throw std::runtime_error("Block-scaled tensors require both value and scale input paths");
    }
    if (scaling && scaling->format != vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM) {
        throw std::runtime_error("Tensor scale format must be E8M0");
    }
    checkShape = checkShape || scaling.has_value();
    if (scaling) {
        auto layout = scaledValueFileLayout(desc.dims, format);
        valueFileShape = std::move(layout.shape);
        valueFileFormat = layout.format;
    }
#endif
    if (values && (values->empty() ||
                   (scales && (scales->empty() || values->lexically_normal() == scales->lexically_normal())))) {
        throw std::runtime_error("Tensor input paths must be nonempty and distinct");
    }
    TensorData result;
    if (values) {
        result = readTensorFile(*values, valueFileFormat);
        if (checkShape && result.shape != valueFileShape) {
            throw std::runtime_error("Tensor value NumPy shape does not match the tensor");
        }
#ifdef VK_ARM_tensors2
        if (scaling) {
            result.shape = desc.dims;
        }
#endif
    } else {
        result.shape = desc.dims;
        const auto expectedSize = elementSizeFromVkFormat(valueFileFormat) * totalElementsFromShape(valueFileShape);
        result.data.resize(expectedSize, std::byte{0});
    }
    result.format = format;
#ifdef VK_ARM_tensors2
    result.blockScaling = scaling;
    if (scaling) {
        const auto scaleShape = tensorScaleShape(desc.dims, *scaling);
        const auto scaleSize = elementSizeFromVkFormat(scaling->format) * totalElementsFromShape(scaleShape);
        if (scales) {
            auto scaleData = readTensorFile(*scales, scaling->format);
            if (scaleData.shape != scaleShape) {
                throw std::runtime_error("Tensor scale NumPy shape does not match its block shape");
            }
            result.scales = std::move(scaleData.data);
        } else {
            result.scales.resize(scaleSize, std::byte{0});
        }
    }
#endif
    return result;
}

void writeTensorFiles(const TensorData &data, const std::filesystem::path &values,
                      const std::optional<std::filesystem::path> &scales) {
    if (values.empty() || (scales && (scales->empty() || values.lexically_normal() == scales->lexically_normal()))) {
        throw std::runtime_error("Tensor output paths must be nonempty and distinct");
    }
    auto valueFileShape = data.shape;
    auto valueFileFormat = data.format.value();
#ifdef VK_ARM_tensors2
    if (data.blockScaling) {
        auto layout = scaledValueFileLayout(data.shape, valueFileFormat);
        valueFileShape = std::move(layout.shape);
        valueFileFormat = layout.format;
    }
#endif
    const auto dtype = getDTypeFromVkFormat(valueFileFormat);
    const vgfutils::numpy::DataPtr valuePayload{reinterpret_cast<const char *>(data.data.data()), valueFileShape,
                                                dtype};
    if (valuePayload.size() != data.data.size()) {
        throw std::runtime_error("Tensor value payload length does not match its shape and format");
    }
    std::optional<vgfutils::numpy::DataPtr> scalePayload;
#ifdef VK_ARM_tensors2
    if (data.blockScaling.has_value() != scales.has_value()) {
        throw std::runtime_error("Block-scaled tensors require both value and scale output paths");
    }
    if (data.blockScaling) {
        if (data.blockScaling->format != vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM) {
            throw std::runtime_error("Tensor scale format must be E8M0");
        }
        scalePayload.emplace(reinterpret_cast<const char *>(data.scales.data()),
                             tensorScaleShape(data.shape, *data.blockScaling),
                             getDTypeFromVkFormat(data.blockScaling->format));
        if (scalePayload->size() != data.scales.size()) {
            throw std::runtime_error("Tensor scale payload length does not match its block shape");
        }
    }
#else
    if (scales) {
        throw std::runtime_error("Block-scaled file I/O requires VK_ARM_tensors2 headers");
    }
#endif
    vgfutils::numpy::write(values.string(), valuePayload);
    if (scalePayload) {
        vgfutils::numpy::write(scales->string(), *scalePayload);
    }
}

} // namespace mlsdk::scenariorunner
