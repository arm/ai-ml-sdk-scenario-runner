/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "image.hpp"
#include "image_formats.hpp"
#include "logging.hpp"
#include "utils.hpp"
#include "vulkan_debug_utils.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mlsdk::scenariorunner {
namespace {
constexpr auto mipGenerationFeatures = vk::FormatFeatureFlagBits::eBlitSrc | vk::FormatFeatureFlagBits::eBlitDst |
                                       vk::FormatFeatureFlagBits::eSampledImageFilterLinear;

void requireFormatFeatures(vk::FormatFeatureFlags supported, vk::FormatFeatureFlags required,
                           const std::string &debugName, vk::Format format, vk::ImageTiling tiling,
                           const std::string &operation) {
    const auto missing = required & ~supported;
    if (missing) {
        throw std::runtime_error("Image '" + debugName + "' (" + vk::to_string(format) + ", " + vk::to_string(tiling) +
                                 " tiling) cannot " + operation + ": missing format features " +
                                 vk::to_string(missing));
    }
}

vk::ImageAspectFlags getImageAspectMaskForVkFormat(vk::Format format) {
    if (format == vk::Format::eD32Sfloat) {
        return vk::ImageAspectFlagBits::eDepth;
    }

    return vk::ImageAspectFlagBits::eColor;
}

template <typename MaxMipLevels>
std::optional<vk::ImageTiling> selectTiling(const vk::FormatProperties &formatProperties,
                                            vk::FormatFeatureFlags required, uint32_t mipLevels,
                                            MaxMipLevels maxMipLevels) {
    for (const auto tiling : {vk::ImageTiling::eOptimal, vk::ImageTiling::eLinear}) {
        const auto supported = tiling == vk::ImageTiling::eLinear ? formatProperties.linearTilingFeatures
                                                                  : formatProperties.optimalTilingFeatures;
        if ((supported & required) == required && mipLevels <= maxMipLevels(tiling)) {
            return tiling;
        }
    }
    return std::nullopt;
}

constexpr vk::Filter convertFilter(const FilterMode filter) {
    switch (filter) {
    case FilterMode::Linear:
        return vk::Filter::eLinear;
    case FilterMode::Nearest:
        return vk::Filter::eNearest;
    default:
        throw std::runtime_error("Unknown filter mode");
    }
}

constexpr vk::SamplerMipmapMode convertSamplerMipmapMode(const FilterMode mode) {
    switch (mode) {
    case FilterMode::Linear:
        return vk::SamplerMipmapMode::eLinear;
    case FilterMode::Nearest:
        return vk::SamplerMipmapMode::eNearest;
    default:
        throw std::runtime_error("Unknown sampler mipmap mode");
    }
}

constexpr vk::SamplerAddressMode convertSamplerAddressMode(const AddressMode mode) {
    switch (mode) {
    case AddressMode::ClampBorder:
        return vk::SamplerAddressMode::eClampToBorder;
    case AddressMode::ClampEdge:
        return vk::SamplerAddressMode::eClampToEdge;
    case AddressMode::Repeat:
        return vk::SamplerAddressMode::eRepeat;
    case AddressMode::MirroredRepeat:
        return vk::SamplerAddressMode::eMirroredRepeat;
    default:
        throw std::runtime_error("Unknown sampler address mode");
    }
}

constexpr vk::BorderColor convertBorderColor(const BorderColor color) {
    switch (color) {
    case BorderColor::FloatTransparentBlack:
        return vk::BorderColor::eFloatTransparentBlack;
    case BorderColor::FloatOpaqueBlack:
        return vk::BorderColor::eFloatOpaqueBlack;
    case BorderColor::FloatOpaqueWhite:
        return vk::BorderColor::eFloatOpaqueWhite;
    case BorderColor::IntTransparentBlack:
        return vk::BorderColor::eIntTransparentBlack;
    case BorderColor::IntOpaqueBlack:
        return vk::BorderColor::eIntOpaqueBlack;
    case BorderColor::IntOpaqueWhite:
        return vk::BorderColor::eIntOpaqueWhite;
    case BorderColor::FloatCustomEXT:
        return vk::BorderColor::eFloatCustomEXT;
    case BorderColor::IntCustomEXT:
        return vk::BorderColor::eIntCustomEXT;
    default:
        throw std::runtime_error("Invalid border color");
    }
}

constexpr vk::ImageTiling convertTiling(const Tiling tiling) {
    switch (tiling) {
    case Tiling::Linear:
        return vk::ImageTiling::eLinear;
    case Tiling::Optimal:
        return vk::ImageTiling::eOptimal;
    default:
        throw std::runtime_error("Unknown tiling");
    }
}

uint64_t calculateMipDataSize(uint32_t width, uint32_t height, uint32_t depth, uint32_t elementSize) {
    return uint64_t{width} * uint64_t{height} * uint64_t{depth} * uint64_t{elementSize};
}

uint32_t calculateMipDimension(uint32_t base, uint32_t level) {
    uint32_t value = base;
    for (uint32_t i = 0; i < level; ++i) {
        value = std::max(value / 2u, 1u);
    }
    return value;
}

} // namespace

Image::Image(const ImageInfo &imageInfo) : _imageInfo(imageInfo) {}

Image::Image(ImageInfo &&imageInfo) : _imageInfo(std::move(imageInfo)) {}

vk::ImageCreateInfo Image::createInfoFor(vk::ImageTiling tiling, vk::ImageUsageFlags usage, vk::Extent3D extent,
                                         const vk::DataGraphOpticalFlowImageFormatInfoARM &opticalFormat) const {
    if (_memoryManager->isTensorAliased() && tiling != vk::ImageTiling::eLinear) {
        usage |= vk::ImageUsageFlagBits::eTensorAliasingARM;
    }
    const auto flags = _memoryManager->isShared() ? vk::ImageCreateFlagBits::eAlias : vk::ImageCreateFlags{};
    return {flags,
            vk::ImageType::e2D,
            _dataType,
            extent,
            _imageInfo.mips,
            /*arrayLayers=*/1,
            vk::SampleCountFlagBits::e1,
            tiling,
            usage,
            vk::SharingMode::eExclusive,
            /*queueFamilyIndices=*/{},
            vk::ImageLayout::eUndefined,
            opticalFormat.usage ? &opticalFormat : nullptr};
}

void Image::setup(const Context &ctx, std::shared_ptr<ResourceMemoryManager> memoryManager, bool generateMipmaps,
                  vk::DataGraphOpticalFlowImageUsageFlagsARM opticalUsage) {
    _memoryManager = std::move(memoryManager);

    // Create image
    if (_imageInfo.mips == 0) {
        throw std::runtime_error("Number of mips cannot be 0");
    }
    const auto extent = mipExtent(0);
    const auto maxDimension = std::max(extent.width, extent.height);
    if (maxDimension == 0 || _imageInfo.mips > static_cast<uint32_t>(std::floor(std::log2(maxDimension))) + 1) {
        throw std::runtime_error("Number of mips exceeds maximum number allowed for the image size");
    }
    if (_memoryManager->isShared() && _imageInfo.mips > 1) {
        throw std::runtime_error("A mipped image cannot be aliased");
    }

    vk::ImageUsageFlags usageFlags = vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst;

    vk::FormatFeatureFlags requiredFormatFlags;
    if (_imageInfo.isInput) {
        requiredFormatFlags |= vk::FormatFeatureFlagBits::eTransferDst;
    }
    if (_imageInfo.isSampled) {
        usageFlags |= vk::ImageUsageFlagBits::eSampled;
        requiredFormatFlags |= vk::FormatFeatureFlagBits::eSampledImage;
    }
    if (_imageInfo.isStorage && !_imageInfo.isColorAttachment) {
        usageFlags |= vk::ImageUsageFlagBits::eStorage;
        requiredFormatFlags |= vk::FormatFeatureFlagBits::eStorageImage | vk::FormatFeatureFlagBits::eTransferSrc;
    }
    if (_imageInfo.isColorAttachment) {
        usageFlags |= vk::ImageUsageFlagBits::eColorAttachment;
        requiredFormatFlags |= vk::FormatFeatureFlagBits::eColorAttachment;
    }
    if (generateMipmaps && _imageInfo.mips > 1) {
        requiredFormatFlags |= mipGenerationFeatures;
    }

    // Force D32S8 to D32 because of limited tiling support for stencil formats.
    _dataType = (_imageInfo.format == vk::Format::eD32SfloatS8Uint) ? vk::Format::eD32Sfloat : _imageInfo.format;

    const vk::DataGraphOpticalFlowImageFormatInfoARM opticalFormat(opticalUsage);
    const auto maxMipLevels = [&](vk::ImageTiling tiling) -> uint32_t {
        const auto image = createInfoFor(tiling, usageFlags, extent, opticalFormat);
        const vk::PhysicalDeviceImageFormatInfo2 query(image.format, image.imageType, image.tiling, image.usage,
                                                       image.flags, image.pNext);
        try {
            const auto limits = ctx.physicalDevice().getImageFormatProperties2(query).imageFormatProperties;
            if (extent.width > limits.maxExtent.width || extent.height > limits.maxExtent.height ||
                extent.depth > limits.maxExtent.depth) {
                return 0;
            }
            return limits.maxMipLevels;
        } catch (const vk::FormatNotSupportedError &) {
            return 0;
        }
    };

    auto featProps = ctx.physicalDevice().getFormatProperties(_dataType);

    const auto requestedTiling = _imageInfo.tiling.value_or(Tiling::Unknown);
    if (requestedTiling != Tiling::Unknown) {
        // Validate an explicit tiling request against the required format features.
        _tiling = convertTiling(requestedTiling);
        const auto supportedFeatures =
            _tiling == vk::ImageTiling::eLinear ? featProps.linearTilingFeatures : featProps.optimalTilingFeatures;
        const auto *operation = generateMipmaps ? "initialize with mip generation" : "create image";
        requireFormatFeatures(supportedFeatures, requiredFormatFlags, _imageInfo.debugName, _dataType, _tiling,
                              operation);
        if (_imageInfo.mips > maxMipLevels(_tiling)) {
            throw std::runtime_error("Image '" + debugName() + "' (" + vk::to_string(_tiling) +
                                     " tiling): the extent or mip level provided is not supported");
        }
        if (_tiling == vk::ImageTiling::eOptimal && _memoryManager->isShared()) {
            mlsdk::logging::info("Allowing OPTIMAL tiling with aliasing for image");
        }
    } else {
        // Preserve support for later partial uploads whenever a suitable tiling exists.
        const auto preferredFormatFlags =
            _imageInfo.mips > 1 ? requiredFormatFlags | mipGenerationFeatures : requiredFormatFlags;
        auto selectedTiling = selectTiling(featProps, preferredFormatFlags, _imageInfo.mips, maxMipLevels);
        if (!selectedTiling && preferredFormatFlags != requiredFormatFlags) {
            selectedTiling = selectTiling(featProps, requiredFormatFlags, _imageInfo.mips, maxMipLevels);
        }
        if (!selectedTiling) {
            throw std::runtime_error(
                "No supported tiling for image '" + _imageInfo.debugName + "' (" + vk::to_string(_dataType) +
                "): requested " + std::to_string(_imageInfo.mips) + " mip levels at this extent; maximum for Linear " +
                std::to_string(maxMipLevels(vk::ImageTiling::eLinear)) + ", Optimal " +
                std::to_string(maxMipLevels(vk::ImageTiling::eOptimal)) + "; missing format features for Linear " +
                vk::to_string(requiredFormatFlags & ~featProps.linearTilingFeatures) + ", Optimal " +
                vk::to_string(requiredFormatFlags & ~featProps.optimalTilingFeatures));
        }
        _tiling = *selectedTiling;
    }

    const auto imageCreateInfo = createInfoFor(_tiling, usageFlags, extent, opticalFormat);
    _image = vk::raii::Image(ctx.device(), imageCreateInfo);
    _usage = imageCreateInfo.usage;
    _opticalFlowUsage = opticalUsage;

    trySetVkRaiiObjectDebugName(ctx, _image, _imageInfo.debugName);

    // Create image sampler
    const auto addressModeU = convertSamplerAddressMode(_imageInfo.samplerSettings.addressModeU);
    const auto addressModeV = convertSamplerAddressMode(_imageInfo.samplerSettings.addressModeV);
    const auto addressModeW = convertSamplerAddressMode(_imageInfo.samplerSettings.addressModeW);
    const auto mipFilter = convertFilter(_imageInfo.samplerSettings.minFilter);
    const auto magFilter = convertFilter(_imageInfo.samplerSettings.magFilter);
    const auto mipMapMode = convertSamplerMipmapMode(_imageInfo.samplerSettings.mipFilter);
    const auto borderColor = convertBorderColor(_imageInfo.samplerSettings.borderColor);
    vk::SamplerCreateInfo samplerCreateInfo(vk::SamplerCreateFlags(), mipFilter, magFilter, mipMapMode, addressModeU,
                                            addressModeV, addressModeW,
                                            /*mipLodBias=*/0.0f, /*anisotropyEnable=*/false, /*maxAnisotropy=*/1.0f,
                                            /*compareEnable=*/false, vk::CompareOp::eNever, /*minLod=*/0.0f,
                                            /*maxLod=*/static_cast<float>(_imageInfo.mips - 1), borderColor);

    vk::SamplerCustomBorderColorCreateInfoEXT customBorderColorCreateInfo;
    if ((borderColor == vk::BorderColor::eFloatCustomEXT) || (borderColor == vk::BorderColor::eIntCustomEXT)) {

        if (!ctx._optionals.custom_border_color) {
            throw std::runtime_error("Error sampler custom border color extension is unsupported "
                                     "on this device/driver");
        }

        vk::ClearColorValue customClearColorValue =
            borderColor == vk::BorderColor::eFloatCustomEXT
                ? vk::ClearColorValue(std::get<std::array<float, 4>>(_imageInfo.samplerSettings.customBorderColor))
                : vk::ClearColorValue(std::get<std::array<int, 4>>(_imageInfo.samplerSettings.customBorderColor));

        customBorderColorCreateInfo.setCustomBorderColor(customClearColorValue);
        customBorderColorCreateInfo.setFormat(_dataType);
        samplerCreateInfo.setPNext(&customBorderColorCreateInfo);
    }
    _sampler = vk::raii::Sampler(ctx.device(), samplerCreateInfo);

    vk::MemoryRequirements memoryRequirements = _image.getMemoryRequirements();
    _memoryManager->updateMemSize(memoryRequirements.size + _imageInfo.memoryOffset);
    _memoryManager->updateMemType(memoryRequirements.memoryTypeBits);

    vk::ImageSubresource targetSubresource(getImageAspectMaskForVkFormat(_dataType));
    if (_imageInfo.mips == 1 && _tiling == vk::ImageTiling::eLinear) {
        vk::SubresourceLayout targetSubresourceLayout = _image.getSubresourceLayout(targetSubresource);

        _memoryManager->updateSubResourceOffset(targetSubresourceLayout.offset);
        _memoryManager->updateSubResourceRowPitch(targetSubresourceLayout.rowPitch);
        _memoryManager->updateSubResourceDepthPitch(targetSubresourceLayout.depthPitch);
        _memoryManager->updateSubResourceArrayPitch(targetSubresourceLayout.arrayPitch);
    }

    _memoryManager->updateFormat(_dataType);
    _memoryManager->updateImageType(vk::ImageType::e2D);
}

vk::Image Image::image() const { return *_image; }

void Image::validateMipLevel(uint32_t mip) const {
    if (mip >= _imageInfo.mips) {
        throw std::runtime_error("Image '" + debugName() + "' mip level " + std::to_string(mip) +
                                 " is out of range (mip count: " + std::to_string(_imageInfo.mips) + ")");
    }
}

vk::ImageView Image::imageView(std::optional<uint32_t> lod) const {
    if (lod) {
        validateMipLevel(*lod);
        if (_imageInfo.mips > 1) {
            return *_imageViewMips.at(*lod);
        }
    }
    return *_imageView;
}

vk::ImageSubresourceRange Image::viewRange(std::optional<uint32_t> lod) const {
    if (lod) {
        validateMipLevel(*lod);
    }
    return {getImageAspectMaskForVkFormat(dataType()), lod.value_or(0), lod ? 1u : _imageInfo.mips, 0, 1};
}

vk::Sampler Image::sampler() const { return *_sampler; }

uint64_t Image::dataSize() const { return mipChainDataSize(_imageInfo.mips); }

uint64_t Image::baseDataSize() const {
    uint64_t size = elementSizeFromVkFormat(_dataType) * totalElementsFromShape(_imageInfo.shape);
    return size;
}

uint64_t Image::mipChainDataSize(uint32_t mipLevels) const {
    uint64_t size = 0;
    auto width = static_cast<uint32_t>(_imageInfo.shape[1]);
    auto height = static_cast<uint32_t>(_imageInfo.shape[2]);
    const auto depth = static_cast<uint32_t>(_imageInfo.shape[3]);
    const auto elementSize = elementSizeFromVkFormat(_dataType);

    for (uint32_t mip = 0; mip < mipLevels; ++mip) {
        size += calculateMipDataSize(width, height, depth, elementSize);
        width = std::max(width / 2u, 1u);
        height = std::max(height / 2u, 1u);
    }
    return size;
}

vk::Format Image::dataType() const { return _dataType; }

const std::vector<int64_t> &Image::shape() const { return _imageInfo.shape; }

vk::Extent3D Image::mipExtent(uint32_t mip) const {
    validateMipLevel(mip);
    return {calculateMipDimension(static_cast<uint32_t>(_imageInfo.shape.at(1)), mip),
            calculateMipDimension(static_cast<uint32_t>(_imageInfo.shape.at(2)), mip),
            calculateMipDimension(static_cast<uint32_t>(_imageInfo.shape.at(3)), mip)};
}

vk::ImageTiling Image::tiling() const { return _tiling; }

void Image::addTransitionLayoutCommand(vk::raii::CommandBuffer &cmdBuf, vk::ImageLayout expectedLayout) const {
    if (_targetLayout == expectedLayout) {
        return; // No transition needed
    }

    constexpr auto srcStage = vk::PipelineStageFlagBits2::eAllCommands;
    constexpr auto srcAccess = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
    constexpr auto dstStage = vk::PipelineStageFlagBits2::eAllCommands;
    constexpr auto dstAccess = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;

    vk::MemoryBarrier2 memoryBarrier{srcStage, srcAccess, dstStage, dstAccess};
    vk::ImageMemoryBarrier2 imageBarrier{
        srcStage,
        srcAccess,
        dstStage,
        dstAccess,
        _targetLayout,
        expectedLayout,
        VK_QUEUE_FAMILY_IGNORED,
        VK_QUEUE_FAMILY_IGNORED,
        *_image,
        vk::ImageSubresourceRange{getImageAspectMaskForVkFormat(_dataType), 0, _imageInfo.mips, 0, 1}};

    vk::DependencyInfo depInfo{
        {},            // memoryBarriers (global)
        memoryBarrier, // memoryBarrier2
        {},            // bufferBarriers
        imageBarrier   // imageBarrier2
    };

    cmdBuf.pipelineBarrier2(depInfo);

    _targetLayout = expectedLayout;
}

void Image::transitionLayout(const Context &ctx, vk::ImageLayout expectedLayout) const {
    const vk::CommandPoolCreateInfo cmdPoolCreateInfo({vk::CommandPoolCreateFlagBits::eResetCommandBuffer},
                                                      ctx.familyQueueIdx());
    auto cmdPool = ctx.device().createCommandPool(cmdPoolCreateInfo);
    const vk::CommandBufferAllocateInfo cmdBufferAllocInfo(*cmdPool, vk::CommandBufferLevel::ePrimary, 1);
    vk::raii::CommandBuffer cmdBuffer = std::move(ctx.device().allocateCommandBuffers(cmdBufferAllocInfo).front());
    const vk::CommandBufferBeginInfo cmdBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    cmdBuffer.begin(cmdBufferBeginInfo);
    addTransitionLayoutCommand(cmdBuffer, expectedLayout);
    cmdBuffer.end();
    vk::SubmitInfo submitInfo({}, {}, *cmdBuffer);
    auto queue = ctx.device().getQueue(ctx.familyQueueIdx(), 0);
    auto fence = ctx.device().createFence({});
    queue.submit(submitInfo, *fence);
    const auto timeout = WAIT_FOR_FENCE_TIMEOUT;
    auto res = ctx.device().waitForFences({*fence}, true, timeout);
    if (res != vk::Result::eSuccess) {
        throw std::runtime_error("Error while waiting for fence.");
    }
}

void Image::allocateMemory(const Context &ctx) {
    // Allocate memory
    if (!_memoryManager->isInitalized()) {
        _memoryManager->allocateDeviceMemory(ctx, vk::MemoryPropertyFlagBits::eDeviceLocal);
    }

    // Bind image to memory
    const vk::BindImageMemoryInfo bindInfo(*_image, *_memoryManager->getDeviceMemory(), _imageInfo.memoryOffset);
    ctx.device().bindImageMemory2(vk::ArrayProxy<vk::BindImageMemoryInfo>(bindInfo));

    vk::ImageViewCreateInfo imageViewCreateInfo({}, *_image, vk::ImageViewType::e2D, _dataType, {}, viewRange());

    _imageView = vk::raii::ImageView(ctx.device(), imageViewCreateInfo);

    trySetVkRaiiObjectDebugName(ctx, _imageView, _imageInfo.debugName + " view (default)");

    // Create image view for each lod
    if (_imageInfo.mips > 1) {
        for (uint32_t m = 0; m < _imageInfo.mips; m++) {
            imageViewCreateInfo.setSubresourceRange(viewRange(m));
            const auto &view = _imageViewMips.emplace_back(ctx.device(), imageViewCreateInfo);
            trySetVkRaiiObjectDebugName(ctx, view, _imageInfo.debugName + " view (mip " + std::to_string(m) + ")");
        }
    }
}

void Image::uploadData(const Context &ctx, const void *data, size_t size, uint32_t mipLevels) {
    // Complete mip chains only need buffer copies; partial chains use linear-filtered blits.
    // Check before staging writes or recording commands, including uploads after setup.
    if (mipLevels < _imageInfo.mips) {
        const auto properties = ctx.physicalDevice().getFormatProperties(_dataType);
        const auto supported =
            _tiling == vk::ImageTiling::eLinear ? properties.linearTilingFeatures : properties.optimalTilingFeatures;
        requireFormatFeatures(supported, mipGenerationFeatures, _imageInfo.debugName, _dataType, _tiling,
                              "generate missing mip levels");
    }
    const auto elementSize = elementSizeFromVkFormat(_dataType);
    const auto baseWidth = static_cast<uint32_t>(_imageInfo.shape[1]);
    const auto baseHeight = static_cast<uint32_t>(_imageInfo.shape[2]);
    const auto depth = static_cast<uint32_t>(_imageInfo.shape[3]);
    const auto copiedMipLevels = std::min(mipLevels, _imageInfo.mips);
    const uint64_t requiredDataSize = mipLevels > 1 ? mipChainDataSize(copiedMipLevels) : baseDataSize();
    const bool requireExactSize = mipLevels <= 1;
    if (size < requiredDataSize || (requireExactSize && size != requiredDataSize)) {
        throw std::runtime_error("Expected image input size " +
                                 std::string(requireExactSize ? "to be " : "to be at least ") +
                                 std::to_string(requiredDataSize) + ", but got " + std::to_string(size) + " instead");
    }

    void *pBufferDeviceMemory = _memoryManager->mapStagingBufferMemory(0, size);
    std::memcpy(pBufferDeviceMemory, data, size);
    _memoryManager->unmapStagingBufferMemory();

    // Create Image barrier
    const auto aspectMask = getImageAspectMaskForVkFormat(_dataType);
    const auto accessFlag = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
    const auto memoryBarrier = vk::MemoryBarrier2(vk::PipelineStageFlagBits2::eAllCommands, accessFlag,
                                                  vk::PipelineStageFlagBits2::eAllCommands, accessFlag);
    auto imageBarrier = vk::ImageMemoryBarrier2();
    imageBarrier.srcAccessMask = vk::AccessFlagBits2::eNone;
    imageBarrier.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
    imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eTopOfPipe;
    imageBarrier.dstStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
    imageBarrier.oldLayout = _targetLayout;
    imageBarrier.newLayout = vk::ImageLayout::eTransferDstOptimal;
    imageBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.image = _image;
    imageBarrier.subresourceRange.aspectMask = aspectMask;
    imageBarrier.subresourceRange.baseMipLevel = 0;
    imageBarrier.subresourceRange.levelCount = _imageInfo.mips;
    imageBarrier.subresourceRange.baseArrayLayer = 0;
    imageBarrier.subresourceRange.layerCount = 1;

    // Setup of casting operation
    const vk::CommandPoolCreateInfo cmdPoolCreateInfo({vk::CommandPoolCreateFlagBits::eResetCommandBuffer},
                                                      ctx.familyQueueIdx());
    auto cmdPool = ctx.device().createCommandPool(cmdPoolCreateInfo);
    const vk::CommandBufferAllocateInfo cmdBufferAllocInfo(*cmdPool, vk::CommandBufferLevel::ePrimary, 1);
    vk::raii::CommandBuffer cmdBuffer = std::move(ctx.device().allocateCommandBuffers(cmdBufferAllocInfo).front());
    const vk::CommandBufferBeginInfo cmdBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    cmdBuffer.begin(cmdBufferBeginInfo);

    cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));

    if (mipLevels > 1) {
        // All mip levels are present in the file data — copy each level directly from the buffer.
        uint64_t bufferOffset = 0;
        auto mipWidth = baseWidth;
        auto mipHeight = baseHeight;

        for (uint32_t mip = 0; mip < copiedMipLevels; ++mip) {
            vk::BufferImageCopy mipRegion{};
            mipRegion.bufferOffset = bufferOffset;
            mipRegion.bufferRowLength = 0;
            mipRegion.bufferImageHeight = 0;
            mipRegion.imageSubresource.aspectMask = aspectMask;
            mipRegion.imageSubresource.mipLevel = mip;
            mipRegion.imageSubresource.baseArrayLayer = 0;
            mipRegion.imageSubresource.layerCount = 1;
            mipRegion.imageOffset = vk::Offset3D(0, 0, 0);
            mipRegion.imageExtent = vk::Extent3D(mipWidth, mipHeight, depth);

            cmdBuffer.copyBufferToImage(_memoryManager->getStagingBuffer(), _image,
                                        vk::ImageLayout::eTransferDstOptimal, mipRegion);

            bufferOffset += calculateMipDataSize(mipWidth, mipHeight, depth, elementSize);
            mipWidth = std::max(mipWidth / 2u, 1u);
            mipHeight = std::max(mipHeight / 2u, 1u);
        }

        // Transition all mip levels that came from file to eTransferSrcOptimal
        imageBarrier.subresourceRange.baseMipLevel = 0;
        imageBarrier.subresourceRange.levelCount = copiedMipLevels;
        imageBarrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
        imageBarrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
        imageBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
        imageBarrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
        imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
        cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));

        if (copiedMipLevels < _imageInfo.mips) {
            // Some mip levels are missing in the file data. Generate remaining levels by blitting.
            vk::ImageBlit2 blit{};
            blit.srcSubresource.baseArrayLayer = 0;
            blit.srcSubresource.layerCount = 1;
            blit.srcSubresource.aspectMask = aspectMask;
            blit.dstSubresource.baseArrayLayer = 0;
            blit.dstSubresource.layerCount = 1;
            blit.dstSubresource.aspectMask = aspectMask;

            for (uint32_t i = copiedMipLevels; i < _imageInfo.mips; ++i) {
                const auto srcMipWidth = static_cast<int32_t>(calculateMipDimension(baseWidth, i - 1));
                const auto srcMipHeight = static_cast<int32_t>(calculateMipDimension(baseHeight, i - 1));
                const auto dstMipWidth = static_cast<int32_t>(calculateMipDimension(baseWidth, i));
                const auto dstMipHeight = static_cast<int32_t>(calculateMipDimension(baseHeight, i));

                blit.srcOffsets[0] = vk::Offset3D(0, 0, 0);
                blit.srcOffsets[1] = vk::Offset3D(srcMipWidth, srcMipHeight, 1);
                blit.srcSubresource.mipLevel = i - 1;
                blit.dstOffsets[0] = vk::Offset3D(0, 0, 0);
                blit.dstOffsets[1] = vk::Offset3D(dstMipWidth, dstMipHeight, 1);
                blit.dstSubresource.mipLevel = i;
                cmdBuffer.blitImage2(vk::BlitImageInfo2(_image, vk::ImageLayout::eTransferSrcOptimal, _image,
                                                        vk::ImageLayout::eTransferDstOptimal, blit,
                                                        vk::Filter::eLinear));

                imageBarrier.subresourceRange.baseMipLevel = i;
                imageBarrier.subresourceRange.levelCount = 1;
                imageBarrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
                imageBarrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
                imageBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
                imageBarrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
                imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
                cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));
            }
        }
    } else {
        // No mips in file — copy base level then generate remaining mips via blit.
        vk::BufferImageCopy region{};
        const vk::Extent3D extent(static_cast<uint32_t>(_imageInfo.shape[1]),
                                  static_cast<uint32_t>(_imageInfo.shape[2]),
                                  static_cast<uint32_t>(_imageInfo.shape[3]));
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = aspectMask;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = vk::Offset3D(0, 0, 0);
        region.imageExtent = extent;

        cmdBuffer.copyBufferToImage(_memoryManager->getStagingBuffer(), _image, vk::ImageLayout::eTransferDstOptimal,
                                    region);

        // Create blit command
        vk::ImageBlit2 blit{};
        blit.srcSubresource.baseArrayLayer = 0;
        blit.srcSubresource.layerCount = 1;
        blit.srcSubresource.aspectMask = aspectMask;
        blit.dstSubresource.baseArrayLayer = 0;
        blit.dstSubresource.layerCount = 1;
        blit.dstSubresource.aspectMask = aspectMask;

        auto mipWidth = static_cast<int32_t>(_imageInfo.shape[1]);
        auto mipHeight = static_cast<int32_t>(_imageInfo.shape[2]);
        for (uint32_t i = 1; i < _imageInfo.mips; i++) {
            // Barrier before each blit: transition previous level from dst to src
            imageBarrier.subresourceRange.baseMipLevel = i - 1;
            imageBarrier.subresourceRange.levelCount = 1;
            imageBarrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
            imageBarrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
            imageBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
            imageBarrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
            imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
            cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));

            blit.srcOffsets[0] = vk::Offset3D(0, 0, 0);
            blit.srcOffsets[1] = vk::Offset3D(mipWidth, mipHeight, 1);
            blit.srcSubresource.mipLevel = i - 1;
            blit.dstOffsets[0] = vk::Offset3D(0, 0, 0);
            blit.dstOffsets[1] = vk::Offset3D(std::max(mipWidth / 2, 1), std::max(mipHeight / 2, 1), 1);
            blit.dstSubresource.mipLevel = i;
            cmdBuffer.blitImage2(vk::BlitImageInfo2(_image, vk::ImageLayout::eTransferSrcOptimal, _image,
                                                    vk::ImageLayout::eTransferDstOptimal, blit, vk::Filter::eLinear));

            mipWidth = blit.dstOffsets[1].x;
            mipHeight = blit.dstOffsets[1].y;
        }

        // Restore the last miplevel to transfer source
        imageBarrier.subresourceRange.baseMipLevel = _imageInfo.mips - 1;
        imageBarrier.subresourceRange.levelCount = 1;
        imageBarrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
        imageBarrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
        imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
        imageBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
        imageBarrier.dstAccessMask = vk::AccessFlagBits2::eTransferRead;
        cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));
    }

    const auto finalLayout = _targetLayout == vk::ImageLayout::eUndefined ? vk::ImageLayout::eGeneral : _targetLayout;
    // Transition all mip levels into the target image layout
    imageBarrier.subresourceRange.baseMipLevel = 0;
    imageBarrier.subresourceRange.levelCount = _imageInfo.mips;
    imageBarrier.oldLayout = vk::ImageLayout::eTransferSrcOptimal;
    imageBarrier.newLayout = finalLayout;
    imageBarrier.srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer;
    imageBarrier.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
    imageBarrier.dstStageMask = vk::PipelineStageFlagBits2::eAllCommands;
    imageBarrier.dstAccessMask = accessFlag;
    _targetLayout = imageBarrier.newLayout;
    cmdBuffer.pipelineBarrier2(vk::DependencyInfo((vk::DependencyFlags)0, memoryBarrier, {}, imageBarrier));

    cmdBuffer.end();
    vk::SubmitInfo submitInfo({}, {}, *cmdBuffer);
    auto queue = ctx.device().getQueue(ctx.familyQueueIdx(), 0);
    auto fence = ctx.device().createFence({});
    queue.submit(submitInfo, *fence);
    const auto timeout = WAIT_FOR_FENCE_TIMEOUT;
    auto res = ctx.device().waitForFences({*fence}, true, timeout);
    if (res != vk::Result::eSuccess) {
        throw std::runtime_error("Error while waiting for fence.");
    }
}

void Image::upload(const Context &ctx, const ImageDataView &imageData) {
    if (imageData.shape != shape()) {
        throw std::runtime_error("Image::upload: provided shape does not match image shape");
    }
    if (imageData.format.has_value() && imageData.format.value() != dataType()) {
        throw std::runtime_error("Image::upload: provided format does not match image format");
    }
    if (imageData.mipLevels == 0 || imageData.mipLevels > _imageInfo.mips) {
        throw std::runtime_error("Image::upload: mipLevels must be between 1 and " + std::to_string(_imageInfo.mips));
    }
    const auto expectedSize = mipChainDataSize(imageData.mipLevels);
    if (imageData.size != expectedSize) {
        throw std::runtime_error("Image::upload: expected packed mip data size to be " + std::to_string(expectedSize) +
                                 ", but got " + std::to_string(imageData.size));
    }
    uploadData(ctx, imageData.data, imageData.size, imageData.mipLevels);
}

ImageData Image::download(const Context &ctx) {
    ImageData imageData;
    imageData.data = getImageData(ctx);
    imageData.shape = shape();
    imageData.mipLevels = 1;
    imageData.format = dataType();
    return imageData;
}

std::vector<std::byte> Image::getImageData(const Context &ctx) {
    const auto originalLayout = _targetLayout;
    if (_targetLayout != vk::ImageLayout::eGeneral) {
        transitionLayout(ctx, vk::ImageLayout::eGeneral);
    }

    // Use staging buffer to get image data
    const vk::CommandPoolCreateInfo cmdPoolCreateInfo({vk::CommandPoolCreateFlagBits::eResetCommandBuffer},
                                                      ctx.familyQueueIdx());
    auto cmdPool = ctx.device().createCommandPool(cmdPoolCreateInfo);
    const vk::CommandBufferAllocateInfo cmdBufferAllocInfo(*cmdPool, vk::CommandBufferLevel::ePrimary, 1);
    vk::raii::CommandBuffer cmdBuffer = std::move(ctx.device().allocateCommandBuffers(cmdBufferAllocInfo).front());
    const vk::CommandBufferBeginInfo cmdBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);
    cmdBuffer.begin(cmdBufferBeginInfo);

    vk::BufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = getImageAspectMaskForVkFormat(_dataType);
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = vk::Offset3D(0, 0, 0);
    region.imageExtent =
        vk::Extent3D(static_cast<uint32_t>(_imageInfo.shape[1]), static_cast<uint32_t>(_imageInfo.shape[2]),
                     static_cast<uint32_t>(_imageInfo.shape[3]));

    cmdBuffer.copyImageToBuffer(_image, vk::ImageLayout::eGeneral, _memoryManager->getStagingBuffer(), {region});
    const vk::MemoryBarrier2 hostReadBarrier{vk::PipelineStageFlagBits2::eCopy, vk::AccessFlagBits2::eTransferWrite,
                                             vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead};
    cmdBuffer.pipelineBarrier2(vk::DependencyInfo({}, hostReadBarrier));
    cmdBuffer.end();

    vk::SubmitInfo submitInfo({}, {}, *cmdBuffer);
    auto queue = ctx.device().getQueue(ctx.familyQueueIdx(), 0);
    auto fence = ctx.device().createFence({});
    queue.submit(submitInfo, *fence);
    const auto timeout = WAIT_FOR_FENCE_TIMEOUT;
    auto res = ctx.device().waitForFences({*fence}, true, timeout);
    if (res != vk::Result::eSuccess) {
        throw std::runtime_error("Error while waiting for fence.");
    }

    std::vector<std::byte> data(baseDataSize());
    const void *pBufferDeviceMemory = _memoryManager->mapStagingBufferMemory(0, data.size());
    std::memcpy(data.data(), pBufferDeviceMemory, data.size());
    _memoryManager->unmapStagingBufferMemory();
    if (originalLayout != vk::ImageLayout::eUndefined && originalLayout != vk::ImageLayout::eGeneral) {
        transitionLayout(ctx, originalLayout);
    }
    return data;
}

void Image::store(const Context &ctx, const std::string &filename) {
    const auto *handler = getImageFormatHandler(filename);
    if (!handler) {
        throw std::runtime_error("Unsupported image destination format: " + filename);
    }
    const auto data = getImageData(ctx);
    handler->saveData(filename, ImageSaveOptions{shape(), dataType(), data});
}

bool Image::isSampled() const { return _imageInfo.isSampled; }

const std::string &Image::debugName() const { return _imageInfo.debugName; }

void Image::setTrackedLayout(vk::ImageLayout layout) const { _targetLayout = layout; }

vk::ImageLayout Image::getImageLayout() const { return _targetLayout; }

vk::ImageLayout Image::getDispatchLayout() const {
    return _targetLayout == vk::ImageLayout::eTensorAliasingARM ? vk::ImageLayout::eGeneral : _targetLayout;
}
} // namespace mlsdk::scenariorunner
