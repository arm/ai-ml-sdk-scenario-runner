/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pipeline.hpp"
#include "logging.hpp"
#include "utils.hpp"

#include "scenario_runner/command_types.hpp"

#include "spirv-tools/libspirv.hpp"
#include "vulkan_debug_utils.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>

namespace mlsdk::scenariorunner {

namespace {
using SpecConstantValue = decltype(SpecializationConstant::value);
constexpr auto specConstValueSize = sizeof(SpecConstantValue);

#ifdef VK_ARM_tensors2
class ScaledConstantDescription {
  public:
    ScaledConstantDescription(vk::Format format, const vgflib::DataView<int64_t> &shape,
                              const vgflib::DataView<int64_t> &strides, const VgfView::ScaledConstantConfig &config,
                              size_t dataSize);

    const vk::BlockScaledTensorDescriptionARM &getDescription() const { return description; }

  private:
    std::vector<int64_t> scaleShape;
    std::vector<int64_t> scaleStrides;
    std::array<vk::TensorDescriptionARM, 2> planes;
    vk::BlockScaledTensorDescriptionARM description;
};

ScaledConstantDescription::ScaledConstantDescription(vk::Format format, const vgflib::DataView<int64_t> &shape,
                                                     const vgflib::DataView<int64_t> &strides,
                                                     const VgfView::ScaledConstantConfig &config, size_t dataSize) {
    constexpr uint32_t ocpMicroscalingBlockSize = 32;
    if (config.blockShape.size() != 1 || config.blockShape[0] != ocpMicroscalingBlockSize ||
        config.scaleFormat != vgflib::ScaleFormat::E8M0) {
        throw std::runtime_error("Scaled graph constants require 32-value blocks and E8M0 scales");
    }
    const auto blockSize = config.blockShape[0];
    switch (format) {
    case vk::Format::eR8SfloatFpencodingFloat8E4M3ARM:
    case vk::Format::eR8SfloatFpencodingFloat8E5M2ARM:
    case vk::Format::eR8SfloatFpencodingMxint8ARM:
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E2M3ARM:
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E3M2ARM:
    case vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat4E2M1ARM:
        break;
    default:
        throw std::runtime_error("Unsupported scaled graph constant value format");
    }
    if (shape.empty() || *(shape.end() - 1) % blockSize != 0) {
        throw std::runtime_error("Scaled graph constant dimensions must be divisible by the block shape");
    }
    const auto valueStorageBytes = vk::blockSize(format);
    const auto valueBlockExtent = vk::blockExtent(format)[0];
    const auto valueBlockBytes = static_cast<size_t>(blockSize) * valueStorageBytes / valueBlockExtent;
    size_t blockCount = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        const auto dimension = shape.data()[i];
        if (dimension <= 0) {
            throw std::runtime_error("Scaled graph constant payload does not match its shape");
        }
        const auto extent = static_cast<uint64_t>(dimension) / (i + 1 == shape.size() ? blockSize : 1);
        if (extent > dataSize / blockCount) {
            throw std::runtime_error("Scaled graph constant payload does not match its shape");
        }
        blockCount *= static_cast<size_t>(extent);
    }
    if (blockCount > dataSize / valueBlockBytes) {
        throw std::runtime_error("Scaled graph constant payload does not match its shape");
    }
    size_t valueSize = blockCount * valueBlockBytes;
    if (!strides.empty()) {
        if (strides.size() != shape.size() || *(strides.end() - 1) != valueStorageBytes) {
            throw std::runtime_error("Scaled graph constant strides must match the shape rank and storage block size");
        }
        valueSize = valueStorageBytes;
        scaleStrides.resize(strides.size(), 1);
        for (size_t i = shape.size(); i != 0; --i) {
            const auto stride = strides.data()[i - 1];
            const auto dimension =
                static_cast<size_t>(shape.data()[i - 1] / (i == shape.size() ? valueBlockExtent : 1));
            if (stride <= 0 || static_cast<uint64_t>(stride) < valueSize ||
                static_cast<uint64_t>(stride) > dataSize / dimension) {
                throw std::runtime_error("Scaled graph constant strides overlap or exceed the payload");
            }
            valueSize = static_cast<size_t>(stride) * dimension;
            if (i < shape.size()) {
                if (stride % static_cast<int64_t>(valueBlockBytes) != 0) {
                    throw std::runtime_error("Scaled graph constant strides must align to whole blocks");
                }
                scaleStrides[i - 1] = stride / static_cast<int64_t>(valueBlockBytes);
            }
        }
    }
    if (valueSize % valueBlockBytes != 0 || dataSize - valueSize != valueSize / valueBlockBytes) {
        throw std::runtime_error("Scaled graph constant payload must contain values followed by scales");
    }

    scaleShape.assign(shape.begin(), shape.end());
    scaleShape.back() /= blockSize;
    planes[0] = vk::TensorDescriptionARM(vk::TensorTilingARM::eLinear, format, static_cast<uint32_t>(shape.size()),
                                         shape.begin(), strides.empty() ? nullptr : strides.begin(),
                                         vk::TensorUsageFlagBitsARM::eDataGraph);
    planes[1] = vk::TensorDescriptionARM(
        vk::TensorTilingARM::eLinear, vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM,
        static_cast<uint32_t>(scaleShape.size()), scaleShape.data(),
        scaleStrides.empty() ? nullptr : scaleStrides.data(), vk::TensorUsageFlagBitsARM::eDataGraph);
    static constexpr std::array planeTypes{vk::TensorPlaneARM::eValues, vk::TensorPlaneARM::eScales};
    description =
        vk::BlockScaledTensorDescriptionARM(vk::TensorBlockScalingSchemeARM::ePlanarOcpMicroscaling,
                                            static_cast<uint32_t>(planes.size()), planeTypes.data(), planes.data());
}
#endif

template <typename T, typename U> inline void insertAfter(T *current, U *next) {
    next->pNext = current->pNext;
    current->pNext = next;
}

bool makePipelineRobustnessCreateInfo(const Context &ctx, vk::PipelineRobustnessCreateInfo &info) {
    if (!ctx.robustnessFeaturesEnabled() || !ctx._optionals.pipeline_robustness) {
        return false;
    }

    info.storageBuffers = vk::PipelineRobustnessBufferBehavior::eRobustBufferAccess;
    info.uniformBuffers = vk::PipelineRobustnessBufferBehavior::eRobustBufferAccess;
    info.vertexInputs = vk::PipelineRobustnessBufferBehavior::eRobustBufferAccess;
    info.images = vk::PipelineRobustnessImageBehavior::eDeviceDefault;
    return true;
}

void throwOnPipelineCacheMiss(const vk::raii::Pipeline &pipeline, const std::shared_ptr<PipelineCache> &pipelineCache,
                              const std::string &pipelineName) {
    if (pipelineCache && pipelineCache->failOnCacheMiss() &&
        (!pipelineCache->wasPipelineCacheHit() ||
         pipeline.getConstructorSuccessCode() == vk::Result::ePipelineCompileRequired)) {
        throw std::runtime_error("Pipeline cache miss for pipeline: " + pipelineName);
    }
}

vk::raii::ShaderModule createShaderModuleFromCode(const Context &ctx, const uint32_t *spvCode, const size_t spvSize) {
    // Validate before creating the shader module
    spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_6);
    tools.SetMessageConsumer(SPIRVMessageConsumer);
    if (!tools.Validate(spvCode, spvSize)) {
        throw std::runtime_error("Failed to validate SPIR-V module");
    }
    const vk::ShaderModuleCreateInfo shaderCreateInfo({}, spvSize * sizeof(uint32_t), spvCode);
    return {ctx.device(), shaderCreateInfo};
}

vk::raii::ShaderModule createShaderModule(const Context &ctx, const ShaderInfo &shaderInfo) {
    if (!shaderInfo.src || shaderInfo.src->empty()) {
        throw std::runtime_error("Shader resource missing src: " + shaderInfo.debugName);
    }
    return createShaderModuleFromCode(ctx, shaderInfo.src->data(), shaderInfo.src->size());
}

std::vector<vk::DescriptorSetLayout>
rawLayouts(const std::vector<vk::raii::DescriptorSetLayout> &descriptorSetLayouts) {
    std::vector<vk::DescriptorSetLayout> layouts;
    layouts.reserve(descriptorSetLayouts.size());
    for (const auto &raiiLayout : descriptorSetLayouts) {
        layouts.push_back(*raiiLayout);
    }
    return layouts;
}

vk::raii::PipelineLayout
createPipelineLayout(const Context &ctx, const std::vector<vk::raii::DescriptorSetLayout> &descriptorSetLayouts,
                     uint32_t pushConstantsSize = 0,
                     vk::ShaderStageFlags pushConstantStages = vk::ShaderStageFlagBits::eCompute) {
    auto layouts = rawLayouts(descriptorSetLayouts);
    if (pushConstantsSize > 0) {
        const vk::PushConstantRange pushConstantRange(pushConstantStages, 0, pushConstantsSize);
        const vk::PipelineLayoutCreateInfo pipelineLayoutCreateInfo({}, layouts, pushConstantRange);
        return {ctx.device(), pipelineLayoutCreateInfo};
    }

    const vk::PipelineLayoutCreateInfo pipelineLayoutCreateInfo({}, layouts);
    return {ctx.device(), pipelineLayoutCreateInfo};
}

vk::raii::DescriptorSetLayout createDescriptorSetLayout(const Context &ctx, const std::vector<TypedBinding> &bindings) {
    std::vector<vk::DescriptorSetLayoutBinding> descBindings;
    for (const auto &binding : bindings) {
        const vk::DescriptorSetLayoutBinding descBinding(binding.id, binding.vkDescriptorType, 1,
                                                         vk::ShaderStageFlagBits::eAll);
        descBindings.emplace_back(descBinding);
    }
    const vk::DescriptorSetLayoutCreateInfo descSetLayoutCreateInfo({}, descBindings);
    return {ctx.device(), descSetLayoutCreateInfo};
}

std::vector<std::vector<TypedBinding>> splitOutSets(const std::vector<TypedBinding> &allBindings) {
    std::vector<std::vector<TypedBinding>> setBindings;

    for (const auto &bindingDesc : allBindings) {
        while (setBindings.size() <= static_cast<size_t>(bindingDesc.set)) {
            setBindings.emplace_back();
        }

        setBindings[bindingDesc.set].push_back(bindingDesc);
    }

    return setBindings;
}

} // namespace

namespace {

void makeResourceInfos(const std::vector<TypedBinding> &bindings, const DataManager &dataManager,
                       std::vector<vk::TensorDescriptionARM> &tensorDescriptions,
                       std::vector<vk::DataGraphPipelineResourceInfoARM> &resourceInfos,
                       std::vector<vk::DataGraphPipelineResourceInfoImageLayoutARM> &imageLayouts
#ifdef VK_ARM_tensors2
                       ,
                       std::vector<vk::BlockScaledTensorDescriptionARM> &scaledDescriptions
#endif
) {
    tensorDescriptions.reserve(tensorDescriptions.size() + bindings.size());
    resourceInfos.reserve(resourceInfos.size() + bindings.size());
    imageLayouts.reserve(imageLayouts.size() + bindings.size());
#ifdef VK_ARM_tensors2
    scaledDescriptions.reserve(bindings.size());
#endif

    for (const auto &binding : bindings) {
        if (const auto *tensorId = std::get_if<TensorId>(&binding.resource)) {
            const auto &tensor = dataManager.getTensor(*tensorId);
#ifdef VK_ARM_tensors2
            if (tensor.blockScaling()) {
                scaledDescriptions.push_back(tensor.blockScaledDescription());
                resourceInfos.emplace_back(binding.set, binding.id, 0, &scaledDescriptions.back());
                continue;
            }
#endif
            const auto &shape = tensor.shape();
            const auto &stridesVec = tensor.dimStrides();
            const auto *strides = stridesVec.empty() ? nullptr : stridesVec.data();

            tensorDescriptions.emplace_back(tensor.tiling(), tensor.dataType(), static_cast<uint32_t>(shape.size()),
                                            shape.data(), strides, tensor.usage());
            resourceInfos.emplace_back(static_cast<uint32_t>(binding.set), static_cast<uint32_t>(binding.id), 0,
                                       &tensorDescriptions.back());
            continue;
        }

        if (const auto *imageId = std::get_if<ImageId>(&binding.resource)) {
            const auto &image = dataManager.getImage(*imageId);

            imageLayouts.emplace_back(image.getDispatchLayout());
            resourceInfos.emplace_back(static_cast<uint32_t>(binding.set), static_cast<uint32_t>(binding.id), 0,
                                       &imageLayouts.back());
            continue;
        }

        throw std::runtime_error("Unsupported graph pipeline resource");
    }
}
} // namespace

void Pipeline::createDescriptorSetLayouts(const Context &ctx, const std::vector<TypedBinding> &bindings) {
    for (const auto &setBindings : splitOutSets(bindings)) {
        _descriptorSetLayouts.push_back(createDescriptorSetLayout(ctx, setBindings));
    }
}

void Pipeline::computePipelineCommon(const Context &ctx, const ShaderInfo &shaderInfo,
                                     const std::shared_ptr<PipelineCache> &pipelineCache) {
    _pipelineLayout = createPipelineLayout(ctx, _descriptorSetLayouts, shaderInfo.pushConstantsSize,
                                           vk::ShaderStageFlagBits::eCompute);
    _pushConstantStages = shaderInfo.pushConstantsSize > 0
                              ? static_cast<vk::ShaderStageFlags>(vk::ShaderStageFlagBits::eCompute)
                              : vk::ShaderStageFlags{};

    std::vector<vk::SpecializationMapEntry> specMapEntries(shaderInfo.specializationConstants.size());
    std::vector<SpecConstantValue> specConstValues(shaderInfo.specializationConstants.size());
    for (uint32_t i = 0, offset = 0; i < static_cast<uint32_t>(shaderInfo.specializationConstants.size());
         ++i, offset += specConstValueSize) {
        const auto &specConst = shaderInfo.specializationConstants[i];
        specMapEntries[i] = vk::SpecializationMapEntry(static_cast<uint32_t>(specConst.id), offset, specConstValueSize);
        specConstValues[i] = specConst.value;
    }

    const vk::SpecializationInfo specInfo(static_cast<uint32_t>(specMapEntries.size()), specMapEntries.data(),
                                          specConstValues.size() * specConstValueSize, specConstValues.data());
    const vk::SpecializationInfo *specInfoPtr = shaderInfo.specializationConstants.empty() ? nullptr : &specInfo;

    const vk::PipelineShaderStageCreateInfo pipelineShaderStageCreateInfo(
        {}, vk::ShaderStageFlagBits::eCompute, *_shader, shaderInfo.entry.c_str(), specInfoPtr);

    vk::PipelineCreateFlags flags{};
    const void *pNext{nullptr};
    const vk::raii::PipelineCache *vkPipelineCache{nullptr};
    if (pipelineCache) {
        if (pipelineCache->failOnCacheMiss()) {
            flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
        }
        pNext = pipelineCache->getCacheFeedbackCreateInfo(_type);
        vkPipelineCache = pipelineCache->get();
    }

    vk::ComputePipelineCreateInfo computePipelineCreateInfo(flags, pipelineShaderStageCreateInfo, *_pipelineLayout, {},
                                                            {}, pNext);
    vk::PipelineRobustnessCreateInfo pipelineRobustnessInfo{};
    if (makePipelineRobustnessCreateInfo(ctx, pipelineRobustnessInfo)) {
        insertAfter(&computePipelineCreateInfo, &pipelineRobustnessInfo);
    }
    _pipeline = vk::raii::Pipeline(ctx.device(), vkPipelineCache, computePipelineCreateInfo);
    throwOnPipelineCacheMiss(_pipeline, pipelineCache, shaderInfo.debugName);

    trySetVkRaiiObjectDebugName(ctx, _pipeline, _debugName);
}

void Pipeline::graphicsPipelineCommon(const Context &ctx, const ShaderInfo &vertexShaderInfo,
                                      const ShaderInfo &fragmentShaderInfo,
                                      const std::vector<vk::Format> &colorAttachmentFormats,
                                      const std::shared_ptr<PipelineCache> &pipelineCache) {
    const uint32_t pushConstantsSize =
        std::max(vertexShaderInfo.pushConstantsSize, fragmentShaderInfo.pushConstantsSize);
    const vk::ShaderStageFlags graphicsStages =
        pushConstantsSize > 0
            ? static_cast<vk::ShaderStageFlags>(vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment)
            : vk::ShaderStageFlags{};
    _pipelineLayout = createPipelineLayout(ctx, _descriptorSetLayouts, pushConstantsSize, graphicsStages);
    _pushConstantStages = graphicsStages;

    auto buildSpecInfo = [](const ShaderInfo &shaderInfo, std::vector<vk::SpecializationMapEntry> &entries,
                            std::vector<SpecConstantValue> &values,
                            vk::SpecializationInfo &info) -> const vk::SpecializationInfo * {
        if (shaderInfo.specializationConstants.empty()) {
            return nullptr;
        }
        entries.resize(shaderInfo.specializationConstants.size());
        values.resize(shaderInfo.specializationConstants.size());
        for (uint32_t i = 0, offset = 0; i < static_cast<uint32_t>(shaderInfo.specializationConstants.size());
             ++i, offset += specConstValueSize) {
            const auto &specConst = shaderInfo.specializationConstants[i];
            entries[i] = vk::SpecializationMapEntry(static_cast<uint32_t>(specConst.id), offset, specConstValueSize);
            values[i] = specConst.value;
        }
        info = vk::SpecializationInfo(static_cast<uint32_t>(entries.size()), entries.data(),
                                      values.size() * specConstValueSize, values.data());
        return &info;
    };

    std::vector<vk::SpecializationMapEntry> vertexSpecEntries;
    std::vector<SpecConstantValue> vertexSpecValues;
    vk::SpecializationInfo vertexSpecInfo;
    const vk::SpecializationInfo *vertexSpecPtr =
        buildSpecInfo(vertexShaderInfo, vertexSpecEntries, vertexSpecValues, vertexSpecInfo);

    std::vector<vk::SpecializationMapEntry> fragmentSpecEntries;
    std::vector<SpecConstantValue> fragmentSpecValues;
    vk::SpecializationInfo fragmentSpecInfo;
    const vk::SpecializationInfo *fragmentSpecPtr =
        buildSpecInfo(fragmentShaderInfo, fragmentSpecEntries, fragmentSpecValues, fragmentSpecInfo);

    vk::PipelineShaderStageCreateInfo vertexStageInfo({}, vk::ShaderStageFlagBits::eVertex, *_shader,
                                                      vertexShaderInfo.entry.c_str(), vertexSpecPtr);
    vk::PipelineShaderStageCreateInfo fragmentStageInfo({}, vk::ShaderStageFlagBits::eFragment, *_fragmentShader,
                                                        fragmentShaderInfo.entry.c_str(), fragmentSpecPtr);
    std::array shaderStages{vertexStageInfo, fragmentStageInfo};

    vk::PipelineVertexInputStateCreateInfo vertexInputState{};
    vk::PipelineInputAssemblyStateCreateInfo inputAssembly({}, vk::PrimitiveTopology::eTriangleList, VK_FALSE);
    vk::PipelineViewportStateCreateInfo viewportState({}, 1, nullptr, 1, nullptr);
    vk::PipelineRasterizationStateCreateInfo rasterizationState({}, VK_FALSE, VK_FALSE, vk::PolygonMode::eFill,
                                                                vk::CullModeFlagBits::eNone, vk::FrontFace::eClockwise,
                                                                VK_FALSE, 0.0f, 0.0f, 0.0f, 1.0f);
    vk::PipelineMultisampleStateCreateInfo multisampleState({}, vk::SampleCountFlagBits::e1, VK_FALSE);

    vk::PipelineColorBlendAttachmentState colorBlendAttachment(VK_FALSE);
    colorBlendAttachment.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    vk::PipelineColorBlendStateCreateInfo colorBlendState{};
    colorBlendState.setLogicOpEnable(VK_FALSE);
    colorBlendState.setLogicOp(vk::LogicOp::eCopy);
    const std::vector<vk::PipelineColorBlendAttachmentState> colorBlendAttachments(colorAttachmentFormats.size(),
                                                                                   colorBlendAttachment);
    if (!colorBlendAttachments.empty()) {
        colorBlendState.setAttachmentCount(static_cast<uint32_t>(colorBlendAttachments.size()));
        colorBlendState.setPAttachments(colorBlendAttachments.data());
    } else {
        colorBlendState.setAttachmentCount(0);
        colorBlendState.setPAttachments(nullptr);
    }

    std::array dynamicStates{vk::DynamicState::eViewport, vk::DynamicState::eScissor};
    vk::PipelineDynamicStateCreateInfo dynamicState({}, dynamicStates);

    vk::PipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.setColorAttachmentCount(static_cast<uint32_t>(colorAttachmentFormats.size()));
    renderingInfo.setPColorAttachmentFormats(colorAttachmentFormats.empty() ? nullptr : colorAttachmentFormats.data());

    vk::GraphicsPipelineCreateInfo graphicsPipelineCreateInfo(
        {}, static_cast<uint32_t>(shaderStages.size()), shaderStages.data(), &vertexInputState, &inputAssembly, nullptr,
        &viewportState, &rasterizationState, &multisampleState, nullptr, &colorBlendState, &dynamicState,
        *_pipelineLayout);
    graphicsPipelineCreateInfo.setPNext(&renderingInfo);

    vk::PipelineRobustnessCreateInfo pipelineRobustnessInfo{};
    if (makePipelineRobustnessCreateInfo(ctx, pipelineRobustnessInfo)) {
        insertAfter(&renderingInfo, &pipelineRobustnessInfo);
    }

    vk::PipelineCreateFlags flags{};
    const vk::raii::PipelineCache *vkPipelineCache{nullptr};
    if (pipelineCache) {
        if (pipelineCache->failOnCacheMiss()) {
            flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
        }
        insertAfter(&renderingInfo, pipelineCache->getCacheFeedbackCreateInfo(_type));
        vkPipelineCache = pipelineCache->get();
    }
    graphicsPipelineCreateInfo.flags = flags;

    _pipeline = vk::raii::Pipeline(ctx.device(), vkPipelineCache, graphicsPipelineCreateInfo);
    throwOnPipelineCacheMiss(_pipeline, pipelineCache, _debugName);

    trySetVkRaiiObjectDebugName(ctx, _pipeline, _debugName);
}

Pipeline::Pipeline(const CommonArguments &args, const ShaderInfo &shaderInfo, const uint32_t *spvCode,
                   const size_t spvSize)
    : _type{PipelineType::Compute}, _debugName(args.debugName) {

    if ((spvCode != nullptr) && (spvSize > 0)) {
        _shader = createShaderModuleFromCode(args.ctx, spvCode, spvSize);
        trySetVkRaiiObjectDebugName(args.ctx, _shader, _debugName + " shader");
    } else {
        _shader = createShaderModule(args.ctx, shaderInfo);

        trySetVkRaiiObjectDebugName(args.ctx, _shader, shaderInfo.debugName);
    }

    createDescriptorSetLayouts(args.ctx, args.bindings);
    computePipelineCommon(args.ctx, shaderInfo, args.pipelineCache);
}

Pipeline::Pipeline(const CommonArguments &args, const ShaderInfo &vertexShaderInfo,
                   const ShaderInfo &fragmentShaderInfo, const std::vector<vk::Format> &colorAttachmentFormats)
    : _type{PipelineType::Graphics}, _shader{createShaderModule(args.ctx, vertexShaderInfo)},
      _debugName(args.debugName) {
    trySetVkRaiiObjectDebugName(args.ctx, _shader, vertexShaderInfo.debugName);

    _fragmentShader = createShaderModule(args.ctx, fragmentShaderInfo);
    trySetVkRaiiObjectDebugName(args.ctx, _fragmentShader, fragmentShaderInfo.debugName);

    createDescriptorSetLayouts(args.ctx, args.bindings);
    graphicsPipelineCommon(args.ctx, vertexShaderInfo, fragmentShaderInfo, colorAttachmentFormats, args.pipelineCache);
}

Pipeline::Pipeline(const CommonArguments &args, const uint32_t segmentIndex, const VgfView &vgfView,
                   const DataManager &dataManager, bool enableNeuralStatistics,
                   vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode)
    : _type{PipelineType::GraphCompute}, _debugName(args.debugName) {

    createDescriptorSetLayouts(args.ctx, args.bindings);
    _pipelineLayout = createPipelineLayout(args.ctx, _descriptorSetLayouts);

    // Setup tensor resource info
    std::vector<vk::TensorDescriptionARM> tensorDescriptions;
    std::vector<vk::DataGraphPipelineResourceInfoImageLayoutARM> imageLayouts;
    std::vector<vk::DataGraphPipelineResourceInfoARM> resourceInfos;
#ifdef VK_ARM_tensors2
    std::vector<vk::BlockScaledTensorDescriptionARM> scaledDescriptions;
#endif
    makeResourceInfos(args.bindings, dataManager, tensorDescriptions, resourceInfos, imageLayouts
#ifdef VK_ARM_tensors2
                      ,
                      scaledDescriptions
#endif
    );

    graphComputePipelineCommon(args.ctx, segmentIndex, vgfView, args.pipelineCache, resourceInfos,
                               enableNeuralStatistics, neuralStatisticsMode);
}

Pipeline::Pipeline(const CommonArguments &args, const ExternalDataGraphBinary &binaryData,
                   const DataManager &dataManager, bool enableNeuralStatistics,
                   vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode)
    : _type{PipelineType::GraphCompute}, _debugName(args.debugName) {
    const auto &binary = dataManager.getRawData(binaryData.binary).mapping();
    validateDataGraphBinaryHeader(static_cast<const uint8_t *>(binary.data()), binary.size());
    if (reinterpret_cast<std::uintptr_t>(binary.data()) % args.ctx.dataGraphPipelineBinaryDataAlignment() != 0) {
        throw std::runtime_error("Data graph binary mapping does not satisfy the device-required alignment");
    }

    createDescriptorSetLayouts(args.ctx, args.bindings);
    _pipelineLayout = createPipelineLayout(args.ctx, _descriptorSetLayouts);
    buildDataGraphBinaryPipeline(args.ctx, binary, binaryData.pipelineIdentifier, binaryData.useApplicationStorage,
                                 enableNeuralStatistics, neuralStatisticsMode);
}

Pipeline::Pipeline(const CommonArguments &args, const DataManager &dataManager, const TypedBinding &inputSearch,
                   const TypedBinding &inputTemplate, const TypedBinding &outputFlow,
                   const std::optional<TypedBinding> &inputHintMV, const std::optional<TypedBinding> &outputCost,
                   vk::DataGraphOpticalFlowPerformanceLevelARM performanceLevel,
                   vk::DataGraphOpticalFlowGridSizeFlagsARM gridSize, uint32_t inputWidth, uint32_t inputHeight)
    : _type{PipelineType::GraphCompute}, _debugName(args.debugName), _opticalFlowSession(true) {

    // Create descriptor set layouts from bindings
    std::vector<TypedBinding> bindings;
    bindings.reserve(5);
    bindings.emplace_back(inputSearch);
    bindings.emplace_back(inputTemplate);
    bindings.emplace_back(outputFlow);
    if (inputHintMV.has_value()) {
        bindings.emplace_back(inputHintMV.value());
    }
    if (outputCost.has_value()) {
        bindings.emplace_back(outputCost.value());
    }
    createDescriptorSetLayouts(args.ctx, bindings);
    _pipelineLayout = createPipelineLayout(args.ctx, _descriptorSetLayouts);

    const auto inputFormat = dataManager.getImage(std::get<ImageId>(inputSearch.resource)).dataType();
    const auto flowFormat = dataManager.getImage(std::get<ImageId>(outputFlow.resource)).dataType();
    vk::Format costFormat{};

    // We expect all bindings to be images (sampled or storage)
    vk::DataGraphOpticalFlowCreateFlagsARM flags{};
    std::vector<vk::DataGraphPipelineResourceInfoARM> resourceInfos;
    resourceInfos.reserve(bindings.size());

    std::vector<vk::DataGraphPipelineResourceInfoImageLayoutARM> resourceImageInfos;
    resourceImageInfos.reserve(bindings.size());

    std::vector<vk::DataGraphPipelineSingleNodeConnectionARM> connections;
    connections.reserve(bindings.size());

    auto addConnection = [&](const TypedBinding &binding, vk::DataGraphPipelineNodeConnectionTypeARM connection) {
        const auto *imageId = std::get_if<ImageId>(&binding.resource);
        if (imageId == nullptr || !dataManager.hasImage(*imageId)) {
            throw std::runtime_error("Optical flow pipeline expects image resources for all bindings");
        }

        vk::DataGraphPipelineSingleNodeConnectionARM conn{};
        conn.setSet(static_cast<uint32_t>(binding.set));
        conn.setBinding(static_cast<uint32_t>(binding.id));
        conn.setConnection(connection);
        connections.emplace_back(conn);

        vk::DataGraphPipelineResourceInfoImageLayoutARM imgInfo{};
        imgInfo.setLayout(vk::ImageLayout::eGeneral);
        resourceImageInfos.emplace_back(imgInfo);

        vk::DataGraphPipelineResourceInfoARM resInfo{};
        resInfo.setDescriptorSet(static_cast<uint32_t>(binding.set));
        resInfo.setBinding(static_cast<uint32_t>(binding.id));
        resInfo.setArrayElement(0);
        resInfo.setPNext(&resourceImageInfos.back());
        resourceInfos.emplace_back(resInfo);
    };

    addConnection(inputSearch, vk::DataGraphPipelineNodeConnectionTypeARM::eOpticalFlowReference);
    addConnection(inputTemplate, vk::DataGraphPipelineNodeConnectionTypeARM::eOpticalFlowInput);
    addConnection(outputFlow, vk::DataGraphPipelineNodeConnectionTypeARM::eOpticalFlowFlowVector);
    if (inputHintMV.has_value()) {
        addConnection(inputHintMV.value(), vk::DataGraphPipelineNodeConnectionTypeARM::eOpticalFlowHint);
        flags |= vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableHint;
    }
    if (outputCost.has_value()) {
        addConnection(outputCost.value(), vk::DataGraphPipelineNodeConnectionTypeARM::eOpticalFlowCost);
        flags |= vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableCost;
        costFormat = dataManager.getImage(std::get<ImageId>(outputCost.value().resource)).dataType();
    }

    vk::DataGraphPipelineSingleNodeCreateInfoARM singleNodeInfo{};
    singleNodeInfo.setNodeType(vk::DataGraphPipelineNodeTypeARM::eOpticalFlow);
    singleNodeInfo.setConnectionCount(static_cast<uint32_t>(connections.size()));
    singleNodeInfo.setPConnections(connections.data());

    vk::DataGraphPipelineOpticalFlowCreateInfoARM opticalFlowCreateInfo{};
    opticalFlowCreateInfo.setWidth(inputWidth);
    opticalFlowCreateInfo.setHeight(inputHeight);
    opticalFlowCreateInfo.setImageFormat(inputFormat);
    opticalFlowCreateInfo.setFlowVectorFormat(flowFormat);
    opticalFlowCreateInfo.setCostFormat(costFormat);
    opticalFlowCreateInfo.setOutputGridSize(gridSize);
    if (inputHintMV.has_value()) {
        opticalFlowCreateInfo.setHintGridSize(gridSize);
    }
    opticalFlowCreateInfo.setPerformanceLevel(performanceLevel);
    opticalFlowCreateInfo.setFlags(flags);
    singleNodeInfo.setPNext(&opticalFlowCreateInfo);

    const vk::raii::DeferredOperationKHR deferredOperation(nullptr);

    vk::PipelineCreateFlags2KHR flags2{};
    const vk::raii::PipelineCache *vkPipelineCache{nullptr};
    if (args.pipelineCache) {
        if (args.pipelineCache->failOnCacheMiss()) {
            flags2 |= vk::PipelineCreateFlagBits2KHR::eFailOnPipelineCompileRequired;
        }
        insertAfter(&opticalFlowCreateInfo, args.pipelineCache->getCacheFeedbackCreateInfo(_type));
        vkPipelineCache = args.pipelineCache->get();
    }

    vk::DataGraphPipelineCreateInfoARM pipelineCreateInfo{};
    pipelineCreateInfo.setFlags(flags2);
    pipelineCreateInfo.setLayout(*_pipelineLayout);
    pipelineCreateInfo.setResourceInfoCount(static_cast<uint32_t>(resourceInfos.size()));
    pipelineCreateInfo.setPResourceInfos(resourceInfos.data());
    pipelineCreateInfo.setPNext(&singleNodeInfo);

    _pipeline = vk::raii::Pipeline(args.ctx.device(), deferredOperation, vkPipelineCache, pipelineCreateInfo);
    throwOnPipelineCacheMiss(_pipeline, args.pipelineCache, _debugName);

    trySetVkRaiiObjectDebugName(args.ctx, _pipeline, _debugName);

    initSession(args.ctx);
}

void Pipeline::graphComputePipelineCommon(const Context &ctx, uint32_t segmentIndex, const VgfView &vgfView,
                                          const std::shared_ptr<PipelineCache> &pipelineCache,
                                          const std::vector<vk::DataGraphPipelineResourceInfoARM> &resourceInfos,
                                          bool enableNeuralStatistics,
                                          vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
    // Setup constant resource info
    const auto &constantBindings = vgfView.getSegmentConstantBindings(segmentIndex);
    std::vector<vk::TensorDescriptionARM> constantTensorDescriptions;
    constantTensorDescriptions.reserve(constantBindings.size());

    std::vector<vk::DataGraphPipelineConstantARM> constantInfos;
    constantInfos.reserve(constantBindings.size());

    std::vector<vk::DataGraphPipelineConstantTensorSemiStructuredSparsityInfoARM> sparsityInfos;
    sparsityInfos.reserve(constantBindings.size());
#ifdef VK_ARM_tensors2
    std::vector<ScaledConstantDescription> scaledDescriptions;
    scaledDescriptions.reserve(constantBindings.size());
#endif

    for (const auto &[graphConstantId, constantIndex] : constantBindings) {
        void *pNext = nullptr;

        auto constantData = vgfView.getConstantData(constantIndex);
        auto shape = vgfView.getConstantShape(constantIndex);
        auto vkFormat = vk::Format(vgfView.getConstantFormat(constantIndex));
        int64_t sparsityDimension = vgfView.getConstantSparsityDimension(constantIndex);
        if (sparsityDimension == vgflib::CONSTANT_INVALID_SPARSITY_DIMENSION) {
            throw std::runtime_error("Invalid constant metadata at index " + std::to_string(constantIndex));
        }

        if (const auto config = vgfView.getConstantScaledTensorConfig(constantIndex); config.has_value()) {
#ifdef VK_ARM_tensors2
            if (!ctx._optionals.tensor_block_scaled) {
                throw std::runtime_error("Scaled graph constants require the tensorBlockScaled device feature");
            }
            if (sparsityDimension >= 0) {
                throw std::runtime_error("Scaled graph constants cannot use sparse metadata");
            }
            const auto &scaled = scaledDescriptions.emplace_back(
                vkFormat, shape, vgfView.getConstantStrides(constantIndex), *config, constantData.size());
            constantInfos.emplace_back(graphConstantId, constantData.begin(), &scaled.getDescription());
            continue;
#else
            throw std::runtime_error("Scaled graph constants require VK_ARM_tensors2 headers");
#endif
        }

        if (sparsityDimension >= 0) {
            constexpr uint32_t zeroCount = 2;
            constexpr uint32_t groupSize = 4;

            sparsityInfos.emplace_back(static_cast<uint32_t>(sparsityDimension), zeroCount, groupSize, nullptr);
            pNext = &sparsityInfos.back();
        }

        constantTensorDescriptions.emplace_back(vk::TensorTilingARM::eLinear, vkFormat,
                                                static_cast<uint32_t>(shape.size()), shape.begin(),
                                                nullptr, // pStrides
                                                vk::TensorUsageFlagBitsARM::eDataGraph, pNext);
        constantInfos.emplace_back(graphConstantId, constantData.begin(), &constantTensorDescriptions.back());
    }

    // Compile SPIR-V code
    auto spv = vgfView.getSPVModuleCode(segmentIndex);
    _shader = createShaderModuleFromCode(ctx, spv.begin(), spv.size());
    trySetVkRaiiObjectDebugName(ctx, _shader, _debugName + " shader");

    auto entryPoint = vgfView.getModuleEntryPoint(segmentIndex);

    buildDataGraphPipeline(ctx, entryPoint, resourceInfos, constantInfos, pipelineCache, enableNeuralStatistics,
                           neuralStatisticsMode);
}

uint64_t Pipeline::getDataGraphPipelineMemoryRequirement() const {
    return std::accumulate(_sessionMemoryDataSizes.begin(), _sessionMemoryDataSizes.end(), uint64_t{0});
}

void Pipeline::initSession(const Context &ctx, bool enableNeuralStatistics,
                           vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
    // Create session for the pipeline
    vk::DataGraphPipelineSessionCreateFlagsARM sessionFlags{};
    if (_opticalFlowSession) {
        sessionFlags |= vk::DataGraphPipelineSessionCreateFlagBitsARM::eOpticalFlowCache;
    }
    vk::DataGraphPipelineSessionCreateInfoARM sessionCreateInfo{sessionFlags, *_pipeline};

    vk::DataGraphPipelineSessionNeuralStatisticsCreateInfoARM sessionNeuralStatsCreateInfo(neuralStatisticsMode);
    if (enableNeuralStatistics) {
        insertAfter(&sessionCreateInfo, &sessionNeuralStatsCreateInfo);
    }

    _session = vk::raii::DataGraphPipelineSessionARM{ctx.device(), sessionCreateInfo};

    // Get memory requirements
    vk::DataGraphPipelineSessionBindPointRequirementsInfoARM bindpointRequirementsInfo(*_session);
    auto bindPointReqs = ctx.device().getDataGraphPipelineSessionBindPointRequirementsARM(bindpointRequirementsInfo);

    std::vector<vk::BindDataGraphPipelineSessionMemoryInfoARM> bindInfos;
    for (auto &bindPointReq : bindPointReqs) {
        if (bindPointReq.bindPointType != vk::DataGraphPipelineSessionBindPointTypeARM::eMemory) {
            continue;
        }

        for (uint32_t objectIndex = 0; objectIndex < bindPointReq.numObjects; ++objectIndex) {
            vk::DataGraphPipelineSessionMemoryRequirementsInfoARM memoryRequirementsInfo(
                *_session, bindPointReq.bindPoint, objectIndex);
            const VkMemoryRequirements2 memoryReqs =
                ctx.device().getDataGraphPipelineSessionMemoryRequirementsARM(memoryRequirementsInfo);

            mlsdk::logging::info("Datagraph pipeline session memory requirement: " +
                                 std::to_string(memoryReqs.memoryRequirements.size));

            //  Allocate memory for the session
            if (memoryReqs.memoryRequirements.size > 0) {
                const bool isNeuralStatisticsBindPoint =
                    bindPointReq.bindPoint == vk::DataGraphPipelineSessionBindPointARM::eNeuralAcceleratorStatistics;
                vk::MemoryPropertyFlags memoryFlags;
                if (ctx.sessionMemoryDumpEnabled()) {
                    mlsdk::logging::warning(
                        "Enabling session memory dumping is known to cause issues on certain GPUs.");
                    memoryFlags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
                } else if (enableNeuralStatistics && isNeuralStatisticsBindPoint) {
                    memoryFlags = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
                } else {
                    memoryFlags = vk::MemoryPropertyFlagBits::eDeviceLocal;
                }
                auto memoryTypeIdx = findMemoryIdx(ctx, memoryReqs.memoryRequirements.memoryTypeBits, memoryFlags);

                vk::MemoryAllocateInfo allocateInfo(memoryReqs.memoryRequirements.size, memoryTypeIdx);
                _sessionMemory.emplace_back(ctx.device(), allocateInfo);
                _sessionMemoryDataSizes.push_back(memoryReqs.memoryRequirements.size);

                if (isNeuralStatisticsBindPoint) {
                    if (_neuralStatisticsMemoryInfo.has_value()) {
                        throw std::runtime_error("More than one bind point for Neural Statistics");
                    }
                    _neuralStatisticsMemoryInfo = {static_cast<uint32_t>(_sessionMemory.size() - 1),
                                                   memoryReqs.memoryRequirements.size};
                }

                // Bind memory to session
                bindInfos.emplace_back(*_session, bindPointReq.bindPoint, objectIndex, *_sessionMemory.back());
            }
        }
    }

    if (!bindInfos.empty()) {
        ctx.device().bindDataGraphPipelineSessionMemoryARM(bindInfos);
    }
}

void Pipeline::buildDataGraphPipeline(const Context &ctx, const std::string &entry,
                                      const std::vector<vk::DataGraphPipelineResourceInfoARM> &resourceInfos,
                                      const std::vector<vk::DataGraphPipelineConstantARM> &constantInfos,
                                      const std::shared_ptr<PipelineCache> &pipelineCache, bool enableNeuralStatistics,
                                      vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
    vk::DataGraphPipelineShaderModuleCreateInfoARM shaderModuleInfo(
        *_shader, entry.c_str(), nullptr, static_cast<uint32_t>(constantInfos.size()), constantInfos.data(), nullptr);

    vk::DataGraphPipelineNeuralStatisticsCreateInfoARM neuralStatsCreateInfo(enableNeuralStatistics);
    if (enableNeuralStatistics) {
        insertAfter(&shaderModuleInfo, &neuralStatsCreateInfo);
    }

    const vk::raii::DeferredOperationKHR deferredOperation(nullptr);

    vk::PipelineCreateFlags2KHR flags{};
    const vk::raii::PipelineCache *vkPipelineCache{nullptr};
    if (pipelineCache) {
        if (pipelineCache->failOnCacheMiss()) {
            flags |= vk::PipelineCreateFlagBits2KHR::eFailOnPipelineCompileRequired;
        }
        insertAfter(&shaderModuleInfo, pipelineCache->getCacheFeedbackCreateInfo(_type));
        vkPipelineCache = pipelineCache->get();
    }

    const vk::DataGraphPipelineCreateInfoARM pipelineCreateInfo(
        flags, *_pipelineLayout, static_cast<uint32_t>(resourceInfos.size()), resourceInfos.data(), &shaderModuleInfo);
    _pipeline = vk::raii::Pipeline(ctx.device(), deferredOperation, vkPipelineCache, pipelineCreateInfo);
    throwOnPipelineCacheMiss(_pipeline, pipelineCache, _debugName);

    trySetVkRaiiObjectDebugName(ctx, _pipeline, _debugName);

    initSession(ctx, enableNeuralStatistics, neuralStatisticsMode);
}

void Pipeline::buildDataGraphBinaryPipeline(const Context &ctx, const MemoryMap &binary,
                                            const std::optional<std::vector<uint8_t>> &identifier,
                                            bool useApplicationStorage, bool enableNeuralStatistics,
                                            vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
#ifdef VK_ARM_data_graph_binaries
    vk::DataGraphPipelineBinaryCreateInfoARM binaryInfo(useApplicationStorage, binary.size(), binary.data());
    vk::DataGraphPipelineIdentifierCreateInfoARM identifierInfo;
    if (identifier) {
        if (identifier->empty() || identifier->size() > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Data graph binary pipeline identifier size is invalid");
        }
        identifierInfo =
            vk::DataGraphPipelineIdentifierCreateInfoARM(static_cast<uint32_t>(identifier->size()), identifier->data());
        insertAfter(&binaryInfo, &identifierInfo);
    }
    vk::DataGraphPipelineNeuralStatisticsCreateInfoARM neuralStatsCreateInfo(enableNeuralStatistics);
    if (enableNeuralStatistics) {
        insertAfter(&binaryInfo, &neuralStatsCreateInfo);
    }

    const vk::DataGraphPipelineCreateInfoARM pipelineCreateInfo({}, *_pipelineLayout, 0, nullptr, &binaryInfo);
    const vk::raii::DeferredOperationKHR deferredOperation(nullptr);
    _pipeline = vk::raii::Pipeline(ctx.device(), deferredOperation, nullptr, pipelineCreateInfo);
    const auto result = _pipeline.getConstructorSuccessCode();
    if (result != vk::Result::eSuccess) {
        throw std::runtime_error("Data graph binary pipeline '" + _debugName + "' creation returned " +
                                 vk::to_string(result));
    }
    if (!*_pipeline) {
        throw std::runtime_error("Data graph binary pipeline '" + _debugName + "' creation returned a null pipeline");
    }

    trySetVkRaiiObjectDebugName(ctx, _pipeline, _debugName);
    initSession(ctx, enableNeuralStatistics, neuralStatisticsMode);
#else
    (void)ctx;
    (void)binary;
    (void)identifier;
    (void)useApplicationStorage;
    (void)enableNeuralStatistics;
    (void)neuralStatisticsMode;
    throw std::runtime_error("dispatch_data_graph_binary requires VK_ARM_data_graph_binaries");
#endif
}

bool Pipeline::hasGraphPipelineProperty(const vk::raii::Device &device,
                                        vk::DataGraphPipelinePropertyARM property) const {
    if (!isDataGraphPipeline()) {
        throw std::runtime_error("getDataGraphPipelineAvailablePropertiesARM called on a non DataGraphPipeline");
    }

    vk::DataGraphPipelineInfoARM pipelineInfo{*_pipeline, nullptr};
    const auto availableProperties = device.getDataGraphPipelineAvailablePropertiesARM(pipelineInfo);
    return std::find(availableProperties.begin(), availableProperties.end(), property) != availableProperties.end();
}

const std::string &Pipeline::debugName() const { return _debugName; }

void validateDataGraphBinaryHeader(const uint8_t *bytes, std::size_t size) {
    constexpr std::size_t headerSize = 16;
    if (size < headerSize) {
        throw std::runtime_error("Data graph binary header is truncated");
    }
    if (bytes == nullptr) {
        throw std::runtime_error("Data graph binary data is null");
    }

    const auto readLittleEndian = [](const uint8_t *data, std::size_t count) {
        uint64_t value = 0;
        for (std::size_t index = 0; index < count; ++index) {
            value |= static_cast<uint64_t>(data[index]) << (index * 8);
        }
        return value;
    };
    // The little-endian magic word appears as FF DD 22 11 in the file.
    if (readLittleEndian(bytes, 4) != 0x1122DDFF) {
        throw std::runtime_error("Data graph binary header has an invalid magic value");
    }
    if (readLittleEndian(bytes + 8, 8) != size - headerSize) {
        throw std::runtime_error("Data graph binary payload size does not match its header");
    }
}

} // namespace mlsdk::scenariorunner
