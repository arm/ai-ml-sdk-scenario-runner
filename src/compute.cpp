/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "compute.hpp"

#include "scenario_runner/command_types.hpp"

#include "graph_dump.hpp"
#include "logging.hpp"
#include "utils.hpp"

#include "workload_execution.hpp"
#include "workload_graph_diagnostics.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mlsdk::scenariorunner {

namespace {

void appendWorkloadMemoryUsage(MemoryProfilingData &data, const workloadlib::Session &session,
                               workloadlib::ExecutableView executable, const ProfiledCommand &profile) {
    if (executable.type() != workloadlib::ExecutableKind::Graph) {
        return;
    }
    const auto executableIndex = executable.index();
    uint64_t total = 0;
    const auto count = session.dataGraphSessionMemoryCount(executableIndex);
    for (uint32_t memoryIndex = 0; memoryIndex < count; ++memoryIndex) {
        total += session.dataGraphSessionMemory(executableIndex, memoryIndex).size;
    }
    data.usages.push_back({profile.name, total});
}

// Keep in sync with the value defined in emulation-layer
constexpr vk::DataGraphPipelinePropertyARM graphProfilingProperty =
    static_cast<vk::DataGraphPipelinePropertyARM>(0x7ffffffe);

struct PipelineBarrierDebugNameBuilder {
    template <class BarrierType> void addBarrier(const BarrierType &barrier) {
        if (!barrier.debugName().empty()) {
            _value += barrier.debugName() + ",";
        }
    }

    std::string buildDebugName() const {
        if (!_value.empty()) {
            return "barriers (" + _value.substr(0, _value.size() - 1) + ")";
        }
        return {};
    }

  private:
    std::string _value;
};

std::vector<vk::DescriptorPoolSize> getPoolSizes(const std::vector<TypedBinding> &bindings) {
    uint32_t numBuffers = 0;
    uint32_t numTensors = 0;
    uint32_t numSampledImages = 0;
    uint32_t numImages = 0;

    for (const auto &binding : bindings) {
        switch (binding.vkDescriptorType) {
        case vk::DescriptorType::eStorageBuffer:
            numBuffers++;
            break;
        case vk::DescriptorType::eTensorARM:
            numTensors++;
            break;
        case vk::DescriptorType::eCombinedImageSampler:
            numSampledImages++;
            break;
        case vk::DescriptorType::eStorageImage:
            numImages++;
            break;
        default:
            throw std::runtime_error("Cannot count unsupported descriptor type");
        }
    }
    std::vector<vk::DescriptorPoolSize> poolSizes;

    if (numBuffers) {
        poolSizes.emplace_back(vk::DescriptorType::eStorageBuffer, numBuffers);
    }
    if (numTensors) {
        poolSizes.emplace_back(vk::DescriptorType::eTensorARM, numTensors);
    }
    if (numSampledImages) {
        poolSizes.emplace_back(vk::DescriptorType::eCombinedImageSampler, numSampledImages);
    }
    if (numImages) {
        poolSizes.emplace_back(vk::DescriptorType::eStorageImage, numImages);
    }

    return poolSizes;
}

} // namespace

struct Compute::DebugMarker {
    DebugMarker(Compute *compute, const std::string &name);
    ~DebugMarker();
    DebugMarker(const DebugMarker &) = delete;
    DebugMarker &operator=(const DebugMarker &) = delete;
    DebugMarker(DebugMarker &&) = delete;
    DebugMarker &operator=(DebugMarker &&) = delete;

  private:
    Compute *_compute;
};

Compute::Compute(Context &ctx) : _ctx(ctx) {
    const vk::CommandPoolCreateInfo cmdPoolCreateInfo({vk::CommandPoolCreateFlagBits::eResetCommandBuffer},
                                                      _ctx.familyQueueIdx());
    _cmdPool = _ctx.device().createCommandPool(cmdPoolCreateInfo);
    _queue = _ctx.device().getQueue(_ctx.familyQueueIdx(), 0);
    _fence = _ctx.device().createFence({});
}

void Compute::_resetFence() { _ctx.device().resetFences({*_fence}); }

void Compute::reset() {
    _cmdBufferArray.clear();
    _cmdPool.reset(vk::CommandPoolResetFlagBits::eReleaseResources);
    _resetFence();
}

void Compute::registerWorkloadExecution(std::shared_ptr<WorkloadExecution> execution, const std::string &debugName,
                                        ProfiledCommand profile, bool implicitBarrier) {
    if (!execution || !execution->isPrepared()) {
        throw std::invalid_argument("Cannot register an unprepared workload execution");
    }
    DebugMarker marker(this, "dispatch (" + debugName + ")");
    _commands.emplace_back(WorkloadDispatch{std::move(execution), std::move(profile)});
    if (implicitBarrier) {
        _addImplicitBarriers();
    }
}

void Compute::registerVgfExecution(std::shared_ptr<WorkloadExecution> execution, const std::string &debugName,
                                   uint32_t &nQueries, bool implicitBarrier) {
    if (!execution || !execution->isPrepared()) {
        throw std::invalid_argument("Cannot register an unprepared VGF execution");
    }
    const auto count = execution->workload().executableCount();
    if (count > (std::numeric_limits<uint32_t>::max() - nQueries) / 2) {
        throw std::overflow_error("Too many VGF profiling queries");
    }
    std::vector<ProfiledCommand> profiles;
    profiles.reserve(count);
    for (const auto executable : execution->workload().executables()) {
        std::string type =
            executable.type() == workloadlib::ExecutableKind::Graph ? "DataGraphDispatch" : "ComputeDispatch";
        profiles.push_back({std::move(type), debugName + '/' + std::string(executable.name())});
    }
    _commands.emplace_back(VgfDispatch{std::move(execution), std::move(profiles), nQueries, implicitBarrier});
    nQueries += 2 * count;
}

void Compute::_setNextCommandBuffer() {
    const vk::CommandBufferAllocateInfo cmdBufferAllocInfo(*_cmdPool, vk::CommandBufferLevel::ePrimary, 1);
    _cmdBufferArray.emplace_back(std::move(_ctx.device().allocateCommandBuffers(cmdBufferAllocInfo).front()));
}

void Compute::_beginCommandBuffer() {
    const vk::CommandBufferBeginInfo commandBufferBeginInfo{
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit, // flags
    };
    _cmdBufferArray.back().begin(commandBufferBeginInfo);
}

void Compute::registerImageLayoutTransition(const Image &image, vk::ImageLayout layout) {
    _commands.emplace_back(ImageTransition{&image, layout});
}

void Compute::_waitForFence() {
    mlsdk::logging::info("Wait for fence");
    const auto timeout = WAIT_FOR_FENCE_TIMEOUT;
    auto res = _ctx.device().waitForFences({*_fence}, true, timeout);
    if (res != vk::Result::eSuccess) {
        throw std::runtime_error("Error while waiting for fence.");
    }
}

Compute::DebugMarker::DebugMarker(Compute *compute, const std::string &name) : _compute(compute) {
    if (!_compute->_ctx.gpuDebugMarkersEnabled()) {
        return;
    }

    _compute->_commands.emplace_back(PushDebugMarker{_compute->_debugMarkerNames.size()});
    _compute->_debugMarkerNames.emplace_back(name);
}

Compute::DebugMarker::~DebugMarker() {
    if (!_compute->_ctx.gpuDebugMarkersEnabled()) {
        return;
    }

    _compute->_commands.emplace_back(PopDebugMarker{});
}

void Compute::_addDescriptorSets(const uint32_t baseDescriptorSetIdxGlobal, uint32_t set,
                                 const std::vector<vk::DescriptorPoolSize> &poolSizes, const Pipeline &pipeline) {
    // Add new sets as needed
    while (_descriptorSets.size() <= baseDescriptorSetIdxGlobal + set) {
        const auto nextSet = static_cast<uint32_t>(_descriptorSets.size() - baseDescriptorSetIdxGlobal);
        const vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo(
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1, poolSizes);
        _descriptorPools.emplace_back(_ctx.device(), descriptorPoolCreateInfo);

        const vk::DescriptorSetAllocateInfo descriptorSetAllocateInfo(*_descriptorPools.back(),
                                                                      pipeline.descriptorSetLayout(nextSet));

        _descriptorSets.push_back(
            std::move(vk::raii::DescriptorSets(_ctx.device(), descriptorSetAllocateInfo).front()));
    }
}

vk::ImageLayout Compute::descriptorImageLayout(const Image &image) const {
    const auto layout = image.getImageLayout();
    // A queued transition establishes the layout before this descriptor is accessed.
    for (auto command = _commands.rbegin(); command != _commands.rend(); ++command) {
        const auto *transition = std::get_if<ImageTransition>(&*command);
        if (transition && transition->image == &image) {
            return transition->layout;
        }
    }
    return layout;
}

void Compute::_updateDescriptorSets(const vk::DescriptorSet &descSet, const TypedBinding &binding,
                                    const IResourceViewer &resourceViewer) {
    if (resourceViewer.hasBuffer()) {
        const vk::Buffer &buf = resourceViewer.getBuffer().buffer();
        const vk::DescriptorBufferInfo info(buf, 0, vk::WholeSize);
        vk::WriteDescriptorSet dwrite(descSet, static_cast<uint32_t>(binding.id), 0, 1, binding.vkDescriptorType, {},
                                      &info);
        _ctx.device().updateDescriptorSets(vk::ArrayProxy<vk::WriteDescriptorSet>(dwrite), {});
    } else if (resourceViewer.hasTensor()) {
        const vk::WriteDescriptorSetTensorARM info(1, &resourceViewer.getTensor().tensorView());
        const vk::WriteDescriptorSet dwrite(descSet, static_cast<uint32_t>(binding.id), 0, 1, binding.vkDescriptorType,
                                            {}, {}, {}, &info);
        _ctx.device().updateDescriptorSets(vk::ArrayProxy<vk::WriteDescriptorSet>(dwrite), {});
    } else if (resourceViewer.hasImage()) {
        vk::ImageView imageView;
        const Image &image = resourceViewer.getImage();

        if (binding.lod.has_value()) {
            imageView = image.imageView(binding.lod.value());
        } else {
            imageView = image.imageView();
        }
        const vk::DescriptorImageInfo info(image.sampler(), imageView, descriptorImageLayout(image));
        const vk::WriteDescriptorSet dwrite(descSet, static_cast<uint32_t>(binding.id), 0, 1, binding.vkDescriptorType,
                                            &info);
        _ctx.device().updateDescriptorSets(vk::ArrayProxy<vk::WriteDescriptorSet>(dwrite), {});
    }
}

void Compute::createPipeline(const PipelineCreateArguments &args, const ShaderInfo &shaderInfo, const uint32_t *spvCode,
                             size_t spvSize) {
    const Pipeline::CommonArguments commonArgs{_ctx, args.debugName, args.bindings, args.pipelineCache};
    (void)_pipelines.emplace_back(commonArgs, shaderInfo, spvCode, spvSize);
}

void Compute::createPipeline(const PipelineCreateArguments &args, uint32_t segmentIndex, const VgfView &vgfView,
                             const DataManager &dataManager, bool enableNeuralStatistics,
                             vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
    const Pipeline::CommonArguments commonArgs{_ctx, args.debugName, args.bindings, args.pipelineCache};
    (void)_pipelines.emplace_back(commonArgs, segmentIndex, vgfView, dataManager, enableNeuralStatistics,
                                  neuralStatisticsMode);
}

void Compute::createPipeline(const PipelineCreateArguments &args, const ExternalDataGraphBinary &binary,
                             const DataManager &dataManager, bool enableNeuralStatistics,
                             vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) {
    const Pipeline::CommonArguments commonArgs{_ctx, args.debugName, args.bindings, args.pipelineCache};
    (void)_pipelines.emplace_back(commonArgs, binary, dataManager, enableNeuralStatistics, neuralStatisticsMode);
}

void Compute::createPipeline(const PipelineCreateArguments &args, const ShaderInfo &vertexShaderInfo,
                             const ShaderInfo &fragmentShaderInfo,
                             const std::vector<vk::Format> &colorAttachmentFormats) {
    const Pipeline::CommonArguments commonArgs{_ctx, args.debugName, args.bindings, args.pipelineCache};
    (void)_pipelines.emplace_back(commonArgs, vertexShaderInfo, fragmentShaderInfo, colorAttachmentFormats);
}

void Compute::createPipeline(const PipelineCreateArguments &args, const DataManager &dataManager,
                             const TypedBinding &inputSearch, const TypedBinding &inputTemplate,
                             const TypedBinding &outputFlow, const std::optional<TypedBinding> &inputHintMV,
                             const std::optional<TypedBinding> &outputCost,
                             vk::DataGraphOpticalFlowPerformanceLevelARM performanceLevel,
                             vk::DataGraphOpticalFlowGridSizeFlagsARM gridSize, uint32_t inputWidth,
                             uint32_t inputHeight) {
    const std::vector<TypedBinding> emptyBindings{};
    const Pipeline::CommonArguments commonArgs{_ctx, args.debugName, emptyBindings, args.pipelineCache};
    (void)_pipelines.emplace_back(commonArgs, dataManager, inputSearch, inputTemplate, outputFlow, inputHintMV,
                                  outputCost, performanceLevel, gridSize, inputWidth, inputHeight);
}

void Compute::_registerPipelineFencedCommon(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                            const char *pushConstantData, size_t pushConstantSize) {
    const auto &pipeline = _pipelines.back();
    DebugMarker dbgMrk0(this, "dispatch (" + pipeline.debugName() + ")");

    // Count exact number of typed resources used by this pipeline
    const auto poolSizes = getPoolSizes(bindings);

    // Populate descriptor sets
    const auto baseDescriptorSetIdxGlobal = static_cast<uint32_t>(_descriptorSets.size());
    uint32_t maxSet = 0;
    for (const auto &binding : bindings) {
        maxSet = maxSet < binding.set ? binding.set : maxSet;

        _addDescriptorSets(baseDescriptorSetIdxGlobal, binding.set, poolSizes, pipeline);

        const auto &descSet = *_descriptorSets[baseDescriptorSetIdxGlobal + binding.set];
        const DataManagerResourceViewer resourceViewer(dataManager, binding.resource);
        _updateDescriptorSets(descSet, binding, resourceViewer);
    }

    _addBinds(pipeline, maxSet, baseDescriptorSetIdxGlobal);
    _addPushConstants(pushConstantData, pipeline, pushConstantSize);
}

void Compute::registerPipelineFenced(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                     const char *pushConstantData, size_t pushConstantSize, bool implicitBarriers,
                                     const ComputeDispatch &computeDispatch,
                                     std::optional<OpticalFlowDispatchInfo> opticalFlowDispatchInfo) {
    _registerPipelineFencedCommon(dataManager, bindings, pushConstantData, pushConstantSize);
    _addDispatch(computeDispatch, opticalFlowDispatchInfo);

    if (implicitBarriers) {
        _addImplicitBarriers();
    }
}

void Compute::registerPipelineFenced(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                     const char *pushConstantData, size_t pushConstantSize, bool implicitBarriers,
                                     const GraphicsDispatchInfo &graphicsDispatch) {
    _registerPipelineFencedCommon(dataManager, bindings, pushConstantData, pushConstantSize);
    _addGraphicsDispatch(graphicsDispatch);

    if (implicitBarriers) {
        _addImplicitBarriers();
    }
}

void Compute::_addBinds(const Pipeline &pipeline, const uint32_t maxSet, const uint32_t baseDescriptorSetIdxGlobal) {
    auto bindPoint = BindPoint::Compute;
    if (pipeline.isDataGraphPipeline()) {
        bindPoint = BindPoint::DataGraph;
    } else if (pipeline.isGraphicsPipeline()) {
        bindPoint = BindPoint::Graphics;
    }

    _commands.emplace_back(BindPipeline{pipeline.pipeline(), bindPoint});

    for (uint32_t setId = 0; setId <= maxSet; setId++) {
        _commands.emplace_back(
            BindDescriptorSet{pipeline.pipelineLayout(), baseDescriptorSetIdxGlobal + setId, setId, bindPoint});
    }
}

void Compute::_addPushConstants(const char *pushConstantData, const Pipeline &pipeline, const size_t pushConstantSize) {
    if (pushConstantData != nullptr && pushConstantSize > 0 && pipeline.pushConstantStages()) {
        _commands.emplace_back(PushConstants{pipeline.pipelineLayout(), pushConstantData,
                                             static_cast<uint32_t>(pushConstantSize), pipeline.pushConstantStages()});
    }
}

void Compute::_addDispatch(const ComputeDispatch &computeDispatch,
                           const std::optional<OpticalFlowDispatchInfo> &dispatchInfo) {
    const auto &pipeline = _pipelines.back();
    if (pipeline.isDataGraphPipeline()) {
        DataGraphDispatch dispatch{pipeline.session(), std::nullopt, pipeline.debugName()};
        if (dispatchInfo.has_value()) {
            dispatch.dispatchInfo = dispatchInfo;
        }
        _commands.emplace_back(dispatch);
    } else {
        _commands.emplace_back(computeDispatch);
    }
}

void Compute::_addGraphicsDispatch(const GraphicsDispatchInfo &graphicsDispatch) {
    _commands.emplace_back(GraphicsDispatch{graphicsDispatch, _pipelines.back().debugName()});
}

void Compute::_addImplicitBarriers() {
    // Set an implicit memory barrier
    const auto memoryBarrierIdx = static_cast<uint32_t>(_memoryBarriers.size());
    const auto imageBarrierIdx = static_cast<uint32_t>(_imageBarriers.size());
    const auto tensorBarrierIdx = static_cast<uint32_t>(_tensorBarriers.size());
    const auto bufferBarrierIdx = static_cast<uint32_t>(_bufferBarriers.size());

    auto accessFlag = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
    _memoryBarriers.emplace_back(std::vector<vk::MemoryBarrier2>{vk::MemoryBarrier2(
        vk::PipelineStageFlagBits2::eAllCommands, accessFlag, vk::PipelineStageFlagBits2::eAllCommands, accessFlag)});
    _imageBarriers.emplace_back();
    _tensorBarriers.emplace_back();
    _bufferBarriers.emplace_back();

    DebugMarker dbgMrk1(this, "barriers (pipeline implicit)");
    _commands.emplace_back(MemoryBarrier{memoryBarrierIdx, imageBarrierIdx, tensorBarrierIdx, bufferBarrierIdx, {}});
}

void Compute::registerWriteTimestamp(uint32_t query, vk::PipelineStageFlagBits2 flag) {
    _commands.emplace_back(WriteTimestamp{query, flag});
}

void Compute::registerPipelineBarrier(const PipelineBarrierData &pipelineBarrierData, const DataManager &dataManager,
                                      std::vector<std::pair<const Image *, vk::ImageLayout>> imageLayouts) {
    const auto memoryBarrierIdx = static_cast<uint32_t>(_memoryBarriers.size());
    const auto imageBarrierIdx = static_cast<uint32_t>(_imageBarriers.size());
    const auto tensorBarrierIdx = static_cast<uint32_t>(_tensorBarriers.size());
    const auto bufferBarrierIdx = static_cast<uint32_t>(_bufferBarriers.size());

    PipelineBarrierDebugNameBuilder debugNameBuilder;

    // Populate each individual barrier struct based on the guids
    std::vector<vk::MemoryBarrier2> memoryBarriers{};
    for (const auto &memoryBarrierRef : pipelineBarrierData.memoryBarriers) {
        const auto &memoryBarrier = dataManager.getMemoryBarrier(memoryBarrierRef);
        debugNameBuilder.addBarrier(memoryBarrier);
        memoryBarriers.emplace_back(memoryBarrier.memoryBarrier());
    }
    _memoryBarriers.emplace_back(memoryBarriers);

    std::vector<vk::ImageMemoryBarrier2> imageBarriers{};
    for (const auto &imageBarrierRef : pipelineBarrierData.imageBarriers) {
        const auto &imageBarrier = dataManager.getImageBarrier(imageBarrierRef);
        debugNameBuilder.addBarrier(imageBarrier);
        imageBarriers.emplace_back(imageBarrier.imageBarrier());
    }
    _imageBarriers.emplace_back(imageBarriers);

    std::vector<vk::TensorMemoryBarrierARM> tensorBarriers{};
    for (const auto &tensorBarrierRef : pipelineBarrierData.tensorBarriers) {
        const auto &tensorBarrier = dataManager.getTensorBarrier(tensorBarrierRef);
        debugNameBuilder.addBarrier(tensorBarrier);
        tensorBarriers.emplace_back(tensorBarrier.tensorBarrier());
    }
    _tensorBarriers.emplace_back(tensorBarriers);

    std::vector<vk::BufferMemoryBarrier2> bufferBarriers{};
    for (const auto &bufferBarrierRef : pipelineBarrierData.bufferBarriers) {
        const auto &bufferBarrier = dataManager.getBufferBarrier(bufferBarrierRef);
        bufferBarriers.emplace_back(bufferBarrier.bufferBarrier());
    }
    _bufferBarriers.emplace_back(bufferBarriers);

    DebugMarker dbgMrk0(this, debugNameBuilder.buildDebugName());
    _commands.emplace_back(
        MemoryBarrier{memoryBarrierIdx, imageBarrierIdx, tensorBarrierIdx, bufferBarrierIdx, std::move(imageLayouts)});
}

vk::FrameBoundaryEXT Compute::_createFrameBoundary() {
    vk::FrameBoundaryEXT frameBoundary;
    frameBoundary.flags = vk::FrameBoundaryFlagBitsEXT::eFrameEnd;
    frameBoundary.frameID = 0;
    frameBoundary.pImages = _imageArray.back().data();
    frameBoundary.imageCount = static_cast<uint32_t>(_imageArray.back().size());
    frameBoundary.pBuffers = _bufferArray.back().data();
    frameBoundary.bufferCount = static_cast<uint32_t>(_bufferArray.back().size());

    vk::FrameBoundaryTensorsARM frameBoundaryTensor;
    frameBoundaryTensor.pTensors = _tensorArray.back().data();
    frameBoundaryTensor.tensorCount = static_cast<uint32_t>(_tensorArray.back().size());
    frameBoundaryTensor.pNext = nullptr;
    _frameBoundaryTensorArray.emplace_back(std::make_unique<vk::FrameBoundaryTensorsARM>(frameBoundaryTensor));
    if (!_tensorArray.back().empty()) {
        frameBoundary.pNext = &(*_frameBoundaryTensorArray.back());
    } else {
        frameBoundary.pNext = nullptr;
    }
    return frameBoundary;
}

void Compute::_addFrameBoundary() { _commands.emplace_back(FrameBoundary{_createFrameBoundary()}); }

void Compute::registerFrameBoundary(const FrameBoundaryData &frameBoundaryData, const DataManager &dataManager) {
    std::vector<vk::Image> imageHandles;
    imageHandles.reserve(frameBoundaryData.images.size());
    for (const auto &resourceRef : frameBoundaryData.images) {
        auto image = dataManager.getImage(resourceRef).image();
        imageHandles.emplace_back(image);
    }
    _imageArray.emplace_back(std::move(imageHandles));

    std::vector<vk::Buffer> bufferHandles;
    bufferHandles.reserve(frameBoundaryData.buffers.size());
    for (const auto &resourceRef : frameBoundaryData.buffers) {
        auto buffer = dataManager.getBuffer(resourceRef).buffer();
        bufferHandles.emplace_back(buffer);
    }
    _bufferArray.emplace_back(std::move(bufferHandles));

    std::vector<vk::TensorARM> tensorHandles;
    tensorHandles.reserve(frameBoundaryData.tensors.size());
    for (const auto &resourceRef : frameBoundaryData.tensors) {
        auto tensor = dataManager.getTensor(resourceRef).tensor();
        tensorHandles.emplace_back(tensor);
    }
    _tensorArray.emplace_back(std::move(tensorHandles));

    _addFrameBoundary();
}

void Compute::submitAndWaitOnFence() {
    // Unused arguments
    std::vector<PerformanceCounter> perfCounters{};
    submitAndWaitOnFence(perfCounters, 0);
}

vk::PipelineBindPoint Compute::_getBindPoint(BindPoint bindPoint) {
    vk::PipelineBindPoint vkBindPoint;
    switch (bindPoint) {
    case BindPoint::DataGraph:
        vkBindPoint = vk::PipelineBindPoint::eDataGraphARM;
        break;
    case BindPoint::Graphics:
        vkBindPoint = vk::PipelineBindPoint::eGraphics;
        break;
    default:
        vkBindPoint = vk::PipelineBindPoint::eCompute;
        break;
    }

    return vkBindPoint;
}

void Compute::_createCmdBuffer() {
    _resetFence();
    _setNextCommandBuffer();
    _beginCommandBuffer();

    // If a frame boundary command is present, also add one after initial setup
    bool hasFrameBoundary = false;
    for (auto &cmd : _commands) {
        if (std::holds_alternative<FrameBoundary>(cmd)) {
            hasFrameBoundary = true;
        }
    }
    if (hasFrameBoundary && _repeatNumber == 0) {
        _cmdBufferArray.back().end();

        auto frameBoundary = _createFrameBoundary();
        frameBoundary.frameID = _repeatNumber++;

        vk::SubmitInfo submitInfo({}, {}, *_cmdBufferArray.back(), {}, &frameBoundary);
        _queue.submit(submitInfo, *_fence);
        _waitForFence();
        _resetFence();
        _setNextCommandBuffer();
        _beginCommandBuffer();
    }

    for (auto &cmd : _commands) {
        if (std::holds_alternative<BindDescriptorSet>(cmd)) {
            auto &typedCmd = std::get<BindDescriptorSet>(cmd);
            const vk::DescriptorSet &descSet = *_descriptorSets[typedCmd.descriptorSetIdxGlobal];

            auto bindPoint = _getBindPoint(typedCmd.bindPoint);
            _cmdBufferArray.back().bindDescriptorSets(bindPoint, typedCmd.pipelineLayout, typedCmd.descriptorSetId,
                                                      vk::ArrayProxy<vk::DescriptorSet>(descSet),
                                                      vk::ArrayProxy<uint32_t>());
        } else if (std::holds_alternative<BindPipeline>(cmd)) {
            auto &typedCmd = std::get<BindPipeline>(cmd);
            auto bindPoint = _getBindPoint(typedCmd.bindPoint);
            _cmdBufferArray.back().bindPipeline(bindPoint, typedCmd.pipeline);
        } else if (std::holds_alternative<ComputeDispatch>(cmd)) {
            mlsdk::logging::info("Dispatch compute");
            auto &typedCmd = std::get<ComputeDispatch>(cmd);
            _cmdBufferArray.back().dispatch(typedCmd.gwcx, typedCmd.gwcy, typedCmd.gwcz);
        } else if (std::holds_alternative<WorkloadDispatch>(cmd)) {
            std::get<WorkloadDispatch>(cmd).execution->record(*_cmdBufferArray.back());
        } else if (std::holds_alternative<VgfDispatch>(cmd)) {
            _recordVgf(std::get<VgfDispatch>(cmd), _cmdBufferArray.back());
        } else if (std::holds_alternative<DataGraphDispatch>(cmd)) {
            mlsdk::logging::info("Dispatch graph");
            auto &typedCmd = std::get<DataGraphDispatch>(cmd);
            if (typedCmd.dispatchInfo.has_value()) {
                vk::DataGraphPipelineOpticalFlowDispatchInfoARM opticalFlowInfo{};
                opticalFlowInfo.setFlags(typedCmd.dispatchInfo->opticalFlowFlags);
                opticalFlowInfo.setMeanFlowL1NormHint(typedCmd.dispatchInfo->meanFlowL1NormHint);

                vk::DataGraphPipelineDispatchInfoARM dispatchInfo{};
                dispatchInfo.setFlags(vk::DataGraphPipelineDispatchFlagsARM{});
                dispatchInfo.setPNext(&opticalFlowInfo);

                _cmdBufferArray.back().dispatchDataGraphARM(typedCmd.session, &dispatchInfo);
            } else {
                _cmdBufferArray.back().dispatchDataGraphARM(typedCmd.session);
            }
        } else if (std::holds_alternative<GraphicsDispatch>(cmd)) {
            mlsdk::logging::info("Dispatch graphics");
            auto &typedCmd = std::get<GraphicsDispatch>(cmd);

            std::vector<vk::RenderingAttachmentInfo> colorAttachmentInfos;
            colorAttachmentInfos.reserve(typedCmd.info.colorAttachments.size());
            for (const auto &attachment : typedCmd.info.colorAttachments) {
                vk::RenderingAttachmentInfo attachmentInfo{};
                attachmentInfo.setImageView(attachment.view);
                attachmentInfo.setImageLayout(attachment.layout);
                attachmentInfo.setLoadOp(vk::AttachmentLoadOp::eDontCare);
                attachmentInfo.setStoreOp(vk::AttachmentStoreOp::eStore);
                colorAttachmentInfos.push_back(attachmentInfo);
            }

            vk::RenderingInfo renderingInfo{};
            renderingInfo.setRenderArea(vk::Rect2D({0, 0}, typedCmd.info.extent));
            renderingInfo.setLayerCount(1);
            renderingInfo.setColorAttachmentCount(static_cast<uint32_t>(colorAttachmentInfos.size()));
            if (colorAttachmentInfos.empty()) {
                renderingInfo.setPColorAttachments(nullptr);
            } else {
                renderingInfo.setPColorAttachments(colorAttachmentInfos.data());
            }

            _cmdBufferArray.back().beginRendering(renderingInfo);
            vk::Viewport viewport(0.0f, 0.0f, static_cast<float>(typedCmd.info.extent.width),
                                  static_cast<float>(typedCmd.info.extent.height), 0.0f, 1.0f);
            vk::Rect2D scissor({0, 0}, typedCmd.info.extent);
            _cmdBufferArray.back().setViewport(0, viewport);
            _cmdBufferArray.back().setScissor(0, scissor);
            _cmdBufferArray.back().draw(3, 1, 0, 0);
            _cmdBufferArray.back().endRendering();
        } else if (std::holds_alternative<ImageTransition>(cmd)) {
            const auto &transition = std::get<ImageTransition>(cmd);
            transition.image->addTransitionLayoutCommand(_cmdBufferArray.back(), transition.layout);
        } else if (std::holds_alternative<MemoryBarrier>(cmd)) {
            auto &typedCmd = std::get<MemoryBarrier>(cmd);
            auto &memoryBarriers = _memoryBarriers[typedCmd.memoryBarrierIdx];
            auto &imageBarriers = _imageBarriers[typedCmd.imageBarrierIdx];
            auto &tensorBarriers = _tensorBarriers[typedCmd.tensorBarrierIdx];
            auto &bufferBarriers = _bufferBarriers[typedCmd.bufferBarrierIdx];

            void *dependencyInfoExt = nullptr;
            auto tensorDependencyInfo =
                vk::TensorDependencyInfoARM(static_cast<uint32_t>(tensorBarriers.size()), tensorBarriers.data());
            if (!tensorBarriers.empty()) {
                dependencyInfoExt = &tensorDependencyInfo;
            }

            _cmdBufferArray.back().pipelineBarrier2(vk::DependencyInfo(
                (vk::DependencyFlags)0, memoryBarriers, bufferBarriers, imageBarriers, dependencyInfoExt));
            for (const auto &[image, layout] : typedCmd.imageLayouts) {
                image->setTrackedLayout(layout);
            }
        } else if (std::holds_alternative<PushConstants>(cmd)) {
            auto &typedCmd = std::get<PushConstants>(cmd);
            _cmdBufferArray.back().pushConstants<char>(typedCmd.pipelineLayout, typedCmd.stages, 0,
                                                       vk::ArrayProxy(typedCmd.size, typedCmd.pushConstantData));
        } else if (std::holds_alternative<WriteTimestamp>(cmd)) {
            const auto &typedCmd = std::get<WriteTimestamp>(cmd);
            _writeTimestamp(_cmdBufferArray.back(), typedCmd.flag, typedCmd.query);
        } else if (std::holds_alternative<FrameBoundary>(cmd)) {
            auto &typeCmd = std::get<FrameBoundary>(cmd);
            _cmdBufferArray.back().end();
            vk::SubmitInfo submitInfo({}, {}, *_cmdBufferArray.back(), {}, &typeCmd.frameBoundary);

            typeCmd.frameBoundary.frameID = _repeatNumber++;

            _queue.submit(submitInfo, *_fence);
            _waitForFence();
            _resetFence();
            _setNextCommandBuffer();
            _beginCommandBuffer();
        } else if (std::holds_alternative<PushDebugMarker>(cmd)) {
            _beginDebugLabel(_cmdBufferArray.back(), _debugMarkerNames[std::get<PushDebugMarker>(cmd).nameIdx]);
        } else if (std::holds_alternative<PopDebugMarker>(cmd)) {
            _endDebugLabel(_cmdBufferArray.back());
        } else {
            throw std::runtime_error("Unsupported compute command");
        }
    }
    _cmdBufferArray.back().end();
}

void Compute::_writeTimestamp(const vk::raii::CommandBuffer &commandBuffer, vk::PipelineStageFlagBits2 stage,
                              uint32_t query) {
    if (*_queryPool) {
        commandBuffer.writeTimestamp2(stage, *_queryPool, query);
    }
}

void Compute::_beginDebugLabel(const vk::raii::CommandBuffer &commandBuffer, const std::string &name) {
    if (_ctx.gpuDebugMarkersEnabled()) {
        commandBuffer.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT(name.c_str()));
    }
}

void Compute::_endDebugLabel(const vk::raii::CommandBuffer &commandBuffer) {
    if (_ctx.gpuDebugMarkersEnabled()) {
        commandBuffer.endDebugUtilsLabelEXT();
    }
}

void Compute::_recordVgf(const VgfDispatch &dispatch, const vk::raii::CommandBuffer &commandBuffer) {
    workloadlib::RecordOptions options;
    options.executableHook = [&](const workloadlib::ExecutableRecordContext &record) {
        const auto index = record.executable.index();
        const auto &profile = dispatch.profiles.at(index);
        const auto stage = record.executable.type() == workloadlib::ExecutableKind::Graph
                               ? vk::PipelineStageFlagBits2::eDataGraphARM
                               : vk::PipelineStageFlagBits2::eComputeShader;
        const auto query = dispatch.firstQuery + (2 * index);
        if (record.phase == workloadlib::ExecutableRecordPhase::Before) {
            _beginDebugLabel(commandBuffer, profile.name);
            _writeTimestamp(commandBuffer, stage, query);
        } else {
            _writeTimestamp(commandBuffer, stage, query + 1);
            _endDebugLabel(commandBuffer);
        }
    };
    dispatch.execution->record(*commandBuffer, options);
    // WL records internal dependencies independently of this command flag.
    // Segment queries bracket dispatches only. WL dependencies and final layout
    // restoration, followed by this optional SR boundary barrier, remain outside.
    if (dispatch.implicitBarrier) {
        const auto access = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
        const vk::MemoryBarrier2 barrier(vk::PipelineStageFlagBits2::eAllCommands, access,
                                         vk::PipelineStageFlagBits2::eAllCommands, access);
        commandBuffer.pipelineBarrier2(vk::DependencyInfo({}, barrier));
    }
}

void Compute::submitAndWaitOnFence(std::vector<PerformanceCounter> &perfCounters, int iteration) {
    auto iterationStr = std::to_string(iteration + 1);
    // Reset query pool
    {
        PerfCounterGuard guard(perfCounters, "Reset Query Pool. Iteration: " + iterationStr, "Run Scenario", false);
        if (*_queryPool) {
            _queryPool.reset(0, _nQueries);
        }
    }

    // Create command buffer vector
    {
        PerfCounterGuard guard(perfCounters, "Creating Command Buffer. Iteration: " + iterationStr, "Run Scenario",
                               false);
        _createCmdBuffer();
    }

    // Run commands
    {
        vk::SubmitInfo submitInfo({}, {}, *_cmdBufferArray.back());
        PerfCounterGuard guard(perfCounters, "Submit Commands. Iteration: " + iterationStr, "Run Scenario", false);
        _queue.submit(submitInfo, *_fence);
    }

    // Wait to finish
    {
        PerfCounterGuard guard(perfCounters, "Wait for Fence. Iteration: " + iterationStr, "Run Scenario", false);
        _waitForFence();
        _cmdBufferArray.clear();
    }
}

void Compute::setupQueryPool(uint32_t nQueries) {
    _nQueries = nQueries;
    const vk::QueryPoolCreateInfo queryPoolCreateInfo({}, vk::QueryType::eTimestamp, _nQueries);
    _queryPool = vk::raii::QueryPool(_ctx.device(), queryPoolCreateInfo);
    _queryPool.reset(0, _nQueries);
}

std::vector<uint64_t> Compute::_queryTimestamps() const {
    if (*_queryPool) {
        auto [_, queryPair] = _queryPool.getResults<uint64_t>(0, _nQueries, _nQueries * sizeof(uint64_t),
                                                              static_cast<vk::DeviceSize>(sizeof(uint64_t)),
                                                              vk::QueryResultFlagBits::e64);
        return queryPair;
    }
    throw std::runtime_error("Failed to retrieve timestamps, since the query pool is empty");
}

RuntimeProfilingData Compute::getRuntimeProfilingData() const {
    RuntimeProfilingData profilingData;
    profilingData.timestamps = _queryTimestamps();
    profilingData.timestampPeriod = _ctx.physicalDevice().getProperties().limits.timestampPeriod;
    for (const auto &command : _commands) {
        if (std::holds_alternative<ComputeDispatch>(command)) {
            const auto &dispatch = std::get<ComputeDispatch>(command);
            profilingData.commands.push_back({"ComputeDispatch", dispatch.profileName});
        } else if (std::holds_alternative<WorkloadDispatch>(command)) {
            profilingData.commands.push_back(std::get<WorkloadDispatch>(command).profile);
        } else if (std::holds_alternative<VgfDispatch>(command)) {
            const auto &profiles = std::get<VgfDispatch>(command).profiles;
            profilingData.commands.insert(profilingData.commands.end(), profiles.begin(), profiles.end());
        } else if (std::holds_alternative<DataGraphDispatch>(command)) {
            const auto &dispatch = std::get<DataGraphDispatch>(command);
            profilingData.commands.push_back({"DataGraphDispatch", dispatch.profileName});
        } else if (std::holds_alternative<GraphicsDispatch>(command)) {
            const auto &dispatch = std::get<GraphicsDispatch>(command);
            profilingData.commands.push_back({"GraphicsDispatch", dispatch.profileName});
        }
    }
    return profilingData;
}

template <typename LegacyCallback, typename WorkloadCallback>
void Compute::_forEachGraphPipeline(LegacyCallback legacy, WorkloadCallback workload) const {
    const auto visitWorkload = [&](const WorkloadExecution &execution) {
        for (const auto executable : execution.workload().executables()) {
            if (executable.type() == workloadlib::ExecutableKind::Graph) {
                workload(execution, executable.index());
            }
        }
    };
    for (const auto &command : _commands) {
        if (const auto *nativeDispatch = std::get_if<DataGraphDispatch>(&command)) {
            const auto pipeline = std::find_if(_pipelines.begin(), _pipelines.end(), [&](const auto &entry) {
                return entry.isDataGraphPipeline() && entry.session() == nativeDispatch->session;
            });
            if (pipeline != _pipelines.end()) {
                legacy(*pipeline);
            }
        } else if (const auto *workloadDispatch = std::get_if<WorkloadDispatch>(&command)) {
            visitWorkload(*workloadDispatch->execution);
        } else if (const auto *vgfDispatch = std::get_if<VgfDispatch>(&command)) {
            visitWorkload(*vgfDispatch->execution);
        }
    }
}

MemoryProfilingData Compute::getMemoryProfilingData() const {
    MemoryProfilingData profilingData;
    for (const auto &pipeline : _pipelines) {
        if (pipeline.isDataGraphPipeline()) {
            profilingData.usages.push_back({pipeline.debugName(), pipeline.getDataGraphPipelineMemoryRequirement()});
        }
    }

    for (const auto &command : _commands) {
        if (const auto *dispatch = std::get_if<WorkloadDispatch>(&command)) {
            const auto &execution = *(dispatch->execution);
            const auto &session = execution.session();
            for (const auto executable : execution.workload().executables()) {
                appendWorkloadMemoryUsage(profilingData, session, executable, dispatch->profile);
            }
        } else if (const auto *vgf = std::get_if<VgfDispatch>(&command)) {
            const auto &execution = *(vgf->execution);
            const auto &session = execution.session();
            for (const auto executable : execution.workload().executables()) {
                appendWorkloadMemoryUsage(profilingData, session, executable, vgf->profiles.at(executable.index()));
            }
        }
    }
    return profilingData;
}

void Compute::dumpNeuralDebugDatabase(const std::filesystem::path &neuralDebugDatabaseDumpDir) const {
    uint32_t graphPipelineIdx = 0;
    _forEachGraphPipeline(
        [&](const Pipeline &pipeline) {
            auto debugDatabaseData = pipeline.getGraphPipelinePropertyData<char>(
                _ctx.device(), vk::DataGraphPipelinePropertyARM::eNeuralAcceleratorDebugDatabase);

            if (debugDatabaseData.empty()) {
                return;
            }

            auto dumpPath = neuralDebugDatabaseDumpDir /
                            ("Graph_Pipeline_" + std::to_string(graphPipelineIdx++) + "_Debug_Database.bin");
            if (writeGraphBinaryDump(dumpPath, debugDatabaseData.data(), debugDatabaseData.size())) {
                mlsdk::logging::info("Graph debug database stored");
            }
        },
        [&](const WorkloadExecution &execution, uint32_t executableIndex) {
            const auto path = neuralDebugDatabaseDumpDir /
                              ("Graph_Pipeline_" + std::to_string(graphPipelineIdx) + "_Debug_Database.bin");
            if (dumpWorkloadGraphDebugDatabase(execution.session(), executableIndex, path)) {
                ++graphPipelineIdx;
            }
        });
}

void Compute::dumpNeuralStatistics(const std::filesystem::path &neuralStatisticsDumpDir,
                                   vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) const {
    uint32_t graphPipelineIdx = 0;
    _forEachGraphPipeline(
        [&](const Pipeline &pipeline) {
            if (pipeline
                    .getGraphPipelinePropertyData<uint32_t>(
                        _ctx.device(), vk::DataGraphPipelinePropertyARM::eNeuralAcceleratorStatisticsInfo)
                    .empty()) {
                return;
            }

            const auto &neuralStatisticsMemoryInfo = pipeline.neuralStatisticsMemoryInfo();
            if (!neuralStatisticsMemoryInfo.has_value()) {
                mlsdk::logging::warning(
                    "Expected one session memory instance for Neural Statistics per pipeline, but found none. "
                    "Neural Statistics file will not be saved.");
                return;
            }

            const auto [sessionMemoryIndex, size] = neuralStatisticsMemoryInfo.value();
            const auto &memory = pipeline.sessionMemory()[sessionMemoryIndex];
            auto *pData = static_cast<char *>(memory.mapMemory(0, size));
            const std::vector<char> statisticsData(pData, pData + size);
            memory.unmapMemory();

            char statisticsModeSuffix =
                neuralStatisticsMode == vk::NeuralAcceleratorStatisticsModeARM::eStatistics0 ? '0' : '1';

            const std::string statisticsFileName =
                "Graph_Pipeline_" + std::to_string(graphPipelineIdx++) + "_Statistics_" + statisticsModeSuffix + ".bin";
            auto dumpPath = neuralStatisticsDumpDir / statisticsFileName;

            if (writeGraphBinaryDump(dumpPath, statisticsData.data(), statisticsData.size())) {
                mlsdk::logging::info("Neural statistics saved to \"" + statisticsFileName + "\"");
            }
        },
        [&](const WorkloadExecution &execution, uint32_t executableIndex) {
            const char mode = neuralStatisticsMode == vk::NeuralAcceleratorStatisticsModeARM::eStatistics0 ? '0' : '1';
            const auto path = neuralStatisticsDumpDir /
                              ("Graph_Pipeline_" + std::to_string(graphPipelineIdx) + "_Statistics_" + mode + ".bin");
            if (dumpWorkloadGraphStatistics(execution.session(), executableIndex, _ctx.device(), path)) {
                ++graphPipelineIdx;
            }
        });
}

void Compute::dumpGraphProfilingData(const std::filesystem::path &graphProfilingDumpDir) const {
    uint32_t graphPipelineIdx = 0;
    _forEachGraphPipeline(
        [&](const Pipeline &pipeline) {
            const auto graphPipelineIdxStr = std::to_string(graphPipelineIdx++);
            try {
                if (!pipeline.hasGraphPipelineProperty(_ctx.device(), graphProfilingProperty)) {
                    logging::warning("Skipping graph profiling dump for graph pipeline " + graphPipelineIdxStr +
                                     ": property 0x7ffffffe is not available");
                    return;
                }
            } catch (const std::exception &err) {
                logging::warning("Failed querying available graph properties for pipeline " + graphPipelineIdxStr +
                                 ": " + err.what());
                return;
            }

            std::vector<char> graphProfilingData;
            try {
                graphProfilingData = pipeline.getGraphPipelinePropertyData<char>(_ctx.device(), graphProfilingProperty);
            } catch (const std::exception &err) {
                logging::warning("Skipping graph profiling dump for graph pipeline " + graphPipelineIdxStr +
                                 ": failed to query property data: " + err.what());
                return;
            }

            if (graphProfilingData.empty()) {
                logging::warning("Skipping graph profiling dump for graph pipeline " + graphPipelineIdxStr +
                                 ": property data is empty");
                return;
            }

            const std::string fileName = "EmulationLayerPipeline_" + graphPipelineIdxStr + ".json";

            if (writeGraphBinaryDump(graphProfilingDumpDir / fileName, graphProfilingData.data(),
                                     graphProfilingData.size())) {
                logging::info("Graph profiling data saved to \"" + fileName + "\"");
            }
        },
        [&](const WorkloadExecution &execution, uint32_t executableIndex) {
            dumpWorkloadGraphProfiling(execution.session(), executableIndex, graphProfilingDumpDir, graphPipelineIdx++);
        });
}

void Compute::sessionRAMsDump(const std::filesystem::path &sessionRAMsDumpDir) const {
    uint32_t graphPipelineIdx = 0;
    _forEachGraphPipeline(
        [&](const Pipeline &pipeline) {
            const auto &sessionMemory = pipeline.sessionMemory();
            const auto &sessionMemoryDataSizes = pipeline.sessionMemoryDataSizes();

            bool allStored = true;
            for (size_t i = 0; i < sessionMemory.size(); i++) {
                const std::string sessionRAMFileName = "Graph_Pipeline_" + std::to_string(graphPipelineIdx++) +
                                                       "_Session_RAM_" + std::to_string(i) + ".txt";
                const vk::raii::DeviceMemory &deviceMemory = sessionMemory.at(i);
                uint64_t dataSize = sessionMemoryDataSizes.at(i);

                auto *dst = reinterpret_cast<unsigned char *>(deviceMemory.mapMemory(0, vk::WholeSize));

                allStored =
                    writeGraphSessionRAMDump(sessionRAMsDumpDir / sessionRAMFileName, dst, dataSize) && allStored;
                deviceMemory.unmapMemory();
            }
            if (allStored) {
                mlsdk::logging::info("Session RAM dump stored");
            }
        },
        [&](const WorkloadExecution &execution, uint32_t executableIndex) {
            dumpWorkloadGraphSessionRAMs(execution.session(), executableIndex, _ctx.device(), sessionRAMsDumpDir,
                                         graphPipelineIdx);
        });
}

} // namespace mlsdk::scenariorunner
