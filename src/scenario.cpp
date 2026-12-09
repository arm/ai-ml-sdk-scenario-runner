/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "scenario_runner/scenario.hpp"
#include "scenario_runner/command_types.hpp"
#include "scenario_runner/resource_data.hpp"
#include "scenario_runner/scenario_options.hpp"
#include "scenario_runner/types.hpp"

#include "compute.hpp"
#include "context.hpp"
#include "data_manager.hpp"
#include "device_selection.hpp"
#include "frame_capturer.hpp"
#include "glsl_compiler.hpp"
#include "group_manager.hpp"
#include "guid.hpp"
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
#    include "hlsl_compiler.hpp"
#endif
#include "image_formats.hpp"
#include "iresource.hpp"
#include "logging.hpp"
#include "optical_flow_utils.hpp"
#include "profiling_json_writer.hpp"
#include "resource_manager.hpp"
#include "scenario_build_data.hpp"
#include "utils.hpp"
#include "vgf_configuration.hpp"

#include "workload_compute.hpp"
#include "workload_data_graph.hpp"
#include "workload_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mlsdk::scenariorunner {

class ScenarioImpl final : public Scenario {
  public:
    ~ScenarioImpl() override = default;

    ScenarioImpl(const ScenarioImpl &) = delete;
    ScenarioImpl &operator=(const ScenarioImpl &) = delete;
    ScenarioImpl(ScenarioImpl &&) = delete;
    ScenarioImpl &operator=(ScenarioImpl &&) = delete;

    void run() override;
    void run(int repeatCount, bool dryRun) override;

    BufferId getBufferId(std::string_view uid) const override;
    ImageId getImageId(std::string_view uid) const override;
    TensorId getTensorId(std::string_view uid) const override;

    void upload(BufferId id, const BufferDataView &data) override;
    void upload(ImageId id, const ImageDataView &data) override;
    void upload(TensorId id, const TensorDataView &data) override;

    BufferData download(BufferId id) const override;
    ImageData download(ImageId id) override;
    TensorData download(TensorId id) const override;

  private:
    using VgfBindings = std::vector<std::vector<TypedBinding>>;
    using ResolvedVgfBindings = std::unordered_map<size_t, VgfBindings>;

    friend const Image &detail::getScenarioImage(const Scenario &scenario, ImageId id);
    friend std::unique_ptr<Scenario> detail::createScenario(const ScenarioOptions &options,
                                                            detail::ScenarioBuildData buildData);

    ScenarioImpl(const ScenarioOptions &opts, detail::ScenarioBuildData buildData);

    void runIteration(int iteration, int repeatCount, bool dryRun);
    void createComputePipeline(const DispatchComputeData &dispatchCompute, uint32_t &nQueries);
    void createVgfPipeline(const DispatchVgfData &dispatchVgf, uint32_t &nQueries, const VgfBindings &bindings);
    void createDataGraphBinaryPipeline(const DispatchDataGraphBinaryData &dispatchDataGraphBinary, uint32_t &nQueries);
    void createDataGraphPipeline(const DispatchDataGraphData &dispatchDataGraph, uint32_t &nQueries);
    void createFragmentPipeline(const DispatchFragmentData &dispatchFragment, uint32_t &nQueries);
    void createOpticalFlowPipeline(const DispatchOpticalFlowData &dispatchOpticalFlow, uint32_t &nQueries);
    void createPipeline(uint32_t segmentIndex, const std::vector<TypedBinding> &sequenceBindings,
                        const VgfView &vgfView, const DispatchVgfData &dispatchVgf,
                        const ExternalDataGraphBinary *binaryData, uint32_t &nQueries);
    void initializeResourceData();
    void setupVgfResources();
    std::optional<Tiling> resolveAliasedTiling(MemoryResourceId resource) const;
    ResolvedVgfBindings setupResources();
    void createRuntimeResources();
    void createRuntimeBarriers();
    void setupRuntimeCommands(const ResolvedVgfBindings &resolvedBindings);
    std::shared_ptr<WorkloadRuntime> workloadRuntime();

    workloadlib::SessionOptions workloadSessionOptions() const;

    void checkWorkloadPipelineCache(const workloadlib::Session &session, workloadlib::ExecutableView executable,
                                    const std::string &pipelineName) const;

    void saveProfilingData(int iteration, int repeatCount, bool dryRun);
    void saveResults(bool dryRun);
    void resetForNextRun();
    void registerAliasedImageLayoutTransition(ImageId id);
    void registerAliasedLayoutTransitions(const std::vector<TypedBinding> &bindings);
    void transitionTensorAliases(TensorId id) const;
    const ShaderInfo &getShader(ShaderId id) const;
    const ShaderInfo *findSubstitutionShader(const std::vector<ResolvedShaderSubstitution> &shaderSubstitutions,
                                             const std::string &moduleName) const;

    ScenarioOptions _opts;
    Context _ctx;
    ResourceManager _resources;
    std::unordered_map<Guid, TypedResourceId> _resourceIds;
    std::unordered_map<VgfId, VgfResourceCreationResult> _vgfResourceCreationResults;
    DataManager _dataManager;
    std::vector<detail::ResourceInitialization> _initializations;
    std::vector<detail::ResourceOutput> _outputs;
    std::vector<detail::ScenarioCommand> _commands;
    std::shared_ptr<PipelineCache> _pipelineCache;
    // Compute owns executions; destroy them before the bridge and SR resources.
    std::shared_ptr<WorkloadRuntime> _workloadRuntime;
    Compute _compute;
    std::vector<PerformanceCounter> _perfCounters;
    std::ptrdiff_t _setupCounterCount{};
    GroupManager _groupManager;
    std::unique_ptr<FrameCapturer> _frameCapturer;
    bool _hasRun{false};
};

namespace {
template <typename... Functions> struct Overloaded : Functions... {
    using Functions::operator()...;
};

template <typename... Functions> Overloaded(Functions...) -> Overloaded<Functions...>;

bool wasApplicationPipelineCacheHit(const workloadlib::PipelineCreationReport &report) {
    const auto requiredFlags = vk::PipelineCreationFeedbackFlagBits::eValid |
                               vk::PipelineCreationFeedbackFlagBits::eApplicationPipelineCacheHit;
    const auto cacheHit = [requiredFlags](const vk::PipelineCreationFeedback &feedback) {
        return (feedback.flags & requiredFlags) == requiredFlags;
    };
    return cacheHit(report.pipelineFeedback) ||
           std::any_of(report.stageFeedbacks.begin(), report.stageFeedbacks.end(), cacheHit);
}

void validateDataGraphBindings(const std::vector<TypedBinding> &bindings) {
    for (const auto &binding : bindings) {
        if (std::holds_alternative<TensorId>(binding.resource)) {
            if (binding.vkDescriptorType != vk::DescriptorType::eTensorARM) {
                throw std::runtime_error("DataGraph tensor binding must use a tensor descriptor");
            }
            continue;
        }
        if (std::holds_alternative<ImageId>(binding.resource)) {
            if (binding.vkDescriptorType != vk::DescriptorType::eStorageImage &&
                binding.vkDescriptorType != vk::DescriptorType::eCombinedImageSampler) {
                throw std::runtime_error("DataGraph image binding must use an image descriptor");
            }
            continue;
        }
        throw std::runtime_error("DataGraph bindings must reference tensors or images");
    }
}

void validateVgfBinaryDispatch(const VgfView &vgfView, const DispatchVgfData &dispatchVgf,
                               bool failOnPipelineCacheMiss) {
    for (uint32_t segmentIndex = 0; segmentIndex < vgfView.getNumSegments(); ++segmentIndex) {
        if (vgfView.isExternalDataGraphBinary(segmentIndex) && dispatchVgf.dataGraphBinaries.count(segmentIndex) == 0) {
            throw std::runtime_error("VGF external data-graph binary segment requires a binary selection: " +
                                     std::to_string(segmentIndex));
        }
    }
    for (const auto &entry : dispatchVgf.dataGraphBinaries) {
        const auto segmentIndex = entry.first;
        if (segmentIndex >= vgfView.getNumSegments()) {
            throw std::runtime_error("VGF binary segment index is out of range: " + std::to_string(segmentIndex));
        }
        if (vgfView.getSegmentType(segmentIndex) != ModuleType::GRAPH) {
            throw std::runtime_error("VGF binary segment must select a graph: " + std::to_string(segmentIndex));
        }
    }
    if (!dispatchVgf.dataGraphBinaries.empty() && failOnPipelineCacheMiss) {
        throw std::runtime_error("dispatch_vgf binary segments cannot be used with --fail-on-pipeline-cache-miss: "
                                 "binary pipelines ignore Vulkan pipeline caches");
    }
}

class Creator final : public IResourceCreator {
  public:
    explicit Creator(ResourceManager &resources) : _resources{resources} {}

    BufferId createBuffer(BufferInfo &&info) override { return _resources.addBuffer(std::move(info)); }

    TensorId createTensor(TensorInfo &&info) override { return _resources.addTensor(std::move(info)); }

    ImageId createImage(ImageInfo &&info) override { return _resources.addImage(std::move(info)); }

  private:
    ResourceManager &_resources;
};

template <typename Key>
MemoryGroupId getOrCreateMemoryGroup(GroupManager &groupManager, std::unordered_map<Key, MemoryGroupId> &memoryGroupIds,
                                     const Key &key) {
    const auto existingGroup = memoryGroupIds.find(key);
    if (existingGroup != memoryGroupIds.end()) {
        return existingGroup->second;
    }
    const auto group = groupManager.createMemoryGroup();
    memoryGroupIds.emplace(key, group);
    return group;
}

template <typename Id>
Id resolveResourceUid(const std::unordered_map<Guid, TypedResourceId> &resourceIds, std::string_view uid,
                      std::string_view resourceType, std::string_view operation) {
    const auto resource = resourceIds.find(Guid(std::string(uid)));
    if (resource == resourceIds.end()) {
        throw std::runtime_error("Scenario::" + std::string(operation) + ": resource UID '" + std::string(uid) +
                                 "' not found.");
    }

    if (const auto *id = std::get_if<Id>(&resource->second)) {
        return *id;
    }
    throw std::runtime_error("Scenario::" + std::string(operation) + ": resource UID '" + std::string(uid) +
                             "' does not identify a " + std::string(resourceType) + " resource.");
}

// Map performance level to Vulkan enum
auto getOpticalFlowPerformanceLevel(OpticalFlowPerformanceLevel performanceLevel) {
    switch (performanceLevel) {
    case OpticalFlowPerformanceLevel::Unknown:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eUnknown;
    case OpticalFlowPerformanceLevel::Slow:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eSlow;
    case OpticalFlowPerformanceLevel::Medium:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eMedium;
    case OpticalFlowPerformanceLevel::Fast:
        return vk::DataGraphOpticalFlowPerformanceLevelARM::eFast;
    default:
        throw std::runtime_error("Unrecognised performance level, expected unknown, slow, medium, or fast.");
    }
}

// Map grid size to Vulkan enums
auto getOpticalFlowGridSize(OpticalFlowGridSize gridSize) {
    switch (gridSize) {
    case OpticalFlowGridSize::e1x1:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e1X1;
    case OpticalFlowGridSize::e2x2:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e2X2;
    case OpticalFlowGridSize::e4x4:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e4X4;
    case OpticalFlowGridSize::e8x8:
        return vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e8X8;
    default:
        throw std::runtime_error("Unrecognised grid size, expected 1x1, 2x2, 4x4, or 8x8.");
    }
}

void verifyOpticalFlowData(const DataManager &dataManager, const DispatchOpticalFlowData &dispatchOpticalFlow) {
    verifyOpticalFlowConfig(dataManager, dispatchOpticalFlow.searchImage, dispatchOpticalFlow.templateImage,
                            dispatchOpticalFlow.outputImage, dispatchOpticalFlow.hintMotionVectors,
                            dispatchOpticalFlow.outputCost, dispatchOpticalFlow.width, dispatchOpticalFlow.height,
                            dispatchOpticalFlow.gridSize);
}

std::pair<const char *, size_t> getPushConstantData(const std::optional<RawDataId> &pushData,
                                                    const DataManager &dataManager) {
    if (pushData) {
        const auto &rawData = dataManager.getRawData(pushData.value());
        const auto numpyData = rawData.numpyData();
        return std::make_pair(numpyData.ptr, numpyData.size());
    }
    return std::make_pair(nullptr, 0U);
}

} // namespace

void detail::validateAliasedResourceTiling(const GroupResources &groups, const ResourceManager &resources,
                                           const std::function<Tiling(const MemoryResourceId &)> &selectedTiling) {
    for (const auto &[group, members] : groups) {
        std::optional<Tiling> groupTiling;
        std::string firstResource;
        for (const auto &member : members) {
            std::string resource;
            if (const auto *tensor = std::get_if<TensorId>(&member)) {
                resource =
                    "tensor '" + resources.get(*tensor).debugName + "' (" + std::to_string(tensor->value()) + ")";
            } else if (const auto *image = std::get_if<ImageId>(&member)) {
                resource = "image '" + resources.get(*image).debugName + "' (" + std::to_string(image->value()) + ")";
            } else {
                // Buffers have no tiling and impose no constraint at this stage.
                continue;
            }
            const Tiling effectiveTiling = selectedTiling(member);
            if (groupTiling && *groupTiling != effectiveTiling) {
                std::ostringstream message;
                message << "Aliased resources must have identical tiling: group " << std::to_string(group.value())
                        << ", " << firstResource << " uses " << (*groupTiling == Tiling::Linear ? "Linear" : "Optimal")
                        << ", but " << resource << " uses "
                        << (effectiveTiling == Tiling::Linear ? "Linear" : "Optimal") << ".";
                throw std::runtime_error(message.str());
            }
            groupTiling = effectiveTiling;
            firstResource = resource;
        }
    }
}

std::unique_ptr<Scenario> detail::createScenario(const ScenarioOptions &options, ScenarioBuildData buildData) {
    return std::unique_ptr<Scenario>{new ScenarioImpl(options, std::move(buildData))};
}

// ScenarioBuildData is intentionally passed by value because this constructor takes ownership of its contents.
// cppcheck-suppress passedByValue
ScenarioImpl::ScenarioImpl(const ScenarioOptions &opts, detail::ScenarioBuildData buildData)
    : _opts{opts}, _ctx{opts, detail::getDeviceRequirements(buildData, opts)},
      _resources{std::move(buildData.resources)}, _resourceIds{std::move(buildData.resourceIds)},
      _initializations{std::move(buildData.initializations)}, _outputs{std::move(buildData.outputs)},
      _commands{std::move(buildData.commands)}, _compute(_ctx), _groupManager{std::move(buildData.groupManager)} {
    auto resolvedBindings = setupResources();
    initializeResourceData();
    setupRuntimeCommands(resolvedBindings);
    _setupCounterCount = _perfCounters.end() - _perfCounters.begin();
}

BufferId ScenarioImpl::getBufferId(std::string_view uid) const {
    return resolveResourceUid<BufferId>(_resourceIds, uid, "Buffer", "getBufferId");
}

ImageId ScenarioImpl::getImageId(std::string_view uid) const {
    return resolveResourceUid<ImageId>(_resourceIds, uid, "Image", "getImageId");
}

TensorId ScenarioImpl::getTensorId(std::string_view uid) const {
    return resolveResourceUid<TensorId>(_resourceIds, uid, "Tensor", "getTensorId");
}

void ScenarioImpl::upload(BufferId id, const BufferDataView &data) {
    if (!_dataManager.hasBuffer(id)) {
        throw std::runtime_error("Scenario::upload: Buffer resource not found.");
    }
    _dataManager.getBuffer(id).upload(_ctx, data);
}

void ScenarioImpl::upload(ImageId id, const ImageDataView &data) {
    if (!_dataManager.hasImage(id)) {
        throw std::runtime_error("Scenario::upload: Image resource not found.");
    }
    _dataManager.getImageMut(id).upload(_ctx, data);
}

void ScenarioImpl::upload(TensorId id, const TensorDataView &data) {
    if (!_dataManager.hasTensor(id)) {
        throw std::runtime_error("Scenario::upload: Tensor resource not found.");
    }
    transitionTensorAliases(id);
    _dataManager.getTensor(id).upload(_ctx, data);
}

BufferData ScenarioImpl::download(BufferId id) const {
    if (!_dataManager.hasBuffer(id)) {
        throw std::runtime_error("Scenario::download: Buffer resource not found.");
    }
    return _dataManager.getBuffer(id).download(_ctx);
}

ImageData ScenarioImpl::download(ImageId id) {
    if (!_dataManager.hasImage(id)) {
        throw std::runtime_error("Scenario::download: Image resource not found.");
    }
    return _dataManager.getImageMut(id).download(_ctx);
}

TensorData ScenarioImpl::download(TensorId id) const {
    if (!_dataManager.hasTensor(id)) {
        throw std::runtime_error("Scenario::download: Tensor resource not found.");
    }
    transitionTensorAliases(id);
    return _dataManager.getTensor(id).download(_ctx);
}

const ShaderInfo &ScenarioImpl::getShader(ShaderId id) const { return _resources.get(id); }

const ShaderInfo *
ScenarioImpl::findSubstitutionShader(const std::vector<ResolvedShaderSubstitution> &shaderSubstitutions,
                                     const std::string &moduleName) const {
    for (const auto &shaderSub : shaderSubstitutions) {
        if (shaderSub.target == moduleName) {
            return &getShader(shaderSub.shader);
        }
    }
    return nullptr;
}

void ScenarioImpl::run() { run(1, false); }

void ScenarioImpl::run(int repeatCount, bool dryRun) {
    if (repeatCount <= 0) {
        throw std::invalid_argument("Scenario repeat count must be greater than zero; received " +
                                    std::to_string(repeatCount) + ".");
    }

    _perfCounters.erase(_perfCounters.begin() + _setupCounterCount, _perfCounters.end());
    for (int iteration = 0; iteration < repeatCount; ++iteration) {
        mlsdk::logging::debug("Iteration: " + std::to_string(iteration));
        runIteration(iteration, repeatCount, dryRun);
    }
    saveResults(dryRun);
}

void ScenarioImpl::runIteration(int iteration, int repeatCount, bool dryRun) {
    if (_opts.captureFrame && !_frameCapturer) {
        _frameCapturer = std::make_unique<FrameCapturer>();
    }

    if (_hasRun) {
        resetForNextRun();
    }
    if (_frameCapturer) {
        _frameCapturer->begin();
    }

    if (!dryRun) {
        _compute.submitAndWaitOnFence(_perfCounters, iteration);
    }
    saveProfilingData(iteration, repeatCount, dryRun);

    _hasRun = true;

    if (_frameCapturer) {
        _frameCapturer->end();
    }
}

void ScenarioImpl::resetForNextRun() { _compute.reset(); }

void ScenarioImpl::createRuntimeResources() {
    for (const auto &[id, info] : _resources.buffers()) {
        _dataManager.createBuffer(id, info);
    }
    for (const auto &[id, info] : _resources.images()) {
        auto resolved = info;
        if (const auto tiling = resolveAliasedTiling(id)) {
            resolved.tiling = tiling;
        }
        _dataManager.createImage(id, std::move(resolved));
    }
    for (const auto &[id, info] : _resources.tensors()) {
        auto resolved = info;
        if (const auto tiling = resolveAliasedTiling(id)) {
            resolved.tiling = *tiling;
        }
        _dataManager.createTensor(id, std::move(resolved));
    }
    for (const auto &[id, info] : _resources.rawData()) {
        _dataManager.createRawData(id, info);
    }
}

void ScenarioImpl::createRuntimeBarriers() {
    for (const auto &[id, info] : _resources.imageBarriers()) {
        _dataManager.createImageBarrier(id, info);
    }
    for (const auto &[id, info] : _resources.memoryBarriers()) {
        _dataManager.createMemoryBarrier(id, info);
    }
    for (const auto &[id, info] : _resources.tensorBarriers()) {
        _dataManager.createTensorBarrier(id, info);
    }
    for (const auto &[id, info] : _resources.bufferBarriers()) {
        _dataManager.createBufferBarrier(id, info);
    }
}

void ScenarioImpl::initializeResourceData() {
    const auto process = [&](const detail::InitializationBase &resource, auto &&initialize) {
        PerfCounterGuard guard(_perfCounters, "Load Resource: " + resource.debugName, "Scenario Setup");
        initialize();
        mlsdk::logging::debug(resource.debugName + " loaded");
    };

    const auto initialize = Overloaded{
        [&](const detail::BufferInitialization &resource) {
            process(resource, [&] { upload(resource.id, {resource.data.data.data(), resource.data.data.size()}); });
        },
        [&](const detail::TensorInitialization &resource) {
            process(resource, [&] { upload(resource.id, resource.data.view()); });
        },
        [&](const detail::ImageInitialization &resource) {
            process(resource, [&] {
                if (resource.data.has_value()) {
                    const auto &data = resource.data.value();
                    upload(resource.id, {data.data.data(), data.data.size(), data.shape, data.format, data.mipLevels});
                } else if (!_groupManager.isAliased(resource.id)) {
                    const auto &image = _dataManager.getImage(resource.id);
                    const auto mipLevels = image.getInfo().mips;
                    const auto dataSize = static_cast<size_t>(image.dataSize());
                    const std::vector<char> data(dataSize, 0);
                    upload(resource.id, {data.data(), data.size(), image.shape(), image.dataType(), mipLevels});
                } else {
                    _dataManager.getImageMut(resource.id).transitionLayout(_ctx, vk::ImageLayout::eGeneral);
                }
            });
        },
    };

    for (const auto &initialization : _initializations) {
        std::visit(initialize, initialization);
    }

    // VGF intermediates and builder images may have no initialization data.
    // Establish their layout before pipeline creation and descriptor updates.
    for (const auto &entry : _resources.images()) {
        const auto &image = _dataManager.getImage(entry.id);
        if (image.getImageLayout() == vk::ImageLayout::eUndefined) {
            image.transitionLayout(_ctx, vk::ImageLayout::eGeneral);
        }
    }
}

void ScenarioImpl::setupVgfResources() {
    for (const auto &[id, info] : _resources.vgfs()) {
        PerfCounterGuard guard(_perfCounters, "Parse VGF: " + info.debugName, "Scenario Setup");
        _dataManager.createVgfView(id, info);
    }

    Creator vgfResourceCreator{_resources};
    // Per VGF, map VGF alias group IDs to runtime memory group IDs.
    std::unordered_map<VgfId, std::unordered_map<uint32_t, MemoryGroupId>> vgfMemoryGroupIds;

    const auto setupVgfDispatch = [&](VgfId vgf, const std::vector<TypedBinding> &bindings) {
        const auto &vgfView = _dataManager.getVgfView(vgf);
        auto [creationResultIt, created] = _vgfResourceCreationResults.try_emplace(vgf);
        if (created) {
            creationResultIt->second = vgfView.createIntermediateResources(vgfResourceCreator);
        }
        const auto &creationResult = creationResultIt->second;
        for (const auto &[aliasGroupId, resourceIds] : creationResult.memoryGroups) {
            auto &aliasGroupIds = vgfMemoryGroupIds[vgf];
            const auto group = getOrCreateMemoryGroup(_groupManager, aliasGroupIds, aliasGroupId);
            for (const auto &resourceId : resourceIds) {
                detail::addResourceToMemoryGroup(_groupManager, _resources, group, resourceId);
            }
        }

        // External resources are resolved for each dispatch because bindings may differ.
        for (const auto &binding : bindings) {
            const auto aliasGroupId = vgfView.getModelResourceAliasGroup(binding.id);
            if (!aliasGroupId.has_value()) {
                continue;
            }
            const auto resourceId = binding.resource;
            auto &aliasGroupIds = vgfMemoryGroupIds[vgf];
            const auto group = getOrCreateMemoryGroup(_groupManager, aliasGroupIds, *aliasGroupId);
            detail::addResourceToMemoryGroup(_groupManager, _resources, group, resourceId);
        }
    };

    for (const auto &command : _commands) {
        if (const auto *dispatch = std::get_if<DispatchVgfData>(&command)) {
            setupVgfDispatch(dispatch->vgf, dispatch->bindings);
        }
    }
}

std::optional<Tiling> ScenarioImpl::resolveAliasedTiling(MemoryResourceId resource) const {
    const auto group = _groupManager.getGroupForResource(resource);
    if (!group) {
        return std::nullopt;
    }
    const auto peers = _groupManager.getResourcesInGroup(*group);
    const bool aliasesBuffer = std::any_of(peers.begin(), peers.end(),
                                           [](const auto &peer) { return std::holds_alternative<BufferId>(peer); });
    std::optional<Tiling> resolved;
    if (aliasesBuffer) {
        resolved = Tiling::Linear;
    }
    for (const auto &peer : peers) {
        const auto requested =
            std::visit(Overloaded{
                           [&](ImageId id) { return _resources.get(id).tiling.value_or(Tiling::Unknown); },
                           [&](TensorId id) { return _resources.get(id).tiling; },
                           [](BufferId) { return Tiling::Unknown; },
                       },
                       peer);
        if (requested == Tiling::Unknown) {
            continue;
        }
        if (aliasesBuffer && requested != Tiling::Linear) {
            const auto debugName = std::visit([&](auto id) { return _resources.get(id).debugName; }, peer);
            throw std::runtime_error(
                "Resource '" + debugName + "' in memory group " + std::to_string(group->value()) +
                " aliases a buffer and requires Linear tiling; explicit non-Linear tiling is unsupported.");
        }
        if (resolved && *resolved != requested) {
            throw std::runtime_error("Aliased resources must have identical tiling. "
                                     "Conflicting explicit tiling requests in memory group " +
                                     std::to_string(group->value()) + ".");
        }
        resolved = requested;
    }
    return resolved;
}

ScenarioImpl::ResolvedVgfBindings ScenarioImpl::setupResources() {
    setupVgfResources();
    _groupManager.finalize();
    createRuntimeResources();

    // Validate scaled resources before any resource memory is allocated.
#ifdef VK_ARM_tensors2
    for (const auto &initialization : _initializations) {
        if (const auto *tensor = std::get_if<detail::TensorInitialization>(&initialization);
            tensor && (_dataManager.getTensor(tensor->id).blockScaling() || tensor->data.blockScaling)) {
            _dataManager.getTensor(tensor->id).validateUpload(tensor->data.view());
        }
    }
#endif

    // Setup aliasing resources, foundation before accessing tensors
    for (const auto &entry : _resources.buffers()) {
        const auto id = entry.id;
        _dataManager.getBufferMut(id).setup(_ctx, _groupManager.getMemoryManager(id));
    }
    for (const auto &entry : _resources.images()) {
        const auto id = entry.id;
        // Require blit capabilities for initial uploads with missing mips; otherwise prefer them for later uploads.
        const auto generatesMips = std::any_of(_initializations.begin(), _initializations.end(), [&](const auto &init) {
            const auto *imageInit = std::get_if<detail::ImageInitialization>(&init);
            return imageInit && imageInit->id == id && imageInit->data.has_value() &&
                   imageInit->data->mipLevels < entry.info.mips;
        });
        _dataManager.getImageMut(id).setup(_ctx, _groupManager.getMemoryManager(id), generatesMips);
    }

    // Setup tensors, aliasing tensors are dependent on other resources having been constructed
    for (const auto &entry : _resources.tensors()) {
        const auto id = entry.id;
        _dataManager.getTensorMut(id).setup(_ctx, _groupManager.getMemoryManager(id));
    }

    // Resolve bindings after setup has finalized resource metadata, but before allocating memory.
    // Keep results per dispatch: the same VGF can use different external resources.
    ResolvedVgfBindings resolvedBindings;
    for (size_t commandIndex = 0; commandIndex < _commands.size(); ++commandIndex) {
        if (const auto *dispatch = std::get_if<DispatchVgfData>(&_commands[commandIndex])) {
            const auto &vgfView = _dataManager.getVgfView(dispatch->vgf);
            auto &bindings = resolvedBindings[commandIndex];
            const auto &intermediates = _vgfResourceCreationResults.at(dispatch->vgf).intermediateResources;
            for (uint32_t segment = 0; segment < vgfView.getNumSegments(); ++segment) {
                bindings.push_back(vgfView.resolveBindings(segment, _dataManager, dispatch->bindings, intermediates));
            }
        }
    }

    detail::validateAliasedResourceTiling(_groupManager.getGroups(), _resources, [&](const MemoryResourceId &id) {
        if (const auto *image = std::get_if<ImageId>(&id)) {
            return _dataManager.getImage(*image).tiling() == vk::ImageTiling::eLinear ? Tiling::Linear
                                                                                      : Tiling::Optimal;
        }
        return _dataManager.getTensor(std::get<TensorId>(id)).tiling() == vk::TensorTilingARM::eLinear
                   ? Tiling::Linear
                   : Tiling::Optimal;
    });

    createRuntimeBarriers();

    // Allocate resource memory before loading runtime input data.
    for (const auto &entry : _resources.tensors()) {
        _dataManager.getTensorMut(entry.id).allocateMemory(_ctx);
    }
    for (const auto &entry : _resources.images()) {
        _dataManager.getImageMut(entry.id).allocateMemory(_ctx);
    }
    for (const auto &entry : _resources.buffers()) {
        _dataManager.getBufferMut(entry.id).allocateMemory(_ctx);
    }
    return resolvedBindings;
}

std::shared_ptr<WorkloadRuntime> ScenarioImpl::workloadRuntime() {
    if (!_workloadRuntime) {
        _workloadRuntime = std::make_shared<WorkloadRuntime>(_ctx);
    }
    return _workloadRuntime;
}

workloadlib::SessionOptions ScenarioImpl::workloadSessionOptions() const {
    // WL applies robustness to compute pipelines and diagnostics to graph sessions.
    workloadlib::SessionOptions options;
    if (_pipelineCache) {
        options.pipelineCache = _pipelineCache->get();
        options.failOnCompileRequired = _pipelineCache->failOnCacheMiss();
        options.collectPipelineCreationFeedback = true;
    }
    if (_ctx.robustnessFeaturesEnabled() && _ctx._optionals.pipeline_robustness) {
        workloadlib::PipelineRobustnessOptions robustness;
        robustness.storageBuffers = vk::PipelineRobustnessBufferBehavior::eRobustBufferAccess;
        robustness.uniformBuffers = vk::PipelineRobustnessBufferBehavior::eRobustBufferAccess;
        options.pipelineRobustness = robustness;
    }
    if (_opts.shouldDumpNeuralStatistics()) {
        options.neuralStatistics = workloadlib::NeuralStatisticsOptions{_opts.neuralStatisticsMode};
    }
    if (!_opts.sessionRAMsDumpDir.empty()) {
        options.requireHostVisibleSessionMemory();
    }
    return options;
}

void ScenarioImpl::checkWorkloadPipelineCache(const workloadlib::Session &session,
                                              workloadlib::ExecutableView executable,
                                              const std::string &pipelineName) const {
    if (!_pipelineCache || !_pipelineCache->failOnCacheMiss()) {
        return;
    }
    const auto report = session.pipelineCreationReport(executable);
    if (!report || !wasApplicationPipelineCacheHit(*report)) {
        throw std::runtime_error("Pipeline cache miss for pipeline: " + pipelineName);
    }
}

void ScenarioImpl::setupRuntimeCommands(const ResolvedVgfBindings &resolvedBindings) {
    if (_opts.enablePipelineCaching) {
        mlsdk::logging::info("Load Pipeline Cache");
        PerfCounterGuard guard(_perfCounters, "Load Pipeline Cache.", "Load Pipeline Cache");
        _pipelineCache = std::make_shared<PipelineCache>(_ctx, _opts.pipelineCachePath, _opts.clearPipelineCache,
                                                         _opts.failOnPipelineCacheMiss);
    }
    // Setup commands
    mlsdk::logging::info("Setup commands");

    uint32_t nQueries = 0;
    size_t commandIndex = 0;
    const auto setupCommand = Overloaded{
        [&](const DispatchComputeData &data) { createComputePipeline(data, nQueries); },
        [&](const PipelineBarrierData &data) {
            std::vector<std::pair<const Image *, vk::ImageLayout>> imageLayouts;
            for (const auto id : data.imageBarriers) {
                const auto imageId = _resources.get(id).image;
                const auto &image = _dataManager.getImage(imageId);
                const auto &barrier = _dataManager.getImageBarrier(id).imageBarrier();
                // Shared images have one mip and one array layer.
                if (_groupManager.isAliased(imageId) && image.tiling() == vk::ImageTiling::eOptimal &&
                    barrier.oldLayout != barrier.newLayout) {
                    imageLayouts.emplace_back(&image, barrier.newLayout);
                }
            }
            _compute.registerPipelineBarrier(data, _dataManager, std::move(imageLayouts));
        },
        [&](const DispatchVgfData &data) { createVgfPipeline(data, nQueries, resolvedBindings.at(commandIndex)); },
        [&](const DispatchDataGraphBinaryData &data) { createDataGraphBinaryPipeline(data, nQueries); },
        [&](const DispatchDataGraphData &data) { createDataGraphPipeline(data, nQueries); },
        [&](const DispatchFragmentData &data) { createFragmentPipeline(data, nQueries); },
        [&](const DispatchOpticalFlowData &data) {
            verifyOpticalFlowData(_dataManager, data);
            createOpticalFlowPipeline(data, nQueries);
        },
        [&](const FrameBoundaryData &data) {
            if (_ctx._optionals.mark_boundary) {
                _compute.registerFrameBoundary(data, _dataManager);
            } else {
                mlsdk::logging::warning("Frame boundary extension not present");
            }
        },
    };
    for (const auto &command : _commands) {
        std::visit(setupCommand, command);
        ++commandIndex;
    }
    if (_pipelineCache) {
        PerfCounterGuard guard(_perfCounters, "Save Pipeline Cache (setup)", "Save Pipeline Cache", false);
        _pipelineCache->save();
    }
    // Setup profiling
    if (!_opts.profilingPath.empty() && nQueries != 0) {
        mlsdk::logging::info("Setup profiling");
        _compute.setupQueryPool(nQueries);
    }
}

void ScenarioImpl::transitionTensorAliases(TensorId id) const {
    if (_dataManager.getTensor(id).tiling() != vk::TensorTilingARM::eOptimal) {
        return;
    }
    if (const auto group = _groupManager.getGroupForResource(id)) {
        for (const auto &peer : _groupManager.getResourcesInGroup(*group)) {
            if (const auto *image = std::get_if<ImageId>(&peer)) {
                _dataManager.getImage(*image).transitionLayout(_ctx, vk::ImageLayout::eTensorAliasingARM);
            }
        }
    }
}

void ScenarioImpl::registerAliasedImageLayoutTransition(ImageId id) {
    const auto &image = _dataManager.getImage(id);
    if (_groupManager.isAliased(id) && image.tiling() == vk::ImageTiling::eOptimal) {
        _compute.registerImageLayoutTransition(image, vk::ImageLayout::eGeneral);
    }
}

void ScenarioImpl::registerAliasedLayoutTransitions(const std::vector<TypedBinding> &bindings) {
    for (const auto &binding : bindings) {
        if (const auto *image = std::get_if<ImageId>(&binding.resource)) {
            registerAliasedImageLayoutTransition(*image);
        } else if (const auto *tensor = std::get_if<TensorId>(&binding.resource)) {
            if (_dataManager.getTensor(*tensor).tiling() != vk::TensorTilingARM::eOptimal) {
                continue;
            }
            if (const auto group = _groupManager.getGroupForResource(*tensor)) {
                for (const auto &peer : _groupManager.getResourcesInGroup(*group)) {
                    if (const auto *peerImage = std::get_if<ImageId>(&peer)) {
                        _compute.registerImageLayoutTransition(_dataManager.getImage(*peerImage),
                                                               vk::ImageLayout::eTensorAliasingARM);
                    }
                }
            }
        }
    }
}

void ScenarioImpl::createComputePipeline(const DispatchComputeData &dispatchCompute, uint32_t &nQueries) {
    registerAliasedLayoutTransitions(dispatchCompute.bindings);
    const auto &shaderInfo = getShader(dispatchCompute.shader);
    const auto options = workloadSessionOptions();

    PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + shaderInfo.debugName, "Pipeline Setup");
    std::shared_ptr<WorkloadExecution> execution;
    try {
        execution = prepareComputeExecution(workloadRuntime(), _dataManager, shaderInfo, dispatchCompute, options);
    } catch (const vk::SystemError &error) {
        if (options.failOnCompileRequired &&
            error.code() == vk::make_error_code(vk::Result::ePipelineCompileRequired)) {
            throw std::runtime_error("Pipeline cache miss for pipeline: " + shaderInfo.debugName);
        }
        throw;
    }
    checkWorkloadPipelineCache(execution->session(), execution->workload().executable(0), shaderInfo.debugName);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eComputeShader);
    _compute.registerWorkloadExecution(std::move(execution), dispatchCompute.debugName,
                                       {"ComputeDispatch", dispatchCompute.computeDispatch.profileName},
                                       dispatchCompute.implicitBarrier);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eComputeShader);
    mlsdk::logging::debug("Shader Pipeline: " + shaderInfo.debugName + " created");
}

void ScenarioImpl::createFragmentPipeline(const DispatchFragmentData &dispatchFragment, uint32_t &nQueries) {
    registerAliasedLayoutTransitions(dispatchFragment.bindings);
    const auto &vertexShaderInfo = getShader(dispatchFragment.vertexShader);
    const auto &fragmentShaderInfo = getShader(dispatchFragment.fragmentShader);
    if (vertexShaderInfo.stage != ShaderStage::Vertex) {
        throw std::runtime_error("dispatch_fragment vertex_shader_ref must reference a vertex shader");
    }
    if (fragmentShaderInfo.stage != ShaderStage::Fragment) {
        throw std::runtime_error("dispatch_fragment fragment_shader_ref must reference a fragment shader");
    }

    const Compute::PipelineCreateArguments args{dispatchFragment.debugName, dispatchFragment.bindings, _pipelineCache};
    PerfCounterGuard guard(_perfCounters, "Create Graphics Pipeline: " + fragmentShaderInfo.debugName,
                           "Pipeline Setup");

    std::vector<vk::Format> colorAttachmentFormats;
    std::vector<GraphicsDispatchAttachment> attachmentInfos;
    colorAttachmentFormats.reserve(dispatchFragment.colorAttachments.size());
    attachmentInfos.reserve(dispatchFragment.colorAttachments.size());

    std::optional<vk::Extent2D> targetExtent = dispatchFragment.renderExtent;
    for (const auto &attachmentSpec : dispatchFragment.colorAttachments) {
        const auto &colorImage = _dataManager.getImage(attachmentSpec.resource);
        const auto &imageInfo = colorImage.getInfo();
        const auto &shape = colorImage.shape();
        if (shape.size() < 3) {
            throw std::runtime_error("Color attachment image does not have enough dimensions for rendering");
        }
        auto attachmentWidth = static_cast<uint32_t>(shape[1]);
        auto attachmentHeight = static_cast<uint32_t>(shape[2]);
        if (attachmentSpec.lod.has_value()) {
            const uint32_t lod = attachmentSpec.lod.value();
            if (lod >= imageInfo.mips) {
                throw std::runtime_error("Color attachment mip level exceeds available mips");
            }
            const uint32_t divisor = 1u << lod;
            attachmentWidth = std::max(1u, attachmentWidth / divisor);
            attachmentHeight = std::max(1u, attachmentHeight / divisor);
        }
        const vk::Extent2D extent(attachmentWidth, attachmentHeight);
        if (!targetExtent.has_value()) {
            targetExtent = extent;
        } else if (targetExtent.value() != extent) {
            throw std::runtime_error("All color attachments must share the same extent");
        }

        colorAttachmentFormats.push_back(imageInfo.targetFormat);
        GraphicsDispatchAttachment attachment{};
        attachment.view =
            attachmentSpec.lod.has_value() ? colorImage.imageView(attachmentSpec.lod.value()) : colorImage.imageView();
        registerAliasedImageLayoutTransition(attachmentSpec.resource);
        attachment.image = colorImage.image();
        attachment.layout = vk::ImageLayout::eGeneral;
        attachmentInfos.push_back(attachment);
    }

    if (!targetExtent.has_value()) {
        throw std::runtime_error("dispatch_fragment requires render_extent when no color attachments are provided");
    }

    _compute.createPipeline(args, vertexShaderInfo, fragmentShaderInfo, colorAttachmentFormats);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eColorAttachmentOutput);
    const auto [pushConstantData, pushConstantSize] = getPushConstantData(dispatchFragment.pushData, _dataManager);

    GraphicsDispatchInfo dispatchInfo{};
    dispatchInfo.colorAttachments = std::move(attachmentInfos);
    dispatchInfo.extent = targetExtent.value();

    _compute.registerPipelineFenced(_dataManager, dispatchFragment.bindings, pushConstantData, pushConstantSize,
                                    dispatchFragment.implicitBarrier, dispatchInfo);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eColorAttachmentOutput);
    mlsdk::logging::debug("Graphics Pipeline: " + fragmentShaderInfo.debugName + " created");
}

void ScenarioImpl::createVgfPipeline(const DispatchVgfData &dispatchVgf, uint32_t &nQueries,
                                     const VgfBindings &bindings) {
    const VgfView &vgfView = _dataManager.getVgfView(dispatchVgf.vgf);
    validateVgfBinaryDispatch(vgfView, dispatchVgf, _opts.failOnPipelineCacheMiss);

    for (uint32_t segmentIndex = 0; segmentIndex < vgfView.getNumSegments(); ++segmentIndex) {
        auto moduleName = vgfView.getModuleName(segmentIndex);
        PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + moduleName, "Pipeline Setup");
        const auto binaryForSegment = dispatchVgf.dataGraphBinaries.find(segmentIndex);
        const auto *binaryData =
            binaryForSegment == dispatchVgf.dataGraphBinaries.end() ? nullptr : &binaryForSegment->second;
        createPipeline(segmentIndex, bindings[segmentIndex], vgfView, dispatchVgf, binaryData, nQueries);
    }
}

void ScenarioImpl::createDataGraphBinaryPipeline(const DispatchDataGraphBinaryData &dispatchDataGraphBinary,
                                                 uint32_t &nQueries) {
    registerAliasedLayoutTransitions(dispatchDataGraphBinary.bindings);
    if (!_ctx._optionals.data_graph_binaries) {
        throw std::runtime_error("dispatch_data_graph_binary requires VK_ARM_data_graph_binaries");
    }
    if (_opts.failOnPipelineCacheMiss) {
        throw std::runtime_error("dispatch_data_graph_binary cannot be used with --fail-on-pipeline-cache-miss: "
                                 "binary pipelines ignore Vulkan pipeline caches");
    }
    validateDataGraphBindings(dispatchDataGraphBinary.bindings);

    const auto &binary = _dataManager.getRawData(dispatchDataGraphBinary.binaryData.binary);
    PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + binary.debugName(), "Pipeline Setup");
    auto options = workloadSessionOptions();
    options.pipelineCache = nullptr;
    options.collectPipelineCreationFeedback = false;
    options.failOnCompileRequired = false;

    std::shared_ptr<WorkloadExecution> execution;
    try {
        execution = prepareDataGraphBinary(workloadRuntime(), dispatchDataGraphBinary, _dataManager, _compute, options);
    } catch (const std::exception &error) {
        throw std::runtime_error("Data graph binary pipeline '" + dispatchDataGraphBinary.debugName +
                                 "' preparation failed: " + error.what());
    }
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
    _compute.registerWorkloadExecution(std::move(execution), dispatchDataGraphBinary.debugName,
                                       {"DataGraphDispatch", dispatchDataGraphBinary.debugName},
                                       dispatchDataGraphBinary.implicitBarrier);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
    mlsdk::logging::debug("Graph Pipeline: " + binary.debugName() + " created");
}

void ScenarioImpl::createDataGraphPipeline(const DispatchDataGraphData &dispatchDataGraph, uint32_t &nQueries) {
    registerAliasedLayoutTransitions(dispatchDataGraph.bindings);
    const auto &shaderInfo = getShader(dispatchDataGraph.graphShader);
    const auto options = workloadSessionOptions();

    PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + shaderInfo.debugName, "Pipeline Setup");
    std::shared_ptr<WorkloadExecution> execution;
    try {
        execution = prepareStandaloneDataGraph(workloadRuntime(), dispatchDataGraph, _resources, _dataManager, options);
    } catch (const vk::SystemError &error) {
        if (options.failOnCompileRequired &&
            error.code() == vk::make_error_code(vk::Result::ePipelineCompileRequired)) {
            throw std::runtime_error("Pipeline cache miss for pipeline: " + shaderInfo.debugName);
        }
        throw;
    }
    checkWorkloadPipelineCache(execution->session(), execution->workload().executable(0), shaderInfo.debugName);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
    _compute.registerWorkloadExecution(std::move(execution), dispatchDataGraph.debugName,
                                       {"DataGraphDispatch", dispatchDataGraph.debugName},
                                       dispatchDataGraph.implicitBarrier);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
    mlsdk::logging::debug("Graph Pipeline: " + shaderInfo.debugName + " created");
}

void ScenarioImpl::createOpticalFlowPipeline(const DispatchOpticalFlowData &dispatchOpticalFlow, uint32_t &nQueries) {
    const std::vector<TypedBinding> emptyBindings{};
    const Compute::PipelineCreateArguments args{dispatchOpticalFlow.debugName, emptyBindings, _pipelineCache};

    const auto perfLevel = getOpticalFlowPerformanceLevel(dispatchOpticalFlow.performanceLevel);
    const auto gridSize = getOpticalFlowGridSize(dispatchOpticalFlow.gridSize);

    PerfCounterGuard guard(_perfCounters, "Create Optical Flow Pipeline: " + dispatchOpticalFlow.debugName,
                           "Pipeline Setup");

    std::vector<TypedBinding> bindings;
    bindings.reserve(5);
    bindings.emplace_back(dispatchOpticalFlow.searchImage);
    bindings.emplace_back(dispatchOpticalFlow.templateImage);
    bindings.emplace_back(dispatchOpticalFlow.outputImage);
    if (dispatchOpticalFlow.hintMotionVectors.has_value()) {
        bindings.emplace_back(dispatchOpticalFlow.hintMotionVectors.value());
    }
    if (dispatchOpticalFlow.outputCost.has_value()) {
        bindings.emplace_back(dispatchOpticalFlow.outputCost.value());
    }
    registerAliasedLayoutTransitions(bindings);
    _compute.createPipeline(args, _dataManager, dispatchOpticalFlow.searchImage, dispatchOpticalFlow.templateImage,
                            dispatchOpticalFlow.outputImage, dispatchOpticalFlow.hintMotionVectors,
                            dispatchOpticalFlow.outputCost, perfLevel, gridSize, dispatchOpticalFlow.width,
                            dispatchOpticalFlow.height);

    // Optical flow is a data graph pipeline; profile it as such.
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);

    Compute::OpticalFlowDispatchInfo dispatchInfo{};
    dispatchInfo.opticalFlowFlags = vk::DataGraphOpticalFlowExecuteFlagsARM{dispatchOpticalFlow.executionFlags};
    dispatchInfo.meanFlowL1NormHint = dispatchOpticalFlow.meanFlowL1NormHint;

    _compute.registerPipelineFenced(_dataManager, bindings, nullptr, 0, dispatchOpticalFlow.implicitBarrier, {},
                                    dispatchInfo);

    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);

    mlsdk::logging::debug("Optical Flow Pipeline: " + dispatchOpticalFlow.debugName + " created");
}

void ScenarioImpl::createPipeline(const uint32_t segmentIndex, const std::vector<TypedBinding> &sequenceBindings,
                                  const VgfView &vgfView, const DispatchVgfData &dispatchVgf,
                                  const ExternalDataGraphBinary *binaryData, uint32_t &nQueries) {
    registerAliasedLayoutTransitions(sequenceBindings);
    const auto profileName = dispatchVgf.debugName + '/' + vgfView.getSegmentName(segmentIndex);
    const Compute::PipelineCreateArguments args{
        profileName, sequenceBindings, binaryData == nullptr ? _pipelineCache : std::shared_ptr<PipelineCache>{}};
    switch (vgfView.getSegmentType(segmentIndex)) {
    case ModuleType::GRAPH: {
        if (binaryData != nullptr) {
            _compute.createPipeline(args, *binaryData, _dataManager, _opts.shouldDumpNeuralStatistics(),
                                    _opts.neuralStatisticsMode);
        } else {
            _compute.createPipeline(args, segmentIndex, vgfView, _dataManager, _opts.shouldDumpNeuralStatistics(),
                                    _opts.neuralStatisticsMode);
        }
        _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
        _compute.registerPipelineFenced(_dataManager, sequenceBindings, nullptr, 0, dispatchVgf.implicitBarrier);
        _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
        mlsdk::logging::debug("Graph Pipeline: " + vgfView.getModuleName(segmentIndex) + " created");
    } break;
    case ModuleType::SHADER: {
        const auto &vgfInfo = _resources.get(dispatchVgf.vgf);
        const auto moduleName = vgfView.getModuleName(segmentIndex);
        bool hasSPVModule = vgfView.hasSPVModule(segmentIndex);
        bool hasGLSLModule = vgfView.hasGLSLModule(segmentIndex);
        bool hasHLSLModule = vgfView.hasHLSLModule(segmentIndex);

        if (const auto *substitution = findSubstitutionShader(dispatchVgf.shaderSubstitutions, moduleName)) {
            ShaderInfo shaderInfo = *substitution;
            applyGraphResourceShaderMetadata(shaderInfo, vgfInfo, moduleName);
            _compute.createPipeline(args, shaderInfo);
            if (hasSPVModule || hasGLSLModule || hasHLSLModule) {
                mlsdk::logging::warning("Performing shader substitution despite shader module containing code");
            }
        } else {
            ShaderInfo shaderInfo;
            shaderInfo.debugName = vgfView.getModuleName(segmentIndex);
            shaderInfo.entry = vgfView.getModuleEntryPoint(segmentIndex);
            shaderInfo.shaderType = ShaderType::SPIR_V;
            shaderInfo.stage = ShaderStage::Compute;
            applyGraphResourceShaderMetadata(shaderInfo, vgfInfo, moduleName);

            if (hasSPVModule) {
                auto spv = vgfView.getSPVModuleCode(segmentIndex);
                _compute.createPipeline(args, shaderInfo, spv.begin(), spv.size());
            } else if (hasGLSLModule) {
                const auto spirv =
                    GlslCompiler::get().compile(vgfView.getGLSLModuleCode(segmentIndex), shaderInfo.stage);
                if (!spirv.first.empty()) {
                    throwShaderCompilationError(moduleName, spirv.first);
                }
                _compute.createPipeline(args, shaderInfo, spirv.second.data(), spirv.second.size());
            } else if (hasHLSLModule) {
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
                const auto spirv = HlslCompiler::get().compile(vgfView.getHLSLModuleCode(segmentIndex),
                                                               shaderInfo.entry, shaderInfo.debugName);
                if (!spirv.first.empty()) {
                    throwShaderCompilationError(moduleName, spirv.first);
                }
                _compute.createPipeline(args, shaderInfo, spirv.second.data(), spirv.second.size());
#else
                throw std::runtime_error("HLSL shaders are not supported on this platform.");
#endif
            } else {
                throw std::runtime_error("No shader code present and no shader substitution defined for module '" +
                                         moduleName + "'.");
            }
        }

        auto dispatchShape = vgfView.getDispatchShape(segmentIndex);
        _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eComputeShader);
        const auto [pushConstantData, pushConstantSize] =
            getPushConstantData(getGraphPushData(dispatchVgf.pushConstants, moduleName), _dataManager);
        _compute.registerPipelineFenced(_dataManager, sequenceBindings, pushConstantData, pushConstantSize,
                                        dispatchVgf.implicitBarrier,
                                        {dispatchShape[0], dispatchShape[1], dispatchShape[2], profileName});
        _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eComputeShader);
        mlsdk::logging::debug("Shader Pipeline: " + vgfView.getModuleName(segmentIndex) + " created");
    } break;
    default:
        throw std::runtime_error("Unknown module type");
    }
}

void ScenarioImpl::saveProfilingData(int iteration, int repeatCount, bool dryRun) {
    // Save profiling data
    if (!_opts.profilingPath.empty()) {
        std::optional<RuntimeProfilingData> runtimeProfilingData;
        if (!dryRun) {
            runtimeProfilingData = _compute.getRuntimeProfilingData();
        }
        const auto memoryProfilingData = _compute.getMemoryProfilingData();
        writeProfilingData(runtimeProfilingData, memoryProfilingData, _opts.profilingPath, iteration, repeatCount);
        mlsdk::logging::info("Profiling data stored");
    }
}

void ScenarioImpl::saveResults(bool dryRun) {
    if (_pipelineCache) {
        PerfCounterGuard guard(_perfCounters, "Save Pipeline Cache", "Save Pipeline Cache", false);
        _pipelineCache->save();
    }

    // Performance counters should be stored also for dry runs
    ScopeExit<void()> onExit([&]() {
        // Save performance counters
        if (!_opts.perfCountersPath.empty()) {
            writePerfCounters(_perfCounters, _opts.perfCountersPath);
            mlsdk::logging::info("Performance stats stored");
        }
    });

    if (dryRun) {
        return;
    }

    // Save resources that have an output destination
    {
        PerfCounterGuard guard(_perfCounters, "Save Resources", "Save Results", false);
        for (const auto &output : _outputs) {
            std::visit(Overloaded{
                           [&](const BufferId id) { _dataManager.getBuffer(id).store(_ctx, output.destination); },
                           [&](const TensorId id) {
                               transitionTensorAliases(id);
                               _dataManager.getTensor(id).store(_ctx, output.destination, output.scalesDestination);
                           },
                           [&](const ImageId id) { _dataManager.getImageMut(id).store(_ctx, output.destination); },
                           [&](const auto) {
                               throw std::runtime_error("Output destination is not supported for resource " +
                                                        output.debugName);
                           },
                       },
                       output.id);
            mlsdk::logging::debug(output.debugName + " output stored");
        }
    }
    mlsdk::logging::info("Results stored");

    // Store Neural Debug Database Dump
    if (_opts.shouldDumpNeuralDebugDatabase()) {
        _compute.dumpNeuralDebugDatabase(_opts.neuralDebugDatabaseDumpDir);
    }

    // Store Neural Statistics Dump
    if (_opts.shouldDumpNeuralStatistics()) {
        _compute.dumpNeuralStatistics(_opts.neuralStatisticsDumpDir, _opts.neuralStatisticsMode);
    }

    // Store Graph Profiling Data Dump
    if (_opts.shouldDumpGraphProfiling()) {
        _compute.dumpGraphProfilingData(_opts.graphProfilingDumpDir);
    }

    // Hexdump the session ram for debugging
    if (!_opts.sessionRAMsDumpDir.empty()) {
        _compute.sessionRAMsDump(_opts.sessionRAMsDumpDir);
    }
}

const Image &detail::getScenarioImage(const Scenario &scenario, ImageId id) {
    return dynamic_cast<const ScenarioImpl &>(scenario)._dataManager.getImage(id);
}

} // namespace mlsdk::scenariorunner
