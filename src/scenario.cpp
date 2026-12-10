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
#include "profiling_json_writer.hpp"
#include "resource_manager.hpp"
#include "scenario_build_data.hpp"
#include "utils.hpp"
#include "vgf_binding_map.hpp"
#include "vgf_bindings.hpp"
#include "vgf_configuration.hpp"
#include "vgf_memory_plan.hpp"
#include "workload_compute.hpp"
#include "workload_data_graph.hpp"
#include "workload_execution.hpp"
#include "workload_optical_flow.hpp"
#include "workload_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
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
    using LegacyVgfBindings = std::vector<std::vector<TypedBinding>>;
    using ResolvedVgfBindings = std::unordered_map<size_t, LegacyVgfBindings>;

    friend const Image &detail::getScenarioImage(const Scenario &scenario, ImageId id);
    friend std::unique_ptr<Scenario> detail::createScenario(const ScenarioOptions &options,
                                                            detail::ScenarioBuildData buildData);

    ScenarioImpl(const ScenarioOptions &opts, detail::ScenarioBuildData buildData);

    void runIteration(int iteration, int repeatCount, bool dryRun);
    void createComputePipeline(const DispatchComputeData &dispatchCompute, uint32_t &nQueries);
    void prepareLegacyVgfDispatch(const DispatchVgfData &dispatchVgf, uint32_t &nQueries,
                                  const LegacyVgfBindings &bindings);
    void createDataGraphBinaryPipeline(const DispatchDataGraphBinaryData &dispatchDataGraphBinary, uint32_t &nQueries);
    void createDataGraphPipeline(const DispatchDataGraphData &dispatchDataGraph, uint32_t &nQueries);
    template <typename Dispatch, typename Prepare>
    void registerStandaloneGraph(const Dispatch &dispatch, const std::string &pipelineName, uint32_t &nQueries,
                                 Prepare prepare);
    void createFragmentPipeline(const DispatchFragmentData &dispatchFragment, uint32_t &nQueries);
    void createOpticalFlowPipeline(const DispatchOpticalFlowData &dispatchOpticalFlow, uint32_t &nQueries);
    void prepareLegacyVgfSegment(uint32_t segmentIndex, const std::vector<TypedBinding> &sequenceBindings,
                                 const VgfView &vgfView, const DispatchVgfData &dispatchVgf,
                                 const ExternalDataGraphBinary *binaryData, uint32_t &nQueries);
    void initializeResourceData();
    void selectVgfExecutionPaths();
    void setupLegacyVgfResources();
    void prepareVgfDispatch(const DispatchVgfData &dispatchVgf, uint32_t &nQueries);
    std::optional<Tiling> resolveAliasedTiling(MemoryResourceId resource) const;
    void importVgfWorkloads();
    void configureVgfWorkloads();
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
    const ShaderInfo *findSubstitutionShader(const std::vector<ResolvedShaderSubstitution> &substitutions,
                                             const std::string &moduleName) const;

    struct VgfAliasRequirements {
        bool requiresLinear = false;
        bool image = false;
        bool tensor = false;
    };

    ScenarioOptions _opts;
    Context _ctx;
    ResourceManager _resources;
    std::unordered_map<Guid, TypedResourceId> _resourceIds;
    std::unordered_map<VgfId, VgfResourceCreationResult> _vgfResourceCreationResults;
    DataManager _dataManager;
    std::vector<detail::ResourceInitialization> _initializations;
    std::vector<detail::ResourceOutput> _outputs;
    std::vector<detail::ScenarioCommand> _commands;
    // Command addresses remain stable throughout setup; each dispatch owns its session.
    std::unordered_map<const DispatchVgfData *, std::shared_ptr<WorkloadExecution>> _vgfExecutions;
    // Selected before setup; configuration failures never change the executor.
    std::unordered_set<const DispatchVgfData *> _legacyVgfDispatches;
    std::unordered_map<MemoryResourceId, VgfAliasRequirements> _vgfAliasRequirements;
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
    if (_opts.enablePipelineCaching) {
        mlsdk::logging::info("Load Pipeline Cache");
        PerfCounterGuard guard(_perfCounters, "Load Pipeline Cache.", "Load Pipeline Cache");
        _pipelineCache = std::make_shared<PipelineCache>(_ctx, _opts.pipelineCachePath, _opts.clearPipelineCache,
                                                         _opts.failOnPipelineCacheMiss);
    }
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

    // Legacy VGF intermediates and builder images may have no initialization data.
    // Establish their layout before pipeline creation and descriptor updates.
    for (const auto &entry : _resources.images()) {
        const auto &image = _dataManager.getImage(entry.id);
        if (image.getImageLayout() == vk::ImageLayout::eUndefined) {
            image.transitionLayout(_ctx, vk::ImageLayout::eGeneral);
        }
    }
}

void ScenarioImpl::selectVgfExecutionPaths() {
    std::unordered_set<MemoryResourceId> deferredAliasResources;
    for (const auto &command : _commands) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&command);
        if (!dispatch) {
            continue;
        }
        const auto &source = *_resources.get(dispatch->vgf).src;
        validateVgfBinaryDispatch(source, *dispatch, _opts.failOnPipelineCacheMiss);
        const auto deferredGroups = source.tensorImageAliasGroups();
        if (source.hasResolvedOverrides() || !deferredGroups.empty()) {
            _legacyVgfDispatches.insert(dispatch);
        }
        std::unordered_map<uint32_t, std::vector<MemoryResourceId>> groups;
        VgfBindingMap bindings(source.getModelInterface());
        for (const auto &binding : dispatch->bindings) {
            bindings.add(binding);
            if (!source.getModelInterfaceMrtIndex(binding.id)) {
                continue;
            }
            if (const auto alias = source.getModelResourceAliasGroup(binding.id)) {
                groups[*alias].push_back(binding.resource);
                if (std::find(deferredGroups.begin(), deferredGroups.end(), *alias) != deferredGroups.end()) {
                    deferredAliasResources.insert(binding.resource);
                }
            }
        }
        for (const auto &group : groups) {
            for (const auto resource : group.second) {
                detail::validateMemoryGroupResource(_resources, resource);
            }
            _groupManager.mergeResourceGroups(group.second);
        }
    }

    // All external VGF/SR groups must be joined before checking their members.
    for (const auto &command : _commands) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&command);
        if (!dispatch || _legacyVgfDispatches.count(dispatch)) {
            continue;
        }
        const auto &source = *_resources.get(dispatch->vgf).src;
        for (const auto &binding : dispatch->bindings) {
            if (!source.getModelInterfaceMrtIndex(binding.id)) {
                continue;
            }
            if (const auto group = _groupManager.getGroupForResource(binding.resource)) {
                const auto members = _groupManager.getResourcesInGroup(*group);
                if (std::any_of(members.begin(), members.end(), [&](const auto &member) {
                        return deferredAliasResources.count(member) ||
                               (members.size() > 1 && !std::holds_alternative<BufferId>(member));
                    })) {
                    _legacyVgfDispatches.insert(dispatch);
                }
            }
        }
    }
}

void ScenarioImpl::setupLegacyVgfResources() {
    Creator vgfResourceCreator{_resources};
    for (const auto &command : _commands) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&command);
        if (!dispatch || !_legacyVgfDispatches.count(dispatch)) {
            continue;
        }

        const auto &vgfView = _dataManager.getVgfView(dispatch->vgf);
        auto [creationResultIt, created] = _vgfResourceCreationResults.try_emplace(dispatch->vgf);
        if (created) {
            creationResultIt->second = vgfView.createIntermediateResources(vgfResourceCreator);
        }
        auto groups = creationResultIt->second.memoryGroups;

        // External resources are resolved for each dispatch because bindings may differ.
        for (const auto &binding : dispatch->bindings) {
            if (const auto aliasGroupId = vgfView.getModelResourceAliasGroup(binding.id)) {
                groups[*aliasGroupId].push_back(binding.resource);
            }
        }
        for (const auto &group : groups) {
            for (const auto resource : group.second) {
                detail::validateMemoryGroupResource(_resources, resource);
            }
            _groupManager.mergeResourceGroups(group.second);
        }
    }
}

void ScenarioImpl::importVgfWorkloads() {
    for (const auto &command : _commands) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&command);
        if (!dispatch || _legacyVgfDispatches.count(dispatch)) {
            continue;
        }
        const auto &source = *_resources.get(dispatch->vgf).src;

        auto execution =
            WorkloadExecution::fromVgf(workloadRuntime(), _resources.get(dispatch->vgf).src, workloadSessionOptions());
        VgfBindingMap bindings(source.getModelInterface());
        for (const auto &binding : dispatch->bindings) {
            bindings.add(binding);
        }
        for (const auto resource : execution->workload().resources()) {
            if (resource.requirements().requiresBoundMemoryInfo() && bindings.hasResourceBinding(resource.index())) {
                auto &aliases = _vgfAliasRequirements[bindings.at(resource.index()).resource];
                const auto collect = [&](workloadlib::ResourceRequirementsView requirements) {
                    switch (requirements.kind()) {
                    case workloadlib::ResourceKind::StorageBuffer:
                        aliases.requiresLinear = true;
                        break;
                    case workloadlib::ResourceKind::Tensor:
                        aliases.tensor = true;
                        aliases.requiresLinear |= !requirements.asTensor().stride().empty();
                        break;
                    case workloadlib::ResourceKind::Image:
                        aliases.image = true;
                        break;
                    default:
                        break;
                    }
                };
                collect(resource.requirements());
                for (uint32_t i = 0; i < resource.aliasPeerCount(); ++i) {
                    collect(resource.aliasPeer(i).requirements());
                }
            }
        }
        _vgfExecutions.emplace(dispatch, std::move(execution));
    }
}

void ScenarioImpl::configureVgfWorkloads() {
    for (const auto &command : _commands) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&command);
        if (!dispatch || _legacyVgfDispatches.count(dispatch)) {
            continue;
        }

        const auto source = _resources.get(dispatch->vgf).src;
        const auto options = workloadSessionOptions();
        const auto &execution = _vgfExecutions.at(dispatch);
        const VgfBindings adapter(*source, execution->workload(), _dataManager, dispatch->bindings);
        PerfCounterGuard guard(_perfCounters, "Create VGF Workload: " + dispatch->debugName, "Pipeline Setup");
        adapter.setResourceTilings(execution->session());
        configureVgfAliasLayouts(adapter, execution->session(), _dataManager, _groupManager);
        configureVgfExecutables(*execution, _resources.get(dispatch->vgf), *dispatch, _resources);
        // DataManager owns mappings until after Compute and the retained executions.
        bindVgfDataGraphBinaries(*execution, *dispatch, _dataManager);
        try {
            execution->session().configure();
        } catch (const vk::SystemError &error) {
            if (options.failOnCompileRequired &&
                error.code() == vk::make_error_code(vk::Result::ePipelineCompileRequired)) {
                throw std::runtime_error("Pipeline cache miss for VGF workload: " + dispatch->debugName);
            }
            throw;
        }
        for (const auto executable : execution->workload().executables()) {
            checkWorkloadPipelineCache(execution->session(), executable,
                                       dispatch->debugName + '/' + std::string(executable.name()));
        }
        std::unordered_map<ResourceMemoryManager *, VgfMemoryPlan> plans;
        for (const auto &peer : adapter.aliasMemoryRequirements(execution->session())) {
            const auto backing = _groupManager.getMemoryManager(peer.resource);
            // Image-backed tensors start at the image's subresource offset;
            // other peers retain the legacy allocation-relative zero placement.
            const auto offset = vgfAliasPeerOffset(peer.peer.requirements().kind(), *backing).value_or(0);
            plans[backing.get()].addAliasPeer(peer.requirements, 0, offset);
        }
        // Each plan updates independent backing; iteration order is irrelevant.
        // NOLINTNEXTLINE(bugprone-nondeterministic-pointer-iteration-order)
        for (const auto &[backing, plan] : plans) {
            plan.apply(*backing);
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
    const bool requiresLinear = std::any_of(peers.begin(), peers.end(), [&](const auto &peer) {
        const auto alias = _vgfAliasRequirements.find(peer);
        return std::holds_alternative<BufferId>(peer) ||
               (alias != _vgfAliasRequirements.end() && alias->second.requiresLinear);
    });
    std::optional<Tiling> resolved;
    if (requiresLinear) {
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
        if (requiresLinear && requested != Tiling::Linear) {
            const auto debugName = std::visit([&](auto id) { return _resources.get(id).debugName; }, peer);
            const auto *reason = aliasesBuffer ? " aliases a buffer and requires Linear tiling; "
                                               : " requires Linear tiling for its alias layout; ";
            throw std::runtime_error("Resource '" + debugName + "' in memory group " + std::to_string(group->value()) +
                                     reason + "explicit non-Linear tiling is unsupported.");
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
    for (const auto &[id, info] : _resources.vgfs()) {
        PerfCounterGuard guard(_perfCounters, "Parse VGF: " + info.debugName, "Scenario Setup");
        _dataManager.createVgfView(id, info);
    }

    selectVgfExecutionPaths();
    setupLegacyVgfResources();
    importVgfWorkloads();
    _groupManager.finalize();
    for (const auto &[resource, aliases] : _vgfAliasRequirements) {
        const auto memory = _groupManager.getMemoryManager(resource);
        memory->markShared();
        if (aliases.tensor) {
            memory->markTensorAliased();
        }
        if (aliases.image) {
            memory->markImageAliased();
        }
    }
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
    std::unordered_map<ImageId, vk::DataGraphOpticalFlowImageUsageFlagsARM> opticalUsages;
    for (const auto &command : _commands) {
        if (const auto *optical = std::get_if<DispatchOpticalFlowData>(&command)) {
            for (const auto &binding : opticalFlowImageBindings(*optical)) {
                opticalUsages[binding.image] |= binding.usage;
            }
        }
    }
    for (const auto &entry : _resources.images()) {
        const auto id = entry.id;
        // Require blit capabilities for initial uploads with missing mips; otherwise prefer them for later uploads.
        const auto generatesMips = std::any_of(_initializations.begin(), _initializations.end(), [&](const auto &init) {
            const auto *imageInit = std::get_if<detail::ImageInitialization>(&init);
            return imageInit && imageInit->id == id && imageInit->data.has_value() &&
                   imageInit->data->mipLevels < entry.info.mips;
        });
        const auto usage = opticalUsages.find(id);
        const auto opticalUsage =
            usage == opticalUsages.end() ? vk::DataGraphOpticalFlowImageUsageFlagsARM{} : usage->second;
        _dataManager.getImageMut(id).setup(_ctx, _groupManager.getMemoryManager(id), generatesMips, opticalUsage);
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
        if (const auto *dispatch = std::get_if<DispatchVgfData>(&_commands[commandIndex]);
            dispatch && _legacyVgfDispatches.count(dispatch)) {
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
    configureVgfWorkloads();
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
        [&](const DispatchVgfData &data) {
            if (_legacyVgfDispatches.count(&data)) {
                prepareLegacyVgfDispatch(data, nQueries, resolvedBindings.at(commandIndex));
            } else {
                prepareVgfDispatch(data, nQueries);
            }
        },
        [&](const DispatchDataGraphBinaryData &data) { createDataGraphBinaryPipeline(data, nQueries); },
        [&](const DispatchDataGraphData &data) { createDataGraphPipeline(data, nQueries); },
        [&](const DispatchFragmentData &data) { createFragmentPipeline(data, nQueries); },
        [&](const DispatchOpticalFlowData &data) { createOpticalFlowPipeline(data, nQueries); },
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
        const auto mipExtent = colorImage.mipExtent(attachmentSpec.lod.value_or(0));
        const vk::Extent2D extent(mipExtent.width, mipExtent.height);
        if (!targetExtent.has_value()) {
            targetExtent = extent;
        } else if (targetExtent.value() != extent) {
            throw std::runtime_error("All color attachments must share the same extent");
        }

        colorAttachmentFormats.push_back(colorImage.getInfo().targetFormat);
        GraphicsDispatchAttachment attachment{};
        attachment.view = colorImage.imageView(attachmentSpec.lod);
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

void ScenarioImpl::prepareVgfDispatch(const DispatchVgfData &dispatchVgf, uint32_t &nQueries) {
    auto execution = _vgfExecutions.at(&dispatchVgf);
    const VgfBindings adapter(_dataManager.getVgfView(dispatchVgf.vgf), execution->workload(), _dataManager,
                              dispatchVgf.bindings);
    auto bindings = execution->session().createBindingSet();
    std::vector<VgfBindings::AliasPeerPlacement> placements;
    for (const auto &entry : adapter.resources()) {
        for (uint32_t i = 0; i < entry.resource.aliasPeerCount(); ++i) {
            const auto peer = entry.resource.aliasPeer(i);
            const auto memory = _groupManager.getMemoryManager(entry.binding.resource);
            if (const auto offset = vgfAliasPeerOffset(peer.requirements().kind(), *memory)) {
                placements.push_back({peer, *offset});
            }
        }
    }

    // Borrow the whole allocation for every member of the same alias group.
    adapter.bind(
        bindings,
        [&](MemoryResourceId resource) {
            const auto backing = _groupManager.getMemoryManager(resource);
            return workloadlib::BoundMemoryInfo{*backing->getDeviceMemory(), 0, backing->getMemSize()};
        },
        placements);
    bindVgfPushConstants(*execution, bindings, dispatchVgf, _dataManager);
    execution->prepare(bindings);
    registerAliasedLayoutTransitions(dispatchVgf.bindings);

    // Replay transitions from SR's tracked layout. WL restores General after
    // its internal transitions, before the next SR command consumes the image.
    for (const auto &entry : adapter.resources()) {
        if (const auto *id = std::get_if<ImageId>(&entry.binding.resource)) {
            _compute.registerImageLayoutTransition(_dataManager.getImage(*id), vk::ImageLayout::eGeneral);
        }
    }
    _compute.registerVgfExecution(std::move(execution), dispatchVgf.debugName, nQueries, dispatchVgf.implicitBarrier);
}

void ScenarioImpl::prepareLegacyVgfDispatch(const DispatchVgfData &dispatchVgf, uint32_t &nQueries,
                                            const LegacyVgfBindings &bindings) {
    const VgfView &vgfView = _dataManager.getVgfView(dispatchVgf.vgf);

    for (uint32_t segmentIndex = 0; segmentIndex < vgfView.getNumSegments(); ++segmentIndex) {
        auto moduleName = vgfView.getModuleName(segmentIndex);
        PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + moduleName, "Pipeline Setup");
        const auto binaryForSegment = dispatchVgf.dataGraphBinaries.find(segmentIndex);
        const auto *binaryData =
            binaryForSegment == dispatchVgf.dataGraphBinaries.end() ? nullptr : &binaryForSegment->second;
        prepareLegacyVgfSegment(segmentIndex, bindings[segmentIndex], vgfView, dispatchVgf, binaryData, nQueries);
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

template <typename Dispatch, typename Prepare>
void ScenarioImpl::registerStandaloneGraph(const Dispatch &dispatch, const std::string &pipelineName,
                                           uint32_t &nQueries, Prepare prepare) {
    const auto options = workloadSessionOptions();
    std::shared_ptr<WorkloadExecution> execution;
    try {
        execution = prepare(options);
    } catch (const vk::SystemError &error) {
        if (options.failOnCompileRequired &&
            error.code() == vk::make_error_code(vk::Result::ePipelineCompileRequired)) {
            throw std::runtime_error("Pipeline cache miss for pipeline: " + pipelineName);
        }
        throw;
    }
    checkWorkloadPipelineCache(execution->session(), execution->workload().executable(0), pipelineName);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
    _compute.registerWorkloadExecution(std::move(execution), dispatch.debugName,
                                       {"DataGraphDispatch", dispatch.debugName}, dispatch.implicitBarrier);
    _compute.registerWriteTimestamp(nQueries++, vk::PipelineStageFlagBits2::eDataGraphARM);
}

void ScenarioImpl::createDataGraphPipeline(const DispatchDataGraphData &dispatch, uint32_t &nQueries) {
    registerAliasedLayoutTransitions(dispatch.bindings);
    const auto &shader = getShader(dispatch.graphShader);
    PerfCounterGuard guard(_perfCounters, "Create Pipeline: " + shader.debugName, "Pipeline Setup");
    registerStandaloneGraph(dispatch, shader.debugName, nQueries, [&](const auto &options) {
        return prepareStandaloneDataGraph(workloadRuntime(), dispatch, _resources, _dataManager, options);
    });
    mlsdk::logging::debug("Graph Pipeline: " + shader.debugName + " created");
}

void ScenarioImpl::createOpticalFlowPipeline(const DispatchOpticalFlowData &dispatch, uint32_t &nQueries) {
    PerfCounterGuard guard(_perfCounters, "Create Optical Flow Pipeline: " + dispatch.debugName, "Pipeline Setup");
    for (const auto &binding : opticalFlowImageBindings(dispatch)) {
        registerAliasedImageLayoutTransition(binding.image);
    }
    registerStandaloneGraph(dispatch, dispatch.debugName, nQueries, [&](const auto &options) {
        return prepareStandaloneOpticalFlow(workloadRuntime(), dispatch, _dataManager, options);
    });
    mlsdk::logging::debug("Optical Flow Pipeline: " + dispatch.debugName + " created");
}

void ScenarioImpl::prepareLegacyVgfSegment(const uint32_t segmentIndex,
                                           const std::vector<TypedBinding> &sequenceBindings, const VgfView &vgfView,
                                           const DispatchVgfData &dispatchVgf,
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
