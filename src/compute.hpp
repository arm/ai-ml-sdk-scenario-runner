/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "scenario_runner/command_types.hpp"

#include "context.hpp"
#include "data_manager.hpp"
#include "perf_counter.hpp"
#include "pipeline.hpp"
#include "profiling_json_writer.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace mlsdk::scenariorunner {

struct PipelineBarrierData;
struct FrameBoundaryData;
class WorkloadExecution;

/// \brief Image attachment used by a graphics dispatch
struct GraphicsDispatchAttachment {
    vk::ImageView view;
    vk::Image image;
    vk::ImageLayout layout;
};

/// \brief Attachment and extent information for a graphics dispatch
struct GraphicsDispatchInfo {
    std::vector<GraphicsDispatchAttachment> colorAttachments;
    vk::Extent2D extent;
};

/// @brief Compute command orchestrator
///
/// @note At the moment each compute handles a single shader
/// @note Not all Vulkan® implementations support push_descriptors hence we
/// register the Commands into a vector and on submission we construct the
/// command buffer and execute.
///
/// Acts as a mechanism to register pipelines or other commands to a command
/// buffer for execution.
/// Handles all scheduling and synchronization
class Compute {
  public:
    /// \brief Constructor
    ///
    /// \param ctx Device related context
    explicit Compute(Context &ctx);

    /// \brief Reset and setup resources
    void reset();

    /// Return the layout at the end of the queued image transitions.
    vk::ImageLayout descriptorImageLayout(const Image &image) const;

    /// Register a prepared workload in scenario order. SR retains submission,
    /// timestamps, debug labels and the optional trailing implicit barrier.
    /// The execution remains owned across command-buffer resets and repeats.
    /// Register timestamps around this call, as for legacy dispatches. Profile
    /// describes the whole command; executable-level VGF profiling is separate.
    void registerWorkloadExecution(std::shared_ptr<WorkloadExecution> execution, const std::string &debugName,
                                   ProfiledCommand profile, bool implicitBarrier);

    /// Record one prepared VGF workload, profiling its executables in workload
    /// order. Reserves two queries per executable in the scenario query pool.
    /// WL owns internal dependencies. The optional SR boundary barrier follows
    /// the complete recording, including WL image-layout restoration.
    void registerVgfExecution(std::shared_ptr<WorkloadExecution> execution, const std::string &debugName,
                              uint32_t &nQueries, bool implicitBarrier);

    struct PipelineCreateArguments {
        const std::string &debugName;
        const std::vector<TypedBinding> &bindings;
        std::shared_ptr<PipelineCache> pipelineCache;
    };

    /// \brief Create a pipeline
    ///
    /// \param args Common arguments struct
    /// \param shaderInfo Shader related meta-data
    /// \param spvCode (Optional) Pointer to SPIR-V code
    /// \param spvSize (Optional) Size of SPIR-V code in number of uint32_t
    void createPipeline(const PipelineCreateArguments &args, const ShaderInfo &shaderInfo,
                        const uint32_t *spvCode = nullptr, size_t spvSize = 0);
    void createPipeline(const PipelineCreateArguments &args, uint32_t segmentIndex, const VgfView &vgfView,
                        const DataManager &dataManager, bool enableNeuralStatistics,
                        vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode);

    /// \brief Create a data graph pipeline from a selected external binary.
    void createPipeline(const PipelineCreateArguments &args, const ExternalDataGraphBinary &binary,
                        const DataManager &dataManager, bool enableNeuralStatistics,
                        vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode);

    /// \brief Create a graphics pipeline
    void createPipeline(const PipelineCreateArguments &args, const ShaderInfo &vertexShaderInfo,
                        const ShaderInfo &fragmentShaderInfo, const std::vector<vk::Format> &colorAttachmentFormats);

    /// \brief Create an optical flow data graph pipeline.
    ///
    /// This builds a VkDataGraphPipelineOpticalFlow using image resources from the DataManager
    /// and the provided bindings. The bindings are interpreted as:
    ///  - sampled images for inputs (search/template/hint)
    ///  - storage images for outputs (flow/cost)
    void createPipeline(const PipelineCreateArguments &args, const DataManager &dataManager,
                        const TypedBinding &inputSearch, const TypedBinding &inputTemplate,
                        const TypedBinding &outputFlow, const std::optional<TypedBinding> &inputHintMV,
                        const std::optional<TypedBinding> &outputCost,
                        vk::DataGraphOpticalFlowPerformanceLevelARM performanceLevel,
                        vk::DataGraphOpticalFlowGridSizeFlagsARM gridSize, uint32_t inputWidth, uint32_t inputHeight);

    /// \brief Optional dispatch info for data graph pipelines.
    struct OpticalFlowDispatchInfo {
        vk::DataGraphOpticalFlowExecuteFlagsARM opticalFlowFlags;
        uint32_t meanFlowL1NormHint{0};
    };

    /// \brief Register last created pipeline for execution with a fence synchronization
    /// in the end
    ///
    /// \param dataManager Data manager object to retrieve resource
    /// \param bindings List of bindings associated to each resource
    /// \param pushConstantData Pointer to push constant data to set for the pipeline
    /// \param pushConstantSize Size of push constants data in bytes
    /// \param implicitBarriers True to enable implicit barriers
    /// \param computeDispatch (Optional) Workgroup count across dimension X, Y and Z. Defaults to: 1, 1 and 1.
    /// \param opticalFlowDispatchInfo (Optional) Optical flow dispatch info (optical flow flags, mean flow hint).
    void registerPipelineFenced(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                const char *pushConstantData, size_t pushConstantSize, bool implicitBarriers,
                                const ComputeDispatch &computeDispatch = {},
                                std::optional<OpticalFlowDispatchInfo> opticalFlowDispatchInfo = std::nullopt);
    void registerPipelineFenced(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                const char *pushConstantData, size_t pushConstantSize, bool implicitBarriers,
                                const GraphicsDispatchInfo &graphicsDispatch);

    /// \brief Register a timestamp query
    /// \param query Index of the query
    /// \param flag type of stage
    void registerWriteTimestamp(uint32_t query, vk::PipelineStageFlagBits2 flag);

    /// \brief Register a pipeline barrier for execution
    /// \param pipelineBarrierData image barrier dispatch descriptor
    /// \param dataManager Data manager object to retrieve resource
    void registerPipelineBarrier(const PipelineBarrierData &pipelineBarrierData, const DataManager &dataManager,
                                 std::vector<std::pair<const Image *, vk::ImageLayout>> imageLayouts = {});

    /// \brief Submit the command buffer for execution and wait for completion
    void submitAndWaitOnFence();
    void submitAndWaitOnFence(std::vector<PerformanceCounter> &perfCounters, int iteration);

    /// \brief Setup a query pool
    /// \param nQueries Number of queries to register
    void setupQueryPool(uint32_t nQueries);

    /// \brief Create the VkFrameBoundaryEXT struct with the correct resource
    /// \param frameBoundaryData FrameBoundary object
    /// \param dataManager Data manager object to retrieve resource
    void registerFrameBoundary(const FrameBoundaryData &frameBoundaryData, const DataManager &dataManager);

    /// Queue a transition alongside the dispatch that needs it; replay uses the current image layout.
    void registerImageLayoutTransition(const Image &image, vk::ImageLayout layout);

    /// \brief Collect runtime timestamp profiling data
    RuntimeProfilingData getRuntimeProfilingData() const;

    /// \brief Collect data graph pipeline memory usage
    MemoryProfilingData getMemoryProfilingData() const;

    void dumpNeuralDebugDatabase(const std::filesystem::path &neuralDebugDatabaseDumpDir) const;
    void dumpNeuralStatistics(const std::filesystem::path &neuralStatisticsDumpDir,
                              vk::NeuralAcceleratorStatisticsModeARM neuralStatisticsMode) const;
    void dumpGraphProfilingData(const std::filesystem::path &graphProfilingDumpDir) const;
    void sessionRAMsDump(const std::filesystem::path &sessionRAMsDumpDir) const;

  private:
    enum class BindPoint {
        Compute,
        DataGraph,
        Graphics,
    };

    struct BindDescriptorSet {
        vk::PipelineLayout pipelineLayout{nullptr};
        uint32_t descriptorSetIdxGlobal;
        uint32_t descriptorSetId;
        BindPoint bindPoint;
    };

    struct BindPipeline {
        vk::Pipeline pipeline{nullptr};
        BindPoint bindPoint;
    };

    struct DataGraphDispatch {
        vk::DataGraphPipelineSessionARM session{nullptr};
        std::optional<OpticalFlowDispatchInfo> dispatchInfo;
        std::string profileName;
    };

    struct ImageTransition {
        const Image *image;
        vk::ImageLayout layout;
    };

    struct MemoryBarrier {
        size_t memoryBarrierIdx;
        size_t imageBarrierIdx;
        size_t tensorBarrierIdx;
        size_t bufferBarrierIdx;
        std::vector<std::pair<const Image *, vk::ImageLayout>> imageLayouts;
    };

    struct PushConstants {
        vk::PipelineLayout pipelineLayout{nullptr};
        const char *pushConstantData;
        uint32_t size;
        vk::ShaderStageFlags stages;
    };

    struct WriteTimestamp {
        uint32_t query;
        vk::PipelineStageFlagBits2 flag;
    };

    struct FrameBoundary {
        vk::FrameBoundaryEXT frameBoundary;
    };

    struct PushDebugMarker {
        size_t nameIdx;
    };

    struct PopDebugMarker {};

    struct WorkloadDispatch {
        std::shared_ptr<WorkloadExecution> execution;
        ProfiledCommand profile;
    };

    struct VgfDispatch {
        std::shared_ptr<WorkloadExecution> execution;
        std::vector<ProfiledCommand> profiles;
        uint32_t firstQuery;
        bool implicitBarrier;
    };

    struct GraphicsDispatch {
        GraphicsDispatchInfo info;
        std::string profileName;
    };

    using Command = std::variant<BindDescriptorSet, BindPipeline, ComputeDispatch, DataGraphDispatch, GraphicsDispatch,
                                 MemoryBarrier, ImageTransition, PushConstants, WriteTimestamp, FrameBoundary,
                                 PushDebugMarker, PopDebugMarker, WorkloadDispatch, VgfDispatch>;

    struct DebugMarker;

    void _setNextCommandBuffer();
    void _beginCommandBuffer();
    void _resetFence();
    void _waitForFence();

    /// \brief Fetch the QueryPoolResults, which contain runtime cycle-timestamps used for profiling
    std::vector<uint64_t> _queryTimestamps() const;

    friend struct DebugMarker;

    Context &_ctx;
    vk::raii::CommandPool _cmdPool{nullptr};
    vk::raii::Queue _queue{nullptr};
    vk::raii::Fence _fence{nullptr};

    std::vector<Pipeline> _pipelines;
    std::vector<vk::raii::DescriptorPool> _descriptorPools;
    std::vector<vk::raii::DescriptorSet> _descriptorSets;
    std::vector<std::vector<vk::MemoryBarrier2>> _memoryBarriers;
    std::vector<std::vector<vk::TensorMemoryBarrierARM>> _tensorBarriers;
    std::vector<std::vector<vk::ImageMemoryBarrier2>> _imageBarriers;
    std::vector<std::vector<vk::BufferMemoryBarrier2>> _bufferBarriers;
    std::vector<std::vector<vk::Image>> _imageArray;
    std::vector<std::vector<vk::Buffer>> _bufferArray;
    std::vector<std::vector<vk::TensorARM>> _tensorArray;
    std::vector<std::unique_ptr<vk::FrameBoundaryTensorsARM>> _frameBoundaryTensorArray;
    std::vector<Command> _commands;
    std::vector<vk::raii::CommandBuffer> _cmdBufferArray;
    std::vector<std::string> _debugMarkerNames;
    uint64_t _repeatNumber{};

    vk::raii::QueryPool _queryPool{nullptr};
    uint32_t _nQueries{0};
#ifdef ML_SDK_ENABLE_RDOC
    bool _isRecording{false};
#endif

    void _addDescriptorSets(uint32_t baseDescriptorSetIdxGlobal, uint32_t set,
                            const std::vector<vk::DescriptorPoolSize> &poolSizes, const Pipeline &pipeline);

    void _updateDescriptorSets(const vk::DescriptorSet &descSet, const TypedBinding &binding,
                               const IResourceViewer &resourceViewer);

    void _registerPipelineFencedCommon(const DataManager &dataManager, const std::vector<TypedBinding> &bindings,
                                       const char *pushConstantData, size_t pushConstantSize);

    void _addBinds(const Pipeline &pipeline, uint32_t maxSet, uint32_t baseDescriptorSetIdxGlobal);

    void _addPushConstants(const char *pushConstantData, const Pipeline &pipeline, size_t pushConstantSize);

    void _addDispatch(const ComputeDispatch &computeDispatch,
                      const std::optional<OpticalFlowDispatchInfo> &dispatchInfo);

    void _addGraphicsDispatch(const GraphicsDispatchInfo &graphicsDispatch);

    void _addImplicitBarriers();

    vk::FrameBoundaryEXT _createFrameBoundary();

    void _addFrameBoundary();

    vk::PipelineBindPoint _getBindPoint(BindPoint bindPoint);

    void _createCmdBuffer();

    void _writeTimestamp(const vk::raii::CommandBuffer &commandBuffer, vk::PipelineStageFlagBits2 stage,
                         uint32_t query);

    void _beginDebugLabel(const vk::raii::CommandBuffer &commandBuffer, const std::string &name);
    void _endDebugLabel(const vk::raii::CommandBuffer &commandBuffer);

    void _recordVgf(const VgfDispatch &dispatch, const vk::raii::CommandBuffer &commandBuffer);

    // Visit native pipelines and graph executables in WL dispatches in command order.
    template <typename LegacyCallback, typename WorkloadCallback>
    void _forEachGraphPipeline(LegacyCallback legacy, WorkloadCallback workload) const;
};
} // namespace mlsdk::scenariorunner
