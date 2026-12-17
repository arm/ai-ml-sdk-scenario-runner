/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario_builder.hpp"
#include "scenario_runner/scenario_json_factory.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "compute.hpp"
#include "data_manager.hpp"
#include "device_selection.hpp"
#include "glsl_compiler.hpp"
#include "profiling_json_writer.hpp"
#include "resource_manager.hpp"
#include "scoped_dispatcher_hook.hpp"
#include "utils.hpp"
#include "workload_data_graph.hpp"
#include "workload_graph_diagnostics.hpp"
#include "workload_optical_flow.hpp"

#include "vgf-utils/temp_folder.hpp"
#include "vgf/encoder.hpp"
#include "vgf/vulkan_helpers.generated.hpp"

#include "nlohmann/json.hpp"

#include <gtest/gtest.h>
#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace mlsdk::scenariorunner;
namespace wl = mlsdk::workloadlib;

void replace(std::string &text, const std::string &from, const std::string &to) {
    size_t pos = 0;
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
    }
}

ShaderInfo graphShader(const std::filesystem::path &asset, bool unshapedOutput = false) {
    std::ifstream file(std::filesystem::path(SCENARIO_RUNNER_TEST_SPVASM_DIR) / asset);
    if (!file) {
        throw std::runtime_error("Cannot open graph SPIR-V test asset: " + asset.string());
    }
    std::string assembly{std::istreambuf_iterator<char>(file), {}};
    replace(assembly, "INPUT_SET", "2");
    replace(assembly, "INPUT_BINDING", "3");
    replace(assembly, "OUTPUT_SET", "0");
    replace(assembly, "OUTPUT_BINDING", "7");
    replace(assembly, "\"main\"", "\"graph_entry\"");
    if (unshapedOutput) {
        replace(assembly, "%12 = OpTypeTensorARM %uchar %uint_4 %13", "%12 = OpTypeTensorARM %uchar %uint_4");
    }
    spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_6);
    std::string diagnostics;
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
        diagnostics += std::string(message) + '\n';
    });
    auto code = std::make_shared<std::vector<uint32_t>>();
    if (!tools.Assemble(assembly, code.get()) || !tools.Validate(*code)) {
        throw std::runtime_error("Cannot assemble graph test asset: " + diagnostics);
    }
    ShaderInfo shader;
    shader.debugName = asset.string();
    shader.shaderType = ShaderType::SPIR_V;
    shader.entry = "graph_entry";
    shader.src = std::move(code);
    return shader;
}

template <typename T> std::vector<std::byte> bytes(const std::vector<T> &values) {
    std::vector<std::byte> result(values.size() * sizeof(T));
    std::memcpy(result.data(), values.data(), result.size());
    return result;
}

detail::DeviceRequirements graphRequirements(detail::DeviceCapabilities extra = {}) {
    detail::DeviceRequirements requirements;
    requirements.queueFlags |= vk::QueueFlagBits::eDataGraphARM;
    requirements.capabilities = detail::DeviceCapability::DataGraphShaderModules | detail::DeviceCapability::Tensors |
                                detail::DeviceCapability::ShaderTensorAccess | extra;
    return requirements;
}

ScenarioOptions graphOptions(bool debugMarkers) {
    ScenarioOptions options;
    options.enableGPUDebugMarkers = debugMarkers;
    return options;
}

class WorkloadDataGraph : public testing::Test {
  protected:
    explicit WorkloadDataGraph(bool debugMarkers = false, detail::DeviceCapabilities extra = {})
        : context(graphOptions(debugMarkers), graphRequirements(extra)) {}

    Context context;
    ResourceManager resources;
    DataManager data;
    std::shared_ptr<workload::Runtime> runtime = std::make_shared<workload::Runtime>(context);

    TensorId addTensor(const std::vector<int64_t> &shape, vk::Format format, Tiling tiling = Tiling::Linear,
                       std::shared_ptr<ResourceMemoryManager> memory = std::make_shared<ResourceMemoryManager>()) {
        TensorInfo info{};
        info.debugName = "tensor";
        info.shape = shape;
        info.format = format;
        info.tiling = tiling;
        const auto id = resources.addTensor(info);
        data.createTensor(id, info);
        auto &tensor = data.getTensorMut(id);
        tensor.setup(context, std::move(memory));
        tensor.allocateMemory(context);
        return id;
    }

    DispatchDataGraphData addGraph(const std::filesystem::path &asset) {
        return DispatchDataGraphData(resources.addShader(graphShader(asset)));
    }

    std::shared_ptr<workload::Execution> prepareVgf(TempFolder &folder, const std::vector<wl::ExecutableKind> &kinds) {
        const auto input = addTensor({1, 16, 16, 16}, vk::Format::eR8Sint);
        const auto output = addTensor({1, 8, 8, 16}, vk::Format::eR8Sint);
        const std::vector<int8_t> values(size_t{16} * 16 * 16, 0);
        data.getTensor(input).upload(context, {values.data(), values.size(), {1, 16, 16, 16}});
        namespace vgf = mlsdk::vgflib;
        auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
        const auto code =
            GlslCompiler::get().compile("#version 450\nlayout(local_size_x=1) in; layout(set=0,binding=0) "
                                        "buffer Scratch { uint value; }; void main() { value=1; }",
                                        ShaderStage::Compute);
        if (code.second.empty()) {
            throw std::runtime_error(code.first);
        }
        const auto computeModule = encoder->AddModule(vgf::ModuleType::COMPUTE, "scratch", "main", code.second);
        const auto graph = encoder->AddModule(vgf::ModuleType::GRAPH, "pool", "graph_entry",
                                              *graphShader("test_vgf_graph/maxpool.spvasm").src);
        const auto descriptor = vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM);
        const auto format = vgf::ToFormatType(VK_FORMAT_R8_SINT);
        const auto vgfInput = encoder->AddInputResource(descriptor, format, {1, 16, 16, 16}, {});
        const auto vgfOutput = encoder->AddOutputResource(descriptor, format, {1, 8, 8, 16}, {});
        const auto inputSlot = encoder->AddBindingSlot(3, vgfInput);
        const auto outputSlot = encoder->AddBindingSlot(7, vgfOutput);
        const auto inputSet = encoder->AddDescriptorSetInfo({inputSlot}, 2);
        const auto outputSet = encoder->AddDescriptorSetInfo({outputSlot}, 0);
        const auto scratch = encoder->AddIntermediateResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                                                              vgf::ToFormatType(VK_FORMAT_R32_UINT), {1}, {});
        const auto scratchSlot = encoder->AddBindingSlot(0, scratch);
        const auto scratchSet = encoder->AddDescriptorSetInfo({scratchSlot}, 0);
        encoder->AddModelSequenceInputsOutputs({inputSlot}, {"input"}, {outputSlot}, {"output"});
        const std::vector<vgf::GraphConstantBindingRef> constants;
        for (uint32_t index = 0; index < kinds.size(); ++index) {
            const auto name = "segment_" + std::to_string(index);
            if (kinds[index] == wl::ExecutableKind::Compute) {
                encoder->AddSegmentInfo(computeModule, name, {scratchSet}, {}, {scratchSlot}, constants, {1, 1, 1});
            } else {
                encoder->AddSegmentInfo(graph, name, {inputSet, outputSet}, {inputSlot}, {outputSlot}, constants);
            }
        }
        encoder->Finish();
        const auto path = folder.relative("mixed.vgf");
        {
            std::ofstream file(path, std::ios::binary);
            encoder->WriteTo(file);
        }
        wl::SessionOptions options;
        options.requireHostVisibleSessionMemory();
        const auto mixed = workload::Execution::fromVgf(runtime, loadVgfView(path.string()), options);
        EXPECT_EQ(mixed->session().configure(), mlsdk::workloadlib::Status::Success);
        auto bindings = mixed->session().createBindingSet();
        EXPECT_EQ(bindings.bindTensor(mixed->workload().resource(0), {data.getTensor(input).tensor()}),
                  wl::Status::Success);
        EXPECT_EQ(bindings.bindTensor(mixed->workload().resource(1), {data.getTensor(output).tensor()}),
                  wl::Status::Success);
        mixed->prepare(bindings);
        return mixed;
    }

    GraphConstantResourceId addConstant(float value) {
        GraphConstantInfo constant{"weights", vk::Format::eR32Sfloat, {1, 3, 2, 1}};
        const std::vector<float> values(6, value);
        constant.data.resize(values.size() * sizeof(float));
        std::memcpy(constant.data.data(), values.data(), constant.data.size());
        return resources.addGraphConstant(std::move(constant));
    }
};

class WorkloadProfiling : public WorkloadDataGraph, public testing::WithParamInterface<bool> {
  public:
    WorkloadProfiling() : WorkloadDataGraph(GetParam()) {}
};

class ProfilingRecorder {
  public:
    explicit ProfilingRecorder(const vk::raii::Device &device)
        : timestamp_(device, &vk::raii::detail::DeviceDispatcher::vkCmdWriteTimestamp2, writeTimestamp),
          barrier_(device, &vk::raii::detail::DeviceDispatcher::vkCmdPipelineBarrier2, pipelineBarrier),
          beginLabel_(device, &vk::raii::detail::DeviceDispatcher::vkCmdBeginDebugUtilsLabelEXT, beginDebugLabel),
          endLabel_(device, &vk::raii::detail::DeviceDispatcher::vkCmdEndDebugUtilsLabelEXT, endDebugLabel) {
        if (active_) {
            throw std::logic_error("A recorder of this kind is already active on this thread");
        }
        active_ = this;
    }

    ~ProfilingRecorder() { active_ = nullptr; }

    ProfilingRecorder(const ProfilingRecorder &) = delete;
    ProfilingRecorder &operator=(const ProfilingRecorder &) = delete;
    ProfilingRecorder(ProfilingRecorder &&) = delete;
    ProfilingRecorder &operator=(ProfilingRecorder &&) = delete;

    enum class Kind { Timestamp, Barrier, BeginLabel, EndLabel };
    struct Call {
        Kind kind;
        VkPipelineStageFlags2 stage = 0;
        uint32_t query = 0;
        // Explicit default allows aggregate initializers to omit the label.
        std::string label{}; // NOLINT(readability-redundant-member-init)
    };
    std::vector<Call> takeCalls() { return std::exchange(calls_, {}); }

  private:
    std::vector<Call> calls_;
    static VKAPI_ATTR void VKAPI_CALL writeTimestamp(VkCommandBuffer command, VkPipelineStageFlags2 stage,
                                                     VkQueryPool pool, uint32_t query) {
        auto &self = *active_;
        self.calls_.push_back({Kind::Timestamp, stage, query});
        self.timestamp_.original()(command, stage, pool, query);
    }

    static VKAPI_ATTR void VKAPI_CALL pipelineBarrier(VkCommandBuffer command, const VkDependencyInfo *info) {
        auto &self = *active_;
        self.calls_.push_back({Kind::Barrier});
        self.barrier_.original()(command, info);
    }

    static VKAPI_ATTR void VKAPI_CALL beginDebugLabel(VkCommandBuffer command, const VkDebugUtilsLabelEXT *label) {
        auto &self = *active_;
        self.calls_.push_back({Kind::BeginLabel, 0, 0, label->pLabelName});
        if (self.beginLabel_.original()) {
            self.beginLabel_.original()(command, label);
        }
    }

    static VKAPI_ATTR void VKAPI_CALL endDebugLabel(VkCommandBuffer command) {
        auto &self = *active_;
        self.calls_.push_back({Kind::EndLabel});
        if (self.endLabel_.original()) {
            self.endLabel_.original()(command);
        }
    }

    inline static thread_local ProfilingRecorder *active_ = nullptr;
    test::ScopedDispatcherHook<PFN_vkCmdWriteTimestamp2> timestamp_;
    test::ScopedDispatcherHook<PFN_vkCmdPipelineBarrier2> barrier_;
    test::ScopedDispatcherHook<PFN_vkCmdBeginDebugUtilsLabelEXT> beginLabel_;
    test::ScopedDispatcherHook<PFN_vkCmdEndDebugUtilsLabelEXT> endLabel_;
};

class GraphPropertiesMock {
  public:
    explicit GraphPropertiesMock(const vk::raii::Device &device)
        : available_(device, &vk::raii::detail::DeviceDispatcher::vkGetDataGraphPipelineAvailablePropertiesARM,
                     availableProperties),
          property_(device, &vk::raii::detail::DeviceDispatcher::vkGetDataGraphPipelinePropertiesARM, queryProperties) {
        if (active_) {
            throw std::logic_error("A recorder of this kind is already active on this thread");
        }
        active_ = this;
    }

    ~GraphPropertiesMock() { active_ = nullptr; }

    GraphPropertiesMock(const GraphPropertiesMock &) = delete;
    GraphPropertiesMock &operator=(const GraphPropertiesMock &) = delete;
    GraphPropertiesMock(GraphPropertiesMock &&) = delete;
    GraphPropertiesMock &operator=(GraphPropertiesMock &&) = delete;

    void capture(wl::Session &session, uint32_t executable, std::string value) {
        payload_ = std::move(value);
        session.dataGraphPipelineProperties(executable);
        payload_.clear();
    }

  private:
    std::map<VkPipeline, std::string> payloads_;
    std::string payload_;
    static VKAPI_ATTR VkResult VKAPI_CALL availableProperties(VkDevice, const VkDataGraphPipelineInfoARM *info,
                                                              uint32_t *count,
                                                              VkDataGraphPipelinePropertyARM *properties) {
        auto &self = *active_;
        if (!self.payload_.empty()) {
            self.payloads_[info->dataGraphPipeline] = self.payload_;
        }
        *count = 1;
        if (properties) {
            properties[0] = static_cast<VkDataGraphPipelinePropertyARM>(0x7ffffffe);
        }
        return VK_SUCCESS;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL queryProperties(VkDevice, const VkDataGraphPipelineInfoARM *info,
                                                          uint32_t count,
                                                          VkDataGraphPipelinePropertyQueryResultARM *properties) {
        auto &self = *active_;
        const auto &value = self.payloads_.at(info->dataGraphPipeline);
        for (uint32_t i = 0; i < count; ++i) {
            if (properties[i].pData) {
                std::memcpy(properties[i].pData, value.data(), value.size());
            }
            properties[i].isText = VK_TRUE;
            properties[i].dataSize = value.size();
        }
        return VK_SUCCESS;
    }

    inline static thread_local GraphPropertiesMock *active_ = nullptr;
    test::ScopedDispatcherHook<PFN_vkGetDataGraphPipelineAvailablePropertiesARM> available_;
    test::ScopedDispatcherHook<PFN_vkGetDataGraphPipelinePropertiesARM> property_;
};

TEST_F(WorkloadDataGraph, RecordsMaxpoolWithReorderedSparseBindings) {
    const auto input = addTensor({1, 16, 16, 16}, vk::Format::eR8Sint);
    const auto output = addTensor({1, 8, 8, 16}, vk::Format::eR8Sint, Tiling::Optimal);
    auto dispatch = addGraph("test_vgf_graph/maxpool.spvasm");
    dispatch.bindings = {{0, 7, output, {}, vk::DescriptorType::eTensorARM},
                         {2, 3, input, {}, vk::DescriptorType::eTensorARM}};
    auto execution = workload::prepareStandaloneDataGraph(runtime, dispatch, resources, data);
    ASSERT_TRUE(execution->isPrepared());
    const auto &workload = execution->workload();
    ASSERT_EQ(workload.resourceCount(), 2u);
    EXPECT_EQ(workload.executable(0).module().entryPoint(), "graph_entry");
    EXPECT_EQ(execution->session().tensorTiling(workload.resource(0)), vk::TensorTilingARM::eOptimal);

    std::vector<int8_t> values(size_t{16} * 16 * 16);
    for (size_t h = 0; h < 16; ++h) {
        for (size_t w = 0; w < 16; ++w) {
            for (size_t c = 0; c < 16; ++c) {
                values[(((h * 16) + w) * 16) + c] = static_cast<int8_t>(h + w + c);
            }
        }
    }
    data.getTensor(input).upload(context, {values.data(), values.size(), {1, 16, 16, 16}});
    Compute compute(context);
    compute.registerWorkloadExecution(execution, "maxpool", {"DataGraphDispatch", "maxpool"}, true);
    compute.submitAndWaitOnFence();
    std::vector<int8_t> expected(size_t{8} * 8 * 16);
    for (size_t h = 0; h < 8; ++h) {
        for (size_t w = 0; w < 8; ++w) {
            for (size_t c = 0; c < 16; ++c) {
                expected[(((h * 8) + w) * 16) + c] = static_cast<int8_t>((2 * h) + (2 * w) + c + 2);
            }
        }
    }
    EXPECT_EQ(data.getTensor(output).download(context).data, bytes(expected));
}

TEST_F(WorkloadDataGraph, ReportsSessionMemoryForStandaloneAndVgfDispatches) {
    const auto input = addTensor({1, 16, 16, 16}, vk::Format::eR8Sint);
    const auto output = addTensor({1, 8, 8, 16}, vk::Format::eR8Sint);
    auto dispatch = addGraph("test_vgf_graph/maxpool.spvasm");
    dispatch.bindings = {{0, 7, output, {}, vk::DescriptorType::eTensorARM},
                         {2, 3, input, {}, vk::DescriptorType::eTensorARM}};
    const auto execution = workload::prepareStandaloneDataGraph(runtime, dispatch, resources, data);
    const auto &session = execution->session();
    uint64_t expectedBytes = 0;
    for (uint32_t i = 0; i < session.dataGraphSessionMemoryCount(0); ++i) {
        expectedBytes += session.dataGraphSessionMemory(0, i).size;
    }

    Compute compute(context);
    compute.registerWorkloadExecution(execution, "standalone", {"DataGraphDispatch", "standalone"}, true);
    uint32_t queries = 0;
    compute.registerVgfExecution(execution, "vgf", queries, true);

    const auto memory = compute.getMemoryProfilingData();
    ASSERT_EQ(memory.usages.size(), 2u);
    EXPECT_EQ(memory.usages[0].commandName, "standalone");
    EXPECT_EQ(memory.usages[0].sessionMemoryBytes, expectedBytes);
    EXPECT_EQ(memory.usages[1].commandName, "vgf/" + std::string(execution->workload().executable(0).name()));
    EXPECT_EQ(memory.usages[1].sessionMemoryBytes, expectedBytes);
}

TEST_P(WorkloadProfiling, ProfilesVgfKindsWithStableQueriesAndLabelsAcrossRuns) {
    const auto input = addTensor({1, 16, 16, 16}, vk::Format::eR8Sint);
    const auto output = addTensor({1, 8, 8, 16}, vk::Format::eR8Sint);
    const std::vector<int8_t> values(size_t{16} * 16 * 16, 0);
    data.getTensor(input).upload(context, {values.data(), values.size(), {1, 16, 16, 16}});
    auto dispatch = addGraph("test_vgf_graph/maxpool.spvasm");
    dispatch.bindings = {{0, 7, output, {}, vk::DescriptorType::eTensorARM},
                         {2, 3, input, {}, vk::DescriptorType::eTensorARM}};
    const auto standalone = workload::prepareStandaloneDataGraph(runtime, dispatch, resources, data);

    if (GetParam()) {
        ASSERT_NE(context.device().getDispatcher()->vkCmdBeginDebugUtilsLabelEXT, nullptr);
        ASSERT_NE(context.device().getDispatcher()->vkCmdEndDebugUtilsLabelEXT, nullptr);
    }
    ProfilingRecorder recorder(context.device());
    const std::vector<std::vector<wl::ExecutableKind>> sequences{
        {wl::ExecutableKind::Compute},
        {wl::ExecutableKind::Graph},
        {wl::ExecutableKind::Compute, wl::ExecutableKind::Graph, wl::ExecutableKind::Compute,
         wl::ExecutableKind::Graph}};
    for (const auto &kinds : sequences) {
        TempFolder folder("vgf_profiling");
        const auto execution = prepareVgf(folder, kinds);
        std::vector<std::string> expectedLabels;
        if (GetParam()) {
            expectedLabels = {"dispatch (before)", "barriers (pipeline implicit)", "", ""};
            for (size_t i = 0; i < kinds.size(); ++i) {
                expectedLabels.push_back("vgf/segment_" + std::to_string(i));
                expectedLabels.emplace_back();
            }
            expectedLabels.insert(expectedLabels.end(), {"dispatch (after)", "barriers (pipeline implicit)", "", ""});
        }
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(testing::Message() << "segments=" << kinds.size() << " profiling=" << enabled);
            Compute compute(context);
            uint32_t queries = 0;
            const auto registerStandalone = [&](const std::string &name) {
                compute.registerWriteTimestamp(queries++, vk::PipelineStageFlagBits2::eDataGraphARM);
                compute.registerWorkloadExecution(standalone, name, {"DataGraphDispatch", name}, true);
                compute.registerWriteTimestamp(queries++, vk::PipelineStageFlagBits2::eDataGraphARM);
            };
            registerStandalone("before");
            compute.registerVgfExecution(execution, "vgf", queries, true);
            const auto vgfQueryEnd = queries;
            registerStandalone("after");
            ASSERT_EQ(queries, 2 * (kinds.size() + 2));
            if (enabled) {
                compute.setupQueryPool(queries);
            }
            const auto memory = compute.getMemoryProfilingData();
            size_t graph = 1;
            ASSERT_GE(memory.usages.size(), 2u);
            EXPECT_EQ(memory.usages.front().commandName, "before");
            for (uint32_t i = 0; i < kinds.size(); ++i) {
                if (kinds[i] == wl::ExecutableKind::Graph) {
                    ASSERT_LT(graph, memory.usages.size());
                    EXPECT_EQ(memory.usages[graph++].commandName, "vgf/segment_" + std::to_string(i));
                }
            }
            ASSERT_EQ(memory.usages.size(), graph + 1);
            EXPECT_EQ(memory.usages.back().commandName, "after");
            for (int iteration = 0; iteration < 2; ++iteration) {
                compute.submitAndWaitOnFence();
                std::vector<std::pair<VkPipelineStageFlags2, uint32_t>> stamps;
                std::vector<std::string> labels;
                bool inSegment = false;
                for (const auto &call : recorder.takeCalls()) {
                    switch (call.kind) {
                    case ProfilingRecorder::Kind::Timestamp:
                        stamps.emplace_back(call.stage, call.query);
                        if (call.query >= 2 && call.query < vgfQueryEnd) {
                            if (GetParam()) {
                                ASSERT_FALSE(labels.empty());
                                EXPECT_EQ(labels.back(), "vgf/segment_" + std::to_string((call.query - 2) / 2));
                            }
                            inSegment = call.query % 2 == 0;
                        }
                        break;
                    case ProfilingRecorder::Kind::Barrier:
                        EXPECT_FALSE(inSegment) << "Synchronization must remain outside VGF segment query pairs";
                        break;
                    case ProfilingRecorder::Kind::BeginLabel:
                        labels.push_back(call.label);
                        break;
                    case ProfilingRecorder::Kind::EndLabel:
                        labels.emplace_back();
                        break;
                    }
                }
                EXPECT_FALSE(inSegment);
                EXPECT_EQ(labels, expectedLabels);
                if (enabled) {
                    const auto profile = compute.getRuntimeProfilingData();
                    ASSERT_EQ(profile.commands.size(), kinds.size() + 2);
                    ASSERT_EQ(profile.timestamps.size(), queries);
                    ASSERT_EQ(stamps.size(), queries);
                    EXPECT_EQ(profile.commands.front().name, "before");
                    EXPECT_EQ(profile.commands.back().name, "after");
                    for (uint32_t i = 0; i < queries; ++i) {
                        EXPECT_EQ(stamps[i].second, i);
                        const auto kind = i >= 2 && i < vgfQueryEnd ? kinds[(i - 2) / 2] : wl::ExecutableKind::Graph;
                        const auto stage = kind == wl::ExecutableKind::Graph ? VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM
                                                                             : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        EXPECT_EQ(stamps[i].first, stage);
                    }
                    for (uint32_t i = 0; i < kinds.size(); ++i) {
                        EXPECT_EQ(profile.commands[i + 1].name, "vgf/segment_" + std::to_string(i));
                        EXPECT_EQ(profile.commands[i + 1].type,
                                  kinds[i] == wl::ExecutableKind::Graph ? "DataGraphDispatch" : "ComputeDispatch");
                    }
                } else {
                    EXPECT_TRUE(stamps.empty());
                }
                const auto repeatedMemory = compute.getMemoryProfilingData();
                ASSERT_EQ(repeatedMemory.usages.size(), memory.usages.size());
                for (size_t i = 0; i < memory.usages.size(); ++i) {
                    EXPECT_EQ(repeatedMemory.usages[i].commandName, memory.usages[i].commandName);
                    EXPECT_EQ(repeatedMemory.usages[i].sessionMemoryBytes, memory.usages[i].sessionMemoryBytes);
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(DebugMarkers, WorkloadProfiling, testing::Bool());

#if !defined(GTEST_OS_MAC)
class OpticalFlowVgfProfiling : public WorkloadDataGraph {
  public:
    OpticalFlowVgfProfiling() : WorkloadDataGraph(false, detail::DeviceCapability::DataGraphOpticalFlow) {}
};

TEST_F(OpticalFlowVgfProfiling, PreservesInterleavedCommandAndMemoryAttributionAcrossRuns) {
    using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
    const auto addImage = [&](int64_t size, vk::Format format, Usage usage) {
        ImageInfo info{};
        info.shape = {1, size, size, 1};
        info.format = info.targetFormat = format;
        info.mips = 1;
        info.isSampled = usage == Usage::eInput;
        info.isStorage = usage == Usage::eOutput;
        const auto id = resources.addImage(info);
        data.createImage(id, info);
        auto &image = data.getImageMut(id);
        image.setup(context, std::make_shared<ResourceMemoryManager>(), false, usage);
        image.allocateMemory(context);
        // Both selected formats use four bytes per pixel.
        const std::vector<uint8_t> pixels(static_cast<size_t>(size * size) * 4, 0);
        image.upload(context, {pixels.data(), pixels.size(), info.shape, format});
        return TypedBinding{0,
                            0,
                            id,
                            {},
                            info.isSampled ? vk::DescriptorType::eCombinedImageSampler
                                           : vk::DescriptorType::eStorageImage};
    };
    const auto search = addImage(64, vk::Format::eR8G8B8A8Unorm, Usage::eInput);
    const auto reference = addImage(64, vk::Format::eR8G8B8A8Unorm, Usage::eInput);
    const auto output = addImage(16, vk::Format::eR16G16Sfloat, Usage::eOutput);
    DispatchOpticalFlowData dispatch{search, reference, output};
    dispatch.width = dispatch.height = 64;
    dispatch.gridSize = OpticalFlowGridSize::e4x4;
    const auto opticalFlow = workload::prepareStandaloneOpticalFlow(runtime, dispatch, data);
    TempFolder folder("of_vgf_profiling");
    const auto vgf = prepareVgf(folder, {wl::ExecutableKind::Compute, wl::ExecutableKind::Graph,
                                         wl::ExecutableKind::Compute, wl::ExecutableKind::Graph});
    const std::vector<std::string> commandNames{"before",        "vgf/segment_0", "vgf/segment_1",
                                                "vgf/segment_2", "vgf/segment_3", "after"};
    const std::vector<std::string> memoryNames{"before", "vgf/segment_1", "vgf/segment_3", "after"};
    for (const bool enabled : {false, true}) {
        SCOPED_TRACE(testing::Message() << "profiling=" << enabled);
        Compute compute(context);
        uint32_t queries = 0;
        const auto registerOpticalFlow = [&](const std::string &name) {
            compute.registerWriteTimestamp(queries++, vk::PipelineStageFlagBits2::eDataGraphARM);
            compute.registerWorkloadExecution(opticalFlow, name, {"DataGraphDispatch", name}, true);
            compute.registerWriteTimestamp(queries++, vk::PipelineStageFlagBits2::eDataGraphARM);
        };
        registerOpticalFlow("before");
        compute.registerVgfExecution(vgf, "vgf", queries, true);
        registerOpticalFlow("after");
        ASSERT_EQ(queries, 2 * commandNames.size());
        if (enabled) {
            compute.setupQueryPool(queries);
        }
        const auto initialMemory = compute.getMemoryProfilingData();
        ASSERT_EQ(initialMemory.usages.size(), memoryNames.size());
        for (int iteration = 0; iteration < 2; ++iteration) {
            SCOPED_TRACE(iteration);
            compute.submitAndWaitOnFence();
            const auto memory = compute.getMemoryProfilingData();
            ASSERT_EQ(memory.usages.size(), memoryNames.size());
            for (size_t i = 0; i < memoryNames.size(); ++i) {
                EXPECT_EQ(memory.usages[i].commandName, memoryNames[i]);
                EXPECT_EQ(memory.usages[i].sessionMemoryBytes, initialMemory.usages[i].sessionMemoryBytes);
            }
            if (enabled) {
                const auto profile = compute.getRuntimeProfilingData();
                ASSERT_EQ(profile.commands.size(), commandNames.size());
                ASSERT_EQ(profile.timestamps.size(), queries);
                for (size_t i = 0; i < commandNames.size(); ++i) {
                    EXPECT_EQ(profile.commands[i].name, commandNames[i]);
                    EXPECT_EQ(profile.commands[i].type, i == 1 || i == 3 ? "ComputeDispatch" : "DataGraphDispatch");
                    EXPECT_LE(profile.timestamps[2 * i], profile.timestamps[2 * i + 1]);
                }
            }
            compute.reset();
        }
    }
}

#endif

TEST_F(WorkloadDataGraph, WritesVgfReportsWithSegmentAndIterationAttribution) {
    const std::vector<std::vector<wl::ExecutableKind>> sequences{
        {wl::ExecutableKind::Compute},
        {wl::ExecutableKind::Graph},
        {wl::ExecutableKind::Compute, wl::ExecutableKind::Graph, wl::ExecutableKind::Compute,
         wl::ExecutableKind::Graph}};
    for (const auto &kinds : sequences) {
        TempFolder folder("vgf_reports");
        const auto execution = prepareVgf(folder, kinds);
        for (const bool enabled : {false, true}) {
            SCOPED_TRACE(testing::Message() << "segments=" << kinds.size() << " profiling=" << enabled);
            Compute compute(context);
            uint32_t queries = 0;
            compute.registerVgfExecution(execution, "vgf", queries, true);
            if (enabled) {
                compute.setupQueryPool(queries);
            }
            const auto memory = compute.getMemoryProfilingData();
            const auto path = folder.relative(enabled ? "timed.json" : "memory.json");
            std::vector<RuntimeProfilingData> profiles;
            for (int iteration = 0; iteration < 2; ++iteration) {
                compute.submitAndWaitOnFence();
                std::optional<RuntimeProfilingData> profile;
                if (enabled) {
                    profile = compute.getRuntimeProfilingData();
                    profiles.push_back(*profile);
                }
                writeProfilingData(profile, memory, path, iteration, 2);
            }
            std::ifstream file(path);
            ASSERT_TRUE(file);
            const auto report = nlohmann::json::parse(file);
            if (enabled) {
                const auto &timestamps = report.at("Timestamps");
                ASSERT_EQ(timestamps.size(), 2 * kinds.size());
                for (size_t iteration = 0; iteration < 2; ++iteration) {
                    for (size_t segment = 0; segment < kinds.size(); ++segment) {
                        const auto &row = timestamps.at((iteration * kinds.size()) + segment);
                        EXPECT_EQ(row.at("Command name"), "vgf/segment_" + std::to_string(segment));
                        EXPECT_EQ(row.at("Command type"), kinds[segment] == wl::ExecutableKind::Graph
                                                              ? "DataGraphDispatch"
                                                              : "ComputeDispatch");
                        EXPECT_EQ(row.at("Iteration"), iteration + 1);
                        EXPECT_EQ(row.at("Cycle count before command"), profiles[iteration].timestamps[2 * segment]);
                        EXPECT_EQ(row.at("Cycle count after command"),
                                  profiles[iteration].timestamps[(2 * segment) + 1]);
                    }
                }
            } else {
                EXPECT_FALSE(report.contains("Timestamps"));
                EXPECT_FALSE(report.contains("Total execution time [ms]"));
            }
            ASSERT_EQ(memory.usages.size(), std::count(kinds.begin(), kinds.end(), wl::ExecutableKind::Graph));
            if (memory.usages.empty()) {
                EXPECT_FALSE(report.contains("Memory Usage"));
            } else {
                const auto &usages = report.at("Memory Usage");
                ASSERT_EQ(usages.size(), 2 * memory.usages.size());
                for (size_t iteration = 0; iteration < 2; ++iteration) {
                    for (size_t graph = 0; graph < memory.usages.size(); ++graph) {
                        const auto &row = usages.at((iteration * memory.usages.size()) + graph);
                        EXPECT_EQ(row.at("Command type"), "DataGraphDispatch");
                        EXPECT_EQ(row.at("Command name"), memory.usages[graph].commandName);
                        EXPECT_EQ(row.at("Session memory [bytes]"), memory.usages[graph].sessionMemoryBytes);
                        // Preserve the existing zero-based iteration numbering for memory rows.
                        EXPECT_EQ(row.at("Iteration"), iteration);
                    }
                }
            }
        }
    }
}

TEST_F(WorkloadDataGraph, ScenarioRetainsVgfShapeInference) {
    TempFolder folder("vgf_shape_inference");
    namespace vgf = mlsdk::vgflib;
    const auto shader = graphShader("test_vgf_graph/maxpool.spvasm", true);
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto module = encoder->AddModule(vgf::ModuleType::GRAPH, "pool", shader.entry, *shader.src);
    const auto input = encoder->AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, {1, 16, 16, 16}, {});
    const auto output =
        encoder->AddOutputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, {-1, -1, -1, -1}, {});
    const auto inputSlot = encoder->AddBindingSlot(3, input);
    const auto outputSlot = encoder->AddBindingSlot(7, output);
    encoder->AddModelSequenceInputsOutputs({inputSlot}, {"input"}, {outputSlot}, {"output"});
    encoder->AddSegmentInfo(
        module, "pool", {encoder->AddDescriptorSetInfo({inputSlot}, 2), encoder->AddDescriptorSetInfo({outputSlot}, 0)},
        {inputSlot}, {outputSlot}, std::vector<vgf::GraphConstantBindingRef>{});
    encoder->Finish();
    {
        std::ofstream file(folder.relative("model.vgf"), std::ios::binary);
        ASSERT_TRUE(encoder->WriteTo(file));
    }
    const auto path = folder.relative("scenario.json");
    {
        std::ofstream file(path);
        file << R"({"resources":[
            {"graph":{"uid":"graph","src":"model.vgf"}},
            {"tensor":{"uid":"input","dims":[1,16,16,16],"format":"VK_FORMAT_R8_SINT","shader_access":"readwrite"}},
            {"tensor":{"uid":"output","dims":["?","?","?","?"],"format":"VK_FORMAT_R8_SINT","shader_access":"readwrite"}}
        ],"commands":[{"dispatch_vgf":{"graph_ref":"graph","bindings":[
            {"id":3,"set":2,"resource_ref":"input"},{"id":7,"set":0,"resource_ref":"output"}
        ]}}]})";
    }
    const auto scenario = ScenarioJsonFactory::make(path);
    const auto inputId = scenario->getTensorId("input");
    const auto outputId = scenario->getTensorId("output");
    for (const int8_t value : {int8_t{3}, int8_t{7}}) {
        const std::vector<int8_t> values(size_t{16} * 16 * 16, value);
        scenario->upload(inputId, {values.data(), values.size(), {1, 16, 16, 16}});
        scenario->run(2, false);
        const auto result = scenario->download(outputId);
        EXPECT_EQ(result.shape, (std::vector<int64_t>{1, 8, 8, 16}));
        EXPECT_EQ(result.data, bytes(std::vector<int8_t>(size_t{8} * 8 * 16, value)));
    }
}

TEST_F(WorkloadDataGraph, ScenarioVgfDispatchAcceptsGraphDiagnostics) {
    TempFolder folder("vgf_scenario_diagnostics");
    namespace vgf = mlsdk::vgflib;
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto shader = graphShader("test_vgf_graph/maxpool.spvasm");
    const auto module = encoder->AddModule(vgf::ModuleType::GRAPH, "pool", shader.entry, *shader.src);
    const auto descriptor = vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM);
    const auto format = vgf::ToFormatType(VK_FORMAT_R8_SINT);
    const auto inputResource = encoder->AddInputResource(descriptor, format, {1, 16, 16, 16}, {});
    const auto outputResource = encoder->AddOutputResource(descriptor, format, {1, 8, 8, 16}, {});
    const auto inputSlot = encoder->AddBindingSlot(3, inputResource);
    const auto outputSlot = encoder->AddBindingSlot(7, outputResource);
    encoder->AddModelSequenceInputsOutputs({inputSlot}, {"input"}, {outputSlot}, {"output"});
    const std::vector<vgf::GraphConstantBindingRef> constants;
    encoder->AddSegmentInfo(
        module, "pool", {encoder->AddDescriptorSetInfo({inputSlot}, 2), encoder->AddDescriptorSetInfo({outputSlot}, 0)},
        {inputSlot}, {outputSlot}, constants);
    encoder->Finish();
    const auto path = folder.relative("graph.vgf");
    {
        std::ofstream file(path, std::ios::binary);
        encoder->WriteTo(file);
    }
    auto builder = createScenarioBuilder();
    const auto input = builder->addTensor({"input", {1, 16, 16, 16}, vk::Format::eR8Sint});
    const auto output = builder->addTensor({"output", {1, 8, 8, 16}, vk::Format::eR8Sint});
    VgfInfo info;
    info.src = loadVgfView(path.string());
    DispatchVgfData dispatch(builder->addVgf(info));
    dispatch.bindings = {{2, 3, input, {}, vk::DescriptorType::eTensorARM},
                         {0, 7, output, {}, vk::DescriptorType::eTensorARM}};
    builder->addDispatchVgf(std::move(dispatch));
    ScenarioOptions options;
    options.graphProfilingDumpDir = folder.relative("profiling");
    options.sessionRAMsDumpDir = folder.relative("ram");
    ASSERT_TRUE(std::filesystem::create_directory(options.graphProfilingDumpDir));
    ASSERT_TRUE(std::filesystem::create_directory(options.sessionRAMsDumpDir));
    // Neural diagnostics need an optional extension that the emulator may not expose.
    if (context._optionals.neural_accelerator_statistics) {
        options.neuralDebugDatabaseDumpDir = folder.relative("debug");
        options.neuralStatisticsDumpDir = folder.relative("statistics");
        options.neuralStatisticsMode = vk::NeuralAcceleratorStatisticsModeARM::eStatistics1;
        ASSERT_TRUE(std::filesystem::create_directory(options.neuralDebugDatabaseDumpDir));
        ASSERT_TRUE(std::filesystem::create_directory(options.neuralStatisticsDumpDir));
    }
    auto scenario = builder->build(options);
    const std::vector<int8_t> values(size_t{16} * 16 * 16, 7);
    scenario->upload(input, {values.data(), values.size(), {1, 16, 16, 16}});
    scenario->run(2, false);
    EXPECT_EQ(scenario->download(output).data, bytes(std::vector<int8_t>(size_t{8} * 8 * 16, 7)));
}

TEST_F(WorkloadDataGraph, DumpsVgfGraphExecutablesInCommandOrder) {
    TempFolder folder("vgf_graph_dumps");
    const auto input = addTensor({1, 16, 16, 16}, vk::Format::eR8Sint);
    const auto output = addTensor({1, 8, 8, 16}, vk::Format::eR8Sint);
    auto dispatch = addGraph("test_vgf_graph/maxpool.spvasm");
    dispatch.bindings = {{0, 7, output, {}, vk::DescriptorType::eTensorARM},
                         {2, 3, input, {}, vk::DescriptorType::eTensorARM}};
    mlsdk::workloadlib::SessionOptions options;
    options.requireHostVisibleSessionMemory();
    const auto standalone = workload::prepareStandaloneDataGraph(runtime, dispatch, resources, data, options);

    const auto mixed = prepareVgf(folder, {wl::ExecutableKind::Compute, wl::ExecutableKind::Graph,
                                           wl::ExecutableKind::Compute, wl::ExecutableKind::Graph});

    // Supply property data independently of driver diagnostics.
    GraphPropertiesMock properties(context.device());
    properties.capture(standalone->session(), 0, "standalone");
    properties.capture(mixed->session(), 1, "first graph");
    properties.capture(mixed->session(), 3, "second graph");
    Compute compute(context);
    compute.registerWorkloadExecution(standalone, "before", {"DataGraphDispatch", "before"}, true);
    uint32_t queries = 0;
    compute.registerVgfExecution(mixed, "mixed", queries, true);
    compute.registerWorkloadExecution(standalone, "after", {"DataGraphDispatch", "after"}, true);
    const auto directory = folder.relative("profiling");
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    compute.dumpGraphProfilingData(directory);
    uint32_t fileIndex = 0;
    for (const std::string expected : {"standalone", "first graph", "second graph", "standalone"}) {
        const auto name = "EmulationLayerPipeline_" + std::to_string(fileIndex++) + ".json";
        std::ifstream file(directory / name, std::ios::binary);
        ASSERT_TRUE(file) << name;
        const std::string actual{std::istreambuf_iterator<char>(file), {}};
        EXPECT_EQ(actual, expected);
    }
    EXPECT_EQ(static_cast<uint32_t>(
                  std::distance(std::filesystem::directory_iterator(directory), std::filesystem::directory_iterator{})),
              fileIndex);

    // Property helpers must also select a graph after the initial compute segment.
    EXPECT_NO_THROW(workload::dumpGraphDebugDatabase(mixed->session(), 3, folder.relative("debug.bin")));
    EXPECT_NO_THROW(
        workload::dumpGraphStatistics(mixed->session(), 1, context.device(), folder.relative("statistics.bin")));
    const auto ramDirectory = folder.relative("ram");
    ASSERT_TRUE(std::filesystem::create_directory(ramDirectory));
    uint32_t ramIndex = 7;
    workload::dumpGraphSessionRAMs(mixed->session(), 3, context.device(), ramDirectory, ramIndex);
    EXPECT_EQ(ramIndex, 7 + mixed->session().dataGraphSessionMemoryCount(3));
}

TEST_F(WorkloadDataGraph, BorrowsConstantsAndRecordsRepeatedlyAfterSetupReturns) {
    const auto input = addTensor({1, 3, 2, 1}, vk::Format::eR32Sfloat);
    const auto output = addTensor({1, 3, 2, 1}, vk::Format::eR32Sfloat);
    const auto constant = addConstant(0.5F);
    std::shared_ptr<workload::Execution> execution;
    {
        auto dispatch = addGraph("test_data_graph/add_f32_constant.spvasm");
        dispatch.bindings = {{0, 7, output, {}, vk::DescriptorType::eTensorARM},
                             {2, 3, input, {}, vk::DescriptorType::eTensorARM}};
        dispatch.graphConstants = {constant};
        execution = workload::prepareStandaloneDataGraph(runtime, dispatch, resources, data);
    }
    ASSERT_TRUE(execution->isPrepared());
    Compute compute(context);
    compute.registerWorkloadExecution(execution, "add", {"DataGraphDispatch", "add"}, true);
    // Compute owns the prepared execution after the adapter and dispatch have gone away.
    execution.reset();
    for (int iteration = 0; iteration < 2; ++iteration) {
        const std::vector<float> values{static_cast<float>(iteration), 1, 2, 3, 4, 5};
        auto expected = values;
        std::transform(expected.begin(), expected.end(), expected.begin(), [](float value) { return value + 0.5F; });
        data.getTensor(input).upload(context, {values.data(), values.size() * sizeof(float), {1, 3, 2, 1}});
        compute.submitAndWaitOnFence();
        EXPECT_EQ(data.getTensor(output).download(context).data, bytes(expected));
        compute.reset();
    }
}

TEST_F(WorkloadDataGraph, DescribesConstantsInDispatchOrderWithoutCopyingPayloads) {
    const auto first = addConstant(1.0F);
    const auto second = addConstant(2.0F);
    auto dispatch = addGraph("test_data_graph/add_f32_constant.spvasm");
    dispatch.graphConstants = {second, first};
    dispatch.implicitBarrier = false;
    const auto description = workload::describeStandaloneDataGraph(dispatch, resources, data);
    EXPECT_FALSE(description.implicitBarrier);
    ASSERT_EQ(description.constants.size(), 2u);
    EXPECT_EQ(description.constants[0].data, resources.get(second).data.data());
    EXPECT_EQ(description.constants[1].data, resources.get(first).data.data());
    EXPECT_EQ(description.constants[0].size, 6u * sizeof(float));
}

TEST_F(WorkloadDataGraph, DescribesResolvedScalarShapeAndImageAliasStrides) {
    const auto scalar = addTensor({}, vk::Format::eR32Sfloat);
    auto memory = std::make_shared<ResourceMemoryManager>();
    memory->updateFormat(vk::Format::eR32Sfloat);
    memory->updateImageType(vk::ImageType::e2D);
    memory->updateSubResourceRowPitch(32);
    memory->updateMemSize(128);
    const auto alias = addTensor({1, 2, 3, 1}, vk::Format::eR32Sfloat, Tiling::Linear, memory);
    auto dispatch = addGraph("test_data_graph/add_f32_constant.spvasm");
    dispatch.bindings = {{2, 3, scalar, {}, vk::DescriptorType::eTensorARM},
                         {0, 7, alias, {}, vk::DescriptorType::eTensorARM}};
    const auto description = workload::describeStandaloneDataGraph(dispatch, resources, data);
    EXPECT_EQ(description.resources[0].resource.tensor.shape, (std::vector<int64_t>{1}));
    EXPECT_EQ(description.resources[1].resource.tensor.stride, (std::vector<int64_t>{128, 32, 4, 4}));
}

TEST(WorkloadDataGraphDescription, DescribesBinarySampledMipWithLatestQueuedLayout) {
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    DataManager data;
    const ImageId input{0};
    ImageInfo info{};
    info.debugName = "sampled_input";
    info.shape = {1, 8, 4, 1};
    info.format = vk::Format::eR8G8B8A8Unorm;
    info.targetFormat = info.format;
    info.isSampled = true;
    info.mips = 3;
    data.createImage(input, info);
    auto &image = data.getImageMut(input);
    image.setup(context);
    image.allocateMemory(context);
    image.transitionLayout(context, vk::ImageLayout::eShaderReadOnlyOptimal);

    Compute compute(context);
    compute.registerImageLayoutTransition(image, vk::ImageLayout::eTransferDstOptimal);
    compute.registerImageLayoutTransition(image, vk::ImageLayout::eGeneral);
    ASSERT_EQ(image.getImageLayout(), vk::ImageLayout::eShaderReadOnlyOptimal);

    DispatchDataGraphBinaryData dispatch{RawDataId{0}};
    dispatch.bindings = {{3, 5, input, 1u, vk::DescriptorType::eCombinedImageSampler}};
    const auto description = workload::describeDataGraphBinary(dispatch, data, compute);

    EXPECT_EQ(description.module.codeKind, wl::ModuleCodeKind::ExternalDataGraphBinary);
    ASSERT_EQ(description.resources.size(), 1u);
    const auto &resource = description.resources.front();
    EXPECT_EQ(resource.set, 3u);
    EXPECT_EQ(resource.binding, 5u);
    EXPECT_EQ(resource.resource.descriptorType, vk::DescriptorType::eCombinedImageSampler);
    EXPECT_EQ(resource.resource.image.requiredLayout, vk::ImageLayout::eGeneral);
    EXPECT_EQ(resource.resource.image.range, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 1, 1, 0, 1));
}

TEST(WorkloadDataGraphDescription, RejectsNonSpirvAndMissingCode) {
    ResourceManager resources;
    DataManager data;
    ShaderInfo shader{};
    shader.shaderType = ShaderType::GLSL;
    DispatchDataGraphData dispatch(resources.addShader(shader));
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    shader.shaderType = ShaderType::SPIR_V;
    dispatch.graphShader = resources.addShader(shader);
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    shader.src = std::make_shared<const std::vector<uint32_t>>();
    dispatch.graphShader = resources.addShader(shader);
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
}

TEST(WorkloadDataGraphDescription, RejectsNonTensorBindingsAndMismatchedDescriptors) {
    ResourceManager resources;
    DataManager data;
    // Description translation checks representation and presence; compilation validates SPIR-V.
    ShaderInfo shader{};
    shader.shaderType = ShaderType::SPIR_V;
    shader.src = std::make_shared<const std::vector<uint32_t>>(1, 0);
    DispatchDataGraphData dispatch(resources.addShader(shader));
    dispatch.bindings = {{0, 0, BufferId{0}, {}, vk::DescriptorType::eStorageBuffer}};
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    dispatch.bindings = {{0, 0, TensorId{0}, {}, vk::DescriptorType::eStorageImage}};
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    dispatch.bindings = {{0, 0, ImageId{0}, {}, vk::DescriptorType::eStorageImage}};
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    dispatch.bindings = {{0, 0, ImageId{0}, {}, vk::DescriptorType::eCombinedImageSampler}};
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
    dispatch.bindings = {{0, 0, ImageId{0}, {}, vk::DescriptorType::eTensorARM}};
    EXPECT_THROW(workload::describeStandaloneDataGraph(dispatch, resources, data), std::runtime_error);
}

} // namespace
