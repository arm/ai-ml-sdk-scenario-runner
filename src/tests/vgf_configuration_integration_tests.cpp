/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario_builder.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "compute.hpp"
#include "device_selection.hpp"
#include "glsl_compiler.hpp"
#include "resource_manager.hpp"
#include "scenario_build_data.hpp"
#include "scoped_dispatcher_hook.hpp"
#include "vgf_bindings.hpp"
#include "vgf_configuration.hpp"
#include "workload_execution.hpp"

#include "vgf-utils/numpy.hpp"
#include "vgf-utils/temp_folder.hpp"
#include "vgf/encoder.hpp"
#include "vgf/vulkan_helpers.generated.hpp"

#include "nlohmann/json.hpp"
#include "spirv-tools/libspirv.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace mlsdk::scenariorunner;
namespace vgf = mlsdk::vgflib;

const std::string shaderSource = R"(
#version 450
layout(local_size_x = 1) in;
layout(constant_id = 5) const int factor = 2;
layout(push_constant) uniform Push { int bias; } push;
layout(set = 0, binding = 0) readonly buffer Input { int inputValue; };
layout(set = 0, binding = 1) writeonly buffer Output { int outputValue; };
void main() { outputValue = inputValue * factor + push.bias; }
)";

std::vector<uint32_t> compileShader(const std::string &source) {
    auto compiled = GlslCompiler::get().compile(source, ShaderStage::Compute);
    if (compiled.second.empty()) {
        throw std::runtime_error(compiled.first);
    }
    return std::move(compiled.second);
}

ShaderInfo replacementShader() {
    ShaderInfo shader;
    shader.debugName = "replacement";
    shader.entry = "replacement_entry";
    shader.pushConstantsSize = 4;
    shader.specializationConstants = {{5, {4}}};
    const spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::string assembly;
    if (!tools.Disassemble(compileShader(shaderSource), &assembly)) {
        throw std::runtime_error("Could not disassemble replacement shader");
    }
    assembly.replace(assembly.find("\"main\""), std::string("\"main\"").size(), "\"replacement_entry\"");
    std::vector<uint32_t> code;
    if (!tools.Assemble(assembly, &code)) {
        throw std::runtime_error("Could not assemble replacement shader");
    }
    shader.src = std::make_shared<const std::vector<uint32_t>>(std::move(code));
    return shader;
}

std::shared_ptr<VgfView> makeVgf(TempFolder &folder, bool withBinaryGraph = false, bool withTensorAlias = false) {
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto first =
        encoder->AddModule(vgf::ModuleType::COMPUTE, "first", "main", vgf::ShaderType::GLSL, shaderSource);
    auto replacedSource = shaderSource;
    replacedSource.replace(replacedSource.find("push.bias;"), std::string("push.bias;").size(), "push.bias + 1000;");
    const auto second = encoder->AddModule(vgf::ModuleType::COMPUTE, "second", "main", compileShader(replacedSource));
    const auto descriptor = vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    const auto format = vgf::ToFormatType(VK_FORMAT_R32_SINT);
    const auto input = encoder->AddInputResource(descriptor, format, {1}, {});
    if (withTensorAlias) {
        encoder->SetAliasGroup(input, 17);
        encoder->AddIntermediateResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM), format, {1}, {}, 17);
    }
    const auto intermediate = encoder->AddIntermediateResource(descriptor, format, {1}, {});
    const auto output = encoder->AddOutputResource(descriptor, format, {1}, {});
    const auto inputBinding = encoder->AddBindingSlot(0, input);
    const auto intermediateOutput = encoder->AddBindingSlot(1, intermediate);
    const auto intermediateInput = encoder->AddBindingSlot(0, intermediate);
    const auto outputBinding = encoder->AddBindingSlot(1, output);
    encoder->AddModelSequenceInputsOutputs({encoder->AddBindingSlot(17, input)}, {"input"},
                                           {encoder->AddBindingSlot(29, output)}, {"output"});
    const std::vector<vgf::GraphConstantBindingRef> constants;
    encoder->AddSegmentInfo(first, "first", {encoder->AddDescriptorSetInfo({inputBinding, intermediateOutput})},
                            {inputBinding}, {intermediateOutput}, constants, {1, 1, 1});
    encoder->AddSegmentInfo(second, "second", {encoder->AddDescriptorSetInfo({intermediateInput, outputBinding})},
                            {intermediateInput}, {outputBinding}, constants, {1, 1, 1});
    if (withBinaryGraph) {
        const auto graph = encoder->DeclareExternalDataGraphBinaryModule("binary_graph");
        encoder->AddSegmentInfo(graph, "binary_segment", {}, {}, {}, constants);
    }
    encoder->Finish();
    const auto path = folder.relative("configured.vgf").string();
    {
        std::ofstream stream(path, std::ios::binary);
        encoder->WriteTo(stream);
    }
    return std::make_shared<VgfView>(VgfView::createVgfView(path));
}

void addPushData(DataManager &resources, TempFolder &folder, RawDataId id, int32_t value) {
    const auto path = folder.relative(std::to_string(value) + ".npy").string();
    mlsdk::vgfutils::numpy::write(path, reinterpret_cast<const char *>(&value), {1}, 'i', sizeof(value));
    resources.createRawData(id, RawDataInfo{"push", path});
}

TEST(VgfConfigurationIntegration, ReportsRejectedShaderSubstitutionDuringBinding) {
    TempFolder folder("vgf_invalid_substitution");
    VgfInfo info;
    info.src = makeVgf(folder);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), info.src);
    detail::ScenarioBuildData buildData;
    auto shader = replacementShader();
    shader.entry.clear();
    DispatchVgfData dispatch{buildData.resources.addVgf(std::move(info))};
    dispatch.shaderSubstitutions = {{buildData.resources.addShader(std::move(shader)), "second"}};
    buildData.commands.emplace_back(dispatch);
    const auto prepared = prepareScenario(buildData, {});

    try {
        workload::configureVgfExecutables(*execution, prepared.vgfShaders.at(0));
        FAIL() << "Expected an empty replacement entry point to be rejected";
    } catch (const std::runtime_error &error) {
        EXPECT_EQ(std::string(error.what()).find("bindModule"), 0u);
    }
}

TEST(VgfConfigurationIntegration, RecordsSourceAndSubstitutionWithPerTargetData) {
    TempFolder folder("vgf_configuration");
    const auto source = makeVgf(folder);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    detail::ScenarioBuildData buildData;
    DispatchVgfData dispatch{VgfId{0}};
    dispatch.shaderSubstitutions = {{buildData.resources.addShader(replacementShader()), "second"}};
    VgfInfo info;
    info.src = source;
    // VGF settings override replacement metadata; the first matching target wins.
    info.pushConstantsSize = 8;
    info.specializationConstantMaps = {{{{5, {3}}}, "first"}, {{{5, {5}}}, "second"}, {{{5, {99}}}, "second"}};
    dispatch.vgf = buildData.resources.addVgf(std::move(info));
    buildData.commands.emplace_back(dispatch);
    workload::configureVgfExecutables(*execution, prepareScenario(buildData, {}).vgfShaders.at(0));
    for (const auto executable : execution->workload().executables()) {
        EXPECT_EQ(execution->session().pushConstantSize(executable), 8u);
    }

    DataManager data;
    const BufferId input{0};
    const BufferId output{1};
    for (const auto id : {input, output}) {
        data.createBuffer(id, BufferInfo{"buffer", sizeof(int32_t)});
        auto &buffer = data.getBufferMut(id);
        buffer.setup(context);
        buffer.allocateMemory(context);
        const int32_t value = id == input ? 3 : 0;
        buffer.fill(context, &value, sizeof(value));
    }
    const workload::VgfBindings adapter(*source, execution->workload(), data,
                                        {{0, 17, input, std::nullopt, vk::DescriptorType::eStorageBuffer},
                                         {0, 29, output, std::nullopt, vk::DescriptorType::eStorageBuffer}});
    adapter.setResourceTilings(execution->session());
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
    auto bindings = execution->session().createBindingSet();
    adapter.bind(bindings);
    addPushData(data, folder, RawDataId{0}, 1);
    addPushData(data, folder, RawDataId{1}, 2);
    // Four-byte prefix updates are valid for the eight-byte effective layout.
    dispatch.pushConstants = {{RawDataId{0}, "first"}, {RawDataId{1}, "second"}, {RawDataId{0}, "second"}};
    workload::bindVgfPushConstants(*execution, bindings, dispatch, data);
    execution->prepare(bindings);
    Compute compute(context);
    uint32_t queries = 0;
    compute.registerVgfExecution(execution, "configured", queries, true);
    compute.submitAndWaitOnFence();
    const auto downloaded = data.getBuffer(output).download(context);
    ASSERT_EQ(downloaded.data.size(), sizeof(int32_t));
    int32_t value = 0;
    std::memcpy(&value, downloaded.data.data(), sizeof(value));
    EXPECT_EQ(value, 52); // (3 * 3 + 1) * 5 + 2, with WL owning the intermediate.
}

TEST(VgfConfigurationIntegration, ScenarioDispatchUsesConfiguredWorkloadAcrossRuns) {
    TempFolder folder("vgf_cutover");
    auto builder = createScenarioBuilder();
    const auto input = builder->addBuffer({"input", sizeof(int32_t)});
    const auto output = builder->addBuffer({"output", sizeof(int32_t)});
    VgfInfo info;
    info.src = makeVgf(folder);
    info.pushConstantsSize = sizeof(int32_t);
    info.specializationConstantMaps = {{{{5, {3}}}, "first"}, {{{5, {5}}}, "second"}};
    DispatchVgfData dispatch(builder->addVgf(info));
    dispatch.debugName = "configured";
    dispatch.bindings = {{0, 17, input, std::nullopt, vk::DescriptorType::eStorageBuffer},
                         {0, 29, output, std::nullopt, vk::DescriptorType::eStorageBuffer}};
    dispatch.shaderSubstitutions = {{builder->addShader(replacementShader()), "second"}};
    const int32_t zero = 0;
    const auto path = folder.relative("zero.npy").string();
    mlsdk::vgfutils::numpy::write(path, reinterpret_cast<const char *>(&zero), {1}, 'i', sizeof(zero));
    const auto push = builder->addRawData({"push", path});
    dispatch.pushConstants = {{push, "first"}, {push, "second"}};
    builder->addDispatchVgf(std::move(dispatch));
    auto scenario = builder->build(ScenarioOptions{});
    for (const int32_t value : {3, 7}) {
        scenario->upload(input, {reinterpret_cast<const std::byte *>(&value), sizeof(value)});
        scenario->run(2, false);
        const auto result = scenario->download(output);
        ASSERT_EQ(result.data.size(), sizeof(int32_t));
        int32_t actual = 0;
        std::memcpy(&actual, result.data.data(), sizeof(actual));
        EXPECT_EQ(actual, value * 3 * 5);
    }
}

TEST(VgfConfigurationIntegration, InterleavesMigratedAndDeferredDispatchesAcrossRuns) {
    for (const bool alias : {false, true}) {
        SCOPED_TRACE(alias);
        TempFolder folder("vgf_staged");
        TempFolder deferredFolder("vgf_deferred");
        const auto source = makeVgf(folder);
        const auto deferred = makeVgf(deferredFolder, false, alias);
        if (!alias) {
            deferred->setTensorShape(0, {1});
            // The serialized second module adds 1000. Its rewritten overlay must be used.
            deferred->setSPVModuleCode(1, compileShader(shaderSource));
        }
        ASSERT_FALSE(source->hasResolvedOverrides());
        ASSERT_EQ(deferred->hasResolvedOverrides(), !alias);
        auto builder = createScenarioBuilder();
        const auto input = builder->addBuffer({"input", sizeof(int32_t)});
        const auto first = builder->addBuffer({"first", sizeof(int32_t)});
        const auto second = builder->addBuffer({"second", sizeof(int32_t)});
        const auto output = builder->addBuffer({"output", sizeof(int32_t)});
        const int32_t bias = 1;
        const auto path = folder.relative("bias.npy").string();
        mlsdk::vgfutils::numpy::write(path, reinterpret_cast<const char *>(&bias), {1}, 'i', sizeof(bias));
        const auto push = builder->addRawData({"bias", path});
        const auto add = [&](const std::shared_ptr<VgfView> &view, BufferId from, BufferId to,
                             const std::string &name) {
            VgfInfo info;
            info.src = view;
            info.pushConstantsSize = sizeof(int32_t);
            info.specializationConstantMaps = {{{{5, {1}}}, "first"}, {{{5, {1}}}, "second"}};
            DispatchVgfData dispatch(builder->addVgf(info));
            dispatch.debugName = name;
            dispatch.bindings = {{0, 17, from, {}, vk::DescriptorType::eStorageBuffer},
                                 {0, 29, to, {}, vk::DescriptorType::eStorageBuffer}};
            dispatch.pushConstants = {{push, "first"}, {push, "second"}};
            builder->addDispatchVgf(std::move(dispatch));
        };
        add(source, input, first, "migrated");
        add(deferred, first, second, "deferred");
        add(source, second, output, "migrated_again");
        ScenarioOptions options;
        options.profilingPath = folder.relative("profile.json");
        auto scenario = builder->build(options);
        for (const int32_t value : {3, 7}) {
            scenario->upload(input, {reinterpret_cast<const std::byte *>(&value), sizeof(value)});
            scenario->run(2, false);
            const auto downloaded = scenario->download(output);
            int32_t actual = 0;
            ASSERT_EQ(downloaded.data.size(), sizeof(actual));
            std::memcpy(&actual, downloaded.data.data(), sizeof(actual));
            EXPECT_EQ(actual, value + (alias ? 3006 : 2006));
            std::ifstream file(options.profilingPath);
            const auto report = nlohmann::json::parse(file);
            const auto &timestamps = report.at("Timestamps");
            ASSERT_EQ(timestamps.size(), 12u);
            const std::array<std::string, 3> names{"migrated", "deferred", "migrated_again"};
            for (size_t i = 0; i < timestamps.size(); ++i) {
                EXPECT_EQ(timestamps[i].at("Command name"), names[(i % 6) / 2] + (i % 2 == 0 ? "/first" : "/second"));
            }
        }
    }
}

#ifdef VK_ARM_data_graph_binaries
// Inspect binary configuration without sending the opaque test bytes to the driver.
class BinaryPipelineMock {
  public:
    explicit BinaryPipelineMock(const Context &context)
        : properties_(context.physicalDevice(), &vk::raii::detail::InstanceDispatcher::vkGetPhysicalDeviceProperties2,
                      getProperties),
          create_(context.device(), &vk::raii::detail::DeviceDispatcher::vkCreateDataGraphPipelinesARM,
                  createPipeline) {
        if (active_) {
            throw std::logic_error("A binary pipeline mock is already active on this thread");
        }
        active_ = this;
    }

    ~BinaryPipelineMock() { active_ = nullptr; }

    BinaryPipelineMock(const BinaryPipelineMock &) = delete;
    BinaryPipelineMock &operator=(const BinaryPipelineMock &) = delete;
    BinaryPipelineMock(BinaryPipelineMock &&) = delete;
    BinaryPipelineMock &operator=(BinaryPipelineMock &&) = delete;

    struct Call {
        VkPipelineCache cache;
        std::optional<bool> applicationStorage;
        const void *data = nullptr;
        size_t size = 0;
        std::vector<uint8_t> identifier;
    };
    std::vector<Call> calls;

  private:
    static VKAPI_ATTR void VKAPI_CALL getProperties(VkPhysicalDevice, VkPhysicalDeviceProperties2 *properties) {
        auto *binary = static_cast<VkPhysicalDeviceDataGraphBinariesPropertiesARM *>(properties->pNext);
        binary->dataGraphPipelineBinaryDataAlignment = 1;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL createPipeline(VkDevice, VkDeferredOperationKHR,
                                                         VkPipelineCache pipelineCache, uint32_t count,
                                                         const VkDataGraphPipelineCreateInfoARM *infos,
                                                         const VkAllocationCallbacks *, VkPipeline *pipelines) {
        auto &self = *active_;
        for (uint32_t i = 0; i < count; ++i) {
            auto &call = self.calls.emplace_back(Call{pipelineCache, std::nullopt, nullptr, 0, {}});
            for (auto *node = static_cast<const VkBaseInStructure *>(infos[i].pNext); node; node = node->pNext) {
                if (node->sType == VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_BINARY_CREATE_INFO_ARM) {
                    const auto *binary = reinterpret_cast<const VkDataGraphPipelineBinaryCreateInfoARM *>(node);
                    call.applicationStorage = binary->useApplicationStorage != VK_FALSE;
                    call.data = binary->pBinaryData;
                    call.size = binary->binarySize;
                } else if (node->sType == VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_IDENTIFIER_CREATE_INFO_ARM) {
                    const auto *identifier = reinterpret_cast<const VkDataGraphPipelineIdentifierCreateInfoARM *>(node);
                    const auto *bytes = static_cast<const uint8_t *>(identifier->pIdentifier);
                    if (identifier->identifierSize != 0) {
                        call.identifier.assign(bytes, bytes + identifier->identifierSize);
                    }
                }
            }
            pipelines[i] = VK_NULL_HANDLE;
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    inline static thread_local BinaryPipelineMock *active_ = nullptr;
    test::ScopedDispatcherHook<PFN_vkGetPhysicalDeviceProperties2> properties_;
    test::ScopedDispatcherHook<PFN_vkCreateDataGraphPipelinesARM> create_;
};

TEST(VgfConfigurationIntegration, RoutesSelectedBinaryAndCachePolicyToGraphExecutable) {
    TempFolder folder("vgf_binary_selection");
    const auto source = makeVgf(folder, true);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const vk::raii::PipelineCache cache(context.device(), vk::PipelineCacheCreateInfo{});
    DataManager data;
    const std::vector<uint8_t> bytes{0xff, 0xdd, 0x22, 0x11, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0xaa};
    const auto path = folder.relative("graph.bin");
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    data.createRawData(RawDataId{0}, {"binary", path.string()});

    const auto runtime = std::make_shared<workload::Runtime>(context);

    BinaryPipelineMock mock(context);
    for (const bool applicationStorage : {false, true}) {
        mock.calls.clear();
        mlsdk::workloadlib::SessionOptions options;
        options.pipelineCache = &cache;
        auto execution = workload::Execution::fromVgf(runtime, source, options);
        VgfInfo info;
        info.src = source;
        info.pushConstantsSize = 4;
        detail::ScenarioBuildData buildData;
        DispatchVgfData dispatch(VgfId{0});
        ExternalDataGraphBinary selected(RawDataId{0});
        selected.pipelineIdentifier = std::vector<uint8_t>{0x12, 0x34};
        selected.useApplicationStorage = applicationStorage;
        dispatch.dataGraphBinaries.emplace(2, std::move(selected));
        dispatch.vgf = buildData.resources.addVgf(std::move(info));
        buildData.commands.emplace_back(dispatch);
        workload::configureVgfExecutables(*execution, prepareScenario(buildData, {}).vgfShaders.at(0));
        workload::bindVgfDataGraphBinaries(*execution, dispatch, data);
        dispatch.dataGraphBinaries.clear(); // WL copies the identifier; binary bytes remain mapped in data.
        try {
            workload::configureSession(execution->session());
            FAIL() << "Expected binary pipeline creation to fail";
        } catch (const workload::ConfigurationError &error) {
            EXPECT_EQ(error.status, mlsdk::workloadlib::Status::VulkanError);
            EXPECT_STRNE(error.what(), "");
        }
        ASSERT_EQ(mock.calls.size(), 1u);
        const auto &call = mock.calls.front();
        EXPECT_EQ(call.cache, VK_NULL_HANDLE);
        ASSERT_TRUE(call.applicationStorage.has_value());
        EXPECT_EQ(*call.applicationStorage, applicationStorage);
        EXPECT_EQ(call.data, data.getRawData(RawDataId{0}).mapping().data());
        EXPECT_EQ(call.size, bytes.size());
        EXPECT_EQ(call.identifier, (std::vector<uint8_t>{0x12, 0x34}));
    }
}
#endif

TEST(VgfConfigurationIntegration, PreservesFullImageViewsAcrossRepeatsAndFollowingCompute) {
    TempFolder folder("vgf_image_boundaries");
    const std::string source = R"(
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform sampler2D inputImage;
layout(set = 0, binding = 1) writeonly buffer Output { float values[]; };
void main() {
    uint index = gl_GlobalInvocationID.x;
    int level = int(index % uint(textureQueryLevels(inputImage)));
    values[index] = texelFetch(inputImage, ivec2(0), level).r;
}
)";
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto module = encoder->AddModule(vgf::ModuleType::COMPUTE, "sample_mips", "main", compileShader(source));
    const auto imageResource =
        encoder->AddInputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                                  vgf::ToFormatType(VK_FORMAT_R32_SFLOAT), {4, 4, 1}, {});
    const auto outputResource = encoder->AddOutputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                                                           vgf::ToFormatType(VK_FORMAT_R32_SFLOAT), {3}, {});
    const auto imageSlot = encoder->AddBindingSlot(0, imageResource);
    const auto outputSlot = encoder->AddBindingSlot(1, outputResource);
    encoder->AddModelSequenceInputsOutputs({encoder->AddBindingSlot(17, imageResource)}, {"image"},
                                           {encoder->AddBindingSlot(29, outputResource)}, {"output"});
    encoder->AddSegmentInfo(module, "sample_mips", {encoder->AddDescriptorSetInfo({imageSlot, outputSlot})},
                            {imageSlot}, {outputSlot}, std::vector<vgf::GraphConstantBindingRef>{}, {3, 1, 1});
    encoder->Finish();
    const auto path = folder.relative("sample_mips.vgf");
    {
        std::ofstream file(path, std::ios::binary);
        encoder->WriteTo(file);
    }
    auto builder = createScenarioBuilder();
    ImageInfo info{};
    info.debugName = "mips";
    info.shape = {1, 4, 4, 1};
    info.format = info.targetFormat = vk::Format::eR32Sfloat;
    info.mips = 3;
    info.isSampled = true;
    info.tiling = Tiling::Optimal;
    const auto image = builder->addImage(info);
    const auto vgfOutput = builder->addBuffer({"vgf output", 3 * sizeof(float)});
    const auto computeOutput = builder->addBuffer({"compute output", 3 * sizeof(float)});
    VgfInfo vgfInfo;
    vgfInfo.src = loadVgfView(path.string());
    DispatchVgfData dispatch(builder->addVgf(vgfInfo));
    // Preserve the legacy VGF resolver's whole-view behavior even with a supplied lod.
    dispatch.bindings = {{0, 17, image, 1, vk::DescriptorType::eCombinedImageSampler},
                         {0, 29, vgfOutput, std::nullopt, vk::DescriptorType::eStorageBuffer}};
    builder->addDispatchVgf(std::move(dispatch));
    ShaderInfo shader;
    shader.entry = "main";
    shader.stage = ShaderStage::Compute;
    shader.shaderType = ShaderType::SPIR_V;
    shader.src = std::make_shared<const std::vector<uint32_t>>(compileShader(source));
    DispatchComputeData following(builder->addShader(shader));
    following.bindings = {{0, 0, image, std::nullopt, vk::DescriptorType::eCombinedImageSampler},
                          {0, 1, computeOutput, std::nullopt, vk::DescriptorType::eStorageBuffer}};
    following.computeDispatch.gwcx = 3;
    builder->addDispatchCompute(std::move(following));
    auto scenario = builder->build(ScenarioOptions{});
    for (const float base : {17.0f, 23.0f}) {
        std::vector<float> pixels(21, base);
        std::fill(pixels.begin() + 16, pixels.begin() + 20, base + 10.0f);
        pixels[20] = base + 20.0f;
        scenario->upload(image, {reinterpret_cast<const std::byte *>(pixels.data()), pixels.size() * sizeof(float),
                                 info.shape, info.format, info.mips});
        scenario->run(2, false);
        const std::array<float, 3> expected{base, base + 10.0f, base + 20.0f};
        for (const auto output : {vgfOutput, computeOutput}) {
            const auto downloaded = scenario->download(output);
            ASSERT_EQ(downloaded.data.size(), sizeof(expected));
            std::array<float, 3> actual{};
            std::memcpy(actual.data(), downloaded.data.data(), sizeof(actual));
            EXPECT_EQ(actual, expected);
        }
    }
}

} // namespace
