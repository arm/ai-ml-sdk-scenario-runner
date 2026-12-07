/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "device_selection.hpp"
#include "pipeline.hpp"
#include "scenario_build_data.hpp"
#include "scenario_runner/scenario.hpp"
#include "scenario_runner/scenario_builder.hpp"
#include "scoped_dispatcher_hook.hpp"
#include "tensor.hpp"
#include "vgf-utils/temp_folder.hpp"
#include "vgf/encoder.hpp"
#include "vgf/vulkan_helpers.generated.hpp"
#include "vgf_view.hpp"

#include <gtest/gtest.h>
#include <spirv-tools/libspirv.hpp>

#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef VK_ARM_tensors2
namespace {
using namespace mlsdk::scenariorunner;
namespace vgf = mlsdk::vgflib;

TensorInfo scaledInfo(vk::Format format = vk::Format::eR8SfloatFpencodingFloat8E4M3ARM) {
    TensorInfo info{};
    info.debugName = "scaled";
    info.shape = {64};
    info.format = format;
    info.tiling = Tiling::Linear;
    info.blockScaling = BlockScalingInfo{{32}};
    return info;
}

TensorData payload() {
    TensorData data;
    data.shape = {64};
    data.format = vk::Format::eR8SfloatFpencodingFloat8E4M3ARM;
    data.blockScaling = BlockScalingInfo{{32}};
    for (uint8_t i = 0; i < 64; ++i) {
        data.data.push_back(std::byte{i});
    }
    data.scales = {std::byte{0x7e}, std::byte{0x81}};
    return data;
}

detail::DeviceRequirements scaledRequirements() {
    detail::DeviceRequirements requirements;
    requirements.capabilities = detail::DeviceCapability::Tensors | detail::DeviceCapability::TensorBlockScaled;
    return requirements;
}

template <typename Action> void expectError(Action action, std::string_view expectedError) {
    try {
        action();
        ADD_FAILURE() << "Expected validation to fail";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string_view(error.what()).find(expectedError), std::string_view::npos) << error.what();
    }
}

class TensorPlaneRecorder {
  public:
    explicit TensorPlaneRecorder(const vk::raii::Device &device)
        : query_(device, &vk::raii::detail::DeviceDispatcher::vkGetTensorMemoryRequirementsARM, queryMemory),
          bind_(device, &vk::raii::detail::DeviceDispatcher::vkBindTensorMemoryARM, bindMemory) {
        if (active_) {
            throw std::logic_error("A recorder of this kind is already active on this thread");
        }
        active_ = this;
    }

    ~TensorPlaneRecorder() { active_ = nullptr; }

    TensorPlaneRecorder(const TensorPlaneRecorder &) = delete;
    TensorPlaneRecorder &operator=(const TensorPlaneRecorder &) = delete;
    TensorPlaneRecorder(TensorPlaneRecorder &&) = delete;
    TensorPlaneRecorder &operator=(TensorPlaneRecorder &&) = delete;

    struct Call {
        VkTensorARM tensor;
        std::optional<VkStructureType> type;
        uint32_t plane = 0;
    };
    std::vector<Call> queried;
    std::vector<Call> bound;

  private:
    static Call capturePlane(VkTensorARM tensor, const void *next) {
        const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(next);
        return {tensor, plane ? std::make_optional(plane->sType) : std::nullopt, plane ? plane->planeIndex : 0};
    }

    static VKAPI_ATTR void VKAPI_CALL queryMemory(VkDevice device, const VkTensorMemoryRequirementsInfoARM *info,
                                                  VkMemoryRequirements2 *requirements) {
        auto &self = *active_;
        self.queried.push_back(capturePlane(info->tensor, info->pNext));
        self.query_.original()(device, info, requirements);
    }

    static VKAPI_ATTR VkResult VKAPI_CALL bindMemory(VkDevice device, uint32_t count,
                                                     const VkBindTensorMemoryInfoARM *infos) {
        auto &self = *active_;
        for (uint32_t i = 0; i < count; ++i) {
            self.bound.push_back(capturePlane(infos[i].tensor, infos[i].pNext));
        }
        return self.bind_.original()(device, count, infos);
    }

    inline static thread_local TensorPlaneRecorder *active_ = nullptr;
    test::ScopedDispatcherHook<PFN_vkGetTensorMemoryRequirementsARM> query_;
    test::ScopedDispatcherHook<PFN_vkBindTensorMemoryARM> bind_;
};

class ScaledPipelineRecorder {
  public:
    explicit ScaledPipelineRecorder(const vk::raii::Device &device)
        : create_(device, &vk::raii::detail::DeviceDispatcher::vkCreateDataGraphPipelinesARM, createPipeline) {
        if (active_) {
            throw std::logic_error("A recorder of this kind is already active on this thread");
        }
        active_ = this;
    }

    ~ScaledPipelineRecorder() { active_ = nullptr; }

    ScaledPipelineRecorder(const ScaledPipelineRecorder &) = delete;
    ScaledPipelineRecorder &operator=(const ScaledPipelineRecorder &) = delete;
    ScaledPipelineRecorder(ScaledPipelineRecorder &&) = delete;
    ScaledPipelineRecorder &operator=(ScaledPipelineRecorder &&) = delete;

    struct Plane {
        VkTensorPlaneARM plane;
        std::vector<int64_t> shape;
        VkFormat format;
    };

    struct Resource {
        uint32_t binding;
        std::optional<VkStructureType> type;
        std::vector<Plane> planes;
    };
    std::vector<std::vector<Resource>> calls;

  private:
    static VKAPI_ATTR VkResult VKAPI_CALL createPipeline(VkDevice device, VkDeferredOperationKHR operation,
                                                         VkPipelineCache cache, uint32_t count,
                                                         const VkDataGraphPipelineCreateInfoARM *infos,
                                                         const VkAllocationCallbacks *callbacks,
                                                         VkPipeline *pipelines) {
        auto &self = *active_;
        for (uint32_t pipeline = 0; pipeline < count; ++pipeline) {
            auto &resources = self.calls.emplace_back();
            for (uint32_t i = 0; i < infos[pipeline].resourceInfoCount; ++i) {
                const auto &resource = infos[pipeline].pResourceInfos[i];
                const auto *scaled = static_cast<const VkBlockScaledTensorDescriptionARM *>(resource.pNext);
                auto &record = resources.emplace_back(Resource{resource.binding, std::nullopt, {}});
                if (!scaled) {
                    continue;
                }
                record.type = scaled->sType;
                for (uint32_t plane = 0; plane < scaled->planeCount; ++plane) {
                    const auto &description = scaled->pPlaneDescriptions[plane];
                    record.planes.push_back(
                        {scaled->pPlaneTypes[plane],
                         {description.pDimensions, description.pDimensions + description.dimensionCount},
                         description.format});
                }
            }
        }
        return self.create_.original()(device, operation, cache, count, infos, callbacks, pipelines);
    }

    inline static thread_local ScaledPipelineRecorder *active_ = nullptr;
    test::ScopedDispatcherHook<PFN_vkCreateDataGraphPipelinesARM> create_;
};

TEST(ScaledTensor, PublicCppRoundTripRetainsBothPlanes) {
    auto builder = createScenarioBuilder();
    auto info = scaledInfo();
    info.tiling = Tiling::Unknown;
    const auto id = builder->addTensor(info);
    const auto scenario = builder->build(ScenarioOptions{});
    const auto data = payload();
    scenario->upload(id, data.view());
    const auto output = scenario->download(id);
    EXPECT_EQ(output.data, data.data);
    EXPECT_EQ(output.scales, data.scales);
    EXPECT_EQ(output.shape, data.shape);
    ASSERT_TRUE(output.blockScaling);
    EXPECT_EQ(output.blockScaling->blockShape, data.blockScaling->blockShape);
    EXPECT_EQ(output.blockScaling->format, data.blockScaling->format);
    EXPECT_EQ(output.format, data.format);

    // A bad second upload must not partially overwrite the value plane.
    auto invalid = data;
    invalid.data.assign(64, std::byte{0xff});
    invalid.scales.pop_back();
    EXPECT_THROW(scenario->upload(id, invalid.view()), std::runtime_error);
    auto missingValues = data.view();
    missingValues.data = nullptr;
    EXPECT_THROW(scenario->upload(id, missingValues), std::runtime_error);
    EXPECT_EQ(scenario->download(id).data, data.data);
    EXPECT_EQ(scenario->download(id).scales, data.scales);
}

TEST(ScaledTensor, DeviceTransfersPreserveShapeAndScaleBytes) {
    for (const auto &[format, blockBytes] : {std::pair{vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat4E2M1ARM, 16u},
                                             std::pair{vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E2M3ARM, 24u},
                                             std::pair{vk::Format::eOcpmxfp32SfloatBlockFpencodingFloat6E3M2ARM, 24u},
                                             std::pair{vk::Format::eR8SfloatFpencodingMxint8ARM, 32u}}) {
        for (size_t blocks : {1u, 2u}) {
            SCOPED_TRACE(testing::Message() << vk::to_string(format) << " blocks=" << blocks);
            auto info = scaledInfo(format);
            info.shape = {static_cast<int64_t>(32 * blocks)};
            auto builder = createScenarioBuilder();
            const auto id = builder->addTensor(info);
            auto scenario = builder->build(ScenarioOptions{});
            auto data = payload();
            data.shape = info.shape;
            data.format = format;
            data.scales.resize(blocks);
            data.data.resize(blockBytes * blocks);
            for (size_t i = 0; i < data.data.size(); ++i) {
                data.data[i] = static_cast<std::byte>((i * 73 + 19) % 256);
            }
            scenario->upload(id, data.view());
            auto invalid = data.view();
            --invalid.size;
            EXPECT_THROW(scenario->upload(id, invalid), std::runtime_error);
            invalid = data.view();
            --invalid.scales.size;
            EXPECT_THROW(scenario->upload(id, invalid), std::runtime_error);
            invalid = data.view();
            invalid.blockScaling.reset();
            expectError([&] { scenario->upload(id, invalid); }, "block scaling metadata");
            const auto output = scenario->download(id);
            EXPECT_EQ(output.data, data.data);
            EXPECT_EQ(output.scales, data.scales);
            EXPECT_EQ(output.shape, info.shape);
            EXPECT_EQ(output.format, format);
            ASSERT_TRUE(output.blockScaling);
            EXPECT_EQ(output.blockScaling->blockShape, info.blockScaling->blockShape);
            EXPECT_EQ(output.blockScaling->format, info.blockScaling->format);
        }
    }
}

TEST(ScaledTensor, QueriesAndBindsBothPlanesOfOneTensor) {
    Context context{ScenarioOptions{}, scaledRequirements()};
    TensorPlaneRecorder recorder(context.device());
    Tensor tensor(scaledInfo());
    tensor.setup(context);
    tensor.allocateMemory(context);
    VkTensorARM handle{tensor.tensor()};
    const std::set<std::pair<VkTensorARM, uint32_t>> expected{{handle, 0}, {handle, 1}};
    for (const auto *calls : {&recorder.queried, &recorder.bound}) {
        std::set<std::pair<VkTensorARM, uint32_t>> actual;
        for (const auto &call : *calls) {
            ASSERT_TRUE(call.type);
            EXPECT_EQ(*call.type, VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM);
            actual.emplace(call.tensor, call.plane);
        }
        EXPECT_EQ(actual, expected);
    }
}

TEST(ScaledTensor, InvalidTensorSetupIsRejected) {
    Context context{ScenarioOptions{}, scaledRequirements()};
    auto info = scaledInfo();
    info.shape = {-1};
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo();
    info.tiling = Tiling::Optimal;
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo(vk::Format::eR32Sfloat);
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo();
    info.blockScaling->format = vk::Format::eR8Uint;
    EXPECT_THROW(Tensor{info}.setup(context), std::runtime_error);
    info = scaledInfo();
    info.blockScaling->blockShape = {16};
    expectError([&] { Tensor{info}.setup(context); }, "block shape [32]");
    info = scaledInfo();
    info.shape = {63};
    expectError([&] { Tensor{info}.setup(context); }, "divisible");
    auto memoryManager = std::make_shared<ResourceMemoryManager>();
    memoryManager->markShared();
    EXPECT_THROW(Tensor{scaledInfo()}.setup(context, memoryManager), std::runtime_error);
    context._optionals.tensor_block_scaled = false;
    expectError([&] { Tensor{scaledInfo()}.setup(context); }, "tensorBlockScaled");
}

enum class ScaledVgfAlias { None, Input, Intermediate };

std::filesystem::path scaledVgf(TempFolder &folder, ScaledVgfAlias alias = ScaledVgfAlias::None,
                                uint32_t blockSize = 32, bool includeImage = false) {
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto input = encoder->AddInputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM),
                                                 vgf::ToFormatType(scaledInfo().format), {64}, {});
    const auto intermediate = encoder->AddIntermediateResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM),
                                                               vgf::ToFormatType(scaledInfo().format), {64}, {});
    for (const auto resource : {input, intermediate}) {
        encoder->AddScaledTensorConfig(resource, {blockSize}, vgf::ScaleFormat::E8M0);
    }
    if (alias != ScaledVgfAlias::None) {
        encoder->SetAliasGroup(alias == ScaledVgfAlias::Input ? input : intermediate, 1);
    }
    const auto in = encoder->AddBindingSlot(3, input);
    const auto out = encoder->AddBindingSlot(7, intermediate);
    const auto descriptors = encoder->AddDescriptorSetInfo({in, out});
    // An identity graph exercises creation without requiring scaled arithmetic operators.
    const std::string assembly = R"(
        OpCapability Shader
        OpCapability GraphARM
        OpCapability TensorsARM
        OpCapability TensorsBlockScaledARM
        OpCapability Float8EXT
        OpCapability Float8UnsignedE8M0EXT
        OpExtension "SPV_ARM_graph"
        OpExtension "SPV_ARM_tensors"
        OpExtension "SPV_ARM_tensors_block_scaled"
        OpExtension "SPV_EXT_float8"
        OpExtension "SPV_EXT_ocp_microscaling_types"
        OpMemoryModel Logical GLSL450
        OpDecorate %input DescriptorSet 0
        OpDecorate %input Binding 3
        OpDecorate %output DescriptorSet 0
        OpDecorate %output Binding 7
        %fp8 = OpTypeFloat 8 Float8E4M3EXT
        %e8m0 = OpTypeFloat 8 Float8UnsignedE8M0EXT
        %uint = OpTypeInt 32 0
        %zero = OpConstant %uint 0
        %one = OpConstant %uint 1
        %thirtyTwo = OpConstant %uint 32
        %sixtyFour = OpConstant %uint 64
        %shapeType = OpTypeArray %uint %one
        %blockShape = OpConstantComposite %shapeType %thirtyTwo
        %shape = OpConstantComposite %shapeType %sixtyFour
        %block = OpTypeTensorScaledBlockARM %fp8 %e8m0 %blockShape
        %tensor = OpTypeTensorARM %block %one %shape
        %pointer = OpTypePointer UniformConstant %tensor
        %input = OpVariable %pointer UniformConstant
        %output = OpVariable %pointer UniformConstant
        %graphType = OpTypeGraphARM 1 %tensor %tensor
        OpGraphEntryPointARM %graph "main" %input %output
        %graph = OpGraphARM %graphType
        %value = OpGraphInputARM %tensor %zero
        OpGraphSetOutputARM %value %zero
        OpGraphEndARM
    )";
    spvtools::SpirvTools tools(SPV_ENV_UNIVERSAL_1_6);
    std::vector<uint32_t> spirv;
    if (!tools.Assemble(assembly, &spirv)) {
        throw std::runtime_error("Cannot assemble scaled metadata fixture");
    }
    const auto module = encoder->AddModule(vgf::ModuleType::GRAPH, "scaled_metadata", "main", spirv);
    std::vector<vgf::BindingSlotRef> inputs{in};
    std::vector<std::string> inputNames{"scaled"};
    if (includeImage) {
        // External bindings are validated even when this segment does not use them.
        const auto image = encoder->AddInputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                                                     vgf::ToFormatType(VK_FORMAT_R8G8B8A8_UNORM), {1, 1, 1, 4}, {});
        inputs.push_back(encoder->AddBindingSlot(9, image));
        inputNames.emplace_back("image");
    }
    encoder->AddModelSequenceInputsOutputs(inputs, inputNames, {}, {});
    encoder->AddSegmentInfo(module, "scaled_metadata", {descriptors}, {in}, {out},
                            std::vector<vgf::GraphConstantBindingRef>{}, {1, 1, 1});
    encoder->Finish();
    const auto path = folder.relative("scaled.vgf");
    std::ofstream file(path, std::ios::binary);
    encoder->WriteTo(file);
    return path;
}

TEST(ScaledTensor, BuilderRejectsScaledGroupsAndStandaloneGraphs) {
    auto builder = createScenarioBuilder();
    const auto input = builder->addTensor(scaledInfo());
    const auto group = builder->createMemoryGroup();
    expectError([&] { builder->addResourceToMemoryGroup(group, input); }, "alias groups");
    const auto buffer = builder->addBuffer(BufferInfo{"ordinary", 64});
    builder->addResourceToMemoryGroup(group, buffer);
    expectError([&] { builder->addResourceToMemoryGroup(group, input); }, "alias groups");

    DispatchDataGraphData dispatch{builder->addShader(ShaderInfo{})};
    dispatch.bindings = {{0, 3, input, {}, vk::DescriptorType::eTensorARM}};
    expectError([&] { builder->addDispatchDataGraph(dispatch); }, "standalone Workload Library graphs");
}

TEST(ScaledTensor, MissingScalePayloadIsRejectedBeforeSetup) {
    auto data = payload();
    data.scales.clear();
    const Tensor tensor{scaledInfo()};
    expectError([&] { tensor.validateUpload(data.view()); }, "scale payload");

    detail::ScenarioBuildData buildData;
    const auto input = buildData.resources.addTensor(scaledInfo());
    buildData.initializations.emplace_back(detail::TensorInitialization{input, std::move(data), "scaled"});
    expectError([&] { detail::createScenario(ScenarioOptions{}, std::move(buildData)); }, "scale payload");
}

TEST(ScaledTensor, InvalidVgfBindingsAreRejectedBeforeSetup) {
    TempFolder folder("sr_scaled_vgf_bindings");
    const auto view = VgfView::createVgfView(scaledVgf(folder).string());
    DataManager dataManager;
    expectError([&] { view.resolveBindings(0, dataManager, {}, {}); }, "No resource found");
    auto ordinary = scaledInfo();
    ordinary.blockScaling.reset();
    const TensorId input{0};
    dataManager.createTensor(input, ordinary);
    const std::vector<TypedBinding> bindings{{0, 3, input, {}, vk::DescriptorType::eTensorARM}};
    expectError([&] { view.resolveBindings(0, dataManager, bindings, {}); }, "block scaling does not match");
}

TEST(ScaledTensor, HandAuthoredVgfCreatesBothPlanes) {
    TempFolder folder("sr_scaled_vgf");
    detail::ScenarioBuildData buildData;
    const auto input = buildData.resources.addTensor(scaledInfo());
    VgfInfo info;
    info.src = loadVgfView(scaledVgf(folder).string());
    DispatchVgfData dispatch{buildData.resources.addVgf(info)};
    dispatch.bindings = {{0, 3, input, {}, vk::DescriptorType::eTensorARM}};
    buildData.commands.emplace_back(std::move(dispatch));
    buildData.initializations.emplace_back(detail::TensorInitialization{input, payload(), "scaled"});
    const auto scenario = detail::createScenario(ScenarioOptions{}, std::move(buildData));
    const auto output = scenario->download(input);
    EXPECT_EQ(output.data, payload().data);
    EXPECT_EQ(output.scales, payload().scales);
}

TEST(ScaledTensor, VgfValidatesImageBindingsAfterResourceSetup) {
    TempFolder folder("sr_scaled_vgf_image");
    auto builder = createScenarioBuilder();
    VgfInfo info;
    info.src = loadVgfView(scaledVgf(folder, ScaledVgfAlias::None, 32, true).string());
    ImageInfo image{};
    image.shape = {1, 1, 1, 1};
    image.format = vk::Format::eR8G8B8A8Unorm;
    image.targetFormat = image.format;
    image.mips = 1;
    image.isStorage = true;
    DispatchVgfData dispatch{builder->addVgf(info)};
    dispatch.bindings = {{0, 3, builder->addTensor(scaledInfo()), {}, vk::DescriptorType::eTensorARM},
                         {0, 9, builder->addImage(image), {}, vk::DescriptorType::eStorageImage}};
    builder->addDispatchVgf(std::move(dispatch));
    EXPECT_NO_THROW(builder->build(ScenarioOptions{}));
}

TEST(ScaledTensor, VgfPipelineDescribesBothPlanesWithOneBindingPerTensor) {
    TempFolder folder("sr_scaled_vgf_pipeline");
    const auto view = VgfView::createVgfView(scaledVgf(folder).string());
    auto requirements = scaledRequirements();
    requirements.capabilities |= detail::DeviceCapability::DataGraphShaderModules;
    requirements.queueFlags |= vk::QueueFlagBits::eDataGraphARM;
    Context context{ScenarioOptions{}, requirements};
    DataManager dataManager;
    const TensorId input{0};
    const TensorId intermediate{1};
    dataManager.createTensor(input, scaledInfo());
    dataManager.createTensor(intermediate, scaledInfo());
    dataManager.getTensorMut(input).setup(context);
    dataManager.getTensorMut(intermediate).setup(context);
    const std::vector<TypedBinding> bindings{{0, 3, input, {}, vk::DescriptorType::eTensorARM},
                                             {0, 7, intermediate, {}, vk::DescriptorType::eTensorARM}};

    ScaledPipelineRecorder recorder(context.device());
    const Pipeline pipeline{{context, "scaled_metadata", bindings, {}}, 0, view, dataManager, false, {}};
    ASSERT_EQ(recorder.calls.size(), 1u);
    const auto &recordedResources = recorder.calls.front();
    ASSERT_EQ(recordedResources.size(), 2u);
    for (size_t i = 0; i < recordedResources.size(); ++i) {
        const auto &resource = recordedResources[i];
        EXPECT_EQ(resource.binding, i == 0 ? 3u : 7u);
        ASSERT_TRUE(resource.type);
        EXPECT_EQ(*resource.type, VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM);
        ASSERT_EQ(resource.planes.size(), 2u);
        EXPECT_EQ(resource.planes[0].plane, VK_TENSOR_PLANE_VALUES_ARM);
        EXPECT_EQ(resource.planes[0].shape, (std::vector<int64_t>{64}));
        EXPECT_EQ(resource.planes[1].plane, VK_TENSOR_PLANE_SCALES_ARM);
        EXPECT_EQ(resource.planes[1].shape, (std::vector<int64_t>{2}));
        EXPECT_EQ(resource.planes[1].format, VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM);
    }
}

TEST(ScaledTensor, VgfRejectsAliasesAndUnsupportedBlocks) {
    TempFolder folder("sr_scaled_vgf_invalid");
    for (const auto alias : {ScaledVgfAlias::None, ScaledVgfAlias::Input, ScaledVgfAlias::Intermediate}) {
        auto builder = createScenarioBuilder();
        const uint32_t blockSize = alias == ScaledVgfAlias::None ? 16 : 32;
        VgfInfo info;
        info.src = loadVgfView(scaledVgf(folder, alias, blockSize).string());
        auto input = scaledInfo();
        input.blockScaling->blockShape = {blockSize};
        DispatchVgfData dispatch{builder->addVgf(info)};
        dispatch.bindings = {{0, 3, builder->addTensor(input), {}, vk::DescriptorType::eTensorARM}};
        builder->addDispatchVgf(std::move(dispatch));
        expectError([&] { builder->build(ScenarioOptions{}); },
                    alias == ScaledVgfAlias::None ? "block shape [32]" : "alias groups");
    }
}
} // namespace
#endif
