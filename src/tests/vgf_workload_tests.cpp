/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario_builder.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "compute.hpp"
#include "device_selection.hpp"
#include "glsl_compiler.hpp"
#include "scoped_dispatcher_hook.hpp"
#include "vgf_bindings.hpp"
#include "vgf_memory_plan.hpp"
#include "vgf_view.hpp"
#include "workload_bindings.hpp"
#include "workload_execution.hpp"

#include "vgf-utils/temp_folder.hpp"
#include "vgf/encoder.hpp"
#include "vgf/vulkan_helpers.generated.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace mlsdk::scenariorunner;
namespace vgf = mlsdk::vgflib;

std::shared_ptr<VgfView> writeVgf(TempFolder &folder, vgf::Encoder &encoder) {
    encoder.Finish();
    const auto path = folder.relative("workload.vgf").string();
    {
        std::ofstream stream(path, std::ios::binary);
        encoder.WriteTo(stream);
    }
    return std::make_shared<VgfView>(VgfView::createVgfView(path));
}

// Use ordinary 32-bit storage buffers so the test needs only compute support.
std::shared_ptr<VgfView> makeTwoSegmentVgf(TempFolder &folder, bool reuseModule = false,
                                           std::optional<vgf::AliasGroupId> aliasGroup = std::nullopt,
                                           bool unusedInput = false) {
    const std::string shader = R"(
#version 450
layout(local_size_x = 1) in;
layout(set = 1, binding = 4) readonly buffer Input { int inputValue; };
layout(set = 2, binding = 9) writeonly buffer Output { int outputValue; };
void main() { outputValue = inputValue OPERATION; }
)";
    const auto compile = [&](const std::string &operation) {
        auto source = shader;
        const std::string_view operationView = "OPERATION";
        source.replace(source.find(operationView), operationView.size(), operation);
        auto result = GlslCompiler::get().compile(source, ShaderStage::Compute);
        if (result.second.empty()) {
            throw std::runtime_error(result.first);
        }
        return result.second;
    };
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto add = encoder->AddModule(vgf::ModuleType::COMPUTE, "add", "main", compile("+ 1"));
    const auto second =
        reuseModule ? add : encoder->AddModule(vgf::ModuleType::COMPUTE, "multiply", "main", compile("* 2"));
    const auto descriptor = vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    const auto format = vgf::ToFormatType(VK_FORMAT_R32_SINT);
    // Deliberately put an internal resource before the public resources.
    const auto intermediate = encoder->AddIntermediateResource(descriptor, format, {1}, {}, aliasGroup);
    const auto input = encoder->AddInputResource(descriptor, format, {1}, {}, aliasGroup);
    const auto output = encoder->AddOutputResource(descriptor, format, {1}, {});
    if (aliasGroup) {
        // A second, larger peer ensures allocation planning visits every peer.
        encoder->AddIntermediateResource(descriptor, format, {16}, {}, aliasGroup);
    }
    const auto inputBinding = encoder->AddBindingSlot(4, input);
    const auto intermediateOutput = encoder->AddBindingSlot(9, intermediate);
    const auto intermediateInput = encoder->AddBindingSlot(4, intermediate);
    const auto outputBinding = encoder->AddBindingSlot(9, output);
    const auto reusedInput = encoder->AddBindingSlot(15, input);
    const auto firstInputSet = encoder->AddDescriptorSetInfo({inputBinding}, 1);
    const auto firstOutputSet = encoder->AddDescriptorSetInfo({intermediateOutput}, 2);
    const auto secondInputSet = encoder->AddDescriptorSetInfo({intermediateInput, reusedInput}, 1);
    const auto secondOutputSet = encoder->AddDescriptorSetInfo({outputBinding}, 2);
    // Interface IDs and names do not identify segment descriptors or public indices.
    std::vector<vgf::BindingSlotRef> interfaceInputs{encoder->AddBindingSlot(17, input)};
    std::vector<std::string> inputNames{"same_name"};
    if (unusedInput) {
        const auto unused = encoder->AddInputResource(descriptor, format, {1}, {}, aliasGroup);
        interfaceInputs.push_back(encoder->AddBindingSlot(99, unused));
        inputNames.emplace_back("unused");
        // This public resource is unused and absent from the model interface.
        encoder->AddOutputResource(descriptor, format, {1}, {});
    }
    std::vector<vgf::BindingSlotRef> interfaceOutputs{encoder->AddBindingSlot(29, output)};
    std::vector<std::string> outputNames{"same_name"};
    encoder->AddModelSequenceInputsOutputs(interfaceInputs, inputNames, interfaceOutputs, outputNames);
    const std::vector<vgf::GraphConstantBindingRef> constants;
    encoder->AddSegmentInfo(add, "first", {firstInputSet, firstOutputSet}, {inputBinding}, {intermediateOutput},
                            constants, {1, 1, 1});
    encoder->AddSegmentInfo(second, "second", {secondInputSet, secondOutputSet}, {intermediateInput, reusedInput},
                            {outputBinding}, constants, {1, 1, 1});
    return writeVgf(folder, *encoder);
}

TEST(VgfWorkload, ResolvesRepeatedModuleTargetsAndRetainsSource) {
    TempFolder folder("vgf_workload_targets");
    auto source = makeTwoSegmentVgf(folder, true);
    std::weak_ptr<const VgfView> retained = source;
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    source.reset();
    EXPECT_FALSE(retained.expired());
    ASSERT_EQ(retained.lock()->getModelInterface().inputs.size(), 1u);
    EXPECT_EQ(retained.lock()->getModelInterface().inputs[0].bindingSlot.mBinding, 17u);

    const auto targets = execution->executableTargets("add");
    ASSERT_EQ(targets.size(), 2u);
    EXPECT_EQ(targets[0].index(), 0u);
    EXPECT_EQ(targets[0].name(), "first");
    EXPECT_EQ(targets[1].index(), 1u);
    EXPECT_EQ(targets[1].name(), "second");
    EXPECT_THROW(execution->executableTargets("missing"), std::runtime_error);
    execution.reset();
    EXPECT_TRUE(retained.expired());
}

TEST(VgfWorkload, RecordsSegmentsInOrderWithProfiling) {
    TempFolder folder("vgf_workload_recording");
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const auto source = makeTwoSegmentVgf(folder);
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);

    DataManager resources;
    BufferInfo info;
    info.size = sizeof(int32_t);
    const BufferId input{0};
    const BufferId output{1};
    for (const auto id : {input, output}) {
        resources.createBuffer(id, info);
        auto &buffer = resources.getBufferMut(id);
        buffer.setup(context);
        buffer.allocateMemory(context);
        const int32_t value = id == input ? 3 : 0;
        buffer.fill(context, &value, sizeof(value));
    }

    const workload::VgfBindings adapter(*source, execution->workload(), resources,
                                        {{0, 29, output, std::nullopt, vk::DescriptorType::eStorageBuffer},
                                         {0, 17, input, std::nullopt, vk::DescriptorType::eStorageBuffer}});
    ASSERT_EQ(adapter.resources().size(), 2u);
    EXPECT_EQ(adapter.resources()[0].binding.resource, MemoryResourceId(input));
    EXPECT_EQ(adapter.resources()[1].binding.resource, MemoryResourceId(output));
    adapter.setResourceTilings(execution->session());
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
    EXPECT_TRUE(adapter.aliasMemoryRequirements(execution->session()).empty());
    auto bindings = execution->session().createBindingSet();
    adapter.bind(bindings);
    execution->prepare(bindings);

    Compute compute(context);
    uint32_t queries = 0;
    compute.registerVgfExecution(execution, "test_vgf", queries, true);
    ASSERT_EQ(queries, 4u);
    compute.setupQueryPool(queries);
    compute.submitAndWaitOnFence();

    const auto &buffer = resources.getBuffer(output);
    buffer.memoryManager()->downloadData(context, 0, sizeof(int32_t));
    int32_t result = 0;
    std::memcpy(&result, buffer.memoryManager()->mapStagingBufferMemory(0, sizeof(result)), sizeof(result));
    buffer.memoryManager()->unmapStagingBufferMemory();
    EXPECT_EQ(result, 8); // (3 + 1) * 2, with the intermediate supplied by workload-lib.

    const auto profile = compute.getRuntimeProfilingData();
    ASSERT_EQ(profile.commands.size(), 2u);
    EXPECT_EQ(profile.commands[0].name, "test_vgf/first");
    EXPECT_EQ(profile.commands[1].name, "test_vgf/second");
    EXPECT_EQ(profile.commands[0].type, "ComputeDispatch");
    EXPECT_EQ(profile.commands[1].type, "ComputeDispatch");
    EXPECT_EQ(profile.timestamps.size(), 4u);
}

class ImageBarrierRecorder {
  public:
    ImageBarrierRecorder(const vk::raii::Device &device, VkImage image)
        : image_(image), barrier_(device, &vk::raii::detail::DeviceDispatcher::vkCmdPipelineBarrier2, recordBarrier) {
        if (active_) {
            throw std::logic_error("An image barrier recorder is already active on this thread");
        }
        active_ = this;
    }

    ~ImageBarrierRecorder() { active_ = nullptr; }

    ImageBarrierRecorder(const ImageBarrierRecorder &) = delete;
    ImageBarrierRecorder &operator=(const ImageBarrierRecorder &) = delete;
    ImageBarrierRecorder(ImageBarrierRecorder &&) = delete;
    ImageBarrierRecorder &operator=(ImageBarrierRecorder &&) = delete;

    std::vector<std::pair<VkImageLayout, VkImageLayout>> transitions;

  private:
    static VKAPI_ATTR void VKAPI_CALL recordBarrier(VkCommandBuffer command, const VkDependencyInfo *dependency) {
        auto &self = *active_;
        for (uint32_t i = 0; i < dependency->imageMemoryBarrierCount; ++i) {
            const auto &barrier = dependency->pImageMemoryBarriers[i];
            if (barrier.image == self.image_) {
                self.transitions.emplace_back(barrier.oldLayout, barrier.newLayout);
            }
        }
        self.barrier_.original()(command, dependency);
    }

    inline static thread_local ImageBarrierRecorder *active_ = nullptr;
    VkImage image_;
    test::ScopedDispatcherHook<PFN_vkCmdPipelineBarrier2> barrier_;
};

TEST(VgfWorkload, RestoresImageBoundaryLayoutAcrossRuns) {
    TempFolder folder("vgf_image_boundary");
    const auto code = GlslCompiler::get().compile(R"(
#version 450
layout(local_size_x = 1) in;
layout(binding = 0) uniform sampler2D inputImage;
layout(binding = 1) writeonly buffer Output { float value; };
void main() { value = texelFetch(inputImage, ivec2(0), 0).r; }
)",
                                                  ShaderStage::Compute);
    ASSERT_TRUE(code.first.empty()) << code.first;
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto module = encoder->AddModule(vgf::ModuleType::COMPUTE, "sample", "main", code.second);
    const auto input =
        encoder->AddInputResource(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_FORMAT_R32_SFLOAT, {1, 1, 1}, {});
    const auto output = encoder->AddOutputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SFLOAT, {1}, {});
    const auto inputSlot = encoder->AddBindingSlot(0, input);
    const auto outputSlot = encoder->AddBindingSlot(1, output);
    encoder->AddModelSequenceInputsOutputs({inputSlot}, {"image"}, {outputSlot}, {"output"});
    encoder->AddSegmentInfo(module, "sample", {encoder->AddDescriptorSetInfo({inputSlot, outputSlot})}, {inputSlot},
                            {outputSlot}, std::vector<vgf::GraphConstantBindingRef>{}, {1, 1, 1});
    const auto source = writeVgf(folder, *encoder);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    DataManager resources;
    const ImageId imageId{0};
    ImageInfo info{};
    info.shape = {1, 1, 1, 1};
    info.format = info.targetFormat = vk::Format::eR32Sfloat;
    info.isSampled = true;
    info.mips = 1;
    resources.createImage(imageId, info);
    auto &image = resources.getImageMut(imageId);
    image.setup(context);
    image.allocateMemory(context);
    const BufferId outputId{0};
    resources.createBuffer(outputId, {"output", sizeof(float)});
    auto &buffer = resources.getBufferMut(outputId);
    buffer.setup(context);
    buffer.allocateMemory(context);
    const workload::VgfBindings adapter(*source, execution->workload(), resources,
                                        {{0, 0, imageId, std::nullopt, vk::DescriptorType::eCombinedImageSampler},
                                         {0, 1, outputId, std::nullopt, vk::DescriptorType::eStorageBuffer}});
    adapter.setResourceTilings(execution->session());
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
    auto bindings = execution->session().createBindingSet();
    adapter.bind(bindings);
    execution->prepare(bindings);

    ImageBarrierRecorder recorder(context.device(), image.image());
    Compute compute(context);
    uint32_t queries = 0;
    compute.registerVgfExecution(execution, "sample", queries, true);
    compute.setupQueryPool(queries);
    for (const float value : {3.0f, 7.0f}) {
        image.upload(context, {&value, sizeof(value), info.shape, info.format});
        image.transitionLayout(context, vk::ImageLayout::eGeneral);
        compute.reset();
        recorder.transitions.clear();
        compute.submitAndWaitOnFence();
        ASSERT_FALSE(recorder.transitions.empty());
        EXPECT_EQ(recorder.transitions.front().first, VK_IMAGE_LAYOUT_GENERAL);
        EXPECT_EQ(recorder.transitions.front().second, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        EXPECT_EQ(recorder.transitions.back().second, VK_IMAGE_LAYOUT_GENERAL);
        const auto result = buffer.download(context);
        ASSERT_EQ(result.data.size(), sizeof(float));
        float actual = 0;
        std::memcpy(&actual, result.data.data(), sizeof(actual));
        EXPECT_FLOAT_EQ(actual, value);
    }
}

TEST(VgfWorkload, ReportsFailedBufferBindingOperation) {
    TempFolder folder("vgf_buffer_binding_failure");
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const auto source = makeTwoSegmentVgf(folder);
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
    auto bindings = execution->session().createBindingSet();

    DataManager resources;
    const BufferId input{0};
    resources.createBuffer(input, BufferInfo{"input", sizeof(int32_t)});
    resources.getBufferMut(input).setup(context);
    const TypedBinding binding{0, 17, input, std::nullopt, vk::DescriptorType::eStorageBuffer};
    const workload::Bindings adapter(resources);

    // The descriptor matches, but the binding set rejects a view owned by another workload.
    const auto other = source->createWorkload();
    try {
        adapter.bind(bindings, other.resource(0), binding);
        FAIL() << "Expected a resource from another workload to be rejected";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("bindBuffer"), std::string::npos) << error.what();
    }
}

TEST(VgfWorkload, RetainsContextualExternalResourceValidation) {
    TempFolder folder("vgf_bindings_validation");
    const auto source = makeTwoSegmentVgf(folder);
    const auto workload = source->createWorkload();
    DataManager resources;
    resources.createBuffer(BufferId{0}, BufferInfo{"input", 4});
    resources.createBuffer(BufferId{1}, BufferInfo{"output", 4});
    resources.createBuffer(BufferId{2}, BufferInfo{"wrong_size", 8});
    const TypedBinding input{0, 17, BufferId{0}, std::nullopt, vk::DescriptorType::eStorageBuffer};
    const TypedBinding output{0, 29, BufferId{1}, std::nullopt, vk::DescriptorType::eStorageBuffer};
    auto wrongSize = input;
    wrongSize.resource = BufferId{2};
    try {
        const workload::VgfBindings bindings(*source, workload, resources, {wrongSize, output});
        FAIL() << "Expected VGF input size validation to fail";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("input idx 0 expects buffer size 4"), std::string::npos);
        EXPECT_NE(std::string(error.what()).find("wrong_size"), std::string::npos);
    }
}

TEST(VgfWorkload, BindsUnusedInterfaceResourcesAndSkipsUndeclaredResources) {
    for (const bool bindUnused : {false, true}) {
        SCOPED_TRACE(bindUnused);
        TempFolder folder("vgf_unused_interface");
        Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
        const auto source = makeTwoSegmentVgf(folder, false, std::nullopt, true);
        auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
        ASSERT_EQ(execution->workload().resourceCount(), 4u);
        DataManager resources;
        const BufferId input{0};
        const BufferId output{1};
        const BufferId unused{2};
        for (const auto id : {input, output, unused}) {
            resources.createBuffer(id, BufferInfo{"buffer", sizeof(int32_t)});
            auto &buffer = resources.getBufferMut(id);
            buffer.setup(context);
            buffer.allocateMemory(context);
            const int32_t value = id == input ? 3 : 101;
            buffer.fill(context, &value, sizeof(value));
        }
        const auto descriptor = vk::DescriptorType::eStorageBuffer;
        const TypedBinding inputBinding{0, 17, input, std::nullopt, descriptor};
        const TypedBinding outputBinding{0, 29, output, std::nullopt, descriptor};
        std::vector<TypedBinding> supplied{outputBinding, inputBinding};
        if (bindUnused) {
            supplied.push_back({0, 99, unused, std::nullopt, descriptor});
        }
        const workload::VgfBindings adapter(*source, execution->workload(), resources, supplied);
        ASSERT_EQ(adapter.resources().size(), bindUnused ? 3u : 2u);
        ASSERT_EQ(source->getModelInterface().inputs.size(), 2u);
        EXPECT_EQ(source->getModelInterface().inputs[1].bindingSlot.mBinding, 99u);
        EXPECT_EQ(source->getModelInterface().inputs[1].inputOutputIndex, 2u);
        if (bindUnused) {
            EXPECT_EQ(adapter.resources()[2].resource.index(), 2u);
            EXPECT_EQ(adapter.resources()[2].binding.resource, MemoryResourceId(unused));
        }
        adapter.setResourceTilings(execution->session());
        ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
        const workload::VgfBindings missingInput(*source, execution->workload(), resources, {outputBinding});
        auto incompleteBindings = execution->session().createBindingSet();
        missingInput.bind(incompleteBindings);
        EXPECT_THROW(execution->prepare(incompleteBindings), std::runtime_error);
        auto bindings = execution->session().createBindingSet();
        adapter.bind(bindings);
        execution->prepare(bindings);
        Compute compute(context);
        uint32_t queries = 0;
        compute.registerVgfExecution(execution, "test_vgf", queries, true);
        compute.submitAndWaitOnFence();
        for (const auto id : {output, unused}) {
            const auto result = resources.getBuffer(id).download(context);
            ASSERT_EQ(result.data.size(), sizeof(int32_t));
            int32_t value = 0;
            std::memcpy(&value, result.data.data(), sizeof(value));
            EXPECT_EQ(value, id == output ? 8 : 101);
        }
    }
}

TEST(VgfWorkload, QueriesEveryAliasPeerBeforeAllocatingAndBindsBackingMemory) {
    TempFolder folder("vgf_alias_requirements");
    const auto source = makeTwoSegmentVgf(folder, false, 17);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    DataManager resources;
    const BufferId input{0};
    const BufferId output{1};
    resources.createBuffer(input, BufferInfo{"input", 4});
    resources.createBuffer(output, BufferInfo{"output", 4});
    auto backing = std::make_shared<ResourceMemoryManager>();
    backing->markShared();
    resources.getBufferMut(input).setup(context, backing);
    resources.getBufferMut(output).setup(context);
    const auto descriptor = vk::DescriptorType::eStorageBuffer;
    const workload::VgfBindings adapter(
        *source, execution->workload(), resources,
        {{0, 17, input, std::nullopt, descriptor}, {0, 29, output, std::nullopt, descriptor}});
    ASSERT_EQ(adapter.resources().size(), 2u);
    EXPECT_EQ(adapter.resources()[0].aliasGroup, 17u);
    EXPECT_FALSE(adapter.resources()[1].aliasGroup.has_value());
    adapter.setResourceTilings(execution->session());
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);
    const auto requirements = adapter.aliasMemoryRequirements(execution->session());
    ASSERT_EQ(requirements.size(), 2u);
    EXPECT_FALSE(backing->isInitalized());
    for (const auto &entry : requirements) {
        EXPECT_EQ(entry.resource, MemoryResourceId(input));
        ASSERT_FALSE(entry.requirements.requiresDedicatedAllocation);
        EXPECT_GT(entry.requirements.memory.alignment, 0u);
        EXPECT_NE(entry.requirements.memory.memoryTypeBits, 0u);
        backing->updateMemSize(entry.requirements.memory.size);
        backing->updateMemType(entry.requirements.memory.memoryTypeBits);
    }
    EXPECT_GE(backing->getMemSize(), 16 * sizeof(int32_t));
    resources.getBufferMut(input).allocateMemory(context);
    resources.getBufferMut(output).allocateMemory(context);
    auto bindings = execution->session().createBindingSet();
    EXPECT_THROW(adapter.bind(bindings), std::invalid_argument);
    adapter.bind(bindings, [&](MemoryResourceId resource) {
        EXPECT_EQ(resource, MemoryResourceId(input));
        return mlsdk::workloadlib::BoundMemoryInfo{*backing->getDeviceMemory(), 0, backing->getMemSize()};
    });
    EXPECT_NO_THROW(execution->prepare(bindings));
}

TEST(VgfWorkload, RecordsAliasPeersAtCallerSelectedOffsets) {
    TempFolder folder("vgf_alias_offsets");
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const auto source = makeTwoSegmentVgf(folder, false, 17);
    auto execution = workload::Execution::fromVgf(std::make_shared<workload::Runtime>(context), source);
    ASSERT_EQ(execution->session().configure(), mlsdk::workloadlib::Status::Success);

    // Choose a nonzero region base compatible with both external and internal buffers.
    const vk::raii::Buffer probe(context.device(), vk::BufferCreateInfo({}, sizeof(int32_t),
                                                                        vk::BufferUsageFlagBits::eStorageBuffer |
                                                                            vk::BufferUsageFlagBits::eTransferSrc |
                                                                            vk::BufferUsageFlagBits::eTransferDst));
    auto base = probe.getMemoryRequirements().alignment;
    const auto inputResource = execution->workload().resource(0);
    for (uint32_t i = 0; i < inputResource.aliasPeerCount(); ++i) {
        base = std::lcm(base,
                        execution->session().aliasPeerMemoryRequirements(inputResource.aliasPeer(i)).memory.alignment);
    }
    DataManager resources;
    const BufferId input{0};
    const BufferId output{1};
    resources.createBuffer(input, BufferInfo{"input", sizeof(int32_t), base});
    resources.createBuffer(output, BufferInfo{"output", sizeof(int32_t)});
    auto backing = std::make_shared<ResourceMemoryManager>();
    backing->markShared();
    resources.getBufferMut(input).setup(context, backing);
    resources.getBufferMut(output).setup(context);
    const auto descriptor = vk::DescriptorType::eStorageBuffer;
    const workload::VgfBindings adapter(
        *source, execution->workload(), resources,
        {{0, 17, input, std::nullopt, descriptor}, {0, 29, output, std::nullopt, descriptor}});
    std::vector<workload::VgfBindings::AliasPeerPlacement> placements;
    workload::VgfMemoryPlan plan;
    // Buffer setup has already collected the external allocation requirements.
    auto nextOffset = base;
    for (const auto &entry : adapter.aliasMemoryRequirements(execution->session())) {
        ASSERT_FALSE(entry.requirements.requiresDedicatedAllocation);
        const auto alignment = entry.requirements.memory.alignment;
        nextOffset = ((nextOffset + alignment - 1) / alignment) * alignment;
        placements.push_back({entry.peer, nextOffset});
        plan.addAliasPeer(entry.requirements, base, nextOffset);
        nextOffset += entry.requirements.memory.size;
    }
    ASSERT_EQ(placements.size(), 2u);
    plan.apply(*backing);
    resources.getBufferMut(input).allocateMemory(context);
    resources.getBufferMut(output).allocateMemory(context);
    EXPECT_THROW(plan.apply(*backing), std::logic_error);
    const workload::VgfBindings::MemoryResolver memory = [&](MemoryResourceId resource) {
        EXPECT_EQ(resource, MemoryResourceId(input));
        return plan.backingRegion(*backing, base);
    };

    // Keep placement validation in WL rather than duplicating Vulkan rules in SR.
    auto invalid = execution->session().createBindingSet();
    auto outside = placements;
    outside[0].byteOffset = backing->getMemSize();
    adapter.bind(invalid, memory, outside);
    EXPECT_THROW(execution->session().prepare(invalid), std::runtime_error);
    auto bindings = execution->session().createBindingSet();
    adapter.bind(bindings, memory, placements);
    execution->prepare(bindings);
    Compute compute(context);
    uint32_t queries = 0;
    compute.registerVgfExecution(execution, "alias offsets", queries, true);
    for (const int32_t value : {3, 7}) {
        resources.getBufferMut(input).fill(context, &value, sizeof(value));
        compute.submitAndWaitOnFence();
        for (const auto id : {input, output}) {
            const auto result = resources.getBuffer(id).download(context);
            int32_t actual = 0;
            ASSERT_EQ(result.data.size(), sizeof(actual));
            std::memcpy(&actual, result.data.data(), sizeof(actual));
            EXPECT_EQ(actual, id == input ? value : (value + 1) * 2);
        }
    }
}

TEST(VgfWorkload, ScenarioMergesBufferAliasGroupsAcrossDispatches) {
    TempFolder folder("vgf_scenario_aliases");
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const vk::raii::Buffer probe(context.device(),
                                 vk::BufferCreateInfo({}, sizeof(int32_t), vk::BufferUsageFlagBits::eStorageBuffer));
    const auto base = std::max(vk::DeviceSize{128}, probe.getMemoryRequirements().alignment) * 16;
    auto builder = createScenarioBuilder();
    const auto input = builder->addBuffer({"input", sizeof(int32_t), base});
    const auto unused = builder->addBuffer({"unused", sizeof(int32_t), 2 * base});
    const auto firstSentinel = builder->addBuffer({"sentinel A", sizeof(int32_t), 3 * base});
    const auto secondSentinel = builder->addBuffer({"sentinel B", sizeof(int32_t), 4 * base});
    const auto a = builder->createMemoryGroup();
    const auto b = builder->createMemoryGroup();
    builder->addResourceToMemoryGroup(a, input);
    builder->addResourceToMemoryGroup(a, firstSentinel);
    builder->addResourceToMemoryGroup(b, unused);
    builder->addResourceToMemoryGroup(b, secondSentinel);
    VgfInfo info;
    info.src = makeTwoSegmentVgf(folder, false, 17, true);
    const auto vgf = builder->addVgf(info);
    std::vector<BufferId> outputs;
    for (int i = 0; i < 2; ++i) {
        const auto output = builder->addBuffer({"output", sizeof(int32_t)});
        outputs.push_back(output);
        DispatchVgfData dispatch(vgf);
        dispatch.bindings = {{0, 17, input, {}, vk::DescriptorType::eStorageBuffer},
                             {0, 29, output, {}, vk::DescriptorType::eStorageBuffer},
                             {0, 99, unused, {}, vk::DescriptorType::eStorageBuffer}};
        builder->addDispatchVgf(std::move(dispatch));
    }
    auto scenario = builder->build(ScenarioOptions{});
    const int32_t sentinel = 123;
    for (const auto id : {unused, firstSentinel, secondSentinel}) {
        scenario->upload(id, {reinterpret_cast<const std::byte *>(&sentinel), sizeof(sentinel)});
    }
    const auto read = [&](BufferId id) {
        const auto result = scenario->download(id);
        int32_t value = 0;
        EXPECT_EQ(result.data.size(), sizeof(value));
        std::memcpy(&value, result.data.data(), sizeof(value));
        return value;
    };
    for (const int32_t value : {3, 7}) {
        scenario->upload(input, {reinterpret_cast<const std::byte *>(&value), sizeof(value)});
        scenario->run(2, false);
        for (const auto output : outputs) {
            EXPECT_EQ(read(output), (value + 1) * 2);
        }
        EXPECT_EQ(read(input), value);
        for (const auto id : {unused, firstSentinel, secondSentinel}) {
            EXPECT_EQ(read(id), sentinel);
        }
    }
}

TEST(VgfWorkload, AppliesExternalTensorAndImageTilingsBeforeConfiguration) {
    TempFolder folder("vgf_resource_tilings");
    auto encoder = vgf::CreateEncoder(VK_HEADER_VERSION);
    const auto module = encoder->AddModule(vgf::ModuleType::COMPUTE, "placeholder", "main");
    const auto tensor = encoder->AddInputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_TENSOR_ARM),
                                                  vgf::ToFormatType(VK_FORMAT_R32_SINT), {1}, {});
    const auto image = encoder->AddOutputResource(vgf::ToDescriptorType(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                                                  vgf::ToFormatType(VK_FORMAT_R8G8B8A8_UNORM), {2, 2, 4}, {});
    const auto input = encoder->AddBindingSlot(4, tensor);
    const auto output = encoder->AddBindingSlot(9, image);
    const auto set = encoder->AddDescriptorSetInfo({input, output});
    encoder->AddModelSequenceInputsOutputs({input}, {"tensor"}, {output}, {"image"});
    encoder->AddSegmentInfo(module, "segment", {set}, {input}, {output}, std::vector<vgf::GraphConstantBindingRef>{},
                            {1, 1, 1});
    const auto source = writeVgf(folder, *encoder);
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    const auto runtime = std::make_shared<workload::Runtime>(context);
    auto execution = workload::Execution::fromVgf(runtime, source);
    DataManager resources;
    TensorInfo tensorInfo{"tensor", {1}, vk::Format::eR32Sint};
    tensorInfo.tiling = Tiling::Optimal;
    resources.createTensor(TensorId{0}, tensorInfo);
    ImageInfo imageInfo{};
    imageInfo.shape = {1, 2, 2, 1};
    imageInfo.format = imageInfo.targetFormat = vk::Format::eR8G8B8A8Unorm;
    imageInfo.isStorage = true;
    imageInfo.mips = 1;
    imageInfo.tiling = Tiling::Linear;
    resources.createImage(ImageId{0}, imageInfo);
    resources.getImageMut(ImageId{0}).setup(context);
    const workload::VgfBindings adapter(*source, execution->workload(), resources,
                                        {{0, 4, TensorId{0}, std::nullopt, vk::DescriptorType::eTensorARM},
                                         {0, 9, ImageId{0}, std::nullopt, vk::DescriptorType::eStorageImage}});
    // No tensor object or pipeline is needed to select session tilings.
    adapter.setResourceTilings(execution->session());
    EXPECT_EQ(execution->session().tensorTiling(execution->workload().resource(0)), vk::TensorTilingARM::eOptimal);
    EXPECT_EQ(execution->session().imageTiling(execution->workload().resource(1)), vk::ImageTiling::eLinear);
    auto foreign = workload::Execution::fromVgf(runtime, source);
    EXPECT_THROW(adapter.setResourceTilings(foreign->session()), std::invalid_argument);
}
} // namespace
