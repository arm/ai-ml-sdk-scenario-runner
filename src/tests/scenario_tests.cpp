/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/resource_data.hpp"
#include "scenario_runner/scenario_builder.hpp"
#include "scenario_runner/scenario_json_factory.hpp"
#include "scenario_runner/scenario_options.hpp"
#include "scenario_runner/types.hpp"

#include "glsl_compiler.hpp"
#include "scenario_desc.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "vgf-utils/temp_folder.hpp"

using namespace mlsdk::scenariorunner;

namespace {
const std::string scenarioJson = R"(
        {
            "commands": [],
            "resources": [
                {
                    "buffer": {
                        "uid": "inBuffer",
                        "size": 4,
                        "shader_access": "readwrite"
                    }
                },
                {
                    "tensor": {
                        "uid": "inTensor",
                        "dims": [1, 2, 2, 1],
                        "format": "VK_FORMAT_R8_SINT",
                        "shader_access": "readwrite"
                    }
                }
            ]
        }
    )";

template <typename T> std::vector<std::byte> asBytes(const std::vector<T> &values) {
    std::vector<std::byte> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

std::unique_ptr<Scenario> makeScenarioFromJson(std::string_view json) {
    TempFolder tempFolder("scenario_json_factory_test");
    const auto scenarioPath = tempFolder.relative("scenario.json");
    std::ofstream(scenarioPath) << json;
    return ScenarioJsonFactory::make(scenarioPath);
}

} // namespace

TEST(ScenarioBuilder, BuildsScenarioWithRetainedTypedHandles) {
    std::unique_ptr<ScenarioBuilder> builder = createScenarioBuilder();
    const auto bufferId = builder->addBuffer(BufferInfo{"in_memory_buffer", 4, 0});

    std::unique_ptr<Scenario> scenario = builder->build(ScenarioOptions{});
    const std::vector<std::byte> payload{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    scenario->upload(bufferId, {payload.data(), payload.size()});
    scenario->run();

    EXPECT_EQ(scenario->download(bufferId).data, payload);
    EXPECT_THROW(builder->build(ScenarioOptions{}), std::runtime_error);
}

TEST(ScenarioSpec, ResolvesShaderIncludeDirectoriesFromScenarioDirectory) {
    constexpr std::string_view json = R"(
        {
            "commands": [],
            "resources": [
                {
                    "shader": {
                        "uid": "shader",
                        "src": "shader.comp",
                        "type": "GLSL",
                        "include_dirs": ["includes", "/shared/includes"]
                    }
                }
            ]
        }
    )";

    const std::filesystem::path workDir{"/scenario"};
    ScenarioSpec spec{std::string{json}, workDir};
    const auto &shader = static_cast<const ShaderDesc &>(*spec.resources.front());

    EXPECT_EQ(shader.includeDirs, (std::vector<std::string>{(workDir / "includes").string(), "/shared/includes"}));
}

TEST(Scenario, ScenarioSupportsVirtualDispatch) {
    std::unique_ptr<Scenario> api = makeScenarioFromJson(scenarioJson);

    const auto bufferId = api->getBufferId("inBuffer");
    const std::vector<std::byte> payload{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    api->upload(bufferId, {payload.data(), payload.size()});
    api->run();

    EXPECT_EQ(api->download(bufferId).data, payload);
    EXPECT_EQ(api->getTensorId("inTensor").value(), 0U);
}

TEST(ScenarioJsonFactory, ExecutesInitializedImageBarrier) {
    const std::string json = R"({
        "commands": [
            {
                "pipeline_barrier": {
                    "image_barrier_refs": ["imageBarrier"],
                    "memory_barrier_refs": [],
                    "buffer_barrier_refs": [],
                    "tensor_barrier_refs": []
                }
            }
        ],
        "resources": [
            {
                "image": {
                    "uid": "image",
                    "dims": [1, 2, 2, 1],
                    "format": "VK_FORMAT_R8_UINT",
                    "shader_access": "readwrite"
                }
            },
            {
                "image_barrier": {
                    "uid": "imageBarrier",
                    "src_access": "compute_shader_write",
                    "dst_access": "compute_shader_read",
                    "old_layout": "general",
                    "new_layout": "general",
                    "image_resource": "image"
                }
            }
        ]
    })";

    auto scenario = makeScenarioFromJson(json);

    // Initialization must establish eGeneral before this runtime barrier executes.
    ASSERT_NO_THROW(scenario->run());
}

TEST(ScenarioJsonFactory, BuiltScenarioOwnsJsonConstructionData) {
    auto api = []() { return makeScenarioFromJson(scenarioJson); }();

    const auto bufferId = api->getBufferId("inBuffer");
    const std::vector<std::byte> payload{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    api->upload(bufferId, {payload.data(), payload.size()});
    api->run();

    EXPECT_EQ(api->download(bufferId).data, payload);
}

TEST(ScenarioInMemoryTransfer, UploadsAndDownloadsByTypedIdAcrossRuns) {
    auto scenario = makeScenarioFromJson(scenarioJson);

    const auto bufferId = scenario->getBufferId("inBuffer");
    const auto tensorId = scenario->getTensorId("inTensor");

    std::vector<std::byte> firstBuffer{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    std::vector<std::byte> firstTensor{std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}};
    scenario->upload(bufferId, {firstBuffer.data(), firstBuffer.size()});
    scenario->upload(tensorId, {firstTensor.data(), firstTensor.size(), {1, 2, 2, 1}, vk::Format::eR8Sint});
    scenario->run();

    EXPECT_EQ(scenario->download(bufferId).data, firstBuffer);
    EXPECT_EQ(scenario->download(tensorId).data, firstTensor);

    std::vector<std::byte> secondBuffer{std::byte{9}, std::byte{10}, std::byte{11}, std::byte{12}};
    std::vector<std::byte> secondTensor{std::byte{13}, std::byte{14}, std::byte{15}, std::byte{16}};
    scenario->upload(bufferId, {secondBuffer.data(), secondBuffer.size()});
    scenario->upload(tensorId, {secondTensor.data(), secondTensor.size(), {1, 2, 2, 1}, vk::Format::eR8Sint});
    scenario->run();

    EXPECT_EQ(scenario->download(bufferId).data, secondBuffer);
    EXPECT_EQ(scenario->download(tensorId).data, secondTensor);
}

TEST(ScenarioInMemoryTransfer, InitializesResourcesWithoutSourcesThroughTypedUploadPath) {
    auto scenario = makeScenarioFromJson(scenarioJson);

    const auto buffer = scenario->download(scenario->getBufferId("inBuffer"));
    const auto tensor = scenario->download(scenario->getTensorId("inTensor"));

    EXPECT_EQ(buffer.data, std::vector<std::byte>(4));
    EXPECT_EQ(tensor.data, std::vector<std::byte>(4));
    EXPECT_EQ(tensor.shape, (std::vector<int64_t>{1, 2, 2, 1}));
    ASSERT_TRUE(tensor.format.has_value());
    EXPECT_EQ(tensor.format.value(), vk::Format::eR8Sint);
}

TEST(ScenarioInMemoryTransfer, RejectsNonPositiveRepeatCount) {
    auto scenario = makeScenarioFromJson(scenarioJson);

    try {
        scenario->run(0, false);
        FAIL() << "Expected std::invalid_argument";
    } catch (const std::invalid_argument &error) {
        EXPECT_STREQ(error.what(), "Scenario repeat count must be greater than zero; received 0.");
    }
}

TEST(ScenarioInMemoryTransfer, RejectsUnknownTypedIds) {
    auto scenario = makeScenarioFromJson(scenarioJson);

    const std::vector<char> data(4);
    const auto expectError = [](const auto &operation, const char *expectedMessage) {
        try {
            operation();
            FAIL() << "Expected std::runtime_error";
        } catch (const std::runtime_error &error) {
            EXPECT_STREQ(error.what(), expectedMessage);
        }
    };

    expectError([&] { scenario->upload(BufferId{1}, {data.data(), data.size()}); },
                "Scenario::upload: Buffer resource not found.");
    expectError([&] { scenario->upload(TensorId{1}, {data.data(), data.size(), {1, 2, 2, 1}, vk::Format::eR8Sint}); },
                "Scenario::upload: Tensor resource not found.");
    expectError([&] { static_cast<void>(scenario->download(BufferId{1})); },
                "Scenario::download: Buffer resource not found.");
    expectError([&] { static_cast<void>(scenario->download(TensorId{1})); },
                "Scenario::download: Tensor resource not found.");

    expectError([&] { static_cast<void>(scenario->getBufferId("missing")); },
                "Scenario::getBufferId: resource UID 'missing' not found.");
    expectError([&] { static_cast<void>(scenario->getTensorId("missing")); },
                "Scenario::getTensorId: resource UID 'missing' not found.");
    expectError([&] { static_cast<void>(scenario->getBufferId("inTensor")); },
                "Scenario::getBufferId: resource UID 'inTensor' does not identify a Buffer resource.");
    expectError([&] { static_cast<void>(scenario->getTensorId("inBuffer")); },
                "Scenario::getTensorId: resource UID 'inBuffer' does not identify a Tensor resource.");
}

TEST(Scenario, SupportsTensorUploadAndDownload) {
    auto api = makeScenarioFromJson(scenarioJson);

    const auto tensorId = api->getTensorId("inTensor");
    const std::vector<std::byte> payload{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    api->upload(tensorId, {payload.data(), payload.size(), {1, 2, 2, 1}, vk::Format::eR8Sint});

    const auto result = api->download(tensorId);
    EXPECT_EQ(result.data, payload);
    EXPECT_EQ(result.shape, (std::vector<int64_t>{1, 2, 2, 1}));
    ASSERT_TRUE(result.format.has_value());
    EXPECT_EQ(result.format.value(), vk::Format::eR8Sint);
}

TEST(Scenario, SupportsRepeatedUploadRunDownload) {
    auto api = makeScenarioFromJson(scenarioJson);
    const auto bufferId = api->getBufferId("inBuffer");

    const std::vector<std::byte> firstPayload{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    api->upload(bufferId, {firstPayload.data(), firstPayload.size()});
    api->run();
    EXPECT_EQ(api->download(bufferId).data, firstPayload);

    const std::vector<std::byte> secondPayload{std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}};
    api->upload(bufferId, {secondPayload.data(), secondPayload.size()});
    api->run();
    EXPECT_EQ(api->download(bufferId).data, secondPayload);
}

TEST(Scenario, ExecutesChainedComputeCommandsWithDifferentInputsAcrossRuns) {
    constexpr std::string_view shaderSource = R"(
        #version 450
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(set = 0, binding = 0) readonly buffer Input { uint values[]; } inputBuffer;
        layout(set = 0, binding = 1) writeonly buffer Output { uint values[]; } outputBuffer;
        void main() {
            outputBuffer.values[gl_GlobalInvocationID.x] = inputBuffer.values[gl_GlobalInvocationID.x] + 1;
        }
    )";

    auto spirv = GlslCompiler::get().compile(std::string{shaderSource}, ShaderStage::Compute);
    ASSERT_TRUE(spirv.first.empty()) << spirv.first;

    std::unique_ptr<ScenarioBuilder> builder = createScenarioBuilder();

    ShaderInfo shaderInfo{};
    shaderInfo.debugName = "increment";
    shaderInfo.entry = "main";
    shaderInfo.src = std::make_shared<const std::vector<uint32_t>>(std::move(spirv.second));
    shaderInfo.shaderType = ShaderType::SPIR_V;
    shaderInfo.stage = ShaderStage::Compute;
    const auto shaderId = builder->addShader(shaderInfo);
    const auto inputId = builder->addBuffer(BufferInfo{"input", 16, 0});
    const auto outputId = builder->addBuffer(BufferInfo{"output", 16, 0});

    DispatchComputeData dispatch{shaderId};
    dispatch.debugName = "increment";
    dispatch.bindings = {{0, 0, inputId, std::nullopt, vk::DescriptorType::eStorageBuffer},
                         {0, 1, outputId, std::nullopt, vk::DescriptorType::eStorageBuffer}};
    dispatch.computeDispatch.gwcx = 4;
    dispatch.computeDispatch.profileName = dispatch.debugName;
    builder->addDispatchCompute(std::move(dispatch));

    DispatchComputeData secondDispatch{shaderId};
    secondDispatch.debugName = "increment again";
    secondDispatch.bindings = {{0, 0, outputId, std::nullopt, vk::DescriptorType::eStorageBuffer},
                               {0, 1, outputId, std::nullopt, vk::DescriptorType::eStorageBuffer}};
    secondDispatch.computeDispatch = {4, 1, 1, secondDispatch.debugName};
    builder->addDispatchCompute(std::move(secondDispatch));

    std::unique_ptr<Scenario> api = builder->build(ScenarioOptions{});

    const auto firstInput = asBytes(std::vector<uint32_t>{1, 2, 3, 4});
    api->upload(inputId, {firstInput.data(), firstInput.size()});
    api->run();
    EXPECT_EQ(api->download(outputId).data, asBytes(std::vector<uint32_t>{3, 4, 5, 6}));

    const auto secondInput = asBytes(std::vector<uint32_t>{10, 20, 30, 40});
    api->upload(inputId, {secondInput.data(), secondInput.size()});
    api->run();
    EXPECT_EQ(api->download(outputId).data, asBytes(std::vector<uint32_t>{12, 22, 32, 42}));
}

TEST(Scenario, RejectsUnknownTypedIds) {
    auto api = makeScenarioFromJson(scenarioJson);
    const std::vector<char> payload(4);

    EXPECT_THROW(api->upload(BufferId{1}, {payload.data(), payload.size()}), std::runtime_error);
    EXPECT_THROW(api->upload(TensorId{1}, {payload.data(), payload.size(), {1, 2, 2, 1}, vk::Format::eR8Sint}),
                 std::runtime_error);
    EXPECT_THROW(api->upload(ImageId{0}, {}), std::runtime_error);
    EXPECT_THROW(static_cast<void>(api->download(BufferId{1})), std::runtime_error);
    EXPECT_THROW(static_cast<void>(api->download(TensorId{1})), std::runtime_error);
    EXPECT_THROW(static_cast<void>(api->download(ImageId{0})), std::runtime_error);
}

TEST(Scenario, OptimalTensorImageAliasesAlternateAcrossDispatchesAndRepeatedRuns) {
    auto builder = createScenarioBuilder();
    const auto addShader = [&](const std::string &source) {
        auto spirv = GlslCompiler::get().compile(source, ShaderStage::Compute);
        EXPECT_TRUE(spirv.first.empty()) << spirv.first;
        ShaderInfo info{};
        info.debugName = "alias_increment";
        info.entry = "main";
        info.src = std::make_shared<const std::vector<uint32_t>>(std::move(spirv.second));
        info.shaderType = ShaderType::SPIR_V;
        info.stage = ShaderStage::Compute;
        return builder->addShader(info);
    };
    const auto tensorShader = addShader(R"(
        #version 450
        #extension GL_ARM_tensors : require
        layout(local_size_x = 1, local_size_y = 1) in;
        layout(set = 0, binding = 0) uniform tensorARM<uint, 4> data;
        void main() {
            uint coords[4] = uint[](0, gl_GlobalInvocationID.y, gl_GlobalInvocationID.x, 0);
            uint value;
            tensorReadARM(data, coords, value);
            tensorWriteARM(data, coords, value + 1);
        }
    )");
    const auto imageShader = addShader(R"(
        #version 450
        layout(local_size_x = 1, local_size_y = 1) in;
        layout(set = 0, binding = 0, r32ui) uniform uimage2D data;
        void main() {
            ivec2 coords = ivec2(gl_GlobalInvocationID.xy);
            imageStore(data, coords, imageLoad(data, coords) + uvec4(1));
        }
    )");
    TensorInfo tensorInfo{"alias_tensor", {1, 2, 64, 1}, vk::Format::eR32Uint};
    tensorInfo.tiling = Tiling::Optimal;
    const auto tensorId = builder->addTensor(tensorInfo);
    ImageInfo imageInfo{};
    imageInfo.debugName = "alias_image";
    imageInfo.shape = {1, 64, 2, 1};
    imageInfo.format = imageInfo.targetFormat = vk::Format::eR32Uint;
    imageInfo.tiling = Tiling::Optimal;
    imageInfo.isStorage = true;
    imageInfo.mips = 1;
    const auto imageId = builder->addImage(imageInfo);
    const auto group = builder->createMemoryGroup();
    builder->addResourceToMemoryGroup(group, tensorId);
    builder->addResourceToMemoryGroup(group, imageId);
    for (const bool useImage : {false, true, false}) {
        DispatchComputeData dispatch{useImage ? imageShader : tensorShader};
        dispatch.bindings = {{0, 0, useImage ? MemoryResourceId{imageId} : MemoryResourceId{tensorId}, std::nullopt,
                              useImage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eTensorARM}};
        dispatch.computeDispatch.gwcx = 64;
        dispatch.computeDispatch.gwcy = 2;
        builder->addDispatchCompute(std::move(dispatch));
    }
    auto scenario = builder->build(ScenarioOptions{});
    std::vector<uint32_t> values(128, 7);
    auto payload = asBytes(values);
    scenario->upload(tensorId, {payload.data(), payload.size(), tensorInfo.shape, tensorInfo.format});
    EXPECT_EQ(scenario->download(imageId).data, payload);
    for (unsigned run = 0; run < 2; ++run) {
        scenario->run();
        for (auto &value : values) {
            value += 3;
        }
        payload = asBytes(values);
        EXPECT_EQ(scenario->download(tensorId).data, payload);
        EXPECT_EQ(scenario->download(imageId).data, payload);
    }
}
