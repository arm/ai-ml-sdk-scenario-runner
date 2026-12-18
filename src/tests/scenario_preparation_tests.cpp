/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_preparation.hpp"

#include "glsl_compiler.hpp"
#include "scenario_build_data.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "vgf-utils/temp_folder.hpp"
#include "vgf/encoder.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace mlsdk::scenariorunner;
namespace vgflib = mlsdk::vgflib;

namespace {

std::string glslSource(bool pushConstant16, ShaderStage stage = ShaderStage::Compute) {
    const auto *const pushType = pushConstant16 ? "float16_t" : "float";
    std::string source = "#version 450\n#extension GL_EXT_shader_16bit_storage : require\n";
    source += std::string("layout(push_constant) uniform Push { ") + pushType + " value; } pc;\n";
    switch (stage) {
    case ShaderStage::Vertex:
        source += "void main() { gl_Position = vec4(float(pc.value)); }\n";
        break;
    case ShaderStage::Fragment:
        source += "layout(location = 0) out vec4 color;\nvoid main() { color = vec4(float(pc.value)); }\n";
        break;
    default:
        source += "layout(local_size_x = 1) in;\n"
                  "layout(set = 0, binding = 0) buffer Output { float value; } outputData;\n"
                  "void main() { outputData.value = float(pc.value); }\n";
        break;
    }
    return source;
}

ShaderInfo makeShader(bool pushConstant16, ShaderStage stage = ShaderStage::Compute) {
    auto [log, code] = GlslCompiler::get().compile(glslSource(pushConstant16, stage), stage);
    if (!log.empty() || code.empty()) {
        throw std::runtime_error("Could not compile preparation test shader: " + log);
    }
    ShaderInfo shader;
    shader.debugName = pushConstant16 ? "push16_shader" : "push32_shader";
    shader.entry = "main";
    shader.shaderType = ShaderType::GLSL;
    shader.stage = stage;
    shader.src = std::make_shared<const std::vector<uint32_t>>(std::move(code));
    return shader;
}

std::shared_ptr<VgfView> makeVgf(TempFolder &folder,
                                 const std::function<vgflib::ModuleRef(vgflib::Encoder &)> &addModule) {
    auto encoder = vgflib::CreateEncoder(123);
    const auto module = addModule(*encoder);
    encoder->AddModelSequenceInputsOutputs({}, {}, {}, {});
    encoder->AddSegmentInfo(module, "test_segment", {}, {}, {}, std::vector<vgflib::GraphConstantBindingRef>{},
                            {1, 1, 1});
    encoder->Finish();
    const auto path = folder.relative("preparation.vgf");
    {
        std::ofstream output(path, std::ios::binary);
        encoder->WriteTo(output);
    }
    return std::make_shared<VgfView>(VgfView::createVgfView(path.string()));
}

ShaderInfo replacementShader() {
    auto shader = makeShader(false);
    shader.debugName = "replacement";
    shader.pushConstantsSize = 4;
    shader.specializationConstants = {{5, {4}}};
    return shader;
}

ShaderInfo prepareVgfShader(VgfInfo vgf, const std::vector<std::pair<std::string, ShaderInfo>> &substitutions,
                            bool embedded = true) {
    TempFolder folder("scenario_preparation");
    vgf.src = makeVgf(folder, [&](vgflib::Encoder &encoder) {
        if (embedded) {
            return encoder.AddModule(vgflib::ModuleType::COMPUTE, "module", "main", *makeShader(false).src);
        }
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "module", "main");
    });

    detail::ScenarioBuildData data;
    DispatchVgfData dispatch{data.resources.addVgf(std::move(vgf))};
    for (const auto &[target, shader] : substitutions) {
        dispatch.shaderSubstitutions.push_back({data.resources.addShader(shader), target});
    }
    data.commands.emplace_back(std::move(dispatch));
    return prepareScenario(data, {}).vgfShaders.at(0).at(0).shader;
}

VgfId addVgf(detail::ScenarioBuildData &data, std::shared_ptr<const VgfView> view) {
    VgfInfo vgf;
    vgf.debugName = "test_vgf";
    vgf.src = std::move(view);
    return data.resources.addVgf(std::move(vgf));
}

TEST(ScenarioPreparation, UnusedResourcesAreNotCompiled) {
    TempFolder folder("scenario_preparation");
    const auto view = makeVgf(folder, [](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "unused_glsl", "main", vgflib::ShaderType::GLSL,
                                 "this is not GLSL");
    });
    detail::ScenarioBuildData data;
    addVgf(data, view);
    data.resources.addShader(makeShader(true));
    data.commands.emplace_back(DispatchComputeData{data.resources.addShader(makeShader(false))});

    EXPECT_NO_THROW(prepareScenario(data, {}));
}

TEST(ScenarioPreparation, EmbeddedSpirvUsesOriginalStorage) {
    TempFolder folder("scenario_preparation");
    const auto shader = makeShader(true);
    const auto view = makeVgf(folder, [&](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "embedded_shader", "main", *shader.src);
    });
    detail::ScenarioBuildData data;
    data.commands.emplace_back(DispatchVgfData{addVgf(data, view)});

    const auto prepared = prepareScenario(data, {});

    const auto &selected = prepared.vgfShaders.at(0).at(0);
    EXPECT_EQ(selected.code().data(), view->getSPVModuleCode(0).data());
    EXPECT_TRUE(prepared.compilationCounters.empty());
}

TEST(ScenarioPreparation, EmbeddedGlslIsCompiledOnceForRepeatedDispatchesWithoutChangingView) {
    TempFolder folder("scenario_preparation");
    const auto source = glslSource(true);
    const auto view = makeVgf(folder, [&](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "embedded_shader", "main", vgflib::ShaderType::GLSL,
                                 source);
    });
    detail::ScenarioBuildData data;
    const auto id = addVgf(data, view);
    data.commands.emplace_back(DispatchVgfData{id});
    data.commands.emplace_back(DispatchVgfData{id});

    const auto prepared = prepareScenario(data, {});

    const auto first = prepared.vgfShaders.at(0).at(0).code();
    const auto second = prepared.vgfShaders.at(1).at(0).code();
    ASSERT_FALSE(first.empty());
    EXPECT_EQ(first.data(), second.data());
    EXPECT_FALSE(view->hasSPVModule(0));
    EXPECT_EQ(view->getGLSLModuleCode(0), source);
    ASSERT_EQ(prepared.compilationCounters.size(), 1u);
    const auto &counter = prepared.compilationCounters.front();
    EXPECT_EQ(counter.getName(), "Compile Shader: embedded_shader");
    EXPECT_EQ(counter.getCategory(), "Pipeline Setup");
    EXPECT_TRUE(counter.isPartOfTimeToInference());
    EXPECT_GT(counter.getElapsedTime(), 0);
}

TEST(ScenarioPreparation, EmbeddedHlslRespectsBuildSupport) {
    TempFolder folder("scenario_preparation");
    const auto view = makeVgf(folder, [](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "hlsl_shader", "main", vgflib::ShaderType::HLSL, R"(
            #warning embedded HLSL warning
            struct Push { float16_t value; };
            [[vk::push_constant]] Push pc;
            RWStructuredBuffer<float> outputData : register(u0);
            [numthreads(1, 1, 1)]
            void main() { outputData[0] = float(pc.value); }
        )");
    });
    detail::ScenarioBuildData data;
    data.commands.emplace_back(DispatchVgfData{addVgf(data, view)});

#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
    const auto prepared = prepareScenario(data, {});
    EXPECT_FALSE(prepared.vgfShaders.at(0).at(0).code().empty());
#else
    EXPECT_THROW(prepareScenario(data, {}), std::runtime_error);
#endif
}

TEST(ScenarioPreparation, UsesShaderDefaultsWithoutMatchingSettings) {
    const auto shader = prepareVgfShader({}, {{"other", ShaderInfo{}}});
    EXPECT_EQ(shader.debugName, "module");
    EXPECT_EQ(shader.entry, "main");
    EXPECT_EQ(shader.pushConstantsSize, 0u);
    EXPECT_TRUE(shader.specializationConstants.empty());
    EXPECT_FALSE(shader.src);
}

TEST(ScenarioPreparation, SelectsFirstSubstitutionAndRetainsItsSettings) {
    auto replacement = replacementShader();
    replacement.entry = "different_entry";
    const auto shader = prepareVgfShader({}, {{"module", replacement}, {"module", ShaderInfo{}}}, false);
    EXPECT_EQ(shader.src, replacement.src);
    EXPECT_EQ(shader.entry, "different_entry");
    EXPECT_EQ(shader.debugName, "replacement");
    EXPECT_EQ(shader.pushConstantsSize, 4u);
    ASSERT_EQ(shader.specializationConstants.size(), 1u);
    EXPECT_EQ(shader.specializationConstants[0].id, 5);
    EXPECT_EQ(shader.specializationConstants[0].value.i, 4);
}

TEST(ScenarioPreparation, AppliesVgfOverridesUsingFirstMatchingTarget) {
    VgfInfo vgf;
    vgf.pushConstantsSize = 8;
    vgf.specializationConstantMaps = {{{{5, {42}}}, "other"}, {{{5, {5}}}, "module"}, {{{5, {99}}}, "module"}};
    const auto shader = prepareVgfShader(vgf, {{"module", replacementShader()}});
    EXPECT_EQ(shader.pushConstantsSize, 8u);
    ASSERT_EQ(shader.specializationConstants.size(), 1u);
    EXPECT_EQ(shader.specializationConstants[0].value.i, 5);
}

TEST(ScenarioPreparation, EmptySpecializationOverrideClearsSubstitutionSettings) {
    VgfInfo vgf;
    vgf.specializationConstantMaps = {{{}, "module"}};
    const auto shader = prepareVgfShader(vgf, {{"module", replacementShader()}});
    EXPECT_TRUE(shader.specializationConstants.empty());
    // Zero in VgfInfo means no size override; retain the replacement's range.
    EXPECT_EQ(shader.pushConstantsSize, 4u);
}

TEST(ScenarioPreparation, RejectsMissingModuleAndEmptySubstitutionCode) {
    EXPECT_THROW(prepareVgfShader({}, {}, false), std::runtime_error);
    ShaderInfo shader;
    EXPECT_THROW(prepareVgfShader({}, {{"module", shader}}), std::runtime_error);
    shader.src = std::make_shared<const std::vector<uint32_t>>();
    EXPECT_THROW(prepareVgfShader({}, {{"module", shader}}), std::runtime_error);
}

TEST(ScenarioPreparation, SubstitutionUsesReplacementStorage) {
    TempFolder folder("scenario_preparation");
    const auto view = makeVgf(folder, [](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "embedded_shader", "main", vgflib::ShaderType::GLSL,
                                 glslSource(true));
    });
    detail::ScenarioBuildData data;
    const auto shader = makeShader(false);
    const auto shaderId = data.resources.addShader(shader);
    DispatchVgfData dispatch{addVgf(data, view)};
    dispatch.shaderSubstitutions = {{shaderId, "embedded_shader"}};
    data.commands.emplace_back(std::move(dispatch));

    const auto prepared = prepareScenario(data, {});

    const auto &selected = prepared.vgfShaders.at(0).at(0);
    EXPECT_EQ(selected.code().data(), shader.src->data());
    EXPECT_TRUE(prepared.compilationCounters.empty());
}

TEST(ScenarioPreparation, RepeatedDispatchesRespectDistinctSubstitutionsWithTheSameName) {
    TempFolder folder("scenario_preparation");
    const auto view = makeVgf(folder, [](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "embedded_shader", "main", vgflib::ShaderType::GLSL,
                                 glslSource(false));
    });
    detail::ScenarioBuildData data;
    const auto id = addVgf(data, view);
    const auto push32 = makeShader(false);
    auto push16 = makeShader(true);
    push16.debugName = push32.debugName;
    data.commands.emplace_back(DispatchVgfData{id});
    DispatchVgfData first{id};
    first.shaderSubstitutions = {{data.resources.addShader(push32), "embedded_shader"}};
    DispatchVgfData second{id};
    second.shaderSubstitutions = {{data.resources.addShader(push16), "embedded_shader"}};
    data.commands.emplace_back(first);
    data.commands.emplace_back(second);
    data.commands.emplace_back(first);

    const auto prepared = prepareScenario(data, {});

    EXPECT_NE(prepared.vgfShaders.at(0).at(0).code().data(), push32.src->data());
    EXPECT_EQ(prepared.vgfShaders.at(1).at(0).code().data(), push32.src->data());
    EXPECT_EQ(prepared.vgfShaders.at(2).at(0).code().data(), push16.src->data());
    EXPECT_EQ(prepared.vgfShaders.at(3).at(0).code().data(), push32.src->data());
}

TEST(ScenarioPreparation, SubstitutionDoesNotCompileReplacedInvalidSource) {
    TempFolder folder("scenario_preparation");
    const auto view = makeVgf(folder, [](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "replaced_shader", "main", vgflib::ShaderType::GLSL,
                                 "this is not GLSL");
    });
    detail::ScenarioBuildData data;
    DispatchVgfData dispatch{addVgf(data, view)};
    dispatch.shaderSubstitutions = {{data.resources.addShader(makeShader(false)), "replaced_shader"}};
    data.commands.emplace_back(std::move(dispatch));

    EXPECT_NO_THROW(prepareScenario(data, {}));
}

TEST(ScenarioPreparation, UsesShapeInferenceOverride) {
    TempFolder folder("scenario_preparation");
    const auto original = makeShader(false);
    const auto shaped = makeShader(true);
    const auto view = makeVgf(folder, [&](vgflib::Encoder &encoder) {
        return encoder.AddModule(vgflib::ModuleType::COMPUTE, "shaped_module", "main", *original.src);
    });
    view->setSPVModuleCode(0, *shaped.src);
    detail::ScenarioBuildData data;
    data.commands.emplace_back(DispatchVgfData{addVgf(data, view)});

    const auto prepared = prepareScenario(data, {});

    EXPECT_EQ(prepared.vgfShaders.at(0).at(0).code().data(), view->getSPVModuleCode(0).data());
    const auto requirements = detail::getDeviceRequirements(data, {});
    EXPECT_EQ(prepared.requirements.capabilities, requirements.capabilities);
    EXPECT_EQ(prepared.requirements.queueFlags, requirements.queueFlags);
}

} // namespace
