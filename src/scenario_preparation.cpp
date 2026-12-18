/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_preparation.hpp"

#include "glsl_compiler.hpp"
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
#    include "hlsl_compiler.hpp"
#endif
#include "logging.hpp"
#include "resource_manager.hpp"
#include "scenario_build_data.hpp"
#include "shader_loader.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace mlsdk::scenariorunner {
namespace {

const ShaderInfo *substitutionShader(const DispatchVgfData &dispatch, const ResourceManager &resources,
                                     std::string_view moduleName) {
    const auto substitution = std::find_if(dispatch.shaderSubstitutions.begin(), dispatch.shaderSubstitutions.end(),
                                           [&](const auto &candidate) { return candidate.target == moduleName; });
    return substitution == dispatch.shaderSubstitutions.end() ? nullptr : &resources.get(substitution->shader);
}

void applyGraphResourceShaderMetadata(ShaderInfo &shader, const VgfInfo &vgf, std::string_view moduleName) {
    if (vgf.pushConstantsSize > 0) {
        shader.pushConstantsSize = vgf.pushConstantsSize;
    }
    const auto map = std::find_if(vgf.specializationConstantMaps.begin(), vgf.specializationConstantMaps.end(),
                                  [&](const auto &candidate) { return candidate.shaderTarget == moduleName; });
    if (map != vgf.specializationConstantMaps.end()) {
        shader.specializationConstants = map->specializationConstants;
    }
}

// Only substitutions supply shader code here. Embedded code is resolved during preparation.
ShaderInfo resolveVgfShaderConfiguration(const VgfInfo &vgf, const DispatchVgfData &dispatch,
                                         const ResourceManager &resources, std::string_view moduleName,
                                         std::string_view entryPoint, bool hasEmbeddedCode) {
    ShaderInfo shader;
    shader.debugName = moduleName;
    shader.entry = entryPoint;
    shader.shaderType = ShaderType::SPIR_V;
    shader.stage = ShaderStage::Compute;
    if (const auto *substitution = substitutionShader(dispatch, resources, moduleName)) {
        shader = *substitution;
        if (!shader.src || shader.src->empty()) {
            throw std::runtime_error("VGF shader substitution has no SPIR-V code: " + shader.debugName);
        }
    } else if (!hasEmbeddedCode) {
        throw std::runtime_error("No shader code present and no shader substitution defined for module '" +
                                 std::string(moduleName) + "'.");
    }
    applyGraphResourceShaderMetadata(shader, vgf, moduleName);
    return shader;
}

std::shared_ptr<const std::vector<uint32_t>> compileEmbeddedShader(const VgfView &view, uint32_t segmentIndex,
                                                                   const ShaderInfo &shader) {
    std::pair<std::string, std::vector<uint32_t>> compiled;
    if (view.hasGLSLModule(segmentIndex)) {
        compiled = GlslCompiler::get().compile(view.getGLSLModuleCode(segmentIndex), shader.stage);
    } else if (view.hasHLSLModule(segmentIndex)) {
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
        compiled = HlslCompiler::get().compile(view.getHLSLModuleCode(segmentIndex), shader.entry, shader.debugName);
#else
        throw std::runtime_error("HLSL shaders are not supported on this platform.");
#endif
    } else {
        throw std::runtime_error("No shader module present and no shader substitution defined: " + shader.debugName);
    }
    if (!compiled.first.empty()) {
        throwShaderCompilationError(shader.debugName, compiled.first);
    }
    return std::make_shared<const std::vector<uint32_t>>(std::move(compiled.second));
}
} // namespace

vgflib::DataView<uint32_t> PreparedVgfShader::code() const {
    if (shader.src) {
        return {shader.src->data(), shader.src->size()};
    }
    if (vgf) {
        return vgf->getSPVModuleCode(segmentIndex);
    }
    return {nullptr, 0};
}

PreparedScenario prepareScenario(const detail::ScenarioBuildData &buildData, const ScenarioOptions &options) {
    PreparedScenario result;
    result.requirements = detail::getDeviceRequirements(buildData, options);
    result.vgfShaders.resize(buildData.commands.size());
    std::unordered_map<VgfId, std::map<uint32_t, std::shared_ptr<const std::vector<uint32_t>>>> embeddedShaders;

    for (size_t commandIndex = 0; commandIndex < buildData.commands.size(); ++commandIndex) {
        const auto *dispatch = std::get_if<DispatchVgfData>(&buildData.commands[commandIndex]);
        if (!dispatch) {
            continue;
        }
        const auto &info = buildData.resources.get(dispatch->vgf);
        if (!info.src) {
            throw std::runtime_error("VGF resource missing src: " + info.debugName);
        }
        const auto &view = *info.src;
        for (uint32_t index = 0; index < view.getNumSegments(); ++index) {
            if (view.getSegmentType(index) != ModuleType::SHADER) {
                continue;
            }
            const bool embedded = view.hasSPVModule(index) || view.hasGLSLModule(index) || view.hasHLSLModule(index);
            auto shader = resolveVgfShaderConfiguration(info, *dispatch, buildData.resources, view.getModuleName(index),
                                                        view.getModuleEntryPoint(index), embedded);
            PreparedVgfShader prepared{std::move(shader), info.src, index};
            if (prepared.shader.src) {
                if (embedded) {
                    logging::warning("Performing shader substitution despite shader module containing code");
                }
            } else if (!view.hasSPVModule(index)) {
                auto &cache = embeddedShaders[dispatch->vgf];
                auto cached = cache.find(index);
                if (cached == cache.end()) {
                    PerfCounterGuard guard(result.compilationCounters, "Compile Shader: " + prepared.shader.debugName,
                                           "Pipeline Setup");
                    cached = cache.emplace(index, compileEmbeddedShader(view, index, prepared.shader)).first;
                }
                prepared.shader.src = cached->second;
            }
            result.vgfShaders[commandIndex].emplace(index, std::move(prepared));
        }
    }
    return result;
}

} // namespace mlsdk::scenariorunner
