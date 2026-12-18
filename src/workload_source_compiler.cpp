/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_source_compiler.hpp"
#include "glsl_compiler.hpp"
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
#    include "hlsl_compiler.hpp"
#endif

#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace mlsdk::scenariorunner::workload {
namespace {
namespace wl = workloadlib;

wl::Status compile(void *, const wl::SourceCompileRequest &request, wl::SourceCompileOutput &output) noexcept {
    try {
        std::vector<std::string> directories;
        for (const auto &directory : request.includeDirs) {
            // DXC expects UTF-8, while glslang opens files using native narrow paths.
            directories.push_back(request.codeKind == wl::ModuleCodeKind::Hlsl ? directory.u8string()
                                                                               : directory.string());
        }
        std::pair<std::string, std::vector<uint32_t>> result;
        switch (request.codeKind) {
        case wl::ModuleCodeKind::Glsl:
            result = GlslCompiler::get().compile(std::string(request.source), ShaderStage::Compute,
                                                 std::string(request.buildOptions), directories,
                                                 std::string(request.entryPoint));
            break;
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
        case wl::ModuleCodeKind::Hlsl:
            result =
                HlslCompiler::get().compile(std::string(request.source), std::string(request.entryPoint),
                                            std::string(request.name), std::string(request.buildOptions), directories);
            break;
#endif
        default:
            return wl::Status::Unsupported;
        }
        output.diagnostics = std::move(result.first);
        output.spirv = std::move(result.second);
        return output.spirv.empty() ? wl::Status::CompilationFailed : wl::Status::Success;
    } catch (const std::exception &error) {
        output.spirv.clear();
        output.diagnostics = error.what();
        return wl::Status::CallbackFailed;
    } catch (...) {
        output.spirv.clear();
        output.diagnostics = "Unexpected source compiler failure";
        return wl::Status::CallbackFailed;
    }
}
} // namespace

workloadlib::SessionOptions withSourceCompiler(workloadlib::SessionOptions options) {
    if (!options.sourceCompiler.compile) {
        options.sourceCompiler = {compile, nullptr};
    }
    return options;
}
} // namespace mlsdk::scenariorunner::workload
