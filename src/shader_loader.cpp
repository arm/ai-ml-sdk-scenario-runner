/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shader_loader.hpp"

#include "glsl_compiler.hpp"
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
#    include "hlsl_compiler.hpp"
#endif
#include "logging.hpp"

#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>

namespace mlsdk::scenariorunner {

std::shared_ptr<const std::vector<uint32_t>> readShaderCode(const std::string &sourcePath,
                                                            const ShaderInfo &shaderInfo) {
    switch (shaderInfo.shaderType) {
    case ShaderType::SPIR_V: {
        std::ifstream shaderFile{sourcePath, std::ios::binary | std::ios::ate};
        if (!shaderFile.is_open()) {
            throw std::runtime_error("Cannot open SPIR-V shader file.");
        }
        shaderFile.exceptions(std::ios::badbit);

        std::streamsize codeSize = shaderFile.tellg();
        if (codeSize < 0) {
            throw std::runtime_error("Failed to get shader file size.");
        }
        if (codeSize % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) {
            throw std::runtime_error("SPIR-V shader file size must be a multiple of 4 bytes.");
        }
        shaderFile.seekg(0);
        auto code = std::make_shared<std::vector<uint32_t>>(static_cast<size_t>(codeSize) / sizeof(uint32_t), 0);
        shaderFile.read(reinterpret_cast<char *>(code->data()), codeSize);
        return code;
    }
    case ShaderType::GLSL: {
        std::ifstream shaderFile{sourcePath};
        if (!shaderFile.is_open()) {
            throw std::runtime_error("Cannot open GLSL shader file.");
        }
        shaderFile.exceptions(std::ios::badbit);
        std::string content((std::istreambuf_iterator<char>(shaderFile)), (std::istreambuf_iterator<char>()));
        auto spirv =
            GlslCompiler::get().compile(content, shaderInfo.stage, shaderInfo.buildOpts, shaderInfo.includeDirs);
        checkShaderCompilation(shaderInfo.debugName, spirv);
        return std::make_shared<const std::vector<uint32_t>>(std::move(spirv.second));
    }
    case ShaderType::HLSL: {
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
        std::ifstream shaderFile{sourcePath};
        if (!shaderFile.is_open()) {
            throw std::runtime_error("Cannot open HLSL shader file.");
        }
        shaderFile.exceptions(std::ios::badbit);
        std::string content((std::istreambuf_iterator<char>(shaderFile)), (std::istreambuf_iterator<char>()));
        auto spirv = HlslCompiler::get().compile(content, shaderInfo.entry, shaderInfo.debugName, shaderInfo.buildOpts,
                                                 shaderInfo.includeDirs);
        checkShaderCompilation(shaderInfo.debugName, spirv);
        return std::make_shared<const std::vector<uint32_t>>(std::move(spirv.second));
#else
        throw std::runtime_error("HLSL shaders are not supported on this platform.");
#endif
    }
    default:
        throw std::runtime_error("Unknown shader type");
    }
}

void checkShaderCompilation(const std::string &shaderName,
                            const std::pair<std::string, std::vector<uint32_t>> &result) {
    const auto &[log, spirv] = result;
    if (spirv.empty()) {
        throw std::runtime_error("Compilation error for shader " + shaderName + ": " + log);
    }
    if (!log.empty()) {
        logging::warning("Compiler diagnostics for shader " + shaderName + ": " + log);
    }
}

} // namespace mlsdk::scenariorunner
