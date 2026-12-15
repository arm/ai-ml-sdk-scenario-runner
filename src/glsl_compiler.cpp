/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "glsl_compiler.hpp"
#include "shader_definitions.hpp"

#include <SPIRV/GlslangToSpv.h>
#include <StandAlone/DirStackFileIncluder.h>
#include <glslang/Public/ShaderLang.h>

#include <cstring>
#include <fstream>

extern const TBuiltInResource *GetDefaultResources();

namespace mlsdk::scenariorunner {
GlslCompiler::GlslCompiler() { glslang::InitializeProcess(); }

GlslCompiler::~GlslCompiler() { glslang::FinalizeProcess(); }

GlslCompiler &GlslCompiler::get() {
    static GlslCompiler glslCompiler;
    return glslCompiler;
}

std::pair<std::string, std::vector<uint32_t>> GlslCompiler::compile(const std::string &source, ShaderStage stage,
                                                                    const std::string &preprocessorOptions,
                                                                    const std::vector<std::string> &shaderDirs,
                                                                    const std::string &entryPoint) {
    std::string log;
    EShLanguage language = EShLanguage::EShLangCompute;
    switch (stage) {
    case ShaderStage::Compute:
        language = EShLangCompute;
        break;
    case ShaderStage::Vertex:
        language = EShLangVertex;
        break;
    case ShaderStage::Fragment:
        language = EShLangFragment;
        break;
    default:
        return {"Unknown shader stage for GLSL compilation", {}};
    }
    const auto messages = static_cast<EShMessages>(EShMsgDefault | EShMsgVulkanRules | EShMsgSpvRules);

    glslang::TShader shader(language);
    shader.setEnvInput(glslang::EShSourceGlsl, language, glslang::EShClientVulkan, 110);
    shader.setEnvClient(glslang::EShClient::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);
    const char *cSource = source.c_str();
    shader.setStrings(&cSource, 1);

    std::string msg;

    DirStackFileIncluder includer;
    for (const auto &dir : shaderDirs) {
        includer.pushExternalDirectory(dir);
    };

    std::vector<std::string> definitions;
    if (auto error = parseShaderDefinitions(preprocessorOptions, definitions); !error.empty()) {
        return {error, {}};
    }
    std::string userPreamble;
    for (auto &definition : definitions) {
        const auto equal = definition.find('=');
        if (equal != std::string::npos) {
            definition[equal] = ' ';
        }
        userPreamble += "#define " + definition + "\n";
    }
    shader.setPreamble(userPreamble.c_str());

    if (!shader.preprocess(GetDefaultResources(), 460, ENoProfile, false, false, messages, &msg, includer)) {
        log = std::string(shader.getInfoLog()) + "\n" + std::string(shader.getInfoDebugLog());
        return {log, {}};
    }

    // Preprocessing resets the entry point. Export GLSL main under the requested name.
    shader.setSourceEntryPoint("main");
    shader.setEntryPoint(entryPoint.c_str());
    if (!shader.parse(GetDefaultResources(), 460, false, messages, includer)) {
        log += std::string(shader.getInfoLog()) + "\n";
        log += std::string(shader.getInfoDebugLog()) + "\n";
        return {log, {}};
    }

    // Attach shader to a program
    glslang::TProgram program;
    program.addShader(&shader);

    // Link program
    if (!program.link(messages)) {
        log += std::string(program.getInfoLog()) + "\n";
        log += std::string(program.getInfoDebugLog()) + "\n";
        return {log, {}};
    }

    // Translate to SPIR-V
    glslang::TIntermediate *intermediate = program.getIntermediate(language);
    if (!intermediate) {
        log += std::string("[ERROR] Could not extract intermediate code\n");
        return {log, {}};
    }
    glslang::SpvOptions spvOpts;
    spvOpts.generateDebugInfo = true;

    spv::SpvBuildLogger spvLogger;
    std::vector<std::uint32_t> spv;
    glslang::GlslangToSpv(*intermediate, spv, &spvLogger, &spvOpts);

    const std::string spvLoggerMessages = spvLogger.getAllMessages();
    if (!spvLoggerMessages.empty()) {
        // The build log combines errors and unsupported features with warnings.
        return {spvLoggerMessages, {}};
    }

    return {log, spv};
}

bool GlslCompiler::load(const std::string &fname, std::string &glsl) {
    std::ifstream ifile{fname, std::ios::in | std::ios::binary};
    if (!ifile.is_open()) {
        return false;
    }

    glsl = std::string((std::istreambuf_iterator<char>(ifile)), (std::istreambuf_iterator<char>()));
    return !ifile.bad();
}

bool GlslCompiler::save(const std::vector<uint32_t> &mod, const std::string &fname) {
    std::ofstream ofile;

    ofile.open(fname, std::ios::out | std::ios::binary);

    if (!ofile.is_open()) {
        return false;
    }

    ofile.write(reinterpret_cast<const char *>(mod.data()), std::streamsize(mod.size() * sizeof(uint32_t)));
    return ofile.good();
}
} // namespace mlsdk::scenariorunner
