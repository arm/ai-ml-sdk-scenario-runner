/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils.hpp"
#include "glsl_compiler.hpp"
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
#    include "hlsl_compiler.hpp"
#endif
#include "logging.hpp"

#include "vgf/vulkan_helpers.generated.hpp"

#include "vulkan/vulkan_format_traits.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <system_error>

namespace mlsdk::scenariorunner {

MemoryMap mapFile(const std::filesystem::path &filename) {
    MemoryMap mapped;
    if (const auto error = MemoryMap::open(filename, mapped)) {
        throw std::system_error(error, "Could not map input file " + filename.string());
    }
    return mapped;
}

uint32_t numComponentsFromVkFormat(vk::Format format) { return vk::componentCount(format); }

namespace {
bool isPow2(uint32_t value) { return ((value & (~(value - 1))) == value); }

} // namespace

void rejectUnsupportedMXFPFormats(vk::Format format) {
    switch (static_cast<int32_t>(format)) {
    case 1000729000: // OCPMXFP FLOAT6E2M3
    case 1000729001: // OCPMXFP FLOAT6E3M2
    case 1000729002: // OCPMXFP FLOAT4E2M1
    case 1000729004: // MXINT8
        throw std::runtime_error("Tensor runtime support is not implemented for format: " +
                                 vgflib::FormatTypeToName(vgflib::ToFormatType(format)));
    default:
        return;
    }
}

uint32_t elementSizeFromVkFormat(vk::Format format) {
    rejectUnsupportedMXFPFormats(format);

    uint32_t value = vk::blockSize(format);

    if (isPow2(value)) {
        return value;
    }

    // Round up to next power of 2
    uint32_t countBits = 1; // start with offset to select next power of 2
    while (value >>= 1) {
        countBits++;
    }
    return 1 << countBits;
}

vk::Format getVkFormatFromString(const std::string &format) {
    if (format == "VK_FORMAT_R8_BOOL_ARM") {
        return vk::Format::eR8BoolARM;
    }
    if (format == "VK_FORMAT_R8_UINT") {
        return vk::Format::eR8Uint;
    }
    if (format == "VK_FORMAT_R8_SINT") {
        return vk::Format::eR8Sint;
    }
    if (format == "VK_FORMAT_R8_SNORM") {
        return vk::Format::eR8Snorm;
    }
    if (format == "VK_FORMAT_R16_UINT") {
        return vk::Format::eR16Uint;
    }
    if (format == "VK_FORMAT_R16_SINT") {
        return vk::Format::eR16Sint;
    }
    if (format == "VK_FORMAT_R16_UNORM") {
        return vk::Format::eR16Unorm;
    }
    if (format == "VK_FORMAT_R16_SNORM") {
        return vk::Format::eR16Snorm;
    }
    if (format == "VK_FORMAT_R8G8_SINT") {
        return vk::Format::eR8G8Sint;
    }
    if (format == "VK_FORMAT_R8G8_UINT") {
        return vk::Format::eR8G8Uint;
    }
    if (format == "VK_FORMAT_R8G8_UNORM") {
        return vk::Format::eR8G8Unorm;
    }
    if (format == "VK_FORMAT_R8G8_SNORM") {
        return vk::Format::eR8G8Snorm;
    }
    if (format == "VK_FORMAT_R8G8B8_SINT") {
        return vk::Format::eR8G8B8Sint;
    }
    if (format == "VK_FORMAT_R8G8B8_UINT") {
        return vk::Format::eR8G8B8Uint;
    }
    if (format == "VK_FORMAT_R8G8B8_UNORM") {
        return vk::Format::eR8G8B8Unorm;
    }
    if (format == "VK_FORMAT_R8G8B8_SRGB") {
        return vk::Format::eR8G8B8Srgb;
    }
    if (format == "VK_FORMAT_R32_SINT") {
        return vk::Format::eR32Sint;
    }
    if (format == "VK_FORMAT_R16_SFLOAT") {
        return vk::Format::eR16Sfloat;
    }
    if (format == "VK_FORMAT_R32_SFLOAT") {
        return vk::Format::eR32Sfloat;
    }
    if (format == "VK_FORMAT_R32G32_UINT") {
        return vk::Format::eR32G32Uint;
    }
    if (format == "VK_FORMAT_R32G32_SINT") {
        return vk::Format::eR32G32Sint;
    }
    if (format == "VK_FORMAT_R32G32_SFLOAT") {
        return vk::Format::eR32G32Sfloat;
    }
    if (format == "VK_FORMAT_B8G8R8A8_UNORM") {
        return vk::Format::eB8G8R8A8Unorm;
    }
    if (format == "VK_FORMAT_B8G8R8A8_SRGB") {
        return vk::Format::eB8G8R8A8Srgb;
    }
    if (format == "VK_FORMAT_R8G8B8A8_UNORM") {
        return vk::Format::eR8G8B8A8Unorm;
    }
    if (format == "VK_FORMAT_R8G8B8A8_UINT") {
        return vk::Format::eR8G8B8A8Uint;
    }
    if (format == "VK_FORMAT_R8G8B8A8_SRGB") {
        return vk::Format::eR8G8B8A8Srgb;
    }
    if (format == "VK_FORMAT_R64_SINT") {
        return vk::Format::eR64Sint;
    }
    if (format == "VK_FORMAT_R8G8B8A8_SNORM") {
        return vk::Format::eR8G8B8A8Snorm;
    }
    if (format == "VK_FORMAT_R8G8B8_SNORM") {
        return vk::Format::eR8G8B8Snorm;
    }
    if (format == "VK_FORMAT_B8G8R8_UNORM") {
        return vk::Format::eB8G8R8Unorm;
    }
    if (format == "VK_FORMAT_B8G8R8_SRGB") {
        return vk::Format::eB8G8R8Srgb;
    }
    if (format == "VK_FORMAT_R8G8B8A8_SINT") {
        return vk::Format::eR8G8B8A8Sint;
    }
    if (format == "VK_FORMAT_R16G16B16A16_UNORM") {
        return vk::Format::eR16G16B16A16Unorm;
    }
    if (format == "VK_FORMAT_R16G16B16A16_UINT") {
        return vk::Format::eR16G16B16A16Uint;
    }
    if (format == "VK_FORMAT_R16G16B16A16_SNORM") {
        return vk::Format::eR16G16B16A16Snorm;
    }
    if (format == "VK_FORMAT_R16G16B16A16_SFLOAT") {
        return vk::Format::eR16G16B16A16Sfloat;
    }
    if (format == "VK_FORMAT_R16G16B16A16_SINT") {
        return vk::Format::eR16G16B16A16Sint;
    }
    if (format == "VK_FORMAT_R32G32B32A32_UINT") {
        return vk::Format::eR32G32B32A32Uint;
    }
    if (format == "VK_FORMAT_R32G32B32A32_SINT") {
        return vk::Format::eR32G32B32A32Sint;
    }
    if (format == "VK_FORMAT_R32G32B32A32_SFLOAT") {
        return vk::Format::eR32G32B32A32Sfloat;
    }
    if (format == "VK_FORMAT_R16G16_UINT") {
        return vk::Format::eR16G16Uint;
    }
    if (format == "VK_FORMAT_R16G16_SINT") {
        return vk::Format::eR16G16Sint;
    }
    if (format == "VK_FORMAT_R16G16_UNORM") {
        return vk::Format::eR16G16Unorm;
    }
    if (format == "VK_FORMAT_R16G16_SNORM") {
        return vk::Format::eR16G16Snorm;
    }
    if (format == "VK_FORMAT_R16G16_SFLOAT") {
        return vk::Format::eR16G16Sfloat;
    }
    if (format == "VK_FORMAT_B10G11R11_UFLOAT_PACK32") {
        return vk::Format::eB10G11R11UfloatPack32;
    }
    if (format == "VK_FORMAT_D32_SFLOAT") {
        return vk::Format::eD32Sfloat;
    }
    if (format == "VK_FORMAT_D24_UNORM_S8_UINT") {
        return vk::Format::eD24UnormS8Uint;
    }
    if (format == "VK_FORMAT_D32_SFLOAT_S8_UINT") {
        return vk::Format::eD32SfloatS8Uint;
    }
    if (format == "VK_FORMAT_R8_UNORM") {
        return vk::Format::eR8Unorm;
    }
    if (format == "VK_FORMAT_R32_UINT") {
        return vk::Format::eR32Uint;
    }
    if (format == "VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM") {
        return vk::Format::eR16SfloatFpencodingBfloat16ARM;
    }
    if (format == "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM") {
        return vk::Format::eR8SfloatFpencodingFloat8E4M3ARM;
    }
    if (format == "VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM") {
        return vk::Format::eR8SfloatFpencodingFloat8E5M2ARM;
    }
    if (format == "VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM" ||
        format == "VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM" ||
        format == "VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM" ||
        format == "VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM") {
        return vgflib::ToRaiiFormat(vgflib::NameToFormatType(format));
    }
    throw std::runtime_error("Unknown VkFormat: " + format);
}

vgfutils::numpy::DType getDTypeFromVkFormat(vk::Format format) {
    rejectUnsupportedMXFPFormats(format);
    if (numComponentsFromVkFormat(format) != 1) {
        throw std::runtime_error("More than 1 components from VkFormat: " +
                                 vgflib::FormatTypeToName(vgflib::ToFormatType(format)));
    }
    // Preserve BFLOAT16 and FLOAT8 bytes using NumPy-compatible descriptors.
    if (format == vk::Format::eR16SfloatFpencodingBfloat16ARM) {
        return {'V', 2};
    }
    if (format == vk::Format::eR8SfloatFpencodingFloat8E4M3ARM) {
        return {'V', 1, '<'};
    }
#ifdef VK_ARM_tensors2
    if (format == vk::Format::eR8UfloatFpencodingFloat8Unsignede8M0ARM) {
        return {'V', 1, '<'};
    }
#endif
    if (format == vk::Format::eR8SfloatFpencodingFloat8E5M2ARM) {
        return {'u', 1};
    }

    char const *numeric = componentNumericFormat(format, 0);
    char encoding = vgfutils::numpy::numpyTypeEncoding(numeric);
    uint32_t size = elementSizeFromVkFormat(format);

    if (encoding == '?') {
        throw std::runtime_error("Unsupported VkFormat: " + vgflib::FormatTypeToName(vgflib::ToFormatType(format)));
    }
    return {encoding, size};
}

uint64_t totalElementsFromShape(const std::vector<int64_t> &shape) {
    return static_cast<uint64_t>(
        std::abs(std::accumulate(shape.cbegin(), shape.cend(), int64_t(1), std::multiplies<>())));
}

std::string formatShape(const std::vector<int64_t> &shape) {
    std::string formatted = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            formatted += ", ";
        }
        formatted += std::to_string(shape[i]);
    }
    return formatted + ']';
}

uint32_t findMemoryIdx(const Context &ctx, uint32_t memTypeBits, vk::MemoryPropertyFlags required) {
    const vk::PhysicalDeviceMemoryProperties memProps = ctx.physicalDevice().getMemoryProperties();

    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((1U << i) & memTypeBits) {
            const vk::MemoryType &memType = memProps.memoryTypes[i];
            if ((memType.propertyFlags & required) == required) {
                return i;
            }
        }
    }

    throw std::runtime_error("No Vulkan memory type matches the required properties " + vk::to_string(required) +
                             " (memoryTypeBits=" + std::to_string(memTypeBits) + ")");
}

std::string lowercaseExtension(const std::string &path) {
    auto ext = std::filesystem::path(path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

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
        if (!spirv.first.empty()) {
            throwShaderCompilationError(shaderInfo.debugName, spirv.first);
        }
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
        if (!spirv.first.empty()) {
            throwShaderCompilationError(shaderInfo.debugName, spirv.first);
        }
        return std::make_shared<const std::vector<uint32_t>>(std::move(spirv.second));
#else
        throw std::runtime_error("HLSL shaders are not supported on this platform.");
#endif
    }
    default:
        throw std::runtime_error("Unknown shader type");
    }
}

void throwShaderCompilationError(const std::string &shaderName, const std::string &compilerLog) {
    throw std::runtime_error("Compilation error for shader " + shaderName + ": " + compilerLog);
}

void SPIRVMessageConsumer(spv_message_level_t level, const char *, const spv_position_t &position,
                          const char *message) {
    mlsdk::logging::LogLevel logLevel;
    switch (level) {
    case SPV_MSG_FATAL:
    case SPV_MSG_INTERNAL_ERROR:
    case SPV_MSG_ERROR:
        logLevel = mlsdk::logging::LogLevel::Error;
        break;
    case SPV_MSG_WARNING:
        logLevel = mlsdk::logging::LogLevel::Warning;
        break;
    default:
        logLevel = mlsdk::logging::LogLevel::Info;
        break;
    }

    mlsdk::logging::log("SPVTools", logLevel, "line:" + std::to_string(position.index) + ": " + message);
}

} // namespace mlsdk::scenariorunner
