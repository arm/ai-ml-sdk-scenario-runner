/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "hlsl_compiler.hpp"
#include "shader_definitions.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>

#include <dxc/Support/Global.h>
#include <dxc/Support/HLSLOptions.h>
#include <llvm/Support/FileSystem.h>

#if defined(_WIN32)
#    include <atlbase.h>
#    include <windows.h>
#endif

#include <dxc/dxcapi.h>

#if defined(SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT)
namespace hlsl {
HRESULT SetupRegistryPassForHLSL();
HRESULT SetupRegistryPassForPIX();
} // namespace hlsl

#endif

namespace mlsdk::scenariorunner {
namespace {
#if !defined(_WIN32)
bool isUtf8ContinuationByte(unsigned char c) noexcept { return (c & 0xC0U) == 0x80U; }

int utf8ContinuationPayload(const std::string &inputString, std::size_t index) {
    if (index >= inputString.size() || !isUtf8ContinuationByte(static_cast<unsigned char>(inputString[index]))) {
        throw std::runtime_error("Invalid UTF-8");
    }
    return static_cast<unsigned char>(inputString[index]) & 0x3F;
}
#endif

std::wstring stringToWstring(const std::string &inputString) {
    if (inputString.empty()) {
        return {};
    }

#if defined(_WIN32)
    if (inputString.size() > static_cast<std::size_t>((std::numeric_limits<int>::max)())) {
        throw std::runtime_error("String is too large to convert to UTF-16");
    }

    const int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, inputString.data(),
                                        static_cast<int>(inputString.size()), nullptr, 0);
    if (len == 0) {
        throw std::runtime_error("Invalid UTF-8");
    }

    std::wstring wide(static_cast<std::size_t>(len), 0);
    const int converted = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, inputString.data(),
                                              static_cast<int>(inputString.size()), wide.data(), len);
    if (converted != len) {
        throw std::runtime_error("Invalid UTF-8");
    }
    return wide;
#else
    std::wstring wide;
    wide.reserve(inputString.size());

    for (std::size_t i = 0; i < inputString.size();) {
        int codePoint = 0;
        const auto c = static_cast<unsigned char>(inputString[i]);

        if (c < 0x80) {
            codePoint = c;
            i += 1;
        } else if ((c & 0xE0U) == 0xC0U) {
            if (c < 0xC2U) {
                throw std::runtime_error("Invalid UTF-8");
            }
            codePoint = ((c & 0x1F) << 6) | utf8ContinuationPayload(inputString, i + 1);
            i += 2;
        } else if ((c & 0xF0U) == 0xE0U) {
            const auto second = utf8ContinuationPayload(inputString, i + 1);
            if ((c == 0xE0U && second < 0x20) || (c == 0xEDU && second >= 0x20)) {
                throw std::runtime_error("Invalid UTF-8");
            }
            codePoint = ((c & 0x0F) << 12) | (second << 6) | utf8ContinuationPayload(inputString, i + 2);
            i += 3;
        } else if ((c & 0xF8U) == 0xF0U) {
            if (c > 0xF4U) {
                throw std::runtime_error("Invalid UTF-8");
            }
            const auto second = utf8ContinuationPayload(inputString, i + 1);
            if ((c == 0xF0U && second < 0x10) || (c == 0xF4U && second >= 0x10)) {
                throw std::runtime_error("Invalid UTF-8");
            }
            codePoint = ((c & 0x07) << 18) | (second << 12) | (utf8ContinuationPayload(inputString, i + 2) << 6) |
                        utf8ContinuationPayload(inputString, i + 3);
            i += 4;
        } else {
            throw std::runtime_error("Invalid UTF-8");
        }

        wide.push_back(static_cast<wchar_t>(codePoint));
    }

    return wide;
#endif
}

std::vector<DxcDefine> makeDxcDefines(const std::vector<std::string> &definitions, std::vector<std::wstring> &storage) {
    // DXC borrows these pointers through both compiler passes. Allocate both slots before taking any pointers.
    storage.resize(2 * definitions.size());
    std::vector<DxcDefine> defines(definitions.size());
    for (std::size_t i = 0; i < definitions.size(); ++i) {
        const auto &definition = definitions[i];
        const auto equal = definition.find('=');
        auto &name = storage[2 * i];
        name = stringToWstring(definition.substr(0, equal));
        defines[i].Name = name.c_str();
        if (equal != std::string::npos) {
            auto &value = storage[(2 * i) + 1];
            value = stringToWstring(definition.substr(equal + 1));
            defines[i].Value = value.c_str();
        }
    }
    return defines;
}

} // namespace

#if defined(SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT)
namespace {
void ensureStaticDxcInitialized() {
    static std::once_flag initFlag;
    static HRESULT initResult = S_OK;

    std::call_once(initFlag, []() {
        bool fsSetup = false;

        initResult = DxcInitThreadMalloc();
        if (FAILED(initResult)) {
            return;
        }

        DxcSetThreadMallocToDefault();
        if (::llvm::sys::fs::SetupPerThreadFileSystem()) {
            initResult = E_FAIL;
            goto cleanup;
        }
        fsSetup = true;

        initResult = ::hlsl::SetupRegistryPassForHLSL();
        if (FAILED(initResult)) {
            goto cleanup;
        }

        initResult = ::hlsl::SetupRegistryPassForPIX();
        if (FAILED(initResult)) {
            goto cleanup;
        }

        if (::hlsl::options::initHlslOptTable()) {
            initResult = E_FAIL;
            goto cleanup;
        }

    cleanup:
        DxcClearThreadMalloc();
        if (FAILED(initResult)) {
            if (fsSetup) {
                ::llvm::sys::fs::CleanupPerThreadFileSystem();
            }
            DxcCleanupThreadMalloc();
        }
    });

    if (FAILED(initResult)) {
        throw std::runtime_error("Failed to initialize statically linked DXC runtime.");
    }
}
} // namespace
#endif

HlslCompiler &HlslCompiler::get() {
    static HlslCompiler hlslCompiler;
    return hlslCompiler;
}

std::pair<std::string, std::vector<uint32_t>> HlslCompiler::compile(const std::string &source, const std::string &entry,
                                                                    const std::string &debugName,
                                                                    const std::string &preprocessorOptions,
                                                                    const std::vector<std::string> &shaderDirs) {
#if defined(SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT)
    ensureStaticDxcInitialized();
#endif

    // Create DXC instances for the IDxcUtils and IDxcCompiler interfaces
    CComPtr<IDxcUtils> utils;
    CComPtr<IDxcCompiler3> compiler;
    HRESULT hr = DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils));
    if (FAILED(hr) || !utils) {
        throw std::runtime_error("Failed to create IDxcUtils instance.");
    }
    hr = DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler));
    if (FAILED(hr) || !compiler) {
        throw std::runtime_error("Failed to create IDxcCompiler3 instance.");
    }

    DxcBuffer buffer;
    buffer.Ptr = source.data();
    buffer.Size = source.size();
    buffer.Encoding = DXC_CP_UTF8;

    // Default include handler
    CComPtr<IDxcIncludeHandler> includeHandler;
    utils->CreateDefaultIncludeHandler(&includeHandler);

    // IDxcCompiler3::Compile function requires string args to be std::wstring rather than std::string
    std::wstring name = stringToWstring(debugName);
    std::wstring entryPoint = stringToWstring(entry);

    // Keep directory strings stable while DXC uses their pointers in both passes.
    std::vector<std::wstring> includeDirs;
    includeDirs.reserve(shaderDirs.size());
    std::vector<const wchar_t *> compileArgs{L"-spirv", L"-enable-16bit-types"};
    for (const auto &dir : shaderDirs) {
        includeDirs.emplace_back(stringToWstring(dir));
        compileArgs.emplace_back(L"-I");
        compileArgs.emplace_back(includeDirs.back().c_str());
    }

    auto preprocessArgs = compileArgs;
    preprocessArgs.emplace_back(L"-P");

    std::vector<std::string> definitions;
    if (auto error = parseShaderDefinitions(preprocessorOptions, definitions); !error.empty()) {
        return {error, {}};
    }
    std::vector<std::wstring> defineIntermediate;
    std::vector<DxcDefine> defineStrings = makeDxcDefines(definitions, defineIntermediate);

    CComPtr<IDxcCompilerArgs> args;
    utils->BuildArguments(name.c_str(), entryPoint.c_str(),
                          L"cs_6_2", // shader type and version
                          preprocessArgs.data(), static_cast<uint32_t>(preprocessArgs.size()), defineStrings.data(),
                          static_cast<uint32_t>(defineStrings.size()), &args);

    // Preprocess
    CComPtr<IDxcResult> result;
    hr = compiler->Compile(&buffer, args->GetArguments(), args->GetCount(), includeHandler, IID_PPV_ARGS(&result));
    if (FAILED(hr) || !result) {
        return {"Failed to preprocess HLSL source", {}};
    }

    std::string log;
    CComPtr<IDxcBlobUtf8> blob;
    result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&blob), nullptr);
    if ((blob) && (blob->GetStringLength() > 0)) {
        log.append(blob->GetStringPointer(), blob->GetStringLength());

        if (result->HasOutput(DXC_OUT_PDB)) {
            CComPtr<IDxcBlobUtf8> debugInfo;
            result->GetOutput(DXC_OUT_PDB, IID_PPV_ARGS(&debugInfo), nullptr);
            log.append(debugInfo->GetStringPointer(), debugInfo->GetStringLength());
        }
    }
    auto status = E_FAIL;
    if (FAILED(result->GetStatus(&status)) || FAILED(status)) {
        return {log, {}};
    }

    // Compile
    compileArgs.emplace_back(L"-Wno-conversion");

    CComPtr<IDxcCompilerArgs> args1;
    utils->BuildArguments(name.c_str(), entryPoint.c_str(), L"cs_6_2", compileArgs.data(),
                          static_cast<uint32_t>(compileArgs.size()), defineStrings.data(),
                          static_cast<uint32_t>(defineStrings.size()), &args1);

    CComPtr<IDxcResult> compileResult;
    hr = compiler->Compile(&buffer, args1->GetArguments(), args1->GetCount(), includeHandler,
                           IID_PPV_ARGS(&compileResult));
    if (FAILED(hr) || !compileResult) {
        return {log + "Failed to compile HLSL source", {}};
    }
    CComPtr<IDxcBlobUtf8> compileBlob;
    compileResult->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&compileBlob), nullptr);
    if (compileBlob && compileBlob->GetStringLength() > 0) {
        // DXC can emit the same diagnostics during preprocessing and compilation.
        if (log.compare(0, log.size(), compileBlob->GetStringPointer(), compileBlob->GetStringLength()) != 0) {
            log.append(compileBlob->GetStringPointer(), compileBlob->GetStringLength());
        }
        if (compileResult->HasOutput(DXC_OUT_PDB)) {
            CComPtr<IDxcBlobUtf8> debugInfo;
            compileResult->GetOutput(DXC_OUT_PDB, IID_PPV_ARGS(&debugInfo), nullptr);
            log.append(debugInfo->GetStringPointer(), debugInfo->GetStringLength());
        }
    }
    status = E_FAIL;
    if (FAILED(compileResult->GetStatus(&status)) || FAILED(status)) {
        return {log, {}};
    }

    // Get SPIR-V blob
    CComPtr<IDxcBlob> obj;
    hr = compileResult->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr);
    if (FAILED(hr) || !obj) {
        return {log + "Failed to retrieve compiled HLSL object", {}};
    }
    const void *data = obj->GetBufferPointer();
    size_t size = obj->GetBufferSize();
    if (size % sizeof(uint32_t) != 0) {
        return {"object blob size is not 4-byte aligned", {}};
    }
    std::vector<uint32_t> spirv(size / sizeof(uint32_t));
    std::memcpy(spirv.data(), data, size);
    return {log, spirv};
}

bool HlslCompiler::load(const std::string &fname, std::string &hlsl) {
    std::ifstream ifile{fname, std::ios::in | std::ios::binary};
    if (!ifile.is_open()) {
        return false;
    }

    hlsl = std::string((std::istreambuf_iterator<char>(ifile)), (std::istreambuf_iterator<char>()));
    return !ifile.bad();
}

bool HlslCompiler::save(const std::vector<uint32_t> &mod, const std::string &fname) {
    std::ofstream ofile{fname, std::ios::out | std::ios::binary};
    if (!ofile.is_open()) {
        return false;
    }

    ofile.write(reinterpret_cast<const char *>(mod.data()), std::streamsize(mod.size() * sizeof(uint32_t)));
    return ofile.good();
}
} // namespace mlsdk::scenariorunner
