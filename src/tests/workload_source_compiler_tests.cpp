/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "context.hpp"
#include "device_selection.hpp"
#include "scenario_runner/scenario_options.hpp"
#include "workload_execution.hpp"
#include "workload_source_compiler.hpp"

#include "vgf-utils/temp_folder.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace mlsdk::scenariorunner {
namespace {
namespace wl = workloadlib;

TEST(WorkloadSourceCompiler, CompilesGlslWithOptionsAndIncludeDirectories) {
    auto options = workload::withSourceCompiler();
    ASSERT_NE(options.sourceCompiler.compile, nullptr);
    TempFolder folder("glsl_include");
    ASSERT_TRUE(std::ofstream(folder.relative("workgroup_size.h")) << "#define THREADS (X + Y)\n");
    wl::SourceCompileRequest request{wl::ModuleCodeKind::Glsl,
                                     "#version 450\n#extension GL_GOOGLE_include_directive : require\n#include "
                                     "\"workgroup_size.h\"\nlayout(local_size_x=THREADS) in; void main() {}",
                                     "main",
                                     "test.comp",
                                     "-DX=1  \t-DY=2",
                                     {&folder.path(), 1}};
    wl::SourceCompileOutput output;
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::Success) << output.diagnostics;
    ASSERT_FALSE(output.spirv.empty());
    EXPECT_EQ(output.spirv[0], 0x07230203u);
    request.source = "invalid GLSL";
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::CompilationFailed);
    EXPECT_FALSE(output.diagnostics.empty());
    EXPECT_TRUE(output.spirv.empty());
}

TEST(WorkloadSourceCompiler, ExecutionConfiguresSourceThroughSrCallback) {
    Context context{ScenarioOptions{}, detail::DeviceRequirements{}};
    auto runtime = std::make_shared<workload::Runtime>(context);
    const auto kinds = {wl::ModuleCodeKind::Glsl
#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
                        ,
                        wl::ModuleCodeKind::Hlsl
#endif
    };
    for (const auto kind : kinds) {
        SCOPED_TRACE(static_cast<int>(kind));
        workload::Execution execution{runtime, [kind] {
                                          wl::ComputeShaderDescription description;
                                          description.module.codeKind = kind;
                                          description.entryPoint = "customEntry";
                                          if (kind == wl::ModuleCodeKind::Glsl) {
                                              description.module.source =
                                                  "#version 450\nlayout(local_size_x=1) in; void main() {}";
                                          } else {
                                              description.module.source = "[numthreads(1,1,1)] void customEntry() {}";
                                          }
                                          return wl::Workload::fromComputeShader(description);
                                      }};
        EXPECT_EQ(execution.session().configure(), wl::Status::Success);
    }
}

#ifdef SCENARIO_RUNNER_ENABLE_HLSL_SUPPORT
TEST(WorkloadSourceCompiler, RejectsTruncatedUtf8InHlslName) {
    auto options = workload::withSourceCompiler();
    wl::SourceCompileRequest request{
        wl::ModuleCodeKind::Hlsl, "[numthreads(1,1,1)] void main() {}", "main", "shader_\xE2\x82", "", {}};
    wl::SourceCompileOutput output;
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::CallbackFailed);
    EXPECT_NE(output.diagnostics.find("Invalid UTF-8"), std::string::npos);
    EXPECT_TRUE(output.spirv.empty());
}

TEST(WorkloadSourceCompiler, CompilesHlslWithWarnings) {
    auto options = workload::withSourceCompiler();
    wl::SourceCompileRequest request{wl::ModuleCodeKind::Hlsl,
                                     "#warning source compiler warning\n[numthreads(1,1,1)] void main() {}",
                                     "main",
                                     "warning.hlsl",
                                     "",
                                     {}};
    wl::SourceCompileOutput output;
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::Success) << output.diagnostics;
    ASSERT_FALSE(output.spirv.empty());
    EXPECT_EQ(output.spirv[0], 0x07230203u);
    EXPECT_NE(output.diagnostics.find("source compiler warning"), std::string::npos);
}

TEST(WorkloadSourceCompiler, CompilesHlslAndReportsErrors) {
    auto options = workload::withSourceCompiler();
    ASSERT_NE(options.sourceCompiler.compile, nullptr);
    TempFolder folder("hlsl_include");
    const auto includeDir = folder.path() / std::filesystem::u8path(u8"include_\u6d4b\u8bd5");
    ASSERT_TRUE(std::filesystem::create_directory(includeDir));
    ASSERT_TRUE(std::ofstream(includeDir / "workgroup_size.h") << "#define THREADS (X + Y)\n");
    wl::SourceCompileRequest request{wl::ModuleCodeKind::Hlsl,
                                     "#include \"workgroup_size.h\"\n[numthreads(THREADS,1,1)] void customEntry() {}",
                                     "customEntry",
                                     "test.hlsl",
                                     "-DX=1  \t-DY=2",
                                     {&includeDir, 1}};
    wl::SourceCompileOutput output;
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::Success) << output.diagnostics;
    ASSERT_FALSE(output.spirv.empty());
    request.source = "invalid HLSL";
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::CompilationFailed);
    EXPECT_FALSE(output.diagnostics.empty());
}
#else
TEST(WorkloadSourceCompiler, ReportsUnsupportedHlslWhenDisabled) {
    auto options = workload::withSourceCompiler();
    wl::SourceCompileRequest request{wl::ModuleCodeKind::Hlsl, "source", "main", "test.hlsl", "", {}};
    wl::SourceCompileOutput output;
    EXPECT_EQ(options.sourceCompiler.compile(nullptr, request, output), wl::Status::Unsupported);
}
#endif
} // namespace
} // namespace mlsdk::scenariorunner
