/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scenario_runner/types.hpp"

#include <string>

namespace mlsdk::scenariorunner {

/** Throw an error that identifies the shader and preserves its compiler diagnostics.
 *
 * @param[in] shaderName Name of the shader that failed to compile.
 * @param[in] compilerLog Diagnostics returned by the shader compiler.
 */
[[noreturn]] void throwShaderCompilationError(const std::string &shaderName, const std::string &compilerLog);

} // namespace mlsdk::scenariorunner
