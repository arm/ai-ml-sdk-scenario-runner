/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scenario_runner/types.hpp"

#include <string>
#include <utility>
#include <vector>

namespace mlsdk::scenariorunner {

// An empty module indicates failure. Successful compilation may still produce warnings.
void checkShaderCompilation(const std::string &shaderName, const std::pair<std::string, std::vector<uint32_t>> &result);

} // namespace mlsdk::scenariorunner
