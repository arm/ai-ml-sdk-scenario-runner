/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "device_selection.hpp"
#include "perf_counter.hpp"
#include "scenario_runner/types.hpp"
#include "vgf_view.hpp"

#include <map>
#include <vector>

namespace mlsdk::scenariorunner {
namespace detail {
struct ScenarioBuildData;
}

// Owns the selected shader's code, either through ShaderInfo::src or an immutable VGF view.
struct PreparedVgfShader {
    ShaderInfo shader;
    std::shared_ptr<const VgfView> vgf;
    uint32_t segmentIndex{};

    vgflib::DataView<uint32_t> code() const;
};

using PreparedVgfShaders = std::map<uint32_t, PreparedVgfShader>;

struct PreparedScenario {
    detail::DeviceRequirements requirements;
    std::vector<PerformanceCounter> compilationCounters;
    // One entry per scenario command, containing only that command's VGF shader segments.
    std::vector<PreparedVgfShaders> vgfShaders;
};

// Prepare the selected VGF shaders and existing device requirements without creating a device.
PreparedScenario prepareScenario(const detail::ScenarioBuildData &buildData, const ScenarioOptions &options);

} // namespace mlsdk::scenariorunner
