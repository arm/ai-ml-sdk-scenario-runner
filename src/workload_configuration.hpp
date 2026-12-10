/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/workload_types.hpp"
#include "scenario_runner/types.hpp"

#include <vector>

namespace mlsdk::scenariorunner::workload {

/// Copy SR specialization constants into Workload Library's byte representation.
workloadlib::SpecializationInfo specializationInfo(const std::vector<SpecializationConstant> &constants);

} // namespace mlsdk::scenariorunner::workload
