/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "workload_configuration.hpp"

#include <cstddef>

namespace mlsdk::scenariorunner::workload {

workloadlib::SpecializationInfo specializationInfo(const std::vector<SpecializationConstant> &constants) {
    workloadlib::SpecializationInfo info;
    for (const auto &constant : constants) {
        const auto offset = static_cast<uint32_t>(info.data.size());
        info.mapEntries.emplace_back(static_cast<uint32_t>(constant.id), offset, sizeof(constant.value));
        const auto *bytes = reinterpret_cast<const std::byte *>(&constant.value);
        info.data.insert(info.data.end(), bytes, bytes + sizeof(constant.value));
    }
    return info;
}

} // namespace mlsdk::scenariorunner::workload
