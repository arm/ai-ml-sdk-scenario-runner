/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "scenario_runner/command_types.hpp"

#include "workload_execution.hpp"

#include <memory>
#include <vector>

namespace mlsdk::scenariorunner {

class DataManager;

struct OpticalFlowImageBinding {
    workloadlib::OpticalFlowRole role;
    vk::DataGraphOpticalFlowImageUsageFlagBitsARM usage;
    ImageId image;
    uint32_t mip;
};

/// Resolve the named roles used for image allocation, layout tracking and binding.
std::vector<OpticalFlowImageBinding> opticalFlowImageBindings(const DispatchOpticalFlowData &dispatch);

std::shared_ptr<WorkloadExecution> prepareStandaloneOpticalFlow(std::shared_ptr<WorkloadRuntime> runtime,
                                                                const DispatchOpticalFlowData &dispatch,
                                                                const DataManager &data,
                                                                workloadlib::SessionOptions options = {});

} // namespace mlsdk::scenariorunner
