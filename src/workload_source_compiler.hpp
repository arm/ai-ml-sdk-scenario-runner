/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "mlworkloadlib/compiled_execution.hpp"

namespace mlsdk::scenariorunner::workload {

// Supply SR source compilation when the caller has not supplied a callback.
workloadlib::SessionOptions withSourceCompiler(workloadlib::SessionOptions options = {});

} // namespace mlsdk::scenariorunner::workload
