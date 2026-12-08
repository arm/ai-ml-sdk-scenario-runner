/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string_view>

namespace mlsdk::scenariorunner {

struct RepeatOptions {
    int count = 1;
    bool loop = false;
    double seconds = 0;
};

RepeatOptions parseRepeat(std::string_view value);

} // namespace mlsdk::scenariorunner
