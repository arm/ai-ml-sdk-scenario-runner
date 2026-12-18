/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sstream>
#include <string>
#include <vector>

namespace mlsdk::scenariorunner {

inline std::string parseShaderDefinitions(const std::string &options, std::vector<std::string> &definitions) {
    std::istringstream stream{options};
    std::string option;
    while (stream >> option) {
        // The compiler tools also accept +D so definitions can be passed as command-line values.
        if (option.size() <= 2 || (option.rfind("-D", 0) != 0 && option.rfind("+D", 0) != 0)) {
            return "Unsupported shader build option '" + option + "'";
        }
        definitions.push_back(option.substr(2));
    }
    return {};
}

} // namespace mlsdk::scenariorunner
