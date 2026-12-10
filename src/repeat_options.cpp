/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "repeat_options.hpp"

#include <charconv>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace mlsdk::scenariorunner {

RepeatOptions parseRepeat(std::string_view value) {
    if (value == "loop") {
        return {1, true};
    }

    const auto invalid = [&] { return std::runtime_error("Invalid --repeat value '" + std::string(value) + "'."); };
    const char *end = value.data() + value.size();
    auto countValue = value;
    int base = 10;
    // Keep the base prefixes accepted by argparse's previous integer scanner.
    if (value.size() > 1 && value.front() == '0') {
        if (value[1] == 'x' || value[1] == 'X' || value[1] == 'b' || value[1] == 'B') {
            base = value[1] == 'x' || value[1] == 'X' ? 16 : 2;
            countValue.remove_prefix(2);
        } else {
            base = 8;
        }
    }
    int count = 0;
    const auto countResult = std::from_chars(countValue.data(), countValue.data() + countValue.size(), count, base);
    if (countResult.ptr == end && countResult.ec == std::errc{} && count > 0) {
        return {count};
    }

    constexpr std::string_view units = "ydhms";
    constexpr std::uint64_t unitSeconds[] = {std::uint64_t{365} * 86400, 86400, 3600, 60, 1};
    constexpr auto maxSeconds = (std::numeric_limits<std::uint64_t>::max)();
    std::uint64_t totalSeconds = 0;
    double fractionalSeconds = 0;
    std::size_t nextUnit = 0;
    for (const auto *part = value.data(); part != end;) {
        std::uint64_t amount = 0;
        auto [unit, error] = std::from_chars(part, end, amount);
        if (error != std::errc{} || unit == end) {
            throw invalid();
        }
        if (*unit == '.') {
            const auto *const fraction = ++unit;
            double place = 0.1;
            for (; unit != end && *unit >= '0' && *unit <= '9'; ++unit) {
                fractionalSeconds += (*unit - '0') * place;
                place *= 0.1;
            }
            if (unit == fraction || unit == end || *unit != 's') {
                throw invalid();
            }
        }
        const auto index = units.find(*unit, nextUnit);
        if (index == std::string_view::npos || amount > (maxSeconds - totalSeconds) / unitSeconds[index]) {
            throw invalid();
        }
        totalSeconds += amount * unitSeconds[index];
        nextUnit = index + 1;
        part = unit + 1;
    }

    if (totalSeconds == 0 && fractionalSeconds == 0) {
        throw invalid();
    }
    return {1, false, static_cast<double>(totalSeconds) + fractionalSeconds};
}

} // namespace mlsdk::scenariorunner
