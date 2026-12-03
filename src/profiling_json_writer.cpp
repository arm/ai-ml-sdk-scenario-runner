/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "profiling_json_writer.hpp"

#include <fstream>
#include <utility>

#include "nlohmann/json.hpp"

namespace mlsdk::scenariorunner {
using json = nlohmann::json;

namespace {
json _profilingDataJsonOutput = json::object();

double calculateElapsedTimeInMilliseconds(uint64_t startTimestamp, uint64_t endTimestamp, float timestampPeriod) {
    return static_cast<double>(endTimestamp - startTimestamp) * static_cast<double>(timestampPeriod) / 1000000.0;
}

struct CommandTimestamps {
    CommandTimestamps() = default;
    CommandTimestamps(ProfiledCommand command, const std::vector<uint64_t> &commandTimestamps,
                      const float timestampPeriod, const int iteration = 1)
        : command(std::move(command)), timestamps(commandTimestamps), period(timestampPeriod), iteration(iteration) {}

    ProfiledCommand command;
    std::vector<uint64_t> timestamps;
    float period{};
    int iteration{};
};

void to_json(json &j, const CommandTimestamps &commandTimestamps) {
    j = json{{"Command type", commandTimestamps.command.type},
             {"Command name", commandTimestamps.command.name},
             {"Cycle count before command", commandTimestamps.timestamps[0]},
             {"Cycle count after command", commandTimestamps.timestamps[1]},
             {"Cycle count for command", commandTimestamps.timestamps[1] - commandTimestamps.timestamps[0]},
             {"Timestamp Period", commandTimestamps.period},
             {"Time for command [ms]",
              calculateElapsedTimeInMilliseconds(commandTimestamps.timestamps[0], commandTimestamps.timestamps[1],
                                                 commandTimestamps.period)},
             {"Iteration", commandTimestamps.iteration + 1}};
}

} // namespace

void to_json(json &j, const PerformanceCounter &perfCounter) {
    j = json{{"name", perfCounter.getName()}, {"value", perfCounter.getElapsedTime()}, {"unit", "microseconds"}};
}

void to_json(json &j, const AggregateStat &stat) {
    j = json{{"total time", stat.aggregateTime}, {"unit", "microseconds"}, {"counters", stat.counters}};
}

void writePerfCounters(std::vector<PerformanceCounter> &perfCounters, std::filesystem::path &path) {
    std::map<std::string, AggregateStat> map;
    int64_t timeToInference = 0;
    int64_t scenarioaggregate = 0;
    json outJson;

    for (auto &pc : perfCounters) {
        const auto &category = pc.getCategory();
        if (!map.count(category)) {
            map[category] = AggregateStat(category);
        }

        if (pc.isPartOfTimeToInference()) {
            timeToInference += pc.getElapsedTime();
        }

        scenarioaggregate += pc.getElapsedTime();
        map[category].aggregateTime += pc.getElapsedTime();
        map[category].counters.push_back(pc);
    }

    // Write aggregated time for the whole scenario
    outJson["Time to Inference"] = timeToInference;
    outJson["Total Scenario Time"] = scenarioaggregate;
    outJson["unit"] = "microseconds";

    // Write aggregated stats for categories
    for (const auto &stat : map) {
        if (!stat.first.empty()) {
            outJson[stat.first] = stat.second;
        }
    }

    // Unaggregated stats not part of a category
    for (const auto &stat : map) {
        if (stat.first.empty()) {
            outJson["Uncategorized"] = stat.second.counters;
            break;
        }
    }

    std::ofstream ostream(path);
    ostream << outJson.dump(4);
    ostream.close();
}

void writeProfilingData(const std::optional<RuntimeProfilingData> &runtimeProfilingData,
                        const MemoryProfilingData &memoryProfilingData, const std::filesystem::path &path,
                        const int iteration, const int repeatCount) {
    if (runtimeProfilingData.has_value()) {
        const auto &[timestamps, timestampPeriod, commands] = runtimeProfilingData.value();
        if (commands.size() * 2 != timestamps.size()) {
            throw std::runtime_error("Cannot map all timestamps to their respective commands");
        }
        if (!timestamps.empty()) {
            const auto totalExecutionTime =
                calculateElapsedTimeInMilliseconds(timestamps.front(), timestamps.back(), timestampPeriod);
            _profilingDataJsonOutput["Total execution time [ms]"] =
                _profilingDataJsonOutput.value("Total execution time [ms]", 0.0) + totalExecutionTime;
        }
        for (size_t idx = 0, commandIdx = 0; idx < timestamps.size(); idx += 2, ++commandIdx) {
            _profilingDataJsonOutput["Timestamps"] += CommandTimestamps(
                commands[commandIdx], {timestamps[idx], timestamps[idx + 1]}, timestampPeriod, iteration);
        }
    }
    for (const auto &memoryUsage : memoryProfilingData.usages) {
        _profilingDataJsonOutput["Memory Usage"] += {{"Command type", "DataGraphDispatch"},
                                                     {"Command name", memoryUsage.commandName},
                                                     {"Session memory [bytes]", memoryUsage.sessionMemoryBytes},
                                                     {"Iteration", iteration}};
    }
    // Check if this is the last iteration
    if (iteration + 1 == repeatCount) {
        std::ofstream dumpFile(path.string());
        dumpFile << _profilingDataJsonOutput.dump(4);
        dumpFile.close();
        _profilingDataJsonOutput = json::object();
    }
}

} // namespace mlsdk::scenariorunner
