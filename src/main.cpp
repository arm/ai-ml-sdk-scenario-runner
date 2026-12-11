/*
 * SPDX-FileCopyrightText: Copyright 2022-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scenario_runner/scenario_json_factory.hpp"
#include "scenario_runner/scenario_options.hpp"

#include "logging.hpp"
#include "repeat_interrupt_handler.hpp"
#include "repeat_options.hpp"
#include "version.hpp"

#include <argparse/argparse.hpp>
#include <vgf-utils/logging.hpp>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__ANDROID__)
#    include <android/log.h>
#    include <jni.h>
#endif

using namespace mlsdk::scenariorunner;
using namespace mlsdk::logging;
namespace {
constexpr auto extensionList = std::array{
    std::string_view{VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME}, std::string_view{VK_EXT_FRAME_BOUNDARY_EXTENSION_NAME},
    std::string_view{VK_ARM_DATA_GRAPH_NEURAL_ACCELERATOR_STATISTICS_EXTENSION_NAME},
    std::string_view{VK_KHR_MAINTENANCE_5_EXTENSION_NAME},
    std::string_view{VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME},
    std::string_view{VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME},
    // Keep the CLI help stable when Vulkan headers lack the DGB extension.
    std::string_view{"VK_ARM_data_graph_binaries"}};

std::string printExtensionList() {
    size_t numExtensions = extensionList.size() - 1;
    std::stringstream outputString;
    for (size_t idx = 0; idx < numExtensions; idx++) {
        outputString << extensionList[idx] << ", ";
    }
    outputString << extensionList[numExtensions];
    return outputString.str();
}

std::string currentTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t currentTime = std::chrono::system_clock::to_time_t(now);

    std::tm localTime{};
#ifdef _WIN32
    localtime_s(&localTime, &currentTime);
#else
    localtime_r(&currentTime, &localTime);
#endif

    std::ostringstream timestamp;
    timestamp << std::put_time(&localTime, "%Y-%m-%d %H:%M:%S") << ',' << std::setw(3) << std::setfill('0')
              << milliseconds.count() << ' ';
    return timestamp.str();
}

void loggingHandler(const std::string &logger, LogLevel logLevel, const std::string &message) {
    std::ostream &stream = logLevel == LogLevel::Error ? std::cerr : std::cout;
    stream << currentTimestamp() << "[" << logger << "] " << logLevel << ": " << message << std::endl;
}

LogLevel mapVGFLogLevel(mlsdk::vgflib::logging::LogLevel logLevel) {
    switch (logLevel) {
    case mlsdk::vgflib::logging::LogLevel::INFO:
        return LogLevel::Info;
    case mlsdk::vgflib::logging::LogLevel::WARNING:
        return LogLevel::Warning;
    case mlsdk::vgflib::logging::LogLevel::DEBUG:
        return LogLevel::Debug;
    case mlsdk::vgflib::logging::LogLevel::ERROR:
    default:
        return LogLevel::Error;
    }
}

void vgfLoggingHandler(mlsdk::vgflib::logging::LogLevel vgfLogLevel, const std::string &message) {
    mlsdk::logging::log("VGF", mapVGFLogLevel(vgfLogLevel), message);
}

LogLevel parseLogLevel(const std::string &logLevel) {
    if (logLevel == "debug") {
        return LogLevel::Debug;
    }

    if (logLevel == "info") {
        return LogLevel::Info;
    }

    if (logLevel == "warning") {
        return LogLevel::Warning;
    }

    if (logLevel == "error") {
        return LogLevel::Error;
    }

    throw std::runtime_error("Unknown log level " + logLevel);
}

void configureLogging() {
    setDefaultLoggerName("Scenario-Runner");
    setDefaultLogLevel(LogLevel::Info);
    setDefaultHandler(loggingHandler);
    mlsdk::vgfutils::logging::EnableLogging(vgfLoggingHandler);
}

int runScenarioRunner(int argc, const char **argv) {
    int retval = 0;
    bool pauseOnExit = false;
    std::optional<RepeatInterruptHandler> interruptHandler;
    try {
        argparse::ArgumentParser parser(argv[0], details::version);

        ScenarioOptions scenarioOptions;

        parser.add_argument("--scenario")
            .help("file to load the scenario from. File should be in JSON format")
            .required()
            .nargs(1);
        parser.add_argument("--output").help("output folder").nargs(1);
        parser.add_argument("--profiling-dump-path").help("path to save runtime profiling").nargs(1);
        parser.add_argument("--pipeline-caching")
            .help("enable the pipeline caching")
            .default_value(false)
            .implicit_value(true);
        parser.add_argument("--clear-pipeline-cache")
            .help("clear pipeline cache")
            .default_value(false)
            .implicit_value(true);
        parser.add_argument("--cache-path")
            .help("set pipeline cache location")
            .default_value<std::string>(std::filesystem::temp_directory_path().string())
            .nargs(1);
        parser.add_argument("--neural-debug-database-dump-dir")
            .help("path to dump Neural Accelerator Debug Database")
            .default_value<std::string>("");
        parser.add_argument("--fail-on-pipeline-cache-miss")
            .help("ensure an error is generated on a pipeline cache miss")
            .default_value(false)
            .implicit_value(true);
        parser.add_argument("--emulation-layer-profiling-dump-dir")
            .help("path to dump Emulation Layer graph profiling data")
            .default_value<std::string>("");
        parser.add_argument("--neural-statistics-dump-dir")
            .help("path to dump Neural Accelerator Statistics")
            .default_value<std::string>("");
        parser.add_argument("--neural-statistics-mode")
            .help("set neural accelerator statistics mode")
            .default_value("1")
            .choices("0", "1")
            .help("set neural accelerator statistics mode to 0 or 1");
        parser.add_argument("--perf-counters-dump-path")
            .help("path to save performance counter stats")
            .default_value<std::string>("")
            .nargs(1);
        parser.add_argument("--log-level")
            .help("set logging level [default: info]")
            .choices("debug", "info", "warning", "error")
            .nargs(1);
        parser.add_argument("--wait-for-key-stroke-before-run")
            .help("wait for a key stroke before run")
            .default_value(false)
            .implicit_value(true);
        parser.add_argument("--dry-run")
            .help("setup pipelines but skip the actual execution")
            .default_value(false)
            .implicit_value(true);
        auto &disableExtensionArg =
            parser.add_argument("--disable-extension")
                .append()
                .store_into(scenarioOptions.disabledExtensions)
                .nargs(argparse::nargs_pattern::at_least_one)
                .help("disable extension names recognized by this build (not a device extension or feature support "
                      "list): " +
                      printExtensionList());
        for (const auto &extension : extensionList) {
            disableExtensionArg.choices(extension);
        }
        parser.add_argument("--enable-gpu-debug-markers")
            .help("enable GPU debug markers")
            .default_value(false)
            .implicit_value(true);
        parser.add_argument("--session-memory-dump-dir")
            .help("path to dump the contents of the sessions ram after inference completes")
            .nargs(1);
        parser.add_argument("--repeat").help("repeat by count, duration (e.g. 1m10s), or loop until Ctrl+C").nargs(1);
        parser.add_argument("--capture-frame")
            .help("enable RenderDoc integration for frame capturing")
            .default_value(false)
            .implicit_value(true);
        // This is needed especially when capturing from RDoc with emulation layers enabled,
        // cause RDoc usually crashes when loading a capture that uses unknown extensions.
        parser.add_argument("--pause-on-exit").help("pause before exiting").default_value(false).implicit_value(true);
        parser.add_argument("--enable-robustness-features")
            .help("Enable Vulkan's robustness features such as robust buffer access and robust image access")
            .default_value(false)
            .implicit_value(true);
        parser.add_description("Use --repeat 5 for five runs, --repeat 1m10s for one minute and ten seconds, or "
                               "--repeat loop until Ctrl+C.");

        // Main Scenario-Runner CLI execution body
        parser.parse_args(argc, argv);

        const auto repeat = parser.is_used("--repeat") ? parseRepeat(parser.get("--repeat")) : RepeatOptions{};
        const bool openRepeat = repeat.loop || repeat.seconds > 0;

        if (parser.is_used("--log-level")) {
            LogLevel logLevel = parseLogLevel(parser.get("--log-level"));
            setDefaultLogLevel(logLevel);
        }

        const auto scenarioArg = parser.get("--scenario");
        const auto scenarioFile = std::filesystem::path(scenarioArg);
        std::filesystem::path workDir = scenarioFile.parent_path();
        std::filesystem::path outputDir = workDir;
        if (parser.is_used("--output")) {
            outputDir = std::filesystem::path(parser.get("--output"));
        }

        if (!outputDir.empty() && !std::filesystem::exists(outputDir)) {
            std::filesystem::create_directory(outputDir);
        }

        scenarioOptions.enablePipelineCaching = parser.get<bool>("--pipeline-caching");
        if (scenarioOptions.enablePipelineCaching) {
            scenarioOptions.clearPipelineCache = parser.get<bool>("--clear-pipeline-cache");
            scenarioOptions.failOnPipelineCacheMiss = parser.get<bool>("--fail-on-pipeline-cache-miss");
            auto cacheDir = std::filesystem::path(parser.get("--cache-path"));
            if (!std::filesystem::is_directory(cacheDir)) {
                throw std::runtime_error("Invalid cache directory: " + cacheDir.string());
            }
            scenarioOptions.pipelineCachePath = cacheDir / scenarioFile.filename().replace_extension("cache");
        }

        scenarioOptions.enableGPUDebugMarkers = parser.get<bool>("--enable-gpu-debug-markers");

        auto graphProfilingDumpDirStr = parser.get("--emulation-layer-profiling-dump-dir");
        if (!graphProfilingDumpDirStr.empty()) {
            scenarioOptions.graphProfilingDumpDir = std::filesystem::path(graphProfilingDumpDirStr);
            if (!std::filesystem::is_directory(scenarioOptions.graphProfilingDumpDir)) {
                throw std::runtime_error("Invalid graph profiling dump directory: " + graphProfilingDumpDirStr);
            }
        }

        auto neuralDebugDatabaseDumpDirStr = parser.get("--neural-debug-database-dump-dir");
        if (!neuralDebugDatabaseDumpDirStr.empty()) {
            scenarioOptions.neuralDebugDatabaseDumpDir = std::filesystem::path(neuralDebugDatabaseDumpDirStr);
            if (!std::filesystem::is_directory(scenarioOptions.neuralDebugDatabaseDumpDir)) {
                throw std::runtime_error("Invalid Neural Debug Database dump directory: " +
                                         neuralDebugDatabaseDumpDirStr);
            }
        }

        auto neuralStatisticsDumpDirStr = parser.get("--neural-statistics-dump-dir");
        if (!neuralStatisticsDumpDirStr.empty()) {
            scenarioOptions.neuralStatisticsDumpDir = std::filesystem::path(neuralStatisticsDumpDirStr);
            if (!std::filesystem::is_directory(scenarioOptions.neuralStatisticsDumpDir)) {
                throw std::runtime_error("Invalid Neural Statistics dump directory: " + neuralStatisticsDumpDirStr);
            }
        }

        if (parser.is_used("--session-memory-dump-dir")) {
            auto sessionRAMsDumpDir = parser.get("--session-memory-dump-dir");
            scenarioOptions.sessionRAMsDumpDir = std::filesystem::path(sessionRAMsDumpDir);
            if (!std::filesystem::is_directory(scenarioOptions.sessionRAMsDumpDir)) {
                throw std::runtime_error("Invalid Session Memory dump directory: " + sessionRAMsDumpDir);
            }
        }

        if (parser.is_used("--perf-counters-dump-path")) {
            auto perfCountersPath = parser.get("--perf-counters-dump-path");
            scenarioOptions.perfCountersPath = std::filesystem::path(perfCountersPath);
            if (!std::ofstream(scenarioOptions.perfCountersPath, std::ios::app)) {
                throw std::runtime_error("Unable to open perf counters file for writing " + perfCountersPath);
            }
        }

        if (parser.is_used("--profiling-dump-path")) {
            auto profilingPath = parser.get("--profiling-dump-path");
            scenarioOptions.profilingPath = std::filesystem::path(profilingPath);
            if (!std::ofstream(scenarioOptions.profilingPath, std::ios::app)) {
                throw std::runtime_error("Unable to open profiling data file for writing " + profilingPath);
            }
        }

        if (parser.get("--neural-statistics-mode") == "0") {
            scenarioOptions.neuralStatisticsMode = vk::NeuralAcceleratorStatisticsModeARM::eStatistics0;
        } else {
            scenarioOptions.neuralStatisticsMode = vk::NeuralAcceleratorStatisticsModeARM::eStatistics1;
        }

        bool dryRun = parser.get<bool>("--dry-run");
        if (dryRun && (repeat.count > 1 || openRepeat)) {
            mlsdk::logging::warning("Repeat options overruled by dry-run");
        }

        scenarioOptions.captureFrame = parser.get<bool>("--capture-frame");
        if (dryRun && scenarioOptions.captureFrame) {
            mlsdk::logging::warning("Frame capture overruled by dry-run");
            scenarioOptions.captureFrame = false;
        }

        pauseOnExit = parser.get<bool>("--pause-on-exit");

        scenarioOptions.enableRobustnessFeatures = parser.get<bool>("--enable-robustness-features");

        auto scenario = ScenarioJsonFactory::make(scenarioFile, workDir, outputDir, scenarioOptions);
        if (parser.get<bool>("--wait-for-key-stroke-before-run")) {
            mlsdk::logging::info("Press enter to continue...");
            std::ignore = getchar();
        }
        if (!dryRun && openRepeat) {
            interruptHandler.emplace();
            const auto startTime = std::chrono::steady_clock::now();
            do {
                if (repeatInterruptRequested()) {
                    break;
                }
                scenario->run();
            } while (repeat.loop ||
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count() <
                         repeat.seconds);
        } else {
            scenario->run(dryRun ? 1 : repeat.count, dryRun);
        }
    } catch (const std::exception &err) {
        mlsdk::logging::error(err.what());
        retval = -1;
    }
    if (interruptHandler) {
        interruptHandler.reset();
        pauseOnExit = pauseOnExit && !repeatInterruptRequested();
    }
    if (pauseOnExit) { // cppcheck-suppress-begin knownConditionTrueFalse
        mlsdk::logging::info("Press enter to continue...");
        std::ignore = getchar();
    }
    // cppcheck-suppress-end knownConditionTrueFalse
    return retval;
}
} // namespace

int main(int argc, const char **argv) {
    configureLogging();
    return runScenarioRunner(argc, argv);
}

#if defined(__ANDROID__)
#    define LOG_TAG "ScenarioRunner"
#    define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#    define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#    define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#    define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

void androidLoggingHandler(const std::string &logger, LogLevel logLevel, const std::string &message) {
    switch (logLevel) {
    case LogLevel::Debug:
        LOGD("[%s] DEBUG: %s", logger.c_str(), message.c_str());
        break;
    case LogLevel::Info:
        LOGI("[%s] INFO: %s", logger.c_str(), message.c_str());
        break;
    case LogLevel::Warning:
        LOGW("[%s] WARNING: %s", logger.c_str(), message.c_str());
        break;
    case LogLevel::Error:
        LOGE("[%s] ERROR: %s", logger.c_str(), message.c_str());
        break;
    }
}

void configureAndroidLogging() {
    setDefaultLoggerName("Scenario-Runner");
    setDefaultLogLevel(LogLevel::Info);
    setDefaultHandler(androidLoggingHandler);
    mlsdk::vgfutils::logging::EnableLogging(vgfLoggingHandler);
}

namespace {
jint runScenarioRunnerFromJni(JNIEnv *env, jobjectArray args) {
    configureAndroidLogging();
    std::vector<std::string> argvStorage = {"scenario-runner"};

    if (args != nullptr) {
        const jsize numArgs = env->GetArrayLength(args);
        argvStorage.reserve(static_cast<size_t>(numArgs) + 1U);
        for (jsize idx = 0; idx < numArgs; ++idx) {
            auto *javaArg = static_cast<jstring>(env->GetObjectArrayElement(args, idx));
            if (javaArg == nullptr) {
                argvStorage.emplace_back();
                continue;
            }

            const char *utfArg = env->GetStringUTFChars(javaArg, nullptr);
            if (utfArg == nullptr) {
                env->DeleteLocalRef(javaArg);
                return -1;
            }

            argvStorage.emplace_back(utfArg);
            env->ReleaseStringUTFChars(javaArg, utfArg);
            env->DeleteLocalRef(javaArg);
        }
    }

    std::vector<const char *> argv;
    argv.reserve(argvStorage.size());
    for (const auto &arg : argvStorage) {
        argv.push_back(arg.c_str());
    }
    for (size_t i = 0; i < argv.size(); ++i) {
        LOGD("Argument %zu: %s", i, argv[i]);
    }
    LOGI("Starting Scenario Runner with %zu arguments", argv.size() - 1);

    return static_cast<jint>(runScenarioRunner(static_cast<int>(argv.size()), argv.data()));
}
} // namespace

extern "C" JNIEXPORT jint JNICALL Java_com_arm_ai_1ml_1sdk_1scenario_1runner_Main_runScenarioRunner(JNIEnv *env,
                                                                                                    jobject /*thiz*/,
                                                                                                    jobjectArray args) {
    return runScenarioRunnerFromJni(env, args);
}
#endif
