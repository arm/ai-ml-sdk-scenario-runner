/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "repeat_interrupt_handler.hpp"

#include <atomic>
#include <stdexcept>

#ifdef _WIN32
#    include <windows.h>
#endif

namespace mlsdk::scenariorunner {
namespace {
std::atomic<bool> repeatInterrupted{false};
static_assert(std::atomic<bool>::is_always_lock_free);

#ifdef _WIN32
BOOL WINAPI requestRepeatStop(DWORD event) {
    if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) {
        return FALSE;
    }
    repeatInterrupted.store(true);
    return TRUE;
}
#else
void requestRepeatStop(int) { repeatInterrupted.store(true); }
#endif
} // namespace

RepeatInterruptHandler::RepeatInterruptHandler() {
    repeatInterrupted.store(false);
#ifdef _WIN32
    if (!SetConsoleCtrlHandler(requestRepeatStop, TRUE)) {
#else
    struct sigaction action{};
    action.sa_handler = requestRepeatStop;
    action.sa_flags = SA_RESTART;
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, &_previousAction) != 0) {
#endif
        throw std::runtime_error("Unable to install repeat interrupt handler.");
    }
}

RepeatInterruptHandler::~RepeatInterruptHandler() {
#ifdef _WIN32
    SetConsoleCtrlHandler(requestRepeatStop, FALSE);
#else
    sigaction(SIGINT, &_previousAction, nullptr);
#endif
}

bool repeatInterruptRequested() { return repeatInterrupted.load(); }

} // namespace mlsdk::scenariorunner
