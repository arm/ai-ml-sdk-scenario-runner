/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifndef _WIN32
#    include <csignal>
#endif

namespace mlsdk::scenariorunner {

class RepeatInterruptHandler {
  public:
    RepeatInterruptHandler();
    ~RepeatInterruptHandler();

    RepeatInterruptHandler(const RepeatInterruptHandler &) = delete;
    RepeatInterruptHandler &operator=(const RepeatInterruptHandler &) = delete;
    RepeatInterruptHandler(RepeatInterruptHandler &&) = delete;
    RepeatInterruptHandler &operator=(RepeatInterruptHandler &&) = delete;

  private:
#ifndef _WIN32
    struct sigaction _previousAction{};
#endif
};

bool repeatInterruptRequested();

} // namespace mlsdk::scenariorunner
