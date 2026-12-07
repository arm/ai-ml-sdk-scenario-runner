/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <utility>

namespace mlsdk::scenariorunner::test {

/// Replace one Vulkan-Hpp dispatcher entry for this scope. The owner must outlive the hook.
template <typename Function> class ScopedDispatcherHook {
  public:
    template <typename Owner, typename Dispatcher>
    ScopedDispatcherHook(Owner &owner, Function Dispatcher::*entry, Function replacement)
        // Vulkan-Hpp exposes only a const dispatcher, even for a mutable owner.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        : entry_(const_cast<Dispatcher &>(*owner.getDispatcher()).*entry),
          original_(std::exchange(entry_, replacement)) {}

    ~ScopedDispatcherHook() { entry_ = original_; }

    ScopedDispatcherHook(const ScopedDispatcherHook &) = delete;
    ScopedDispatcherHook &operator=(const ScopedDispatcherHook &) = delete;
    ScopedDispatcherHook(ScopedDispatcherHook &&) = delete;
    ScopedDispatcherHook &operator=(ScopedDispatcherHook &&) = delete;

    Function original() const { return original_; }

  private:
    Function &entry_;
    Function original_;
};

} // namespace mlsdk::scenariorunner::test
