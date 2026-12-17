/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "workload_runtime.hpp"

#include "mlworkloadlib/session.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mlsdk::scenariorunner {

class VgfView;

namespace workload {

class ConfigurationError : public std::runtime_error {
  public:
    ConfigurationError(workloadlib::Status status, const std::string &diagnostic)
        : std::runtime_error(diagnostic), status(status) {}

    const workloadlib::Status status;
};

void configureSession(workloadlib::Session &session);

/// Owns one migrated command's workload, session and prepared binding snapshot.
/// Adapters configure session-specific inputs before configure(), then bind and
/// prepare once before registering with Compute. Recording never submits work.
/// Bound SR resources must outlive this object and GPU completion.
class Execution {
  public:
    using WorkloadFactory = std::function<workloadlib::Workload()>;

    /// Construct the immovable workload directly in its final location.
    Execution(std::shared_ptr<Runtime> runtime, const WorkloadFactory &createWorkload,
              workloadlib::SessionOptions options = {});
    ~Execution() = default;

    /// Import one VGF dispatch, retaining the mapped bytes until the workload
    /// and session have been destroyed. The returned session is unconfigured.
    static std::shared_ptr<Execution> fromVgf(std::shared_ptr<Runtime> runtime, std::shared_ptr<const VgfView> source,
                                              workloadlib::SessionOptions options = {});

    /// A module target can identify multiple segments. Return stable views in
    /// dispatch order rather than treating module names as executable indices.
    std::vector<workloadlib::ExecutableView> executableTargets(std::string_view moduleName) const;

    // Keep a stable address: prepared executions borrow the session.
    Execution(const Execution &) = delete;
    Execution &operator=(const Execution &) = delete;
    Execution(Execution &&) = delete;
    Execution &operator=(Execution &&) = delete;

    const workloadlib::Workload &workload() const { return _workload; }
    workloadlib::Session &session() { return _session; }
    const workloadlib::Session &session() const { return _session; }
    bool isPrepared() const { return _prepared.has_value(); }

    /// Freezes the bindings for all subsequent recordings. Replacing a prepared
    /// snapshot could invalidate command buffers, so it requires a new owner.
    void prepare(const workloadlib::BindingSet &bindings);
    void record(vk::CommandBuffer commandBuffer, const workloadlib::RecordOptions &options = {});

  private:
    // Declaration order is intentional: borrowed objects are destroyed last.
    std::shared_ptr<Runtime> _runtime;
    std::shared_ptr<const VgfView> _vgfSource;
    workloadlib::Workload _workload;
    workloadlib::Session _session;
    std::optional<workloadlib::PreparedExecution> _prepared;
};

} // namespace workload
} // namespace mlsdk::scenariorunner
