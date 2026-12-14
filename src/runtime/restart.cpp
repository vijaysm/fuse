// SPDX-License-Identifier: BSD-3-Clause
#include "fuse/base/config.hpp"
#include "fuse/runtime/restart.hpp"

#if FUSE_HAVE_MPI
#include <mpi.h>
#endif

namespace fuse {

namespace {
constexpr char kTimeName[] = "__point/time";
constexpr char kPeriodName[] = "__point/period_index";

/// The collective refusal docs/dev/restart.md Section 1.1 requires: "a
/// restart point can only be taken at a period boundary... This must be a
/// collective refusal... checked and agreed before the write begins, not
/// discovered mid-write." Reduces `runner.has_suspended_period()` (a per-rank
/// fact -- only this rank knows whether ITS OWN resume_period() coroutine is
/// outstanding) across `runner.base_communicator()`, when one is set, with a
/// logical OR: any rank suspended refuses every rank, by the SAME code,
/// never on a locally computed condition alone. With no base communicator
/// (tier 0, or a build without MPI), the local answer is the whole answer --
/// there is only one rank to ask.
Result<void> refuse_if_period_suspended(const Runner& runner) {
  bool suspended = runner.has_suspended_period();
#if FUSE_HAVE_MPI
  if (const std::optional<int> comm_f = runner.base_communicator();
      comm_f.has_value()) {
    const MPI_Comm comm = MPI_Comm_f2c(static_cast<MPI_Fint>(*comm_f));
    if (comm == MPI_COMM_NULL) {
      return Failure{"E-RESTART-MID-PERIOD-COMM",
                     "refuse_if_period_suspended: base_communicator is "
                     "MPI_COMM_NULL"};
    }
    int local = suspended ? 1 : 0;
    int global = 0;
    if (MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, comm) !=
        MPI_SUCCESS) {
      return Failure{"E-RESTART-MID-PERIOD-COMM",
                     "refuse_if_period_suspended: MPI_Allreduce failed while "
                     "agreeing whether any rank has a period coroutine "
                     "outstanding"};
    }
    suspended = global != 0;
  }
#endif
  if (suspended) {
    return Failure{
        "E-RESTART-MID-PERIOD",
        "write_restart_point/restore_restart_point: a period coroutine is "
        "outstanding -- an externally driven participant is suspended "
        "mid-period, on this rank or a peer rank sharing the same base "
        "communicator. A restart point can only be taken at a period "
        "boundary (docs/dev/restart.md Section 1.1): finish the period "
        "first (call Runner::resume_period() until it returns std::nullopt, "
        "or use run_period()/run() instead) before writing or restoring a "
        "restart point."};
  }
  return Result<void>::success();
}
}  // namespace

Result<void> write_restart_point(Runner& runner, ComponentSet& components,
                                 RestartWriter& writer, const Rational& time,
                                 std::int64_t period_index) {
  Result<void> suspended = refuse_if_period_suspended(runner);
  if (!suspended.ok()) return suspended;
  Result<void> r = writer.put_scalar_rational(kTimeName, time);
  if (!r.ok()) return r;
  r = writer.put_scalar(kPeriodName, period_index);
  if (!r.ok()) return r;
  r = runner.write_restart_fields(writer, components);
  if (!r.ok()) return r;
  return writer.finish_point();
}

Result<RestartRequestStatus> request_restart_point(Runner& runner,
                                                   ComponentSet& components,
                                                   RestartWriter& writer) {
  const bool suspended = runner.has_suspended_period();
  const std::int64_t here = runner.current_period_index();
  // {target period index, any request already pending}, both reduced with MAX.
  std::int64_t agreed[2] = {here + (suspended ? 1 : 0),
                            runner.has_deferred_boundary_action() ? 1 : 0};
#if FUSE_HAVE_MPI
  if (const std::optional<int> comm_f = runner.base_communicator();
      comm_f.has_value()) {
    const MPI_Comm comm = MPI_Comm_f2c(static_cast<MPI_Fint>(*comm_f));
    if (comm == MPI_COMM_NULL) {
      return Failure{"E-RESTART-MID-PERIOD-COMM",
                     "request_restart_point: base_communicator is "
                     "MPI_COMM_NULL"};
    }
    std::int64_t local[2] = {agreed[0], agreed[1]};
    if (MPI_Allreduce(local, agreed, 2, MPI_INT64_T, MPI_MAX, comm) !=
        MPI_SUCCESS) {
      return Failure{"E-RESTART-MID-PERIOD-COMM",
                     "request_restart_point: MPI_Allreduce failed while "
                     "agreeing on the restart point's period boundary"};
    }
  }
#endif
  if (agreed[1] != 0) {
    return Failure{"E-RESTART-REQUEST-PENDING",
                   "request_restart_point: a deferred restart point is still "
                   "pending on this rank or a peer rank; let it complete "
                   "(Runner::has_deferred_boundary_action()) first"};
  }
  const std::int64_t target = agreed[0];
  auto write_at_boundary = [&runner, &components, &writer]() -> Result<void> {
    return write_restart_point(runner, components, writer,
                               runner.boundary_time(),
                               runner.current_period_index());
  };
  if (target == here && !suspended) {
    Result<void> r = write_at_boundary();
    if (!r.ok()) return r.error();
    return RestartRequestStatus::Written;
  }
  Result<void> r = runner.defer_to_period_boundary(target, write_at_boundary);
  if (!r.ok()) return r.error();
  return RestartRequestStatus::Deferred;
}

Result<void> check_restart_rank_count(const ComponentSet& components,
                                      std::uint32_t written_by_rank_count,
                                      std::uint32_t target_rank_count) {
  if (written_by_rank_count == target_rank_count) return Result<void>::success();
  for (const Component& c : components) {
    if (c.supports_restart_form_b() && !c.supports_restart_form_a()) {
      return Failure{"E-RESTART-FORMB-ONLY-RANK-CHANGE",
                     "check_restart_rank_count: component '" + c.name() +
                         "' offers only Form B (same-decomposition-only), "
                         "and this restart point was written at " +
                         std::to_string(written_by_rank_count) +
                         " ranks but is being restored at " +
                         std::to_string(target_rank_count)};
    }
  }
  return Result<void>::success();
}

Result<void> restore_restart_point(Runner& runner, ComponentSet& components,
                                   RestartReader& reader,
                                   bool allow_accelerator_reset_on_mismatch,
                                   bool& any_accelerator_reset,
                                   Rational& out_time,
                                   std::int64_t& out_period_index) {
  Result<void> suspended = refuse_if_period_suspended(runner);
  if (!suspended.ok()) return suspended;
  const Result<Rational> time = reader.get_scalar_rational(kTimeName);
  if (!time.ok()) return time.error();
  const Result<fuse::ReadConversionReport> period =
      reader.get_scalar(kPeriodName, out_period_index);
  if (!period.ok()) return period.error();
  out_time = time.value();
  const Result<void> r = runner.restore_restart_fields(
      reader, components, allow_accelerator_reset_on_mismatch,
      any_accelerator_reset);
  if (!r.ok()) return r;
  // The Runner's own clock is not a fuse::Component and restore_restart_
  // fields() does not touch it -- see Runner::set_current_period_index()'s
  // own doc comment for why this call belongs here, after fields succeed,
  // rather than folded into restore_restart_fields() itself.
  runner.set_current_period_index(out_period_index);
  return Result<void>::success();
}

}  // namespace fuse
