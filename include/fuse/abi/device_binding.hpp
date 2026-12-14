// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Rank-to-device binding (docs/dev/device-resident-arcs.md): which
/// Kokkos device id a process should bind to, decided BEFORE
/// Kokkos::initialize()/Kokkos::ScopeGuard construction -- Kokkos has no
/// API to rebind a device after that point.
///
/// Header-only and framework-free on purpose: `resolve_device_id()` below
/// is pure arithmetic, so a test can assert the binding rule with a mocked
/// device count as well as the real one. A single-GPU host has
/// exactly one GPU, so nothing running there can exercise
/// `local_rank % device_count > 1` against a real device backend; the
/// mock is how that branch gets covered at all.

#include <cstdlib>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace fuse::abi {

/// `explicit_override`, if set, wins outright -- the caller reads it from
/// an explicit `--kokkos-device-id=N` argument or the `KOKKOS_DEVICE_ID`
/// environment variable before calling this function; this function never
/// touches either itself, so it stays testable with a plain int. Absent an
/// override, the answer is this process's local rank within its node,
/// modulo how many devices this build's Kokkos backend reports visible.
/// `device_count <= 0` (no device backend, or a probe that found nothing)
/// returns device id 0 -- a defined answer rather than a division by
/// zero -- but the real call sites never pass a non-null device id to
/// Kokkos in that case at all (see `resolve_device_id_for_this_process`
/// at the two call sites in src/abi/participant.cpp and
/// test/support/fuse_test_main.cpp), so 0 from this branch is never
/// actually handed to `InitializationSettings::set_device_id`.
[[nodiscard]] inline int resolve_device_id(
    int local_rank, int device_count,
    std::optional<int> explicit_override) noexcept {
  if (explicit_override.has_value()) return *explicit_override;
  if (device_count <= 0) return 0;
  if (local_rank < 0) local_rank = 0;
  return local_rank % device_count;
}

/// Decides which of the two spellings of an explicit device-id request
/// wins: the `KOKKOS_DEVICE_ID` environment variable is consulted first,
/// and a `--kokkos-device-id=N` command-line argument is used only when
/// the variable is unset or empty (docs/user/environment.md and
/// docs/user/power-users.md both state this precedence explicitly;
/// docs/user/c-abi.md documents only the ABI call site, which has no
/// `argv` at all and so never states an ordering between the two
/// spellings, just that the environment variable is what it reads). This
/// function is the single place that implements the precedence, so the
/// participant ABI's `ensure_kokkos_initialized()` and the test harness's
/// `fuse_test_main.cpp` cannot drift apart again as two separately
/// maintained copies once did.
///
/// `env_value` is the raw result of `std::getenv("KOKKOS_DEVICE_ID")`,
/// passed in rather than read here so this function stays testable
/// without mutating the real process environment. `argc == 0`/`argv ==
/// nullptr` (the ABI call site, which has no `argv` at all -- `fuse_create()`
/// is a library entry point, not a `main()`) simply finds nothing in the
/// argv scan and falls through to the environment variable, which remains
/// the only override available there.
[[nodiscard]] inline std::optional<int> explicit_device_id_override(
    int argc, char** argv, const char* env_value) {
  if (env_value != nullptr && env_value[0] != '\0') {
    return std::atoi(env_value);
  }
  constexpr std::string_view kPrefix = "--kokkos-device-id=";
  for (int i = 0; i < argc; ++i) {
    if (argv == nullptr || argv[i] == nullptr) continue;
    const std::string_view a{argv[i]};
    if (a.substr(0, kPrefix.size()) == kPrefix) {
      return std::atoi(std::string(a.substr(kPrefix.size())).c_str());
    }
  }
  return std::nullopt;
}

}  // namespace fuse::abi
