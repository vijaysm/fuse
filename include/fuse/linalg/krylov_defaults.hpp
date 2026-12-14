// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// The default tolerances `gmres()`/`pcg()` (gmres.hpp, pcg.hpp) use when a
/// caller does not supply its own: ONE function template per quantity, so
/// that `GmresOptions`/`PcgOptions` themselves stay exactly as they were
/// (plain, non-templated structs with a `double rel_tol = 1e-10;` member --
/// "a function or variable template of T, not a member default that
/// silently stays 1e-10" is the owner's own wording for why this lives
/// here and not as a per-type specialisation of the options struct).
/// `gmres<Op, Precond, T>`'s and `pcg<Op, Precond, T>`'s own default
/// ARGUMENT expressions call `default_rel_tol<T>()` to build the
/// `GmresOptions`/`PcgOptions` a caller who wrote `gmres(a, m, x, b)` with
/// no fifth argument gets -- a default function argument may name its own
/// function template's parameter, so this still resolves per call, with
/// `T` deduced the same way it always is, from `x`/`b`.
///
/// DERIVATION. `u_T = std::numeric_limits<T>::epsilon() / 2` is `T`'s own
/// UNIT ROUNDOFF (the half-ulp bound a correctly-rounded operation's
/// result differs from the exact one by, at most) -- `u_double = 2^-53`,
/// `u_float = 2^-24`, matching `dist_vector.hpp`'s own `VectorAlgebraElement`
/// comment, which already cites both. A tolerance tighter than the
/// element type's own unit roundoff cannot be verified by ANY computation
/// in that type (the recomputed residual itself carries at least `u_T`'s
/// own relative error), so the default for `T != double` is the `double`
/// default's own ANCHOR, rescaled by the ratio of the two types' unit
/// roundoffs: `(anchor / u_double) * u_T`. `double`'s own default is NOT
/// this formula evaluated at `T = double` (that gives back only `anchor`,
/// not `double`'s actual default): the two are independent, one historical
/// (the existing `1e-10`, unchanged, no reason to re-derive it now) and
/// one new (the scaling rule for every OTHER `T`).
#include <limits>
#include <type_traits>

namespace fuse::linalg {

/// `gmres`'s and `pcg`'s own default `GmresOptions::rel_tol`/
/// `PcgOptions::rel_tol` for element type `T`. `double`: `1e-10`,
/// unchanged. Any other `T`: `(1e-12 / u_double) * u_T` -- `1e-12`, one
/// order tighter than the historical double default, is the SAME anchor
/// `default_gmres_breakdown_threshold` below scales from its own anchor,
/// so widening this set of defaults to a THIRD type is one more line, not
/// a new rule. For `T = float`: `(1e-12 / 2^-53) * 2^-24 = 2^29 * 1e-12 ~=
/// 5.369e-4` (the exact value, not transcribed here as a literal, is
/// whatever this expression evaluates to).
template <class T>
constexpr double default_rel_tol() {
  if constexpr (std::is_same_v<T, double>) {
    return 1e-10;
  } else {
    constexpr double anchor = 1e-12;
    constexpr double u_double = std::numeric_limits<double>::epsilon() / 2.0;
    constexpr double u_t = std::numeric_limits<T>::epsilon() / 2.0;
    return (anchor / u_double) * u_t;
  }
}

/// `gmres`'s own Arnoldi-breakdown threshold (`h_subdiag <= ... * beta`,
/// gmres.hpp): the new basis candidate's own norm is indistinguishable
/// from rounding noise relative to the cycle's starting residual once it
/// falls below this. `double`: the existing literal `1e-14`. Any other
/// `T`: `(1e-14 / u_double) * u_T` -- unlike `default_rel_tol` above, this
/// one formula already gives back the `double` literal exactly when
/// `T = double` (`(1e-14 / u_double) * u_double == 1e-14`), so there is no
/// separate branch: the SAME expression serves every `T`, `double`
/// included. For `T = float`: `(1e-14 / 2^-53) * 2^-24 = 2^29 * 1e-14`.
template <class T>
constexpr double default_gmres_breakdown_threshold() {
  constexpr double anchor = 1e-14;
  constexpr double u_double = std::numeric_limits<double>::epsilon() / 2.0;
  constexpr double u_t = std::numeric_limits<T>::epsilon() / 2.0;
  return (anchor / u_double) * u_t;
}

}  // namespace fuse::linalg
