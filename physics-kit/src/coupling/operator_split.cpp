// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/operator_split.hpp"

namespace fuse::physics::fe {

Result<int> advance_operator_split(SplitScheme scheme, GrayScottSpeciesSystem& u,
                                   GrayScottSpeciesSystem& v, double t_begin, double t_end) {
  int total_iterations = 0;
  if (scheme == SplitScheme::Lie) {
    u.set_coupled(v.representative_state());
    auto ru = u.advance_step(t_begin, t_end);
    if (!ru.ok()) return ru.error();
    total_iterations += ru.value().newton_iterations;
    v.set_coupled(u.representative_state());
    auto rv = v.advance_step(t_begin, t_end);
    if (!rv.ok()) return rv.error();
    total_iterations += rv.value().newton_iterations;
    return total_iterations;
  }

  const double t_mid = 0.5 * (t_begin + t_end);
  u.set_coupled(v.representative_state());
  auto ru1 = u.advance_step(t_begin, t_mid);
  if (!ru1.ok()) return ru1.error();
  total_iterations += ru1.value().newton_iterations;
  v.set_coupled(u.representative_state());
  auto rv = v.advance_step(t_begin, t_end);
  if (!rv.ok()) return rv.error();
  total_iterations += rv.value().newton_iterations;
  u.set_coupled(v.representative_state());
  auto ru2 = u.advance_step(t_mid, t_end);
  if (!ru2.ok()) return ru2.error();
  total_iterations += ru2.value().newton_iterations;
  return total_iterations;
}

}  // namespace fuse::physics::fe
