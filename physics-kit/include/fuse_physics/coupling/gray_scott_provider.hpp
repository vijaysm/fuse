// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Gray-Scott U and V as reference participants THROUGH THE PROVIDER ABI
/// (include/fuse/abi/provider.h): two fuse_provider_abi_v1 tables, one per
/// species, each wrapping one GrayScottSpeciesSystem (gray_scott_species.hpp)
/// behind the plain-C11 boundary provider.h defines -- "the coupler drives a
/// plugin through this table" (that header's own words), with ProviderComponent
/// (provider_component.hpp) the one piece of C++ that drives it as a
/// fuse::Component.
///
/// SCOPE OF THESE TWO TABLES: fixed to the problem
/// upstream/karma's own gray_scott_operator_split_test.C measures its Lie/
/// Strang baseline against -- feed_rate = kill_rate = 0, diffusion_u =
/// diffusion_v = 0 (GrayScottReaction reduces to the pure quadratic
/// coupling -u v^2 / u v^2 that test's own `parameters()` helper sets,
/// isolating the OPERATOR-SPLIT temporal error from everything else). A
/// Pearson-parameter pattern-forming provider needs a configuration
/// channel the v1 provider ABI's own create() does not carry (create()
/// takes `const fuse_null*`, no caller-supplied arguments -- provider.h's
/// own table comment); that is future work, not built here. Each table's
/// own `fuse_*_provider_abi()` entry point is this file's one answer to
/// "what GrayScottParameters does this instance use", exactly as a real
/// dlopen()'d plugin's own compiled-in defaults would be.
///
/// Fields (both tables, identical shape): "state" (Provides, 1 component,
/// F64, host) is this species' own representative_state(); "coupled"
/// (Requires, 1 component, F64, host) is the partner's state, written by
/// the host before advance() (operator_split.hpp's own exchange, or any
/// other driver that holds both instances). advance() performs exactly one
/// crank_nicolson_step() over the window it is given; save_state()/
/// restore_state() checkpoint the full dof vector (FUSE_CAP_CHECKPOINT is
/// set).

#include <cstdint>

#include "fuse/abi/provider.h"

namespace fuse::physics::fe {

const fuse_provider_abi_v1* fuse_gray_scott_u_provider_abi(std::uint32_t abi_version);
const fuse_provider_abi_v1* fuse_gray_scott_v_provider_abi(std::uint32_t abi_version);

}  // namespace fuse::physics::fe
