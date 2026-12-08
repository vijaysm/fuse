// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/gray_scott_provider.hpp"

#include <new>

#include "fuse/abi/types.h"
#include "fuse_physics/coupling/gray_scott_species.hpp"

namespace fuse::physics::fe {

namespace {

/// The one problem these two reference participants reproduce: KARMA's own
/// gray_scott_operator_split_test.C `parameters()` helper
/// (feed_rate = kill_rate = diffusion = 0) -- see this file's own header
/// comment.
GrayScottParameters baseline_parameters() {
  GrayScottParameters p;
  p.diffusion_u = 0.0;
  p.diffusion_v = 0.0;
  p.feed_rate = 0.0;
  p.kill_rate = 0.0;
  return p;
}

struct Instance {
  explicit Instance(GrayScottSpecies species) : system(species, baseline_parameters()) {}
  GrayScottSpeciesSystem system;
  double* state_ptr = nullptr;
  double* coupled_ptr = nullptr;
  std::vector<double> saved_state;
  bool has_checkpoint = false;
};

Instance* as_instance(fuse_provider_ctx* self) { return reinterpret_cast<Instance*>(self); }

}  // namespace

/// The table's own function-pointer members carry C linkage (provider.h
/// wraps the whole fuse_provider_abi_v1 declaration in `extern "C"`), so
/// the functions assigned to them are declared with it too -- the same
/// `extern "C" { static ... }` nesting test/abi/plugins/
/// device_layout_provider.cpp's own header comment uses for the identical
/// reason, `static` keeping each one internally linked regardless.
extern "C" {

namespace {

fuse_status p_version(fuse_provider_ctx*, const fuse_null*, fuse_version_info* out) {
  if (out == nullptr) return FUSE_ERR_INVALID;
  out->struct_size = sizeof(fuse_version_info);
  out->library = fuse_semantic_version{1, 0, 0};
  out->abi_version = FUSE_ABI_VERSION;
  out->reserved = 0;
  out->string = "fuse physics-kit gray-scott reference participant";
  return FUSE_OK;
}

fuse_status u_create(fuse_provider_ctx*, const fuse_null*, fuse_provider_instance* out) {
  if (out == nullptr) return FUSE_ERR_INVALID;
  auto* inst = new (std::nothrow) Instance(GrayScottSpecies::U);
  if (inst == nullptr) return FUSE_ERR_RUNTIME;
  out->struct_size = sizeof(fuse_provider_instance);
  out->self = reinterpret_cast<fuse_provider_ctx*>(inst);
  return FUSE_OK;
}

fuse_status v_create(fuse_provider_ctx*, const fuse_null*, fuse_provider_instance* out) {
  if (out == nullptr) return FUSE_ERR_INVALID;
  auto* inst = new (std::nothrow) Instance(GrayScottSpecies::V);
  if (inst == nullptr) return FUSE_ERR_RUNTIME;
  out->struct_size = sizeof(fuse_provider_instance);
  out->self = reinterpret_cast<fuse_provider_ctx*>(inst);
  return FUSE_OK;
}

fuse_status p_destroy(fuse_provider_ctx* self, const fuse_null*, fuse_null*) {
  delete as_instance(self);
  return FUSE_OK;
}

fuse_status p_describe(fuse_provider_ctx*, const fuse_null*, fuse_field_table* out) {
  if (out == nullptr) return FUSE_ERR_INVALID;
  out->struct_size = sizeof(fuse_field_table);
  out->written = 2;
  if (out->buffer != nullptr && out->capacity >= 2) {
    out->buffer[0] = fuse_field_spec{sizeof(fuse_field_spec), "state", 1,
                                     /*intent=*/0 /* Provides */, FUSE_ELEMENT_F64,
                                     FUSE_MEMSPACE_HOST, 0};
    out->buffer[1] = fuse_field_spec{sizeof(fuse_field_spec), "coupled", 1,
                                     /*intent=*/1 /* Requires */, FUSE_ELEMENT_F64,
                                     FUSE_MEMSPACE_HOST, 0};
  }
  return FUSE_OK;
}

/// Call order mirrors describe()'s own row order: "state" then "coupled"
/// (test/abi/plugins/device_layout_provider.cpp's own header comment
/// documents this convention for ProviderAdapter::register_fields(); this
/// file's own test, provider_abi_participant_test.cpp, mounts both tables
/// through the same ProviderComponent bridge and checks it holds here too).
fuse_status p_bind(fuse_provider_ctx* self, const fuse_field_view* in, fuse_null*) {
  Instance* inst = as_instance(self);
  if (inst == nullptr || in == nullptr) return FUSE_ERR_INVALID;
  if (in->count > 0 && in->data == nullptr) return FUSE_ERR_INVALID;
  if (inst->state_ptr == nullptr) {
    inst->state_ptr = static_cast<double*>(in->data);
  } else if (inst->coupled_ptr == nullptr) {
    inst->coupled_ptr = static_cast<double*>(in->data);
  } else {
    return FUSE_ERR_INVALID;
  }
  return FUSE_OK;
}

fuse_status p_advance(fuse_provider_ctx* self, const fuse_step_request* in, fuse_step_report* out) {
  Instance* inst = as_instance(self);
  if (inst == nullptr || in == nullptr || out == nullptr) return FUSE_ERR_INVALID;
  if (inst->coupled_ptr != nullptr) inst->system.set_coupled(*inst->coupled_ptr);
  const double t_begin = static_cast<double>(in->t_begin.numerator) /
                        static_cast<double>(in->t_begin.denominator);
  const double t_end = static_cast<double>(in->t_end.numerator) /
                      static_cast<double>(in->t_end.denominator);
  const auto stepped = inst->system.advance_step(t_begin, t_end);
  if (!stepped.ok()) return FUSE_ERR_RUNTIME;
  if (inst->state_ptr != nullptr) *inst->state_ptr = inst->system.representative_state();

  out->struct_size = sizeof(fuse_step_report);
  out->requires_checkpoint = 0;
  out->requires_restore = 0;
  out->step = in->step;
  out->iteration = in->iteration;
  out->reserved = 0;
  out->t_begin = in->t_begin;
  out->t_end = in->t_end;
  return FUSE_OK;
}

fuse_status p_save_state(fuse_provider_ctx* self, const fuse_null*, fuse_null*) {
  Instance* inst = as_instance(self);
  if (inst == nullptr) return FUSE_ERR_INVALID;
  inst->saved_state = inst->system.state();
  inst->has_checkpoint = true;
  return FUSE_OK;
}

fuse_status p_restore_state(fuse_provider_ctx* self, const fuse_null*, fuse_null*) {
  Instance* inst = as_instance(self);
  if (inst == nullptr || !inst->has_checkpoint) return FUSE_ERR_STATE;
  inst->system.set_state(inst->saved_state);
  if (inst->state_ptr != nullptr) *inst->state_ptr = inst->system.representative_state();
  return FUSE_OK;
}

fuse_status p_capabilities(fuse_provider_ctx*, const fuse_null*, fuse_capability_set* out) {
  if (out == nullptr) return FUSE_ERR_INVALID;
  out->struct_size = sizeof(fuse_capability_set);
  out->flags = FUSE_CAP_CHECKPOINT;
  return FUSE_OK;
}

const fuse_provider_abi_v1 kUTable = {
    sizeof(fuse_provider_abi_v1), FUSE_ABI_VERSION,
    p_version, u_create, p_destroy, p_describe, p_bind, p_advance,
    p_save_state, p_restore_state, p_capabilities,
    nullptr /* save_restart_blob */, nullptr /* load_restart_blob */,
};

const fuse_provider_abi_v1 kVTable = {
    sizeof(fuse_provider_abi_v1), FUSE_ABI_VERSION,
    p_version, v_create, p_destroy, p_describe, p_bind, p_advance,
    p_save_state, p_restore_state, p_capabilities,
    nullptr /* save_restart_blob */, nullptr /* load_restart_blob */,
};

}  // namespace

}  // extern "C"

const fuse_provider_abi_v1* fuse_gray_scott_u_provider_abi(std::uint32_t abi_version) {
  return abi_version == FUSE_ABI_VERSION ? &kUTable : nullptr;
}

const fuse_provider_abi_v1* fuse_gray_scott_v_provider_abi(std::uint32_t abi_version) {
  return abi_version == FUSE_ABI_VERSION ? &kVTable : nullptr;
}

}  // namespace fuse::physics::fe
