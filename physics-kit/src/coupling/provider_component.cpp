// SPDX-License-Identifier: BSD-3-Clause
#include "fuse_physics/coupling/provider_component.hpp"

#include <vector>

#include "fuse/abi/types.h"
#include "fuse_physics/refuse.hpp"

namespace fuse::physics::fe {

namespace {

using fuse::CouplingGraph;
using fuse::FieldId;
using fuse::FieldRef;
using fuse::FieldRegistry;
using fuse::Layout;
using fuse::MemorySpace;

fuse_provider_ctx* as_ctx(void* p) { return reinterpret_cast<fuse_provider_ctx*>(p); }

}  // namespace

ProviderComponent::ProviderComponent(std::string name, const fuse_provider_abi_v1* table,
                                     std::size_t entity_count)
    : name_(std::move(name)), table_(table), entity_count_(entity_count) {
  if (table_ == nullptr) {
    refuse("ProviderComponent: null provider table for '" + name_ + "'");
  }
  fuse_provider_instance created{sizeof(fuse_provider_instance), nullptr};
  const fuse_status status = table_->create(nullptr, nullptr, &created);
  if (status != FUSE_OK) {
    refuse("ProviderComponent '" + name_ + "': provider create() failed with status " +
          std::to_string(status));
  }
  instance_ = created.self;
}

ProviderComponent::~ProviderComponent() {
  if (table_ != nullptr && instance_ != nullptr) {
    table_->destroy(as_ctx(instance_), nullptr, nullptr);
  }
}

fuse::Result<void> ProviderComponent::register_fields(FieldRegistry& registry, const CouplingGraph& graph) {
  fuse_field_table probe{sizeof(fuse_field_table), nullptr, 0, 0};
  if (table_->describe(as_ctx(instance_), nullptr, &probe) != FUSE_OK) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-DESCRIBE",
                        "ProviderComponent '" + name_ + "': describe() (query) failed"};
  }
  std::vector<fuse_field_spec> specs(probe.written);
  fuse_field_table filled{sizeof(fuse_field_table), specs.data(), probe.written, 0};
  if (!specs.empty() && table_->describe(as_ctx(instance_), nullptr, &filled) != FUSE_OK) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-DESCRIBE",
                        "ProviderComponent '" + name_ + "': describe() (fill) failed"};
  }

  const auto cid = graph.find_component(name_);
  if (!cid.has_value()) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-COMPONENT",
                        "ProviderComponent: component '" + name_ + "' not in graph"};
  }

  field_names_.clear();
  storage_.clear();
  for (const fuse_field_spec& spec : specs) {
    if (spec.memspace != FUSE_MEMSPACE_HOST) {
      return fuse::Failure{"E-PHYSICS-PROVIDER-MEMSPACE",
                          "ProviderComponent '" + name_ + "': field '" + std::string(spec.name) +
                              "' asks for a non-host memory space, which this bridge does not "
                              "allocate"};
    }
    const std::string field_name(spec.name);
    FieldId resolved{};
    bool found = false;
    for (const FieldId f : graph.component(*cid).fields) {
      if (graph.field(f).name == field_name) {
        resolved = f;
        found = true;
        break;
      }
    }
    if (!found) {
      return fuse::Failure{"E-PHYSICS-PROVIDER-FIELD",
                          "ProviderComponent '" + name_ + "': provider field '" + field_name +
                              "' is not declared on this component in the graph"};
    }

    const std::size_t width = entity_count_ * static_cast<std::size_t>(spec.components);
    storage_.emplace_back(width, 0.0);
    field_names_.push_back(field_name);
    double* base = storage_.back().data();

    auto bound = registry.bind(
        resolved, FieldRef{base, Layout{.stride = static_cast<std::int64_t>(spec.components), .count = entity_count_},
                          MemorySpace::Host});
    if (!bound.ok()) return bound.error();

    fuse_field_view view{sizeof(fuse_field_view)};
    view.handle = static_cast<std::int32_t>(storage_.size() - 1);
    view.element_type = FUSE_ELEMENT_F64;
    view.memspace = FUSE_MEMSPACE_HOST;
    view.ownership = FUSE_OWNERSHIP_OWNED;
    view.components = spec.components;
    view.count = entity_count_;
    view.owned_count = entity_count_;
    view.stride = spec.components;
    view.component_stride = 1;
    view.data = base;
    view.window_samples = 0;
    view.reserved = 0;
    view.gradient_size = 0;
    if (table_->bind(as_ctx(instance_), &view, nullptr) != FUSE_OK) {
      return fuse::Failure{"E-PHYSICS-PROVIDER-BIND",
                          "ProviderComponent '" + name_ + "': bind() failed for field '" +
                              field_name + "'"};
    }
  }
  return fuse::Result<void>::success();
}

fuse::Result<void> ProviderComponent::advance(const fuse::StepContext& ctx) {
  fuse_step_request req{sizeof(fuse_step_request)};
  req.component = name_.c_str();
  req.t_begin = fuse_exact_time{ctx.t_begin.num(), ctx.t_begin.den()};
  req.t_end = fuse_exact_time{ctx.t_end.num(), ctx.t_end.den()};
  req.step = ctx.step;
  req.iteration = ctx.iteration;
  req.requires_checkpoint = 0;
  req.requires_restore = 0;
  req.reserved = 0;

  fuse_step_report report{sizeof(fuse_step_report)};
  const fuse_status status = table_->advance(as_ctx(instance_), &req, &report);
  if (status != FUSE_OK) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-ADVANCE",
                        "ProviderComponent '" + name_ + "': advance() failed with status " +
                            std::to_string(status)};
  }
  return fuse::Result<void>::success();
}

fuse::Result<void> ProviderComponent::save_state() {
  if (table_->save_state == nullptr) return fuse::Result<void>::success();
  if (table_->save_state(as_ctx(instance_), nullptr, nullptr) != FUSE_OK) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-SAVE",
                        "ProviderComponent '" + name_ + "': save_state() failed"};
  }
  return fuse::Result<void>::success();
}

fuse::Result<void> ProviderComponent::restore_state() {
  if (table_->restore_state == nullptr) return fuse::Result<void>::success();
  if (table_->restore_state(as_ctx(instance_), nullptr, nullptr) != FUSE_OK) {
    return fuse::Failure{"E-PHYSICS-PROVIDER-RESTORE",
                        "ProviderComponent '" + name_ + "': restore_state() failed"};
  }
  return fuse::Result<void>::success();
}

std::uint64_t ProviderComponent::capabilities() const {
  bool rollback = false;
  if (table_->capabilities != nullptr) {
    fuse_capability_set caps{sizeof(fuse_capability_set), 0};
    if (table_->capabilities(as_ctx(instance_), nullptr, &caps) == FUSE_OK) {
      rollback = (caps.flags & FUSE_CAP_CHECKPOINT) != 0;
    }
  }
  // hidden_state=true unconditionally: the provider's own internal state
  // (gray_scott_provider.hpp's own Instance::system) is never registered
  // through this bridge's FieldRegistry, so FUSE's byte-for-byte rollback
  // verification cannot see it regardless of whether rollback itself works.
  // Bitwise determinism: both reference participants behind this bridge
  // are a deterministic dense Newton iteration (crank_nicolson_step.cpp's
  // own solve_dense_linear_system(), sequential Gaussian elimination with
  // partial pivoting) -- no RNG, and no reduction whose summation order
  // could vary from run to run.
  return fuse::make_capabilities(rollback, fuse::DeterminismLevel::Bitwise, /*hidden_state=*/true);
}

}  // namespace fuse::physics::fe
