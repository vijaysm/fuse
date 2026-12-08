// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// Drives an arbitrary fuse_provider_abi_v1 table (include/fuse/abi/
/// provider.h) as a fuse::Component -- the one piece of C++ that turns a
/// provider-ABI reference participant (gray_scott_provider.hpp,
/// diffusion_reaction_provider.hpp) into something a real
/// fuse::ComponentSet/CouplingGraph run can hold.
///
/// NOT fuse's own internal ProviderAdapter (src/abi/provider_adapter.cpp):
/// that class is built into fuse-abi-objects, an OBJECT library that
/// fuse-abi-shared/fuse-abi-static (aliased fuse::abi/fuse::abi-static)
/// link PRIVATE via $<BUILD_LOCAL_INTERFACE:...> (src/CMakeLists.txt) --
/// a SEPARATE target from fuse::runtime, which fuse-abi-objects itself
/// depends on (PUBLIC), not the reverse. physics-kit/CMakeLists.txt links
/// fuse::runtime, fuse::backend, fuse::num and fuse::linalg only, never
/// fuse::abi, so ProviderAdapter's symbols are simply not part of what
/// physics-kit builds against. This class is a SEPARATE, independent
/// implementation of the same idea, which the provider ABI's own stability
/// contract exists to make possible: "the coupler drives a plugin through
/// this table" (provider.h's own header comment) does not say WHICH
/// coupler -- any host speaking the table, fuse's own internal one or this
/// one, is a legitimate driver. Only entities describe()/bind() actually
/// reports are touched; a table member fuse does not define here
/// (save_restart_blob/load_restart_blob, the adjoint pair) is simply never
/// called, the same struct_size-gated pattern ProviderAdapter itself
/// follows (abi-design.md rule 2).
///
/// SCOPE. `entity_count` is fixed at construction and used for EVERY field
/// this table describes (both gray_scott_provider.hpp tables report only
/// scalar, one-entity fields, so the default of 1 is exact for them); a
/// provider with per-field entity counts needs a richer constructor this
/// class does not yet offer. Device fields (FUSE_MEMSPACE_DEVICE) are
/// refused (E-PHYSICS-PROVIDER-MEMSPACE): this bridge allocates host
/// storage only.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fuse/abi/provider.h"
#include "fuse/runtime/component.hpp"

namespace fuse::physics::fe {

class ProviderComponent final : public fuse::Component {
 public:
  ProviderComponent(std::string name, const fuse_provider_abi_v1* table, std::size_t entity_count = 1);
  ~ProviderComponent() override;

  [[nodiscard]] std::string name() const override { return name_; }

  fuse::Result<void> register_fields(fuse::FieldRegistry& registry,
                                     const fuse::CouplingGraph& graph) override;
  fuse::Result<void> advance(const fuse::StepContext& ctx) override;
  fuse::Result<void> save_state() override;
  fuse::Result<void> restore_state() override;
  [[nodiscard]] std::uint64_t capabilities() const override;

 private:
  std::string name_;
  const fuse_provider_abi_v1* table_;
  std::size_t entity_count_;
  void* instance_ = nullptr;  // fuse_provider_ctx*, opaque to this header
  std::vector<std::string> field_names_;
  std::vector<std::vector<double>> storage_;
};

}  // namespace fuse::physics::fe
