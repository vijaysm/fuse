// SPDX-License-Identifier: BSD-3-Clause
#pragma once

/// A dense vector split across participants by row: each one holds an
/// OWNED block in its own local order, plus a GHOST region -- copies of
/// entries other participants own, refreshed on request rather than kept
/// continuously in sync. `DistSparseMatrix::apply` is the reason the ghost
/// region exists at all: `y = A x` needs the off-process columns' current
/// values, and a ghost update is the one communication step that supplies
/// them (docs/dev/linalg-distributed.md has the full layout).
///
/// Communication is injected (`fuse::linalg::Reducer`,
/// `fuse::linalg::GhostExchanger`, comm.hpp), never included: this header
/// names neither `mpi.h` nor any MPI type, the same boundary `linalg`'s
/// position in docs/dev/layering.md requires (it depends on `base` alone).
///
/// TWO LEVELS. `BasicDistVector<T>` offers storage and ghost exchange for
/// any trivially copyable, standard-layout `T` -- construction,
/// `data()`/`owned_size()`/`ghost_size()`/`size()`, `update_ghosts()`,
/// `copy_from()`, `set_zero()` move or zero `T`'s bytes with no arithmetic
/// on them, the same "an operation that only moves values moves the
/// limbs" posture `Reducer::allgather`'s int64 overload already takes
/// (comm.hpp). The arithmetic methods below -- `axpy`, `scale`, `dot`,
/// `norm2`, `norm_inf` -- are defined only where a cross-rank reduction of
/// `T` exists: `VectorAlgebraElement<T>` below names exactly that set,
/// which at this point in `fuse::linalg::Reducer`'s own development
/// (comm.hpp: `sum`/`max` are `double`-only) is `double` alone.
/// `DistVector = BasicDistVector<double>` is the one type every existing
/// caller already names; it is unaffected by `T` ever being anything
/// else, the same precedent `fuse::BasicFieldRef<T>`/`fuse::FieldRef`
/// (`fuse/field/field_ref.hpp`) already sets for a type with one
/// overwhelmingly common instantiation named by its own alias.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "fuse/base/error.hpp"
#include "fuse/linalg/comm.hpp"

namespace fuse::linalg {

/// The element types `BasicDistVector`'s own arithmetic is defined for:
/// exactly the types `fuse::linalg::Reducer`'s own `sum()`/`max()` reduce
/// (comm.hpp), which is `double` alone. Extending `Reducer` with a closed
/// list of typed overloads (the same
/// `FUSE_ARITHMETIC_TYPE`-style X-macro mechanism
/// `include/fuse/num/arithmetic_types.def` already uses for `dd`/`qd`)
/// widens this set by editing this ONE definition; nothing else in
/// `BasicDistVector` changes shape when it does, because every arithmetic
/// method below is gated on this concept alone, not re-templated or
/// re-declared.
template <class T>
concept VectorAlgebraElement = std::same_as<T, double>;

template <class T>
class BasicDistVector {
 public:
  // Trivially copyable alone, not also standard layout: [basic.types.general]
  // guarantees that copying the OBJECT REPRESENTATION (the bytes) of a
  // trivially copyable object into storage of the same type and reading it
  // back reproduces the original value, with no further condition on the
  // object's layout -- GhostExchanger::update_bytes (comm.hpp) moves T's
  // bytes exactly this way, never interpreting a member's own offset, so a
  // non-standard-layout T (a base class, members with mixed access control)
  // is exchanged just as soundly as a plain struct.
  static_assert(std::is_trivially_copyable_v<T>,
                "BasicDistVector<T>: T must be trivially copyable. "
                "GhostExchanger::update_bytes (comm.hpp) moves T's bytes directly with no "
                "per-element arithmetic; a T without a well-defined, uniform byte image cannot "
                "be exchanged this way.");

  /// `owned_n` entries owned by this participant; the ghost count is
  /// `exchanger->ghost_size()` (comm.hpp's header comment states why that
  /// is where it comes from rather than a fourth argument here). Storage
  /// is one contiguous buffer, owned block first, so `data()` matches the
  /// layout `DistSparseMatrix::apply`'s local CSR products read directly.
  /// Value-initialised: every entry, owned and ghost, starts as `T{}` --
  /// for a trivial `T` this zeroes the full object representation,
  /// padding bytes included (the same zero-fill a `std::vector<T>(n)` of
  /// any trivial `T` already performs; `test/linalg/basic_dist_vector_test.cpp`
  /// checks this on a struct with padding).
  BasicDistVector(std::size_t owned_n, std::shared_ptr<const GhostExchanger> exchanger,
                  std::shared_ptr<const Reducer> reducer)
      : storage_(owned_n + (exchanger ? exchanger->ghost_size() : 0)),
        owned_n_(owned_n),
        exchanger_(std::move(exchanger)),
        reducer_(std::move(reducer)) {
    FUSE_ASSERT(exchanger_ != nullptr, "BasicDistVector built with a null GhostExchanger");
    FUSE_ASSERT(reducer_ != nullptr, "BasicDistVector built with a null Reducer");
  }

  [[nodiscard]] T* data() noexcept { return storage_.data(); }
  [[nodiscard]] const T* data() const noexcept { return storage_.data(); }
  [[nodiscard]] std::size_t owned_size() const noexcept { return owned_n_; }
  [[nodiscard]] std::size_t ghost_size() const noexcept { return storage_.size() - owned_n_; }
  [[nodiscard]] std::size_t size() const noexcept { return storage_.size(); }

  /// `data()[owned_size() + g]` becomes `exchanger`'s current answer for
  /// ghost `g`, for every `g`. COLLECTIVE under MPI -- see
  /// `GhostExchanger::update`'s own documentation. For `T = double` this
  /// calls `GhostExchanger::update` directly, exactly as before this
  /// type became a template (bit for bit the same call); for any other
  /// `T` it calls the byte-and-size `GhostExchanger::update_bytes`
  /// instead, which an exchanger that has not implemented it refuses by
  /// name (comm.hpp).
  [[nodiscard]] Result<void> update_ghosts() {
    if constexpr (std::is_same_v<T, double>) {
      return exchanger_->update(storage_.data(), owned_n_, storage_.data() + owned_n_, ghost_size());
    } else {
      return exchanger_->update_bytes(reinterpret_cast<const std::byte*>(storage_.data()), owned_n_,
                                      sizeof(T), reinterpret_cast<std::byte*>(storage_.data() + owned_n_),
                                      ghost_size());
    }
  }

  /// The owned-block partial dot, reduced across every participant. Reads
  /// only `[0, owned_size())` of `this` and `other` -- a caller that wants
  /// the ghost region included has mixed up which block means what.
  [[nodiscard]] double dot(const BasicDistVector& other) const
    requires VectorAlgebraElement<T>
  {
    check_same_distribution(*this, other, "dot");
    double local = 0.0;
    for (std::size_t i = 0; i < owned_n_; ++i) local += storage_[i] * other.storage_[i];
    return reducer_->sum(local);
  }
  /// `sqrt(dot(*this, *this))`.
  [[nodiscard]] double norm2() const
    requires VectorAlgebraElement<T>
  {
    return std::sqrt(dot(*this));
  }
  /// The owned-block partial max absolute value, reduced (via
  /// `Reducer::max`) across every participant.
  [[nodiscard]] double norm_inf() const
    requires VectorAlgebraElement<T>
  {
    double local = 0.0;
    for (std::size_t i = 0; i < owned_n_; ++i) local = std::max(local, std::fabs(storage_[i]));
    return reducer_->max(local);
  }

  /// `this <- this + a * x`, owned block AND ghost region both (an axpy
  /// is elementwise and needs no communication either way; leaving the
  /// ghost region stale here would silently disagree with whichever of
  /// `this`/`x` was updated more recently).
  void axpy(double a, const BasicDistVector& x)
    requires VectorAlgebraElement<T>
  {
    check_same_distribution(*this, x, "axpy");
    FUSE_ASSERT(size() == x.size(),
               "BasicDistVector::axpy: total sizes disagree ({} vs {}); the two vectors carry a "
               "different number of ghosts",
               size(), x.size());
    for (std::size_t i = 0; i < storage_.size(); ++i) storage_[i] += a * x.storage_[i];
  }
  void scale(double a)
    requires VectorAlgebraElement<T>
  {
    for (T& v : storage_) v *= a;
  }

  /// Every entry, owned and ghost, becomes `T{}` -- the same
  /// value-initialised state construction leaves it in, zeroing padding
  /// for a non-scalar `T` the same way (trivial copy-assignment of a
  /// trivially copyable type copies the full object representation, so
  /// assigning a zeroed temporary zeroes the destination's padding too).
  void set_zero() { std::fill(storage_.begin(), storage_.end(), T{}); }

  /// Copies both the owned block AND the ghost region (the present
  /// contract, unchanged by this type becoming a template: `storage_ =
  /// other.storage_` always copied the whole buffer, never just the
  /// owned block).
  void copy_from(const BasicDistVector& other) {
    check_same_distribution(*this, other, "copy_from");
    FUSE_ASSERT(size() == other.size(),
               "BasicDistVector::copy_from: total sizes disagree ({} vs {}); the two vectors "
               "carry a different number of ghosts",
               size(), other.size());
    storage_ = other.storage_;
  }

 private:
  /// Preconditions here are caller mistakes (two vectors built against
  /// different distributions), not a runtime outcome -- throws rather
  /// than returning a Result, the same split `least_squares.cpp`'s
  /// `check_shape` draws between a caller's shape error and a
  /// Result-carried failure.
  static void check_same_distribution(const BasicDistVector& a, const BasicDistVector& b, const char* op) {
    if (a.owned_size() != b.owned_size()) {
      FUSE_THROW(InvalidArgument,
                "BasicDistVector::{}: owned sizes disagree ({} vs {}); the two vectors were not "
                "built against the same distribution",
                op, a.owned_size(), b.owned_size());
    }
  }

  std::vector<T> storage_;  ///< [0, owned_n_) owned, [owned_n_, size()) ghost
  std::size_t owned_n_ = 0;
  std::shared_ptr<const GhostExchanger> exchanger_;
  std::shared_ptr<const Reducer> reducer_;
};

/// The one state-vector type every existing caller names; see this
/// header's own "TWO LEVELS" paragraph for why `T` being open-ended does
/// not change anything for this instantiation.
using DistVector = BasicDistVector<double>;

}  // namespace fuse::linalg
