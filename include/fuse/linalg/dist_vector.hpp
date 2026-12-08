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
/// any trivially copyable `T` -- construction,
/// `data()`/`owned_size()`/`ghost_size()`/`size()`, `update_ghosts()`,
/// `copy_from()`, `set_zero()` move or zero `T`'s bytes with no arithmetic
/// on them, the same "an operation that only moves values moves the
/// limbs" posture `Reducer::allgather`'s int64 overload already takes
/// (comm.hpp). The arithmetic methods below -- `axpy`, `scale`, `dot`,
/// `norm2`, `norm_inf` -- are defined only where a cross-rank reduction of
/// `T` exists: `VectorAlgebraElement<T>` below names exactly that set,
/// `double` and `float` (its own comment has the double-to-float widening
/// this reduction takes, and why `dot`/`norm2`/`norm_inf` return `double`
/// regardless of `T`). `DistVector = BasicDistVector<double>` is the one
/// type every existing caller already names; it is unaffected by `T`
/// ever being anything else, the same precedent
/// `fuse::BasicFieldRef<T>`/`fuse::FieldRef` (`fuse/field/field_ref.hpp`)
/// already sets for a type with one overwhelmingly common instantiation
/// named by its own alias.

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
/// `double` and `float`. `fuse::linalg::Reducer`'s own `sum()`/`max()`
/// (comm.hpp) reduce `double` alone; a `float` reduction widens every
/// value to `double` first (below) and reduces through that SAME
/// double-typed `sum()`/`max()`, so no new `Reducer` virtual is needed
/// for it. Extending `Reducer` with a closed list of further typed
/// overloads (the same `FUSE_ARITHMETIC_TYPE`-style X-macro mechanism
/// `include/fuse/num/arithmetic_types.def` already uses for `dd`/`qd`)
/// widens this set by editing this ONE definition; nothing else in
/// `BasicDistVector` changes shape when it does, because every arithmetic
/// method below is gated on this concept alone, not re-templated or
/// re-declared.
///
/// WHY A FLOAT PRODUCT WIDENS TO DOUBLE EXACTLY. A binary32 (`float`)
/// value has a 24-bit significand (23 stored, plus the implicit leading
/// bit); the product of two such values needs at most 24 + 24 = 48
/// significand bits to represent exactly -- inside binary64 (`double`)'s
/// own 53-bit significand, so casting both operands to `double` before
/// multiplying introduces NO rounding in the multiplication itself. The
/// EXPONENT RANGE this also requires: binary32's own exponent range
/// (normal down to 2^-126, subnormal down to 2^-149, up to just under
/// 2^128) means the product of two finite binary32 values has an exponent
/// within roughly [-298, 254] -- entirely inside binary64's own
/// representable exponent range ([-1074, 1023] including subnormals),
/// for EVERY finite pair, never a case that can be chosen to fail.
/// Outside "finite" (a NaN or an infinity among the operands) the product
/// is a NaN or an infinity in either precision, the same IEEE-754
/// propagation rule either way -- not a precision question. Each method
/// below therefore casts every element to `double` BEFORE any arithmetic
/// on it, accumulates in `double`, and reduces in `double`: for `T =
/// double` this cast is the identity (no rounding: bit for bit the same
/// expression this type already evaluated before `float` joined this
/// concept), so the `double` behaviour below is UNCHANGED.
///
/// RETURN TYPE: `double`, for every `T` this concept admits, never `T`.
/// `dot()`/`norm2()`/`norm_inf()` accumulate in `double` regardless of
/// `T` (above); returning the accumulated value itself, rather than
/// rounding it down to `T` on the way out, lets a caller compare it
/// against a tolerance in the precision it was actually computed in -- a
/// caller that wants a `T` converts explicitly. `include/fuse/linalg/
/// pcg.hpp` and `gmres.hpp` already read every one of these as `const
/// double` (`pcg.hpp:77,92,103,107,113,121,134,142`;
/// `gmres.hpp:129,149,183,186,249`); nothing found there needs `T` back
/// from a reduction once a native Krylov solver over this element type is
/// templated.
template <class T>
concept VectorAlgebraElement = std::same_as<T, double> || std::same_as<T, float>;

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

  /// The owned-block partial dot, each product widened to `double` BEFORE
  /// the sum (`VectorAlgebraElement`'s own comment: exact for any finite
  /// `T` this concept admits), reduced across every participant. Reads
  /// only `[0, owned_size())` of `this` and `other` -- a caller that wants
  /// the ghost region included has mixed up which block means what.
  [[nodiscard]] double dot(const BasicDistVector& other) const
    requires VectorAlgebraElement<T>
  {
    check_same_distribution(*this, other, "dot");
    double local = 0.0;
    for (std::size_t i = 0; i < owned_n_; ++i)
      local += static_cast<double>(storage_[i]) * static_cast<double>(other.storage_[i]);
    return reducer_->sum(local);
  }
  /// `sqrt(dot(*this, *this))`.
  [[nodiscard]] double norm2() const
    requires VectorAlgebraElement<T>
  {
    return std::sqrt(dot(*this));
  }
  /// The owned-block partial max absolute value, each entry widened to
  /// `double` before the comparison (exact: taking an absolute value
  /// rounds nothing, in either precision), reduced (via `Reducer::max`)
  /// across every participant.
  [[nodiscard]] double norm_inf() const
    requires VectorAlgebraElement<T>
  {
    double local = 0.0;
    for (std::size_t i = 0; i < owned_n_; ++i)
      local = std::max(local, std::fabs(static_cast<double>(storage_[i])));
    return reducer_->max(local);
  }

  /// `this <- this + a * x`, owned block AND ghost region both (an axpy
  /// is elementwise and needs no communication either way; leaving the
  /// ghost region stale here would silently disagree with whichever of
  /// `this`/`x` was updated more recently). ELEMENTWISE IN `T`: unlike
  /// dot/norm2/norm_inf above, this never accumulates across entries --
  /// there is no running sum whose rounding grows with `owned_size()` for
  /// widening to `double` to avoid. Each entry's own update takes exactly
  /// one rounding, in `T`'s own precision, either way, so computing it in
  /// `T` is both the plain reading of "axpy in T" and no less accurate
  /// than a promote-then-narrow alternative would be.
  void axpy(T a, const BasicDistVector& x)
    requires VectorAlgebraElement<T>
  {
    check_same_distribution(*this, x, "axpy");
    FUSE_ASSERT(size() == x.size(),
               "BasicDistVector::axpy: total sizes disagree ({} vs {}); the two vectors carry a "
               "different number of ghosts",
               size(), x.size());
    for (std::size_t i = 0; i < storage_.size(); ++i) storage_[i] += a * x.storage_[i];
  }
  /// `this <- a * this`, elementwise in `T` -- the same reasoning as
  /// `axpy` above (no cross-entry accumulation to protect by widening).
  void scale(T a)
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
