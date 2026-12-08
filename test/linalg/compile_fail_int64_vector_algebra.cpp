// SPDX-License-Identifier: BSD-3-Clause
// MUST NOT COMPILE. Registered with WILL_FAIL, paired with the control
// below it so that "the build failed" cannot pass for the wrong reason
// (the same pairing field/compile_fail_dangling_span.cpp uses).
//
// dist_vector.hpp's own VectorAlgebraElement concept gates dot()/norm2()/
// norm_inf()/axpy()/scale() to exactly the element types this header
// gives a cross-rank reduction for -- double and float. A
// BasicDistVector<std::int64_t> compiles for storage and exchange (the
// other test in this pair) but calling dot() on one must not.

#include "fuse/linalg/dist_vector.hpp"

#include <cstdint>

int main() {
  auto exchanger = fuse::linalg::make_serial_exchanger();
  auto reducer = fuse::linalg::make_serial_reducer();
  fuse::linalg::BasicDistVector<std::int64_t> v(4, exchanger, reducer);
  const double d = v.dot(v);  // no such member for int64_t: VectorAlgebraElement<std::int64_t> is false
  return static_cast<int>(d);
}
