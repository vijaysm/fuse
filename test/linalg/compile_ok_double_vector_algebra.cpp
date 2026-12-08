// SPDX-License-Identifier: BSD-3-Clause
// The control for compile_fail_float_vector_algebra.cpp: the SAME
// shape (construct, call dot()), on BasicDistVector<double> (= DistVector),
// for which VectorAlgebraElement is true -- this MUST build, so the
// paired test's failure is known to be about the element type, not a
// typo or a missing include.

#include "fuse/linalg/dist_vector.hpp"

int main() {
  auto exchanger = fuse::linalg::make_serial_exchanger();
  auto reducer = fuse::linalg::make_serial_reducer();
  fuse::linalg::DistVector v(4, exchanger, reducer);
  const double d = v.dot(v);
  return static_cast<int>(d);
}
