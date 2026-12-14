// SPDX-License-Identifier: BSD-3-Clause
// The control for compile_fail_non_trivial_element.cpp: the SAME shape
// (construct a BasicDistVector of a plain struct), for a type that IS
// trivially copyable -- this MUST build, so the paired test's failure is
// known to be about trivial copyability, not a typo or a missing include.

#include "fuse/linalg/dist_vector.hpp"

struct TriviallyCopyable {
  int value = 0;
};

int main() {
  auto exchanger = fuse::linalg::make_serial_exchanger();
  auto reducer = fuse::linalg::make_serial_reducer();
  fuse::linalg::BasicDistVector<TriviallyCopyable> v(1, exchanger, reducer);
  return v.owned_size() == 1 ? 0 : 1;
}
