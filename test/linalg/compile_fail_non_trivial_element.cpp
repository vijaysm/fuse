// SPDX-License-Identifier: BSD-3-Clause
// MUST NOT COMPILE. Registered with WILL_FAIL, paired with the control
// below it, the same shape field/compile_fail_dangling_span.cpp uses.
//
// dist_vector.hpp's own BasicDistVector<T> static_asserts
// std::is_trivially_copyable_v<T>: a type with a user-provided destructor
// (so it is NOT trivially copyable) must be refused at the point
// BasicDistVector<T> is named, not later when a ghost exchange tries to
// byte-copy it.

#include "fuse/linalg/dist_vector.hpp"

struct NotTriviallyCopyable {
  ~NotTriviallyCopyable() {}  // a user-provided destructor: not trivially copyable
  int value = 0;
};

int main() {
  auto exchanger = fuse::linalg::make_serial_exchanger();
  auto reducer = fuse::linalg::make_serial_reducer();
  fuse::linalg::BasicDistVector<NotTriviallyCopyable> v(1, exchanger, reducer);
  return v.owned_size() == 1 ? 0 : 1;
}
