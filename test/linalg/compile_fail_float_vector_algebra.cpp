// MUST NOT COMPILE. Registered with WILL_FAIL, paired with the control
// below it so that "the build failed" cannot pass for the wrong reason
// (the same pairing field/compile_fail_dangling_span.cpp uses).
//
// dist_vector.hpp's own VectorAlgebraElement concept gates dot()/norm2()/
// norm_inf()/axpy()/scale() to exactly the element types
// fuse::linalg::Reducer's own sum()/max() reduce today -- double alone.
// A BasicDistVector<float> compiles for storage and exchange (the other
// test in this pair) but calling dot() on one must not.

#include "fuse/linalg/dist_vector.hpp"

int main() {
  auto exchanger = fuse::linalg::make_serial_exchanger();
  auto reducer = fuse::linalg::make_serial_reducer();
  fuse::linalg::BasicDistVector<float> v(4, exchanger, reducer);
  const double d = v.dot(v);  // no such member for float: VectorAlgebraElement<float> is false
  return static_cast<int>(d);
}
