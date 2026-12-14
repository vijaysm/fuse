// SPDX-License-Identifier: BSD-3-Clause
#pragma once
// How physics-kit raises an error.
//
// Every refusal in physics-kit goes through fuse::physics::refuse(), which
// raises a fuse::InvalidArgument through the error path of the coupler
// (fuse/base/error.hpp): the on-error policy runs (FUSE_ON_ERROR: throw,
// print a backtrace, wait for a debugger, or abort), the error carries the
// source location of the refusing call and the rank, and in a build with
// FUSE_ENABLE_EXCEPTIONS=OFF the process reports the error and aborts. A
// throw of a standard-library exception would do none of that, and
// tools/check-invariants.py refuses one in physics-kit/src and
// physics-kit/include as it does in the coupler.
//
// The message of a refusal ends with its code in parentheses, for example
// "(E-PHYSICS-BC-UNMATCHED)"; fuse::Error::what() is that message prefixed
// with "[InvalidArgument] ".

#include <source_location>
#include <string>

#include "fuse/base/error.hpp"

namespace fuse::physics {

/// Raises fuse::InvalidArgument with `message`, located at the caller.
[[noreturn]] inline void refuse(const std::string& message,
                                std::source_location where = std::source_location::current()) {
  ::fuse::detail::raise<::fuse::InvalidArgument>("InvalidArgument", message, where);
}

}  // namespace fuse::physics
