// SPDX-License-Identifier: BSD-3-Clause
// fuse::linalg::agree_outcome -- see collective_agreement.hpp's own
// header comment for the algorithm and why this is not a second overload
// of fuse::agree_outcome (fuse/field/collective_agreement.hpp).

#include "fuse/linalg/collective_agreement.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace fuse::linalg {

std::string format_agreed_refusal(std::string_view phase, int origin_rank, int refusing_ranks,
                                   int communicator_size, std::string_view origin_code,
                                   std::string_view origin_message) {
  return std::string(phase) + ": rank " + std::to_string(origin_rank) + " of " +
         std::to_string(communicator_size) + " refused (" + std::to_string(refusing_ranks) +
         " refusing rank(s); the lowest-numbered is reported) with " + std::string(origin_code) + ": " +
         std::string(origin_message);
}

Result<void> agree_outcome(const std::shared_ptr<const Reducer>& reducer, const Result<void>& local,
                            std::string_view agreed_code, std::string_view phase) {
  const int rank = reducer->rank();
  const int size = reducer->size();
  // Every reduced quantity below is an integer no larger than size() or the
  // length of one message, held in a double. Sums and maxima of such
  // integers are exact in binary64, so the conversions back are exact.
  const double refused = local.ok() ? 0.0 : 1.0;
  const double max_candidate = reducer->max(refused * static_cast<double>(size - rank));
  const int refusing_ranks = static_cast<int>(reducer->sum(refused));
  if (refusing_ranks == 0) return Result<void>::success();
  const int origin_rank = size - static_cast<int>(max_candidate);

  // Only the origin contributes a payload (its code, a NUL, its message),
  // so the common width is the length of the origin's payload exactly.
  std::string own_payload;
  if (rank == origin_rank) {
    own_payload = local.error().code;
    own_payload.push_back('\0');
    own_payload += local.error().message;
  }
  const auto width = static_cast<std::size_t>(reducer->max(static_cast<double>(own_payload.size())));
  std::vector<std::int64_t> send(width, 0);
  for (std::size_t i = 0; i < own_payload.size(); ++i) send[i] = static_cast<unsigned char>(own_payload[i]);
  std::vector<std::int64_t> recv(width * static_cast<std::size_t>(size), 0);
  reducer->allgather(send.data(), width, recv.data());

  const std::int64_t* origin_slice = recv.data() + static_cast<std::size_t>(origin_rank) * width;
  std::string origin_code;
  std::string origin_message;
  std::size_t i = 0;
  for (; i < width && origin_slice[i] != 0; ++i) origin_code.push_back(static_cast<char>(origin_slice[i]));
  for (++i; i < width; ++i) origin_message.push_back(static_cast<char>(origin_slice[i]));

  Failure failure{std::string(agreed_code),
                  format_agreed_refusal(phase, origin_rank, refusing_ranks, size, origin_code, origin_message)};
  failure.origin_rank = origin_rank;
  failure.origin_code = origin_code;
  return failure;
}

}  // namespace fuse::linalg
