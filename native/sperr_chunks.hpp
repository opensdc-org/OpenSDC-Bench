#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace lfcb {
inline size_t sperr_threads() {
  const char* value = std::getenv("LFCB_SPERR_THREADS");
  if (!value) return 1;
  size_t used = 0;
  const auto n = std::stoul(value, &used);
  if (value[used] || !n || n > 64 || (n & (n - 1)))
    throw std::invalid_argument("SPERR threads must be a power of two in [1,64]");
  return n;
}

// C API order is x,y,z (fastest first). See run_sperr_para in
// BingluCS/Falcons_PPoPP_Artifacts, test/test.py at 986f85d.
inline std::array<size_t,3> sperr_chunks(size_t x, size_t y, size_t z, size_t threads) {
  const std::array<size_t,3> dims{x,y,z};
  auto chunks = dims;
  for (auto& c : chunks) {
    c = std::min<size_t>(c, 256);
    if (threads > 1) {
      size_t power = 1;
      while (power < c) power *= 2;
      c = power;
    }
  }
  for (size_t divisor = 2; threads > 1; divisor *= 2) {
    for (int axis = 2; axis >= 0 && threads > 1; --axis, threads /= 2)
      chunks[axis] /= divisor;
  }
  // The pinned C API clips each preferred dimension to [1, volume dimension].
  for (size_t i = 0; i < 3; ++i) {
    if (chunks[i] == 0) throw std::invalid_argument("SPERR chunk dimension below 1");
    chunks[i] = std::min(chunks[i], dims[i]);
  }
  return chunks;
}
}
