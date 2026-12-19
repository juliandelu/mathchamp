/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Calls only the baseline entry point, as a correct dispatcher does on a CPU
// without the wider extension. The wide one is linked in but never run.

#include <cstddef>
#include <cstdio>

void entry_base(const float*, float*, size_t);
void entry_wide(const float*, float*, size_t);

int main(int argc, char**) {
  if (argc > 99) {
    entry_wide(nullptr, nullptr, 0);
  }
  float a[64], out[64];
  for (int i = 0; i < 64; ++i) {
    a[i] = 0.5f + 0.25f * static_cast<float>(i);
  }
  entry_base(a, out, 64);
  std::printf("baseline entry point returned, out[0] = %g\n", out[0]);
  return 0;
}
