// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/version>

#include <algorithm>
#include <execution>
#include <numeric>
#include <vector>

// Ensure that we are indeed using the correct CCCL version
static_assert(CCCL_MAJOR_VERSION == CMAKE_CCCL_VERSION_MAJOR);
static_assert(CCCL_MINOR_VERSION == CMAKE_CCCL_VERSION_MINOR);
static_assert(CCCL_PATCH_VERSION == CMAKE_CCCL_VERSION_PATCH);

int main()
{
  const std::vector<int> input{1, 2, 3, 4, 5};
  std::vector<int> output(input.size() + 2, -1);

  // Check the default addition operation and preserve the output boundaries.
  std::exclusive_scan(
    std::execution::par, input.begin(), input.end(), output.begin() + 1, 10);

  const std::vector<int> expected{10, 11, 13, 16, 20};
  if (!std::equal(expected.begin(), expected.end(), output.begin() + 1))
  {
    return 1;
  }
  if (output.front() != -1 || output.back() != -1)
  {
    return 1;
  }

  // Check the overload accepting a custom binary operation.
  std::exclusive_scan(
    std::execution::par, input.begin(), input.end(), output.begin() + 1, 2, [](int lhs, int rhs) {
      return lhs * rhs;
    });

  const std::vector<int> expected_product{2, 2, 4, 12, 48};
  if (!std::equal(expected_product.begin(), expected_product.end(), output.begin() + 1))
  {
    return 1;
  }

  // An empty input range must leave the destination untouched.
  std::exclusive_scan(
    std::execution::par, input.begin(), input.begin(), output.begin() + 1, 7);
  if (output.front() != -1 || output.back() != -1 || output[1] != 2)
  {
    return 1;
  }

  return 0;
}
