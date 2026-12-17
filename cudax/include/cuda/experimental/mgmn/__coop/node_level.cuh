//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_LEVEL_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_LEVEL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_HAS_CTK()

#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_level_base.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/level_dimensions.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__fwd/span.h>
#  include <cuda/std/__mdspan/extents.h>
#  include <cuda/std/cstdint>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

struct node_cluster_level;

struct node_level : ::cuda::hierarchy_level_base<node_level>
{
  using __product_type _CCCL_NODEBUG  = ::cuda::std::uint64_t;
  using __allowed_above _CCCL_NODEBUG = ::cuda::__allowed_levels<node_cluster_level>;
  using __allowed_below _CCCL_NODEBUG = ::cuda::__allowed_levels<::cuda::grid_level>;
};

_CCCL_GLOBAL_CONSTANT node_level node;

template <::cuda::std::size_t _Grids>
[[nodiscard]] _CCCL_API constexpr auto node_dims() noexcept
{
  return ::cuda::hierarchy_level_desc<node_level, ::cuda::std::extents<unsigned, _Grids, 1, 1>>{};
}

[[nodiscard]] _CCCL_API constexpr auto node_dims(unsigned __grids) noexcept
{
  using _Extents = ::cuda::std::extents<unsigned, ::cuda::std::dynamic_extent, 1, 1>;
  return ::cuda::hierarchy_level_desc<node_level, _Extents>{_Extents{__grids}};
}

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_LEVEL_CUH
