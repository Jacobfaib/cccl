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

//! @brief The hierarchy level above `cuda::grid_level`, i.e. the ranks of a single node.
//!
//! A unit of this level is a grid, i.e. a single kernel launch on a single rank. "Node" here
//! means the set of ranks that can address each other's memory directly. This is usually, but
//! not necessarily, a physical machine.
//!
//! A launch only ever starts the grid of the calling rank. The level describes the grids that
//! the other ranks of the node launch alongside it.
struct node_level : ::cuda::hierarchy_level_base<node_level>
{
  using __product_type _CCCL_NODEBUG  = ::cuda::std::uint64_t;
  using __allowed_above _CCCL_NODEBUG = ::cuda::__allowed_levels<node_cluster_level>;
  using __allowed_below _CCCL_NODEBUG = ::cuda::__allowed_levels<::cuda::grid_level>;
};

_CCCL_GLOBAL_CONSTANT node_level node;

//! @brief Describes a node with a statically known number of grids.
//!
//! @return The level description of a node of `_Grids` grids.
template <::cuda::std::size_t _Grids>
[[nodiscard]] _CCCL_API constexpr auto node_dims() noexcept
{
  return ::cuda::hierarchy_level_desc<node_level, ::cuda::std::extents<unsigned, _Grids, 1, 1>>{};
}

//! @brief Describes a node with a number of grids known only at runtime.
//!
//! @param __grids The number of grids, i.e. the number of ranks of the node.
//!
//! @return The level description of a node of `__grids` grids.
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
