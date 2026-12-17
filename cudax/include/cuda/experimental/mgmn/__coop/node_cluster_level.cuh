//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_CLUSTER_LEVEL_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_CLUSTER_LEVEL_CUH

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

#  include <cuda/experimental/mgmn/__coop/node_level.cuh>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

struct node_cluster_level : ::cuda::hierarchy_level_base<node_cluster_level>
{
  using __product_type _CCCL_NODEBUG  = ::cuda::std::uint64_t;
  using __allowed_above _CCCL_NODEBUG = ::cuda::__allowed_levels<>;
  using __allowed_below _CCCL_NODEBUG = ::cuda::__allowed_levels<node_level, ::cuda::grid_level>;
};

_CCCL_GLOBAL_CONSTANT node_cluster_level node_cluster;

template <::cuda::std::size_t _Units>
[[nodiscard]] _CCCL_API constexpr auto node_cluster_dims() noexcept
{
  return ::cuda::hierarchy_level_desc<node_cluster_level, ::cuda::std::extents<unsigned, _Units, 1, 1>>{};
}

[[nodiscard]] _CCCL_API constexpr auto node_cluster_dims(::cuda::std::uint32_t __units) noexcept
{
  using _Extents = ::cuda::std::extents<::cuda::std::uint32_t, ::cuda::std::dynamic_extent, 1, 1>;
  return ::cuda::hierarchy_level_desc<node_cluster_level, _Extents>{_Extents{__units}};
}

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_HAS_CTK()

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_NODE_CLUSTER_LEVEL_CUH
