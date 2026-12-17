//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_REDUCE_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_REDUCE_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/is_trivially_copyable.h>
#  include <cuda/std/cstdint>
#  include <cuda/std/optional>

#  include <cuda/experimental/__utility/result_policy.cuh>
#  include <cuda/experimental/coop/__algorithm/reduce.cuh>
#  include <cuda/experimental/mgmn/__concepts/device_communicator.h>
#  include <cuda/experimental/mgmn/__coop/comm_group.cuh>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)

namespace cuda::experimental::coop
{
// Used by the root thread of a rank to hand the result to the rest of its threads.
//
// TODO(jfaibussowit): this is per-device, so 2 ranks sharing a device can't reduce the same
// _Tp concurrently. __reduce_grid_partials has the same problem, both should go away once
// scratch becomes a parameter.
template <class _Tp>
_CCCL_DEVICE _Tp __reduce_comm_group_result;

template <bool _Broadcasted,
          class _Unit,
          class _Boundary,
          class _Hierarchy,
          class _Comm,
          class _Tp,
          ::cuda::std::size_t _Np,
          class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API auto __reduce_comm_group_impl(
  const ::cuda::experimental::mgmn::comm_group<_Unit, _Boundary, _Hierarchy, _Comm>& __group,
  _Tp (&__thread_data)[_Np],
  _RedFn&& __red_fn)
{
  static_assert(::cuda::std::is_trivially_copyable_v<_Tp>,
                "cuda::coop::reduce requires a trivially copyable type to exchange values between ranks");
  static_assert(::cuda::experimental::mgmn::__device_communicator<_Comm, _Boundary, _Tp>,
                "cuda::coop::reduce requires a communicator that can exchange the value type within the boundary");

  const auto& __grid   = __group.__grid();
  const auto& __comm   = __group.communicator();
  const bool __is_root = ::cuda::gpu_thread.is_root_rank(__grid);

  const auto __partial = ::cuda::experimental::coop::reduce(__grid, __thread_data, __red_fn);

  if (__is_root)
  {
    __comm.store(_Boundary{}, __partial.value());
  }
  __group.sync(::cuda::__coop::aligned);

  _Tp __result{};
  if (__is_root)
  {
    // Everyone folds in ascending rank order. This guarantees that all ranks end up with
    // bitwise identical results, even for floating point where __red_fn isn't truly
    // associative.
    __result = __comm.template load<_Tp>(_Boundary{}, 0);
    for (::cuda::std::int32_t __peer = 1; __peer < __comm.size(_Boundary{}); ++__peer)
    {
      __result = __red_fn(__result, __comm.template load<_Tp>(_Boundary{}, __peer));
    }

    if constexpr (_Broadcasted)
    {
      __reduce_comm_group_result<_Tp> = __result;
    }
  }

  // Nobody may store again until every rank is done reading, otherwise the next reduction
  // could stomp on values that are still being read.
  __group.sync(::cuda::__coop::aligned);

  if constexpr (_Broadcasted)
  {
    const auto __broadcast_result = __reduce_comm_group_result<_Tp>;
    // Wait for every shared read before the next reduction can overwrite it.
    __grid.sync(::cuda::__coop::aligned);
    return __broadcast_result;
  }
  else
  {
    return (__is_root && __comm.rank(_Boundary{}) == 0) ? ::cuda::std::optional{__result} : ::cuda::std::nullopt;
  }
}

//! @brief Reduces the values of every thread of a kernel on every rank of a `comm_group`.
//!
//! Treats the `_Np` values of every thread, on every rank within the boundary of the group, as
//! one big sequence and reduces it with `__red_fn`. Only the root thread of rank 0 within the
//! boundary gets the result, everyone else gets an empty optional.
//!
//! This is a collective call: every thread of the kernel, on every rank within the boundary,
//! must make it at the same point in the kernel. `__red_fn` must be associative and
//! commutative, and must describe the same operation on every rank. The value type must be
//! trivially copyable since it has to cross ranks.
//!
//! @par Snippet
//! @code
//! const cudax::mgmn::comm_group group{cuda::grid, cudax::mgmn::node, comm, config};
//! // Every thread on every rank of the node contributes a 1.
//! int ones[] = {1};
//! // Holds the number of threads on the node in the root thread of rank 0.
//! const auto count = cudax::coop::reduce(group, ones, cuda::std::plus<>{});
//! @endcode
//!
//! @param __group The communicator group.
//! @param __thread_data The values of the calling thread.
//! @param __red_fn The binary reduction operator.
//!
//! @return The reduced value in the root thread of rank 0, otherwise an empty optional.
template <class _Unit, class _Boundary, class _Hierarchy, class _Comm, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API ::cuda::std::optional<_Tp>
reduce(const ::cuda::experimental::mgmn::comm_group<_Unit, _Boundary, _Hierarchy, _Comm>& __group,
       _Tp (&__thread_data)[_Np],
       _RedFn __red_fn)
{
  return ::cuda::experimental::coop::__reduce_comm_group_impl<false>(__group, __thread_data, __red_fn);
}

//! @brief Reduces the values of every thread on every rank, broadcasting the result.
//!
//! Treats the `_Np` values of every thread, on every rank within the boundary of the group, as
//! one big sequence and reduces it with `__red_fn`. Every thread on every rank gets the same
//! result.
//!
//! This is a collective call: every thread of the kernel, on every rank within the boundary,
//! must make it at the same point in the kernel. `__red_fn` must be associative and
//! commutative, and must describe the same operation on every rank. The value type must be
//! trivially copyable since it has to cross ranks.
//!
//! @par Snippet
//! @code
//! const cudax::mgmn::comm_group group{cuda::grid, cudax::mgmn::node, comm, config};
//! // Every thread on every rank of the node contributes a 1.
//! int ones[] = {1};
//! // Holds the number of threads on the node, in every thread.
//! const int count = cudax::coop::reduce(cudax::broadcasted, group, ones, cuda::std::plus<>{});
//! @endcode
//!
//! @param __group The communicator group.
//! @param __thread_data The values of the calling thread.
//! @param __red_fn The binary reduction operator.
//!
//! @return The reduced value.
template <class _Unit, class _Boundary, class _Hierarchy, class _Comm, class _Tp, ::cuda::std::size_t _Np, class _RedFn>
[[nodiscard]] _CCCL_DEVICE_API _Tp reduce(
  broadcasted_t,
  const ::cuda::experimental::mgmn::comm_group<_Unit, _Boundary, _Hierarchy, _Comm>& __group,
  _Tp (&__thread_data)[_Np],
  _RedFn __red_fn)
{
  return ::cuda::experimental::coop::__reduce_comm_group_impl<true>(__group, __thread_data, __red_fn);
}
} // namespace cuda::experimental::coop

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_REDUCE_CUH
