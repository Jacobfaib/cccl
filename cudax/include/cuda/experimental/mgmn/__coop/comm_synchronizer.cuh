//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_SYNCHRONIZER_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_SYNCHRONIZER_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#if _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#  include <cuda/__coop/__group/fwd.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/this_group.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/std/__memory/addressof.h>

#  include <cuda/experimental/mgmn/__concepts/device_communicator.h>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

template <class _Comm>
class comm_synchronizer
{
  _Comm* __comm_;

public:
  template <class _Boundary>
  struct __synchronizer_instance
  {
    using arrival_token _CCCL_NODEBUG = ::cuda::__coop::disabled_arrival_token;

    _Comm* __comm_;

    // The communicator can only synchronize all of its ranks at once.
    [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
    {
      return false;
    }

    template <class _Hierarchy, class... _Tags>
    _CCCL_DEVICE_API void __sync_impl(const _Hierarchy& __hier, const _Tags&... __tags) const
    {
      // The grid group reconstructs its hierarchy from the CUDA built-ins, which know nothing
      // about the levels above the grid.
      const ::cuda::__coop::this_grid __grid{__hier.fragment(::cuda::gpu_thread, ::cuda::grid)};

      // Without this the other ranks could get past the barrier while some of our threads
      // haven't even arrived yet.
      __grid.sync(__tags...);
      if (::cuda::gpu_thread.is_root_rank(__grid))
      {
        __comm_->sync(_Boundary{});
      }
      // Only the root thread waited for the other ranks. Everyone else waits for it here.
      __grid.sync(__tags...);
    }

    template <class _Hierarchy>
    _CCCL_DEVICE_API void do_sync(const _Hierarchy& __hier) const
    {
      __sync_impl(__hier);
    }

    template <class _Hierarchy>
    _CCCL_DEVICE_API void do_sync_aligned(const _Hierarchy& __hier) const
    {
      __sync_impl(__hier, ::cuda::__coop::aligned);
    }

    template <class _MappingResult, class _Hierarchy>
    _CCCL_DEVICE_API void deinit(const _MappingResult&, const _Hierarchy&)
    {}
  };

  _CCCL_API explicit comm_synchronizer(_Comm& __comm _CCCL_LIFETIMEBOUND) noexcept
      : __comm_{::cuda::std::addressof(__comm)}
  {}

  template <class _Unit, class _Boundary, class _MappingResult>
  [[nodiscard]] _CCCL_DEVICE_API __synchronizer_instance<_Boundary>
  make_instance(const _Unit&, const _Boundary&, const _MappingResult&) const _CCCL_LIFETIMEBOUND
  {
    static_assert(__device_communicator<_Comm, _Boundary>, "_Comm must be a device communicator for the boundary");
    return {__comm_};
  }
};

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_SYNCHRONIZER_CUH
