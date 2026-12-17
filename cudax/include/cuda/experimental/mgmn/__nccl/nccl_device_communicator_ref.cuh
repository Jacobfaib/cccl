//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___NCCL_NCCL_DEVICE_COMMUNICATOR_REF_CUH
#define _CUDA_EXPERIMENTAL_MGMN___NCCL_NCCL_DEVICE_COMMUNICATOR_REF_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

// Unlike the host API, we can't dlopen our way out of this one. The NCCL device API is all
// inline device code, so it only exists if the header does.
#if _CCCL_CUDA_COMPILATION() && __has_include(<nccl_device.h>)

#  include <cuda/std/__cstddef/types.h>
#  include <cuda/std/__type_traits/is_trivially_copyable.h>
#  include <cuda/std/atomic>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/mgmn/__concepts/device_communicator.h>
#  include <cuda/experimental/mgmn/__coop/node_cluster_level.cuh>
#  include <cuda/experimental/mgmn/__coop/node_level.cuh>

#  include <nccl_device.h>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

class nccl_device_communicator_ref
{
public:
  _CCCL_API nccl_device_communicator_ref(
    const ::ncclDevComm& __dev_comm, ::ncclWindow_t __window, ::cuda::std::size_t __offset) noexcept
      : __dev_comm_{__dev_comm}
      , __window_{__window}
      , __offset_{__offset}
  {}

  [[nodiscard]] _CCCL_API ::cuda::std::int32_t rank(const node_cluster_level&) const noexcept
  {
    return __dev_comm_.rank;
  }

  [[nodiscard]] _CCCL_API ::cuda::std::int32_t size(const node_cluster_level&) const noexcept
  {
    return __dev_comm_.nRanks;
  }

  [[nodiscard]] _CCCL_API ::cuda::std::int32_t rank(const node_level&) const noexcept
  {
    return __dev_comm_.lsaRank;
  }

  [[nodiscard]] _CCCL_API ::cuda::std::int32_t size(const node_level&) const noexcept
  {
    return __dev_comm_.lsaSize;
  }

  _CCCL_DEVICE_API void sync(const node_level&) const
  {
    // NCCL keeps the state of the barrier in the device communicator, so a session per call
    // loses nothing.
    ::ncclLsaBarrierSession<::ncclCoopThread> __barrier{
      ::ncclCoopThread(), __dev_comm_, ::ncclTeamTagLsa(), /*index=*/0};
    __barrier.sync(::ncclCoopThread(), ::cuda::memory_order_acq_rel);
  }

  _CCCL_DEVICE_API void sync(const node_cluster_level&) const
  {
    ::ncclGin __gin{__dev_comm_, /*contextIndex=*/0};
    // Our slot is the source of the puts in store(), it isn't safe to overwrite until flushed.
    __gin.flush(::ncclCoopThread());
    // The hybrid barrier, i.e. load/store within a node and GIN across nodes. The put fence
    // is what makes load() safe, every put issued to us before the barrier has landed by the
    // time it returns.
    ::ncclBarrierSession<::ncclCoopThread> __barrier{::ncclCoopThread(), ::ncclTeamTagWorld(), __gin, /*index=*/0};
    __barrier.sync(::ncclCoopThread(), ::cuda::memory_order_acq_rel, ::ncclGinFenceLevel::Put);
  }

  template <class _Tp>
  _CCCL_DEVICE_API void store(const node_cluster_level&, const _Tp& __value) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    // put() divides the peer rank by the stride, so anything but 1 sends our values to the
    // wrong rank.
    _CCCL_ASSERT(__dev_comm_.ginConnectionStride == 1, "every rank must have a GIN connection to every other rank");

    // Slot r holds the value of rank r, on every rank. We can't read remote memory, so
    // instead of everyone reading our slot we push it into the same slot on everyone else.
    const auto __slot = __offset_ + static_cast<::cuda::std::size_t>(__dev_comm_.rank) * sizeof(_Tp);

    *static_cast<_Tp*>(::ncclGetLocalPointer(__window_, __slot)) = __value;

    ::ncclGin __gin{__dev_comm_, /*contextIndex=*/0};
    for (::cuda::std::int32_t __peer = 0; __peer < __dev_comm_.nRanks; ++__peer)
    {
      if (__peer != __dev_comm_.rank)
      {
        __gin.put(::ncclTeamWorld(__dev_comm_), __peer, __window_, __slot, __window_, __slot, sizeof(_Tp));
      }
    }
  }

  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API _Tp load(const node_cluster_level&, ::cuda::std::int32_t __peer) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    const auto __slot = __offset_ + static_cast<::cuda::std::size_t>(__peer) * sizeof(_Tp);

    return *static_cast<const _Tp*>(::ncclGetLocalPointer(__window_, __slot));
  }

  template <class _Tp>
  _CCCL_DEVICE_API void store(const node_level&, const _Tp& __value) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    // The ranks of a node read our memory in place, so unlike the node cluster a single slot
    // is enough.
    *static_cast<_Tp*>(::ncclGetLocalPointer(__window_, __offset_)) = __value;
  }

  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API _Tp load(const node_level&, ::cuda::std::int32_t __peer) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    return *static_cast<const _Tp*>(::ncclGetLsaPointer(__window_, __offset_, __peer));
  }

private:
  ::ncclDevComm __dev_comm_;
  ::ncclWindow_t __window_;
  ::cuda::std::size_t __offset_;
};

static_assert(__device_communicator<nccl_device_communicator_ref, node_level>);
static_assert(__device_communicator<nccl_device_communicator_ref, node_cluster_level>);

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && __has_include(<nccl_device.h>)

#endif // _CUDA_EXPERIMENTAL_MGMN___NCCL_NCCL_DEVICE_COMMUNICATOR_REF_CUH
