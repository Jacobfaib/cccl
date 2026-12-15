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

#  include <nccl_device.h>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! @brief A non-owning device communicator over a NCCL device communicator (`ncclDevComm`).
//!
//! `nccl_device_communicator_ref` adapts the NCCL device API to the `cuda::experimental::mgmn`
//! device communicator model, which is what lets a kernel use `this_communicator` and the
//! cooperative algorithms. It is trivially copyable and is meant to be passed to kernels by
//! value.
//!
//! Neither the device communicator nor the window are owned; the caller is responsible for
//! creating both (via NCCL) and for keeping them alive for as long as any kernel using this
//! object may still be running. In addition:
//!
//! - The ranks do **not** need to be load/store accessible from each other, so the communicator
//!   may span several nodes.
//! - The device communicator must have been created with GIN connections between every pair of
//!   ranks (`NCCL_GIN_CONNECTION_FULL`), and with at least one LSA barrier and one world
//!   barrier. GIN context 0, LSA barrier 0 and world barrier 0 belong to this object.
//! - A node is NCCL's LSA team, i.e. the ranks that are load/store accessible from each other.
//! - The window must be symmetric. On every rank, the bytes starting at `__offset` are
//!   reserved for this object, up to `size()` times the size of the largest value a kernel
//!   exchanges. `__offset` must be suitably aligned for that value.
class nccl_device_communicator_ref
{
public:
  //! @brief RAII object representing one thread's active connection to the ranks of its node.
  //!
  //! Every thread of exactly one block per rank must hold one.
  class node_session_type
  {
  public:
    //! @brief Opens the session, blocking until every other rank of the node has opened theirs.
    //!
    //! @param __comm The device communicator of this rank.
    _CCCL_DEVICE_API explicit node_session_type(const nccl_device_communicator_ref& __comm)
        : __barrier_{::ncclCoopCta(), __comm.__dev_comm_, ::ncclTeamTagLsa(), /*index=*/0}
    {
      __barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_acquire);
    }

    _CCCL_DEVICE_API ~node_session_type()
    {
      __barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_release);
    }

    node_session_type(const node_session_type&)            = delete;
    node_session_type(node_session_type&&)                 = delete;
    node_session_type& operator=(const node_session_type&) = delete;
    node_session_type& operator=(node_session_type&&)      = delete;

  private:
    friend class nccl_device_communicator_ref;

    ::ncclLsaBarrierSession<::ncclCoopCta> __barrier_;
  };

  //! @brief RAII object representing one thread's active connection to the other ranks.
  //!
  //! Every thread of exactly one block per rank must hold one.
  class session_type
  {
  public:
    //! @brief Opens the session, blocking until every other rank has opened theirs.
    //!
    //! @param __comm The device communicator of this rank.
    _CCCL_DEVICE_API explicit session_type(const nccl_device_communicator_ref& __comm)
        : __gin_{__comm.__dev_comm_, /*contextIndex=*/0}
        , __barrier_{::ncclCoopCta(), ::ncclTeamTagWorld(), __gin_, /*index=*/0}
    {
      // put() divides the peer rank by the stride, so anything but 1 sends our values to the
      // wrong rank.
      _CCCL_ASSERT(__comm.__dev_comm_.ginConnectionStride == 1,
                   "every rank must have a GIN connection to every other rank");
      __barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_acquire, ::ncclGinFenceLevel::None);
    }

    _CCCL_DEVICE_API ~session_type()
    {
      // Nothing forces a sync() after the last store(), and the puts must not outlive us.
      __gin_.flush(::ncclCoopCta());
      __barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_release, ::ncclGinFenceLevel::None);
    }

    session_type(const session_type&)            = delete;
    session_type(session_type&&)                 = delete;
    session_type& operator=(const session_type&) = delete;
    session_type& operator=(session_type&&)      = delete;

  private:
    friend class nccl_device_communicator_ref;

    ::ncclGin __gin_;
    // The hybrid barrier, i.e. load/store within a node and GIN across nodes.
    ::ncclBarrierSession<::ncclCoopCta> __barrier_;
  };

  //! @brief Constructs a device communicator from NCCL device objects.
  //!
  //! @param __dev_comm The NCCL device communicator of this rank.
  //! @param __window The symmetric window that holds the exchange storage.
  //! @param __offset The offset in bytes of the exchange storage in `__window`.
  _CCCL_API nccl_device_communicator_ref(
    const ::ncclDevComm& __dev_comm, ::ncclWindow_t __window, ::cuda::std::size_t __offset) noexcept
      : __dev_comm_{__dev_comm}
      , __window_{__window}
      , __offset_{__offset}
  {}

  //! @brief Returns the rank of this kernel in the communicator.
  //!
  //! @return The rank, in the range `[0, size())`.
  [[nodiscard]] _CCCL_API ::cuda::std::int32_t rank() const noexcept
  {
    return __dev_comm_.rank;
  }

  //! @brief Returns the number of ranks in the communicator.
  //!
  //! @return The number of ranks.
  [[nodiscard]] _CCCL_API ::cuda::std::int32_t size() const noexcept
  {
    return __dev_comm_.nRanks;
  }

  //! @brief Returns the rank of this kernel among the ranks of its node.
  //!
  //! @return The rank, in the range `[0, node_size())`.
  [[nodiscard]] _CCCL_API ::cuda::std::int32_t node_rank() const noexcept
  {
    return __dev_comm_.lsaRank;
  }

  //! @brief Returns the number of ranks on this kernel's node.
  //!
  //! @return The number of ranks.
  [[nodiscard]] _CCCL_API ::cuda::std::int32_t node_size() const noexcept
  {
    return __dev_comm_.lsaSize;
  }

  //! @brief Returns the index of this kernel's node in the communicator.
  //!
  //! @return The index, in the range `[0, node_count())`.
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::int32_t node_index() const noexcept
  {
    // The rail team is made up of the ranks with our LSA rank, one per node.
    return ::ncclTeamRail(__dev_comm_).rank;
  }

  //! @brief Returns the number of nodes in the communicator.
  //!
  //! @return The number of nodes.
  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::int32_t node_count() const noexcept
  {
    return ::ncclTeamRail(__dev_comm_).nRanks;
  }

  //! @brief Waits until every rank of the node has called `sync()`.
  //!
  //! @param __session The session of the calling thread.
  _CCCL_DEVICE_API void sync(node_session_type& __session) const
  {
    __session.__barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_acq_rel);
  }

  //! @brief Waits until every rank has called `sync()`.
  //!
  //! @param __session The session of the calling thread.
  _CCCL_DEVICE_API void sync(session_type& __session) const
  {
    // Our slot is the source of the puts in store(), it isn't safe to overwrite until flushed.
    __session.__gin_.flush(::ncclCoopCta());
    // The put fence is what makes load() safe, every put issued to us before the barrier has
    // landed by the time it returns.
    __session.__barrier_.sync(::ncclCoopCta(), ::cuda::memory_order_acq_rel, ::ncclGinFenceLevel::Put);
  }

  //! @brief Makes `__value` readable by every rank after the next `sync()`.
  //!
  //! @param __session The session of the calling thread.
  //! @param __value The value to store.
  template <class _Tp>
  _CCCL_DEVICE_API void store(session_type& __session, const _Tp& __value) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    // Slot r holds the value of rank r, on every rank. We can't read remote memory, so
    // instead of everyone reading our slot we push it into the same slot on everyone else.
    const auto __slot = __offset_ + static_cast<::cuda::std::size_t>(rank()) * sizeof(_Tp);

    *static_cast<_Tp*>(::ncclGetLocalPointer(__window_, __slot)) = __value;
    for (::cuda::std::int32_t __peer = 0; __peer < size(); ++__peer)
    {
      if (__peer != rank())
      {
        __session.__gin_.put(::ncclTeamWorld(__dev_comm_), __peer, __window_, __slot, __window_, __slot, sizeof(_Tp));
      }
    }
  }

  //! @brief Returns the value that rank `__peer` last stored.
  //!
  //! @param __peer The rank to read from, in the range `[0, size())`.
  //!
  //! @return The value that rank `__peer` last stored.
  template <class _Tp>
  [[nodiscard]] _CCCL_DEVICE_API _Tp load(session_type&, ::cuda::std::int32_t __peer) const
  {
    static_assert(::cuda::std::is_trivially_copyable_v<_Tp>);
    const auto __slot = __offset_ + static_cast<::cuda::std::size_t>(__peer) * sizeof(_Tp);

    return *static_cast<const _Tp*>(::ncclGetLocalPointer(__window_, __slot));
  }

private:
  ::ncclDevComm __dev_comm_;
  ::ncclWindow_t __window_;
  ::cuda::std::size_t __offset_;
};

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && __has_include(<nccl_device.h>)

#endif // _CUDA_EXPERIMENTAL_MGMN___NCCL_NCCL_DEVICE_COMMUNICATOR_REF_CUH
