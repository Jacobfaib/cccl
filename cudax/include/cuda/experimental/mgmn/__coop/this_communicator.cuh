//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_COMMUNICATOR_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_COMMUNICATOR_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__coop/__group/tags.h>
#include <cuda/__coop/__group/this_group.h>
#include <cuda/__coop/__group/traits.h>
#include <cuda/__fwd/hierarchy.h>
#include <cuda/__hierarchy/hierarchy_levels.h>
#include <cuda/__hierarchy/traits.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/optional>

#include <cuda/experimental/mgmn/__concepts/device_communicator.h>
#include <cuda/experimental/mgmn/__coop/communicator_level.cuh>
#include <cuda/experimental/mgmn/__coop/node_level.cuh>
#include <cuda/experimental/mgmn/__coop/this_node.cuh>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! @brief The group of every thread of a kernel on every rank of a communicator.
//!
//! A unit of the group is a node, i.e. a set of ranks that can address each other's memory
//! directly, and the boundary is the communicator. The group models
//! `cuda::experimental::coop::group`. `node.rank(group)` is the index of the calling
//! kernel's node within the communicator, and `node.count(group)` is the number of nodes.
//!
//! The group holds the `this_node` group of the calling rank, see `node()`. Queries below the
//! node, e.g. the rank of the calling kernel among the ranks of its node, go through that
//! group. The rank of the calling kernel among all ranks is `communicator().rank()`.
//!
//! Every rank of the communicator **must** launch the same kernel, and every thread of every
//! launch must construct the group at the same point in the kernel. Both construction and
//! destruction are synchronization points for the entire group. Neither returns until every
//! thread on every rank has reached it.
//!
//! The group needs to synchronize the whole grid, so the kernel must be launched with
//! `cuda::cooperative_launch`.
//!
//! @tparam _Hierarchy The hierarchy of the launched kernel.
//! @tparam _Comm The device communicator type. Must model the device communicator concept.
template <class _Hierarchy, class _Comm>
class this_communicator
{
  static_assert(::cuda::__is_hierarchy_v<_Hierarchy>);
  static_assert(__device_communicator<_Comm>, "_Comm must be a device communicator");

  using _Node _CCCL_NODEBUG    = this_node<_Hierarchy, _Comm>;
  using _Grid _CCCL_NODEBUG    = ::cuda::__coop::this_grid<_Hierarchy>;
  using _Session _CCCL_NODEBUG = typename _Comm::session_type;

  _Node __node_;
  __single_group_mapping_result __mapping_result_;
  // Only the root block of each rank ever talks to the other ranks, so its threads are the
  // only ones holding a session. Everyone else leaves this empty.
  mutable ::cuda::std::optional<_Session> __session_{};

public:
  using unit_level                          = node_level;
  using boundary_level                      = communicator_level;
  using __mapping_result_type _CCCL_NODEBUG = __single_group_mapping_result;
  using hierarchy_type                      = _Hierarchy;

  //! @brief Constructs the group for the calling thread.
  //!
  //! @param __hier_like The launch configuration of the kernel, or its hierarchy.
  //! @param __comm The device communicator of this rank.
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API this_communicator(const _HierarchyLike& __hier_like, const _Comm& __comm)
      : __node_{__hier_like, __comm}
      , __mapping_result_{static_cast<::cuda::std::uint32_t>(__comm.node_count()),
                          static_cast<::cuda::std::uint32_t>(__comm.node_index())}
  {
    if (::cuda::block.is_root_rank(__grid()))
    {
      __session_.emplace(communicator());
    }
    __grid().sync();
  }

  _CCCL_DEVICE_API ~this_communicator()
  {
    __grid().sync();
    __session_.reset();
  }

  // Groups can't be copied, moved nor assigned.
  this_communicator(const this_communicator&)            = delete;
  this_communicator(this_communicator&&)                 = delete;
  this_communicator& operator=(const this_communicator&) = delete;
  this_communicator& operator=(this_communicator&&)      = delete;

  //! @brief Returns the hierarchy of the launched kernel.
  //!
  //! @return The hierarchy of the launched kernel.
  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return __node_.hierarchy();
  }

  //! @brief Returns the device communicator of this rank.
  //!
  //! @return The device communicator the group was constructed with.
  [[nodiscard]] _CCCL_DEVICE_API const _Comm& communicator() const noexcept _CCCL_LIFETIMEBOUND
  {
    return __node_.communicator();
  }

  //! @brief Returns the group of the calling rank's node.
  //!
  //! @return The `this_node` group that the calling thread belongs to.
  [[nodiscard]] _CCCL_DEVICE_API const _Node& node() const noexcept _CCCL_LIFETIMEBOUND
  {
    return __node_;
  }

  //! @brief Synchronizes every thread of the kernel on every rank.
  //!
  //! Does not return until every thread on every rank has also called `sync()`.
  _CCCL_DEVICE_API void sync() const
  {
    __grid().sync();
    if (__session_.has_value())
    {
      communicator().sync(*__session_);
    }
    // Hold everyone here until the root block is back from the cross-rank sync.
    __grid().sync();
  }

  //! @brief Synchronizes every thread of the kernel on every rank.
  //!
  //! Does not return until every thread on every rank has also called `sync()`. By passing
  //! `aligned`, the caller guarantees that all threads of this rank execute the same `sync()`
  //! statement.
  _CCCL_DEVICE_API void sync(const ::cuda::__coop::aligned_t&) const
  {
    __grid().sync(::cuda::__coop::aligned);
    if (__session_.has_value())
    {
      communicator().sync(*__session_);
    }
    // Hold everyone here until the root block is back from the cross-rank sync.
    __grid().sync(::cuda::__coop::aligned);
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return __mapping_result_type::is_always_contiguous();
  }

  [[nodiscard]] _CCCL_DEVICE_API const __mapping_result_type& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _Grid& __grid() const _CCCL_LIFETIMEBOUND
  {
    return __node_.__grid();
  }

  [[nodiscard]] _CCCL_DEVICE_API _Session& __session() const _CCCL_LIFETIMEBOUND
  {
    _CCCL_ASSERT(__session_.has_value(), "only the root block of a rank holds a session");
    return *__session_;
  }
};

_CCCL_TEMPLATE(class _HierarchyLike, class _Comm)
_CCCL_REQUIRES(::cuda::__is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_communicator(const _HierarchyLike&, const _Comm&)
  -> this_communicator<::cuda::__coop::__hierarchy_type_of<_HierarchyLike>, _Comm>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_COMMUNICATOR_CUH
