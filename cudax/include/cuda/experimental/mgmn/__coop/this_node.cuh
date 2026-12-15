//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_NODE_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_NODE_CUH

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
#include <cuda/__warp/lane_mask.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/span.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/cstdint>
#include <cuda/std/optional>

#include <cuda/experimental/mgmn/__concepts/device_communicator.h>
#include <cuda/experimental/mgmn/__coop/node_level.cuh>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

// For groups that only ever have a single instance, where the units and our rank among them
// come straight from the communicator.
class __single_group_mapping_result
{
  ::cuda::std::uint32_t __unit_count_;
  ::cuda::std::uint32_t __unit_rank_;

public:
  _CCCL_DEVICE_API constexpr __single_group_mapping_result(
    ::cuda::std::uint32_t __unit_count, ::cuda::std::uint32_t __unit_rank) noexcept
      : __unit_count_{__unit_count}
      , __unit_rank_{__unit_rank}
  {}

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_count()
  {
    return 1;
  }

  [[nodiscard]] _CCCL_DEVICE_API ::cuda::std::uint32_t group_count() const
  {
    return static_group_count();
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_group_rank()
  {
    return 0;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t group_rank() const
  {
    return static_group_rank();
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool has_uniform_static_unit_count()
  {
    return true;
  }

  // We can't know the number of units statically, the communicator only exists at runtime.
  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count()
  {
    return ::cuda::std::dynamic_extent;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr ::cuda::std::size_t static_unit_count(::cuda::std::size_t __i)
  {
    _CCCL_ASSERT(__i < static_group_count(), "__i out of range");
    return static_unit_count();
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t unit_count() const
  {
    return __unit_count_;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::std::uint32_t unit_rank() const
  {
    return __unit_rank_;
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr ::cuda::device::lane_mask lane_mask() const
  {
    return ::cuda::device::lane_mask::all();
  }

  [[nodiscard]] _CCCL_DEVICE_API constexpr bool is_valid() const
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_exhaustive()
  {
    return true;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return true;
  }
};

//! @brief The group of every thread of a kernel on every rank of the calling rank's node.
//!
//! A unit of the group is a grid, i.e. a single launch of the kernel on a single rank, and the
//! boundary is the node. The group models `cuda::experimental::coop::group`, so all of the
//! usual group queries work. For example, `cuda::grid.rank(group)` is the calling kernel's
//! rank among the ranks of its node, and `cuda::grid.count(group)` is the number of ranks on
//! the node.
//!
//! Every rank of the node **must** launch the same kernel, and every thread of every launch
//! must construct the group at the same point in the kernel. Both construction and
//! destruction are synchronization points for the entire group. Neither returns until every
//! thread on every rank of the node has reached it.
//!
//! The group needs to synchronize the whole grid, so the kernel must be launched with
//! `cuda::cooperative_launch`.
//!
//! @tparam _Hierarchy The hierarchy of the launched kernel.
//! @tparam _Comm The device communicator type. Must model the device communicator concept.
template <class _Hierarchy, class _Comm>
class this_node
{
  static_assert(::cuda::__is_hierarchy_v<_Hierarchy>);
  static_assert(__device_communicator<_Comm>, "_Comm must be a device communicator");

  using _Grid _CCCL_NODEBUG    = ::cuda::__coop::this_grid<_Hierarchy>;
  using _Session _CCCL_NODEBUG = typename _Comm::node_session_type;

  _Comm __comm_;
  __single_group_mapping_result __mapping_result_;
  _Grid __grid_;
  // Only the root block of each rank ever talks to the other ranks, so its threads are the
  // only ones holding a session. Everyone else leaves this empty.
  mutable ::cuda::std::optional<_Session> __session_{};

public:
  using unit_level                          = ::cuda::grid_level;
  using boundary_level                      = node_level;
  using __mapping_result_type _CCCL_NODEBUG = __single_group_mapping_result;
  using hierarchy_type                      = _Hierarchy;

  //! @brief Constructs the group for the calling thread.
  //!
  //! @param __hier_like The launch configuration of the kernel, or its hierarchy.
  //! @param __comm The device communicator of this rank.
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API this_node(const _HierarchyLike& __hier_like, const _Comm& __comm)
      : __comm_{__comm}
      , __mapping_result_{static_cast<::cuda::std::uint32_t>(__comm.node_size()),
                          static_cast<::cuda::std::uint32_t>(__comm.node_rank())}
      , __grid_{__hier_like}
  {
    if (::cuda::block.is_root_rank(__grid_))
    {
      __session_.emplace(__comm_);
    }
    __grid_.sync();
  }

  _CCCL_DEVICE_API ~this_node()
  {
    __grid_.sync();
    __session_.reset();
  }

  // Groups can't be copied, moved nor assigned.
  this_node(const this_node&)            = delete;
  this_node(this_node&&)                 = delete;
  this_node& operator=(const this_node&) = delete;
  this_node& operator=(this_node&&)      = delete;

  //! @brief Returns the hierarchy of the launched kernel.
  //!
  //! @return The hierarchy of the launched kernel.
  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return __grid_.hierarchy();
  }

  //! @brief Returns the device communicator of this rank.
  //!
  //! @return The device communicator the group was constructed with.
  [[nodiscard]] _CCCL_DEVICE_API const _Comm& communicator() const noexcept _CCCL_LIFETIMEBOUND
  {
    return __comm_;
  }

  //! @brief Synchronizes every thread of the kernel on every rank of the node.
  //!
  //! Does not return until every thread on every rank of the node has also called `sync()`.
  _CCCL_DEVICE_API void sync() const
  {
    __grid_.sync();
    if (__session_.has_value())
    {
      __comm_.sync(*__session_);
    }
    // Hold everyone here until the root block is back from the cross-rank sync.
    __grid_.sync();
  }

  //! @brief Synchronizes every thread of the kernel on every rank of the node.
  //!
  //! Does not return until every thread on every rank of the node has also called `sync()`.
  //! By passing `aligned`, the caller guarantees that all threads of this rank execute the
  //! same `sync()` statement.
  _CCCL_DEVICE_API void sync(const ::cuda::__coop::aligned_t&) const
  {
    __grid_.sync(::cuda::__coop::aligned);
    if (__session_.has_value())
    {
      __comm_.sync(*__session_);
    }
    // Hold everyone here until the root block is back from the cross-rank sync.
    __grid_.sync(::cuda::__coop::aligned);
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
    return __grid_;
  }

  [[nodiscard]] _CCCL_DEVICE_API _Session& __session() const _CCCL_LIFETIMEBOUND
  {
    _CCCL_ASSERT(__session_.has_value(), "only the root block of a rank holds a session");
    return *__session_;
  }
};

_CCCL_TEMPLATE(class _HierarchyLike, class _Comm)
_CCCL_REQUIRES(::cuda::__is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES this_node(const _HierarchyLike&, const _Comm&)
  -> this_node<::cuda::__coop::__hierarchy_type_of<_HierarchyLike>, _Comm>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_THIS_NODE_CUH
