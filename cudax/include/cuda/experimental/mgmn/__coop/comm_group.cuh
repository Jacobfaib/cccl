//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_GROUP_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_GROUP_CUH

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
#  include <cuda/__coop/__group/mapping/mapping_result.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/this_group.h>
#  include <cuda/__coop/__group/traits.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_level_base.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/mgmn/__concepts/device_communicator.h>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! @brief The group of every thread of a kernel on every rank within a boundary.
//!
//! The boundary is a hierarchy level above the grid, for example `node_level` for the ranks of
//! the calling rank's node, or `node_cluster_level` for the ranks of every node. The unit is
//! the grid or any level below it. The group models `cuda::experimental::coop::group`, so all
//! of the usual group queries work. For example, with a grid unit `cuda::grid.rank(group)` is
//! the calling kernel's rank among the ranks within the boundary, and `cuda::grid.count(group)`
//! is the number of those ranks.
//!
//! Every rank within the boundary **must** launch the same kernel with the same hierarchy, and
//! every thread of every launch must construct the group. Neither construction nor destruction
//! synchronize the group. The ranks only meet in `sync()`, so it is up to the caller to call
//! it before relying on anything another rank did.
//!
//! The hierarchy must contain the boundary level, and must describe exactly one grid per rank
//! within the boundary. `sync()` synchronizes the whole grid, so the kernel must be launched
//! with `cuda::cooperative_launch`.
//!
//! @par Snippet
//! @code
//! struct kernel
//! {
//!   template <class Config, class Comm>
//!   __device__ void operator()(const Config& config, const Comm& comm) const
//!   {
//!     const cudax::mgmn::comm_group group{cuda::grid, cudax::mgmn::node, comm, config};
//!     // 0 on the first rank of the node, 1 on the second, and so on.
//!     const auto rank = cuda::grid.rank(group);
//!     group.sync();
//!   }
//! };
//!
//! // Every rank of a node of 4 ranks launches the same kernel.
//! const auto config = cuda::make_config(
//!   cudax::mgmn::node_dims<4>(), cuda::grid_dims<8>(), cuda::block_dims<128>(), cuda::cooperative_launch{});
//! cuda::launch(stream, config, kernel{}, comm);
//! @endcode
//!
//! @tparam _Unit The unit level of the group. Must be `cuda::grid_level` or a level below it.
//! @tparam _Boundary The boundary level of the group. Must be a level above `cuda::grid_level`.
//! @tparam _Hierarchy The hierarchy of the launched kernel, including the boundary level.
//! @tparam _Comm The device communicator type. Must model the device communicator concept for
//!               `_Boundary`.
template <class _Unit, class _Boundary, class _Hierarchy, class _Comm>
class comm_group
{
  static_assert(::cuda::__is_hierarchy_v<_Hierarchy>);
  static_assert(::cuda::__unit_same_as_or_below_v<_Unit, ::cuda::grid_level>,
                "the unit of a comm_group must be the grid or a level below it");
  static_assert(!::cuda::__unit_same_as_or_below_v<_Boundary, ::cuda::grid_level>,
                "the boundary of a comm_group must be a level above the grid");
  static_assert(_Hierarchy::has_level(_Boundary{}) && _Hierarchy::has_level(::cuda::grid)
                  && _Hierarchy::has_level(::cuda::block),
                "the hierarchy of a comm_group must have the boundary, grid and block levels");
  static_assert(__device_communicator<_Comm, _Boundary>, "_Comm must be a device communicator for the boundary");

  // The local groups reconstruct their hierarchy from the CUDA built-ins, which know nothing
  // about the levels above the grid.
  using _GridHierarchy _CCCL_NODEBUG =
    decltype(::cuda::std::declval<const _Hierarchy&>().fragment(::cuda::gpu_thread, ::cuda::grid));
  using _Grid _CCCL_NODEBUG = ::cuda::__coop::this_grid<_GridHierarchy>;

  static constexpr auto __static_unit_count = ::cuda::__static_count_query<_Unit, _Boundary, _Hierarchy>();
  using _MappingResult _CCCL_NODEBUG =
    ::cuda::__coop::__mapping_result<::cuda::__coop::__uniform_static_unit_count<1, __static_unit_count>, true, true>;

  _Comm __comm_;
  _Hierarchy __hierarchy_;
  _Grid __grid_;
  _MappingResult __mapping_result_;

  // The grids are numbered by their rank within the boundary, and the units of a grid keep
  // the order they have in the grid.
  [[nodiscard]] _CCCL_DEVICE_API _MappingResult __make_mapping_result() const
  {
    const auto __grid_count = static_cast<::cuda::std::uint32_t>(__comm_.size(_Boundary{}));
    const auto __grid_rank  = static_cast<::cuda::std::uint32_t>(__comm_.rank(_Boundary{}));

    if constexpr (::cuda::std::is_same_v<_Unit, ::cuda::grid_level>)
    {
      return {1, 0, __grid_count, __grid_rank, ::cuda::device::lane_mask::all()};
    }
    else
    {
      const auto __grid_hierarchy  = __hierarchy_.fragment(::cuda::gpu_thread, ::cuda::grid);
      const auto __units_in_grid   = _Unit::template count_as<::cuda::std::uint32_t>(::cuda::grid, __grid_hierarchy);
      const auto __unit_grid_rank  = _Unit::template rank_as<::cuda::std::uint32_t>(::cuda::grid, __grid_hierarchy);
      const auto __unit_count      = __grid_count * __units_in_grid;
      const auto __unit_group_rank = (__grid_rank * __units_in_grid) + __unit_grid_rank;
      return {1, 0, __unit_count, __unit_group_rank, ::cuda::device::lane_mask::all()};
    }
  }

  template <class... _Tags>
  _CCCL_DEVICE_API void __sync_impl(const _Tags&... __tags) const
  {
    __grid_.sync(__tags...);
    // Only the root thread of each rank ever talks to the other ranks.
    if (::cuda::gpu_thread.is_root_rank(__grid_))
    {
      __comm_.sync(_Boundary{});
    }
    // Hold everyone here until the root thread is back from the cross-rank sync.
    __grid_.sync(__tags...);
  }

public:
  using unit_level                          = _Unit;
  using boundary_level                      = _Boundary;
  using hierarchy_type                      = _Hierarchy;
  using arrival_token                       = ::cuda::__coop::disabled_arrival_token;
  using __mapping_result_type _CCCL_NODEBUG = _MappingResult;

  //! @brief Constructs the group for the calling thread.
  //!
  //! The number of grids that the hierarchy has within the boundary must equal the number of
  //! ranks that `__comm` has within the boundary.
  //!
  //! @param __comm The device communicator of this rank.
  //! @param __hier_like The launch configuration of the kernel, or its hierarchy.
  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(::cuda::std::is_same_v<_Hierarchy, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>>)
  _CCCL_DEVICE_API explicit comm_group(
    const _Unit&, const _Boundary&, const _Comm& __comm, const _HierarchyLike& __hier_like)
      : __comm_{__comm}
      , __hierarchy_{::cuda::__unpack_hierarchy_if_needed(__hier_like)}
      , __grid_{__hierarchy_.fragment(::cuda::gpu_thread, ::cuda::grid)}
      , __mapping_result_{__make_mapping_result()}
  {
    _CCCL_ASSERT(::cuda::grid.count_as<::cuda::std::int32_t>(_Boundary{}, __hierarchy_)
                   == static_cast<::cuda::std::int32_t>(__comm_.size(_Boundary{})),
                 "the hierarchy must have one grid per rank within the boundary");
  }

  // Groups can't be copied, moved nor assigned.
  comm_group(const comm_group&)            = delete;
  comm_group(comm_group&&)                 = delete;
  comm_group& operator=(const comm_group&) = delete;
  comm_group& operator=(comm_group&&)      = delete;

  //! @brief Returns the hierarchy of the launched kernel, including the boundary level.
  //!
  //! @return The hierarchy the group was constructed with.
  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return __hierarchy_;
  }

  //! @brief Returns the device communicator of this rank.
  //!
  //! @return The device communicator the group was constructed with.
  [[nodiscard]] _CCCL_DEVICE_API const _Comm& communicator() const noexcept _CCCL_LIFETIMEBOUND
  {
    return __comm_;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return __mapping_result_type::is_always_contiguous();
  }

  // The communicator can only synchronize the whole group.
  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return false;
  }

  //! @brief Synchronizes every thread of the kernel on every rank within the boundary.
  //!
  //! Does not return until every thread on every rank within the boundary has also called
  //! `sync()`.
  _CCCL_DEVICE_API void sync() const
  {
    __sync_impl();
  }

  //! @brief Synchronizes every thread of the kernel on every rank within the boundary.
  //!
  //! Does not return until every thread on every rank within the boundary has also called
  //! `sync()`. By passing `aligned`, the caller guarantees that all threads of this rank
  //! execute the same `sync()` statement.
  _CCCL_DEVICE_API void sync(const ::cuda::__coop::aligned_t& __tag) const
  {
    __sync_impl(__tag);
  }

  [[nodiscard]] _CCCL_DEVICE_API const __mapping_result_type& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _Grid& __grid() const _CCCL_LIFETIMEBOUND
  {
    return __grid_;
  }
};

_CCCL_TEMPLATE(class _Unit, class _Boundary, class _Comm, class _HierarchyLike)
_CCCL_REQUIRES(::cuda::__is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES comm_group(const _Unit&, const _Boundary&, const _Comm&, const _HierarchyLike&)
  -> comm_group<_Unit, _Boundary, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>, _Comm>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_GROUP_CUH
