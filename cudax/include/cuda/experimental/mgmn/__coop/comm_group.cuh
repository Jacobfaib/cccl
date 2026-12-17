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

#  include <cuda/__coop/__group/mapping/mapping_result.h>
#  include <cuda/__coop/__group/tags.h>
#  include <cuda/__coop/__group/traits.h>
#  include <cuda/__fwd/hierarchy.h>
#  include <cuda/__hierarchy/hierarchy_level_base.h>
#  include <cuda/__hierarchy/hierarchy_levels.h>
#  include <cuda/__hierarchy/queries/count.h>
#  include <cuda/__hierarchy/traits.h>
#  include <cuda/__warp/lane_mask.h>
#  include <cuda/std/__concepts/concept_macros.h>
#  include <cuda/std/__memory/addressof.h>
#  include <cuda/std/__type_traits/is_same.h>
#  include <cuda/std/__utility/declval.h>
#  include <cuda/std/__utility/forward.h>
#  include <cuda/std/__utility/move.h>
#  include <cuda/std/cstdint>

#  include <cuda/experimental/mgmn/__concepts/device_communicator.h>
#  include <cuda/experimental/mgmn/__coop/comm_synchronizer.cuh>

#  include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

// A comm_group is always a single group that spans the whole boundary.
template <class _Unit, class _Boundary, class _Hierarchy>
using __comm_group_mapping_result_t _CCCL_NODEBUG = ::cuda::__coop::__mapping_result<
  ::cuda::__coop::__uniform_static_unit_count<1, ::cuda::__static_count_query<_Unit, _Boundary, _Hierarchy>()>,
  /* _IsAlwaysExhaustive */ true,
  /* _IsAlwaysContiguous */ true>;

template <class _Unit, class _Boundary, class _Hierarchy, class _Synchronizer>
using __comm_group_synchronizer_instance_t _CCCL_NODEBUG =
  decltype(::cuda::std::declval<_Synchronizer&>().make_instance(
    ::cuda::std::declval<const _Unit&>(),
    ::cuda::std::declval<const _Boundary&>(),
    ::cuda::std::declval<const __comm_group_mapping_result_t<_Unit, _Boundary, _Hierarchy>&>()));

template <class _Unit, class _Boundary, class _Hierarchy, class _Comm, class _SynchronizerInstance>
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

  using _MappingResult _CCCL_NODEBUG = __comm_group_mapping_result_t<_Unit, _Boundary, _Hierarchy>;

  _Comm* __comm_;
  _Hierarchy __hierarchy_;
  _MappingResult __mapping_result_;
  _SynchronizerInstance __synchronizer_instance_;

  [[nodiscard]] _CCCL_DEVICE_API _MappingResult __make_mapping_result() const
  {
    constexpr ::cuda::std::uint32_t __group_count = 1;
    constexpr ::cuda::std::uint32_t __group_rank  = 0;
    const auto __grid_count                       = static_cast<::cuda::std::uint32_t>(__comm_->size(_Boundary{}));
    const auto __grid_rank                        = static_cast<::cuda::std::uint32_t>(__comm_->rank(_Boundary{}));

    if constexpr (::cuda::std::is_same_v<_Unit, ::cuda::grid_level>)
    {
      return {__group_count, __group_rank, __grid_count, __grid_rank, ::cuda::device::lane_mask::all()};
    }
    else
    {
      auto&& __grid_hierarchy      = __hierarchy_.fragment(::cuda::gpu_thread, ::cuda::grid);
      const auto __units_in_grid   = _Unit::template count_as<::cuda::std::uint32_t>(::cuda::grid, __grid_hierarchy);
      const auto __unit_grid_rank  = _Unit::template rank_as<::cuda::std::uint32_t>(::cuda::grid, __grid_hierarchy);
      const auto __unit_count      = __grid_count * __units_in_grid;
      const auto __unit_group_rank = (__grid_rank * __units_in_grid) + __unit_grid_rank;

      return {__group_count, __group_rank, __unit_count, __unit_group_rank, ::cuda::device::lane_mask::all()};
    }
  }

public:
  using unit_level                                 = _Unit;
  using boundary_level                             = _Boundary;
  using hierarchy_type                             = _Hierarchy;
  using __mapping_result_type _CCCL_NODEBUG        = _MappingResult;
  using __synchronizer_instance_type _CCCL_NODEBUG = _SynchronizerInstance;
  using arrival_token                              = typename _SynchronizerInstance::arrival_token;

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool provides_arrive_wait()
  {
    return _SynchronizerInstance::provides_arrive_wait();
  }

  _CCCL_TEMPLATE(class _HierarchyLike)
  _CCCL_REQUIRES(
    ::cuda::std::is_same_v<_Hierarchy, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>> _CCCL_AND ::cuda::std::
      is_same_v<_SynchronizerInstance,
                __comm_group_synchronizer_instance_t<_Unit, _Boundary, _Hierarchy, comm_synchronizer<_Comm>>>)
  _CCCL_DEVICE_API explicit comm_group(
    const _Unit& __unit,
    const _Boundary& __boundary,
    _Comm& __comm _CCCL_LIFETIMEBOUND,
    const _HierarchyLike& __hier_like)
      : comm_group{__unit, __boundary, __comm, __hier_like, comm_synchronizer<_Comm>{__comm}}
  {}

  _CCCL_TEMPLATE(class _HierarchyLike, class _Synchronizer)
  _CCCL_REQUIRES(
    ::cuda::std::is_same_v<_Hierarchy, ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>> _CCCL_AND ::cuda::std::
      is_same_v<_SynchronizerInstance, __comm_group_synchronizer_instance_t<_Unit, _Boundary, _Hierarchy, _Synchronizer>>)
  _CCCL_DEVICE_API explicit comm_group(
    const _Unit& __unit,
    const _Boundary& __boundary,
    _Comm& __comm _CCCL_LIFETIMEBOUND,
    const _HierarchyLike& __hier_like,
    _Synchronizer&& __synchronizer)
      : __comm_{::cuda::std::addressof(__comm)}
      , __hierarchy_{::cuda::__unpack_hierarchy_if_needed(__hier_like)}
      , __mapping_result_{__make_mapping_result()}
      , __synchronizer_instance_{
          ::cuda::std::forward<_Synchronizer>(__synchronizer).make_instance(__unit, __boundary, __mapping_result_)}
  {
    _CCCL_ASSERT(::cuda::grid.count_as<::cuda::std::int32_t>(_Boundary{}, __hierarchy_)
                   == static_cast<::cuda::std::int32_t>(__comm_->size(_Boundary{})),
                 "the hierarchy must have one grid per rank within the boundary");
  }

  // Groups can't be copied, moved nor assigned.
  comm_group(const comm_group&)            = delete;
  comm_group(comm_group&&)                 = delete;
  comm_group& operator=(const comm_group&) = delete;
  comm_group& operator=(comm_group&&)      = delete;

  _CCCL_DEVICE_API ~comm_group()
  {
    __synchronizer_instance_.deinit(__mapping_result_, __hierarchy_);
  }

  [[nodiscard]] _CCCL_DEVICE_API hierarchy_type hierarchy() const
  {
    return __hierarchy_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _Comm& communicator() const noexcept
  {
    return *__comm_;
  }

  [[nodiscard]] _CCCL_DEVICE_API _Comm& communicator() noexcept
  {
    return *__comm_;
  }

  [[nodiscard]] _CCCL_DEVICE_API static constexpr bool is_always_contiguous()
  {
    return __mapping_result_type::is_always_contiguous();
  }

  _CCCL_DEVICE_API void sync() const
  {
    __synchronizer_instance_.do_sync(__hierarchy_);
  }

  _CCCL_DEVICE_API void sync(const ::cuda::__coop::aligned_t&) const
  {
    __synchronizer_instance_.do_sync_aligned(__hierarchy_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token arrive() const
  {
    return __synchronizer_instance_.do_arrive(__hierarchy_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  [[nodiscard]] _CCCL_DEVICE_API typename _SynchronizerInstance2::arrival_token
  arrive(const ::cuda::__coop::aligned_t&) const
  {
    return __synchronizer_instance_.do_arrive_aligned(__hierarchy_);
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait(__hierarchy_, ::cuda::std::move(__tok));
  }

  _CCCL_TEMPLATE(class _SynchronizerInstance2 = _SynchronizerInstance)
  _CCCL_REQUIRES((_SynchronizerInstance2::provides_arrive_wait()))
  _CCCL_DEVICE_API void wait(const ::cuda::__coop::aligned_t&,
                             typename _SynchronizerInstance2::arrival_token&& __tok) const
  {
    __synchronizer_instance_.do_wait_aligned(__hierarchy_, ::cuda::std::move(__tok));
  }

  [[nodiscard]] _CCCL_DEVICE_API const __mapping_result_type& __mapping_result() const _CCCL_LIFETIMEBOUND
  {
    return __mapping_result_;
  }

  [[nodiscard]] _CCCL_DEVICE_API const _SynchronizerInstance& __synchronizer_instance() const _CCCL_LIFETIMEBOUND
  {
    return __synchronizer_instance_;
  }
};

_CCCL_TEMPLATE(class _Unit,
               class _Boundary,
               class _Comm,
               class _HierarchyLike,
               class _Hierarchy = ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>)
_CCCL_REQUIRES(::cuda::__is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES comm_group(const _Unit&, const _Boundary&, _Comm&, const _HierarchyLike&)
  -> comm_group<_Unit,
                _Boundary,
                _Hierarchy,
                _Comm,
                __comm_group_synchronizer_instance_t<_Unit, _Boundary, _Hierarchy, comm_synchronizer<_Comm>>>;

_CCCL_TEMPLATE(class _Unit,
               class _Boundary,
               class _Comm,
               class _HierarchyLike,
               class _Synchronizer,
               class _Hierarchy = ::cuda::__coop::__hierarchy_type_of<_HierarchyLike>)
_CCCL_REQUIRES(::cuda::__is_or_has_hierarchy_member_v<_HierarchyLike>)
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES
comm_group(const _Unit&, const _Boundary&, _Comm&, const _HierarchyLike&, _Synchronizer&&)
  -> comm_group<_Unit,
                _Boundary,
                _Hierarchy,
                _Comm,
                __comm_group_synchronizer_instance_t<_Unit, _Boundary, _Hierarchy, _Synchronizer>>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#  include <cuda/std/__cccl/epilogue.h>

#endif // _CCCL_CUDA_COMPILATION() && defined(_CCCL_ENABLE_GROUPS)

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_COMM_GROUP_CUH
