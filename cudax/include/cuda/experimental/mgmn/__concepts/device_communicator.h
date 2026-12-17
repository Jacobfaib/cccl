//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___CONCEPTS_DEVICE_COMMUNICATOR_H
#define _CUDA_EXPERIMENTAL_MGMN___CONCEPTS_DEVICE_COMMUNICATOR_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/same_as.h> // IWYU pragma: keep
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! The handle a kernel uses to talk to its counterparts on the other ranks. It gets passed to
//! kernels by value, hence the trivially copyable requirement.
//!
//! A communicator talks to the ranks within a boundary, which is a hierarchy level above the
//! grid. For example `node_level` for the ranks that can address each other's memory directly,
//! or `node_cluster_level` for the ranks it reaches over the network. A communicator may
//! support several boundaries, and everything below is relative to the one that is asked for.
//!
//! - `rank(boundary)` and `size(boundary)` are our rank among, and the number of, the ranks
//!   within the boundary.
//! - `sync(boundary)` is collective, i.e. it doesn't return until every rank within the
//!   boundary has also called it.
//! - `store(boundary, value)` makes `value` readable by every rank within the boundary, but
//!   only after the next `sync(boundary)`.
//! - `load<T>(boundary, peer)` returns whatever the rank that is `peer` within the boundary
//!   last stored.
//!
//! `sync()`, `store()` and `load()` are called by exactly one thread per rank. Nothing else
//! synchronizes the ranks, in particular neither creating nor destroying a communicator does.
template <class _Comm, class _Boundary, class _Tp = int>
_CCCL_CONCEPT __device_communicator_impl = _CCCL_REQUIRES_EXPR(
  (_Comm, _Boundary, _Tp),
  const _Comm& __comm,
  const _Boundary& __boundary,
  ::cuda::std::int32_t __peer,
  const _Tp& __value)(
  requires(::cuda::std::is_trivially_copyable_v<_Comm>),
  _Satisfies(::cuda::std::convertible_to, ::cuda::std::int32_t) __comm.rank(__boundary),
  _Satisfies(::cuda::std::convertible_to, ::cuda::std::int32_t) __comm.size(__boundary),
  _Same_as(void) __comm.sync(__boundary),
  _Same_as(void) __comm.store(__boundary, __value),
  _Same_as(_Tp) __comm.template load<_Tp>(__boundary, __peer));

template <class _Comm, class _Boundary, class _Tp = int>
_CCCL_CONCEPT __device_communicator = __device_communicator_impl<::cuda::std::remove_cvref_t<_Comm>, _Boundary, _Tp>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___CONCEPTS_DEVICE_COMMUNICATOR_H
