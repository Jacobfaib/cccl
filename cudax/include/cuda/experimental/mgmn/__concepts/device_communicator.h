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
#include <cuda/std/__type_traits/is_constructible.h>
#include <cuda/std/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! The handle a kernel uses to talk to its counterparts on the other ranks. It gets passed to
//! kernels by value, hence the trivially copyable requirement.
//!
//! - `session_type` is constructed from the communicator by exactly one thread per rank. Both
//!   the constructor and the destructor are collective, i.e. they don't return until every
//!   rank has reached the same point.
//! - `sync(session)` is likewise collective.
//! - `store(session, value)` makes `value` readable by every rank, but only after the next
//!   `sync()`.
//! - `load<T>(session, peer)` returns whatever rank `peer` last stored.
template <class _Comm, class _Tp = int>
_CCCL_CONCEPT __device_communicator_impl =
  _CCCL_REQUIRES_EXPR((_Comm, _Tp), const _Comm& __comm, ::cuda::std::int32_t __peer, const _Tp& __value)(
    requires(::cuda::std::is_trivially_copyable_v<_Comm>),
    typename(typename _Comm::session_type),
    requires(::cuda::std::is_constructible_v<typename _Comm::session_type, const _Comm&>),
    _Satisfies(::cuda::std::convertible_to, ::cuda::std::int32_t) __comm.rank(),
    _Satisfies(::cuda::std::convertible_to, ::cuda::std::int32_t) __comm.size(),
    _Same_as(void) __comm.sync(::cuda::std::declval<typename _Comm::session_type&>()),
    _Same_as(void) __comm.store(::cuda::std::declval<typename _Comm::session_type&>(), __value),
    _Same_as(_Tp) __comm.template load<_Tp>(::cuda::std::declval<typename _Comm::session_type&>(), __peer));

template <class _Comm, class _Tp = int>
_CCCL_CONCEPT __device_communicator = __device_communicator_impl<::cuda::std::remove_cvref_t<_Comm>, _Tp>;

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___CONCEPTS_DEVICE_COMMUNICATOR_H
