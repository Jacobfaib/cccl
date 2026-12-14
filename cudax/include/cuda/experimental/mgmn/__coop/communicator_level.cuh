//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef _CUDA_EXPERIMENTAL_MGMN___COOP_COMMUNICATOR_LEVEL_CUH
#define _CUDA_EXPERIMENTAL_MGMN___COOP_COMMUNICATOR_LEVEL_CUH

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__hierarchy/hierarchy_level_base.h>
#include <cuda/std/cstdint>

#include <cuda/std/__cccl/prologue.h>

// NOLINTBEGIN(bugprone-reserved-identifier)
_CCCL_BEGIN_NAMESPACE_CUDA_MGMN

//! @brief The hierarchy level above `cuda::grid_level`, i.e. all ranks of a communicator.
//!
//! A unit of this level is a single kernel launch on a single rank. It serves as the boundary
//! of `this_communicator`. Note that it is deliberately *not* part of a launch configuration,
//! since no single launch can ever span more than one rank.
struct communicator_level : ::cuda::hierarchy_level_base<communicator_level>
{
  using __product_type _CCCL_NODEBUG = ::cuda::std::uint64_t;
};

_CCCL_END_NAMESPACE_CUDA_MGMN

// NOLINTEND(bugprone-reserved-identifier)

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_EXPERIMENTAL_MGMN___COOP_COMMUNICATOR_LEVEL_CUH
