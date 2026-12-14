//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <cuda/experimental/mgmn/concepts>

#include <testing.cuh>

namespace
{
// nvcc ignores [[maybe_unused]] entirely
_CCCL_BEGIN_NV_DIAG_SUPPRESS(177)

struct device_communicator_model
{
  struct session_type
  {
    explicit session_type(const device_communicator_model&);
  };

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  void sync(session_type&) const;
  template <class Tp>
  void store(session_type&, const Tp&) const;
  template <class Tp>
  Tp load(session_type&, cuda::std::int32_t) const;
};

struct no_session_type
{
  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
};

// The group builds the session from the communicator, so a default-constructible session is
// not enough.
struct session_not_constructible_from_communicator
{
  struct session_type
  {};

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  void sync(session_type&) const;
  template <class Tp>
  void store(session_type&, const Tp&) const;
  template <class Tp>
  Tp load(session_type&, cuda::std::int32_t) const;
};

struct no_sync
{
  struct session_type
  {
    explicit session_type(const no_sync&);
  };

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  template <class Tp>
  void store(session_type&, const Tp&) const;
  template <class Tp>
  Tp load(session_type&, cuda::std::int32_t) const;
};

struct store_returns_int
{
  struct session_type
  {
    explicit session_type(const store_returns_int&);
  };

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  void sync(session_type&) const;
  template <class Tp>
  int store(session_type&, const Tp&) const;
  template <class Tp>
  Tp load(session_type&, cuda::std::int32_t) const;
};

struct load_returns_pointer
{
  struct session_type
  {
    explicit session_type(const load_returns_pointer&);
  };

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  void sync(session_type&) const;
  template <class Tp>
  void store(session_type&, const Tp&) const;
  template <class Tp>
  const Tp* load(session_type&, cuda::std::int32_t) const;
};

// A kernel receives the communicator by value, which requires a trivially copyable type.
struct not_trivially_copyable
{
  struct session_type
  {
    explicit session_type(const not_trivially_copyable&);
  };

  not_trivially_copyable(const not_trivially_copyable&);

  cuda::std::int32_t rank() const;
  cuda::std::int32_t size() const;
  void sync(session_type&) const;
  template <class Tp>
  void store(session_type&, const Tp&) const;
  template <class Tp>
  Tp load(session_type&, cuda::std::int32_t) const;
};

_CCCL_END_NV_DIAG_SUPPRESS()
} // namespace

C2H_TEST("__device_communicator concept", "[multi_gpu][concepts]")
{
  STATIC_REQUIRE(cudax::mgmn::__device_communicator<device_communicator_model>);
  STATIC_REQUIRE(cudax::mgmn::__device_communicator<device_communicator_model, double>);
  STATIC_REQUIRE(cudax::mgmn::__device_communicator<const device_communicator_model&>);

  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<no_session_type>);
  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<session_not_constructible_from_communicator>);
  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<no_sync>);
  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<store_returns_int>);
  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<load_returns_pointer>);
  STATIC_REQUIRE(!cudax::mgmn::__device_communicator<not_trivially_copyable>);
}
