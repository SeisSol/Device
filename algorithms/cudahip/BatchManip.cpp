// SPDX-FileCopyrightText: 2020 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#include "AbstractAPI.h"
#include "Internals.h"
#include "algorithms/Common.h"
#include "algorithms/Instantiations.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <device.h>
#include <utility>

namespace device {
namespace {
// (the groups of threads per element and how they copy: algorithms/Common.h)

// the blocks of a launch: as many as the device keeps resident, but no more than the groups need
// (a small cluster then does not start hundreds of blocks without an element)
template <int GroupSize, typename K>
dim3 groupGrid(K&& kernel, std::size_t numElements) {
  constexpr auto PerBlock = groupsPerBlock<GroupSize>();
  const std::size_t needed = std::max<std::size_t>(1, (numElements + PerBlock - 1) / PerBlock);
  const auto resident = static_cast<std::size_t>(blockcount(std::forward<K>(kernel)));
  return dim3(static_cast<unsigned>(std::min(resident, needed)), 1, 1);
}

// the blocks of a kernel the device keeps resident, as the group size of a launch asks for them
// (blockcount keeps one count per kernel signature, which the group sizes of a kernel share)
template <typename K>
std::size_t residentBlocks(K&& kernel) {
  return static_cast<std::size_t>(blockcount(std::forward<K>(kernel)));
}

// the first element of the calling thread's group, the step to its next one, and its lane
template <int GroupSize>
__device__ __forceinline__ std::size_t groupElement() {
  return static_cast<std::size_t>(blockIdx.x) * groupsPerBlock<GroupSize>() +
         threadIdx.x / GroupSize;
}

template <int GroupSize>
__device__ __forceinline__ std::size_t groupStride() {
  return static_cast<std::size_t>(gridDim.x) * groupsPerBlock<GroupSize>();
}

template <int GroupSize>
__device__ __forceinline__ int groupLane() {
  return static_cast<int>(threadIdx.x % GroupSize);
}
} // namespace

template <int GroupSize>
__global__ void kernel_streamBatchedData(const void** baseSrcPtr,
                                         void** baseDstPtr,
                                         size_t elementSize,
                                         size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    const void* srcElement = baseSrcPtr[element];
    void* dstElement = baseDstPtr[element];
    if (srcElement != nullptr && dstElement != nullptr) {
      groupCopy<GroupSize>(dstElement, srcElement, elementSize, lane);
    }
  }
}

void Algorithms::streamBatchedDataI(const void** baseSrcPtr,
                                    void** baseDstPtr,
                                    size_t elementSize,
                                    size_t numElements,
                                    void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(
      elementSize, numElements, residentBlocks(kernel_streamBatchedData<32>), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        dim3 block(device::internals::DefaultBlockDim, 1, 1);
        dim3 grid = groupGrid<GroupSize>(kernel_streamBatchedData<GroupSize>, numElements);
        kernel_streamBatchedData<GroupSize>
            <<<grid, block, 0, stream>>>(baseSrcPtr, baseDstPtr, elementSize, numElements);
      });
  CHECK_ERR;
}

//--------------------------------------------------------------------------------------------------
template <typename T, int GroupSize>
__global__ void kernel_accumulateBatchedData(const T** baseSrcPtr,
                                             T** baseDstPtr,
                                             size_t elementSize,
                                             size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    const T* srcElement = baseSrcPtr[element];
    T* dstElement = baseDstPtr[element];
    if (srcElement == nullptr || dstElement == nullptr) {
      continue;
    }
    groupAccumulate<T, GroupSize, true>(dstElement, srcElement, elementSize, lane);
  }
}

template <typename T>
void Algorithms::accumulateBatchedData(
    const T** baseSrcPtr, T** baseDstPtr, size_t elementSize, size_t numElements, void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(elementSize * sizeof(T),
                numElements,
                residentBlocks(kernel_accumulateBatchedData<T, 32>),
                [&](auto groupSize) {
                  constexpr int GroupSize = decltype(groupSize)::value;
                  dim3 block(device::internals::DefaultBlockDim, 1, 1);
                  dim3 grid =
                      groupGrid<GroupSize>(kernel_accumulateBatchedData<T, GroupSize>, numElements);
                  kernel_accumulateBatchedData<T, GroupSize><<<grid, block, 0, stream>>>(
                      baseSrcPtr, baseDstPtr, elementSize, numElements);
                });
  CHECK_ERR;
}

DEVICE_ALGORITHMS_FLOATING_TYPES(DEVICE_ALGORITHMS_INSTANTIATE_ACCUMULATE_BATCHED_DATA)

//--------------------------------------------------------------------------------------------------
template <int GroupSize>
__global__ void
    kernel_touchBatchedMemory(void** basePtr, size_t elementSize, bool clean, size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    void* data = basePtr[element];
    if (data != nullptr) {
      if (clean) {
        imemset(data, elementSize, lane, GroupSize);
      } else {
        groupCopy<GroupSize>(data, data, elementSize, lane);
      }
    }
  }
}

void Algorithms::touchBatchedMemoryI(
    void** basePtr, size_t elementSize, size_t numElements, bool clean, void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(
      elementSize, numElements, residentBlocks(kernel_touchBatchedMemory<32>), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        dim3 block(device::internals::DefaultBlockDim, 1, 1);
        dim3 grid = groupGrid<GroupSize>(kernel_touchBatchedMemory<GroupSize>, numElements);
        kernel_touchBatchedMemory<GroupSize>
            <<<grid, block, 0, stream>>>(basePtr, elementSize, clean, numElements);
      });
  CHECK_ERR;
}

//--------------------------------------------------------------------------------------------------
template <typename T, int GroupSize>
__global__ void kernel_setToValue(T** out, T value, size_t elementSize, size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    T* data = out[element];
    if (data == nullptr) {
      continue;
    }
    groupFill<T, GroupSize, true>(data, value, elementSize, lane);
  }
}

template <typename T>
void Algorithms::setToValue(
    T** out, T value, size_t elementSize, size_t numElements, void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(elementSize * sizeof(T),
                numElements,
                residentBlocks(kernel_setToValue<T, 32>),
                [&](auto groupSize) {
                  constexpr int GroupSize = decltype(groupSize)::value;
                  dim3 block(device::internals::DefaultBlockDim, 1, 1);
                  dim3 grid = groupGrid<GroupSize>(kernel_setToValue<T, GroupSize>, numElements);
                  kernel_setToValue<T, GroupSize>
                      <<<grid, block, 0, stream>>>(out, value, elementSize, numElements);
                });
  CHECK_ERR;
}

DEVICE_ALGORITHMS_VALUE_TYPES(DEVICE_ALGORITHMS_INSTANTIATE_SET_TO_VALUE)

//--------------------------------------------------------------------------------------------------
template <int GroupSize>
__global__ void kernel_copyUniformToScatter(
    const void* src, void** dst, size_t srcOffset, size_t copySize, size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    const void* srcElement =
        reinterpret_cast<const void*>(&reinterpret_cast<const char*>(src)[element * srcOffset]);
    void* dstElement = dst[element];
    if (dstElement != nullptr) {
      groupCopy<GroupSize>(dstElement, srcElement, copySize, lane);
    }
  }
}

void Algorithms::copyUniformToScatterI(const void* src,
                                       void** dst,
                                       size_t srcOffset,
                                       size_t copySize,
                                       size_t numElements,
                                       void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(
      copySize, numElements, residentBlocks(kernel_copyUniformToScatter<32>), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        dim3 block(device::internals::DefaultBlockDim, 1, 1);
        dim3 grid = groupGrid<GroupSize>(kernel_copyUniformToScatter<GroupSize>, numElements);
        kernel_copyUniformToScatter<GroupSize>
            <<<grid, block, 0, stream>>>(src, dst, srcOffset, copySize, numElements);
      });
  CHECK_ERR;
}

//--------------------------------------------------------------------------------------------------
template <int GroupSize>
__global__ void kernel_copyScatterToUniform(
    const void** src, void* dst, size_t dstOffset, size_t copySize, size_t elementCount) {
  const int lane = groupLane<GroupSize>();
  for (size_t element = groupElement<GroupSize>(); element < elementCount;
       element += groupStride<GroupSize>()) {
    const void* srcElement = src[element];
    void* dstElement = reinterpret_cast<void*>(&reinterpret_cast<char*>(dst)[element * dstOffset]);
    if (srcElement != nullptr) {
      groupCopy<GroupSize>(dstElement, srcElement, copySize, lane);
    }
  }
}

void Algorithms::copyScatterToUniformI(const void** src,
                                       void* dst,
                                       size_t dstOffset,
                                       size_t copySize,
                                       size_t numElements,
                                       void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(
      copySize, numElements, residentBlocks(kernel_copyScatterToUniform<32>), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        dim3 block(device::internals::DefaultBlockDim, 1, 1);
        dim3 grid = groupGrid<GroupSize>(kernel_copyScatterToUniform<GroupSize>, numElements);
        kernel_copyScatterToUniform<GroupSize>
            <<<grid, block, 0, stream>>>(src, dst, dstOffset, copySize, numElements);
      });
  CHECK_ERR;
}
} // namespace device
