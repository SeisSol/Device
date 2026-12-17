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
#include <type_traits>
#include <utility>

namespace device {
namespace {
/*
 * The batched algorithms below let a group of threads work on one element, not a whole block.
 *
 * Most batched elements are small: a face trace of SeisSol is a few hundred bytes, a time integral
 * about 2 KiB. With a block per element, a block has one element in flight at a time, so a launch
 * runs at the latency of an element per block (the pointer load, then the data) instead of at the
 * bandwidth; and below 16 KiB, a block cannot fill one round of 16-byte accesses, so imemcpy takes
 * 4-byte accesses. A warp per element keeps DefaultBlockDim / 32 elements in flight per block;
 * large elements keep larger groups.
 *
 * A lane of a group loads a chunk of its values before it stores any of them. In a loop that
 * stores each value right after its load, the next load has to wait for the store, since the
 * destination may alias the source; an element then takes a memory round trip per step of the
 * group, and the lines of an element arrive one after another. The loads of a chunk are not
 * guarded: a lane past the end of the element loads its last value again, and only the stores
 * check the end (with guarded loads, the compiler issued them one by one in some variants).
 */
constexpr std::size_t WarpElementBytes = 4096;
constexpr std::size_t MediumElementBytes = 32768;
constexpr int MediumGroupSize = 256;

// calls launch with the group size for elements of the given size, as an integral_constant
template <typename F>
void withGroupSize(std::size_t elementBytes, F&& launch) {
  if (elementBytes <= WarpElementBytes) {
    std::forward<F>(launch)(std::integral_constant<int, 32>());
  } else if (elementBytes <= MediumElementBytes) {
    std::forward<F>(launch)(std::integral_constant<int, MediumGroupSize>());
  } else {
    std::forward<F>(launch)(std::integral_constant<int, device::internals::DefaultBlockDim>());
  }
}

// (host and device: without the attribute, device code may only call it under
// --expt-relaxed-constexpr)
template <int GroupSize>
__host__ __device__ constexpr std::size_t groupsPerBlock() {
  static_assert(device::internals::DefaultBlockDim % GroupSize == 0,
                "a block holds a whole number of groups");
  return device::internals::DefaultBlockDim / GroupSize;
}

// the blocks of a launch: as many as the device keeps resident, but no more than the groups need
// (a small cluster then does not start hundreds of blocks without an element)
template <int GroupSize, typename K>
dim3 groupGrid(K&& kernel, std::size_t numElements) {
  constexpr auto PerBlock = groupsPerBlock<GroupSize>();
  const std::size_t needed = std::max<std::size_t>(1, (numElements + PerBlock - 1) / PerBlock);
  const auto resident = static_cast<std::size_t>(blockcount(std::forward<K>(kernel)));
  return dim3(static_cast<unsigned>(std::min(resident, needed)), 1, 1);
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

// the position of value k of a chunk for a lane
template <int GroupSize>
__device__ __forceinline__ std::size_t chunkIndex(std::size_t base, int k, int lane) {
  return base + static_cast<std::size_t>(k) * GroupSize + lane;
}

// where a lane loads value k of a chunk: past the end of the element, the last value again
template <int GroupSize>
__device__ __forceinline__ std::size_t
    chunkLoadIndex(std::size_t base, int k, int lane, std::size_t count) {
  const auto index = chunkIndex<GroupSize>(base, k, lane);
  return index < count ? index : count - 1;
}

// copies count values of T within a group, a chunk of them per lane at a time
template <typename T, int GroupSize, int Chunk>
__device__ __forceinline__ void
    groupCopyAs(void* dst, const void* src, std::size_t count, int lane) {
  auto* target = reinterpret_cast<T*>(dst);
  const auto* source = reinterpret_cast<const T*>(src);
  for (std::size_t base = 0; base < count; base += static_cast<std::size_t>(GroupSize) * Chunk) {
    T values[Chunk];
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      values[k] = ntload(&source[chunkLoadIndex<GroupSize>(base, k, lane, count)]);
    }
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      const auto index = chunkIndex<GroupSize>(base, k, lane);
      if (index < count) {
        ntstore(&target[index], values[k]);
      }
    }
  }
}

// copies bytes within a group, in the widest access that both addresses and the size allow
// (batched elements are arrays of floats or doubles: there is no tail of narrower accesses); a
// chunk is up to 64 bytes per lane
template <int GroupSize>
__device__ __forceinline__ void groupCopy(void* dst, const void* src, std::size_t bytes, int lane) {
  const auto bits = unalignedBits(dst, src) | (bytes & 15U);
  if (bits % sizeof(LocalInt4) == 0) {
    groupCopyAs<LocalInt4, GroupSize, 4>(dst, src, bytes / sizeof(LocalInt4), lane);
  } else if (bits % sizeof(LocalInt2) == 0) {
    groupCopyAs<LocalInt2, GroupSize, 8>(dst, src, bytes / sizeof(LocalInt2), lane);
  } else if (bits % sizeof(int) == 0) {
    groupCopyAs<int, GroupSize, 8>(dst, src, bytes / sizeof(int), lane);
  } else {
    groupCopyAs<char, GroupSize, 8>(dst, src, bytes, lane);
  }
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
  withGroupSize(elementSize, [&](auto groupSize) {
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
    // a chunk is 32 bytes per lane and operand
    constexpr int Chunk = sizeof(T) >= 32 ? 1 : static_cast<int>(32 / sizeof(T));
    for (size_t base = 0; base < elementSize; base += static_cast<size_t>(GroupSize) * Chunk) {
      T targets[Chunk];
      T sources[Chunk];
#pragma unroll
      for (int k = 0; k < Chunk; ++k) {
        const auto index = chunkLoadIndex<GroupSize>(base, k, lane, elementSize);
        targets[k] = ntload(&dstElement[index]);
        sources[k] = ntload(&srcElement[index]);
      }
#pragma unroll
      for (int k = 0; k < Chunk; ++k) {
        const auto index = chunkIndex<GroupSize>(base, k, lane);
        if (index < elementSize) {
          ntstore(&dstElement[index], targets[k] + sources[k]);
        }
      }
    }
  }
}

template <typename T>
void Algorithms::accumulateBatchedData(
    const T** baseSrcPtr, T** baseDstPtr, size_t elementSize, size_t numElements, void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(elementSize * sizeof(T), [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    dim3 block(device::internals::DefaultBlockDim, 1, 1);
    dim3 grid = groupGrid<GroupSize>(kernel_accumulateBatchedData<T, GroupSize>, numElements);
    kernel_accumulateBatchedData<T, GroupSize>
        <<<grid, block, 0, stream>>>(baseSrcPtr, baseDstPtr, elementSize, numElements);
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
  withGroupSize(elementSize, [&](auto groupSize) {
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
#pragma unroll 4
    for (size_t index = lane; index < elementSize; index += GroupSize) {
      ntstore(&data[index], value);
    }
  }
}

template <typename T>
void Algorithms::setToValue(
    T** out, T value, size_t elementSize, size_t numElements, void* streamPtr) {
  auto stream = reinterpret_cast<internals::DeviceStreamT>(streamPtr);
  withGroupSize(elementSize * sizeof(T), [&](auto groupSize) {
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
  withGroupSize(copySize, [&](auto groupSize) {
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
  withGroupSize(copySize, [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    dim3 block(device::internals::DefaultBlockDim, 1, 1);
    dim3 grid = groupGrid<GroupSize>(kernel_copyScatterToUniform<GroupSize>, numElements);
    kernel_copyScatterToUniform<GroupSize>
        <<<grid, block, 0, stream>>>(src, dst, dstOffset, copySize, numElements);
  });
  CHECK_ERR;
}
} // namespace device
