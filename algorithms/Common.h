// SPDX-FileCopyrightText: 2023 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef SEISSOLDEVICE_ALGORITHMS_COMMON_H_
#define SEISSOLDEVICE_ALGORITHMS_COMMON_H_

#include "AbstractAPI.h"
#include "Algorithms.h"
#include "Internals.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#if defined(__ACPP__)
#include <sycl/sycl.hpp>
#endif

namespace device {
inline size_t alignToMultipleOf(size_t size, size_t base) {
  return ((size + base - 1) / base) * base;
}

template <typename F>
int blockcount(F&& func, int blocksize = internals::DefaultBlockDim);

#if defined(__ACPP__) || (defined(SYCL_LANGUAGE_VERSION) && defined(__INTEL_LLVM_COMPILER))
#define DEVICE_DEVICEFUNC inline
#define DEVICE_HOSTDEVICEFUNC
// (see the batched algorithms below: under SYCL, a lane past the end of an element skips its loads,
// and a copy takes one plain value per lane and round)
constexpr bool ClampChunkLoads = false;
constexpr bool StreamingCopies = false;
// the pointer as one into global memory (only HIP on AMD GPUs tells the compiler so)
template <typename T>
DEVICE_DEVICEFUNC T* asGlobal(T* pointer) {
  return pointer;
}
template <typename T>
DEVICE_DEVICEFUNC void ntstore(T* location, T value) {
  __builtin_nontemporal_store(value, location);
}

template <typename T>
DEVICE_DEVICEFUNC T ntload(const T* location) {
  return __builtin_nontemporal_load(location);
}

template <typename F>
int blockcount(F&& func, int blocksize) {
  return 1;
}

using LocalInt4 = __attribute__((vector_size(16))) int;
using LocalInt2 = __attribute__((vector_size(8))) int;
#elif defined(__CUDACC__) || (defined(__HIP_PLATFORM_NVIDIA__) && defined(__HIP__))
#define DEVICE_DEVICEFUNC __device__ __forceinline__
#define DEVICE_HOSTDEVICEFUNC __host__ __device__
constexpr bool ClampChunkLoads = true;
constexpr bool StreamingCopies = true;
// the pointer as one into global memory (only HIP on AMD GPUs tells the compiler so)
template <typename T>
DEVICE_DEVICEFUNC T* asGlobal(T* pointer) {
  return pointer;
}

template <typename T>
DEVICE_DEVICEFUNC void ntstore(T* location, T value) {
  __stcs(location, value);
}

template <typename T>
DEVICE_DEVICEFUNC T ntload(const T* location) {
  return __ldcs(location);
}

template <typename F>
int blockcount(F&& func, int blocksize) {
  // The occupancy of a kernel does not change while the program runs, and this sits in front of
  // every algorithm launch, so it is asked once per kernel. Every caller uses the default block
  // size, and the devices of a node are the same model.
  static const int count = [&]() {
    int device = 0;
    int smCount = 0;
    int blocksPerSM = 0;
    APIWRAP(cudaGetDevice(&device));
    APIWRAP(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device));
    APIWRAP(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM, std::forward<F>(func), blocksize, 0));
    // a grid of zero blocks is not a valid launch configuration
    return std::max(1, smCount * blocksPerSM);
  }();
  return count;
}

using LocalInt4 = int4;
using LocalInt2 = int2;
#elif defined(__HIP_PLATFORM_AMD__) && defined(__HIP__)
#define DEVICE_DEVICEFUNC __device__ __forceinline__
#define DEVICE_HOSTDEVICEFUNC __host__ __device__
constexpr bool ClampChunkLoads = true;
constexpr bool StreamingCopies = true;
// the pointer as one into global memory: the batched algorithms take their element pointers from
// tables, so the compiler cannot tell where they point and takes flat instructions, which also
// count on the LDS counter; at every guarded store, their waits then fall back to zero (on gfx90a,
// each store waited for the one before it). Global instructions count on the memory counter alone.
template <typename T>
DEVICE_DEVICEFUNC __attribute__((address_space(1))) T* asGlobal(T* pointer) {
  return (__attribute__((address_space(1))) T*)pointer;
}

template <typename T>
DEVICE_DEVICEFUNC void ntstore(__attribute__((address_space(1))) T* location, T value) {
  __builtin_nontemporal_store(value, location);
}

template <typename T>
DEVICE_DEVICEFUNC T ntload(const __attribute__((address_space(1))) T* location) {
  return __builtin_nontemporal_load(location);
}
template <typename T>
DEVICE_DEVICEFUNC void ntstore(T* location, T value) {
  __builtin_nontemporal_store(value, location);
}

template <typename T>
DEVICE_DEVICEFUNC T ntload(const T* location) {
  return __builtin_nontemporal_load(location);
}

template <typename F>
int blockcount(F&& func, int blocksize) {
  // The occupancy of a kernel does not change while the program runs, and this sits in front of
  // every algorithm launch, so it is asked once per kernel. Every caller uses the default block
  // size, and the devices of a node are the same model.
  static const int count = [&]() {
    int device = 0;
    int smCount = 0;
    int blocksPerSM = 0;
    APIWRAP(hipGetDevice(&device));
    APIWRAP(hipDeviceGetAttribute(&smCount, hipDeviceAttributeMultiprocessorCount, device));
    APIWRAP(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSM, std::forward<F>(func), blocksize, 0));
    // a grid of zero blocks is not a valid launch configuration
    return std::max(1, smCount * blocksPerSM);
  }();
  return count;
}

using LocalInt4 = __attribute__((vector_size(16))) int;
using LocalInt2 = __attribute__((vector_size(8))) int;
#else
#define DEVICE_DEVICEFUNC
#define DEVICE_HOSTDEVICEFUNC
constexpr bool ClampChunkLoads = true;
constexpr bool StreamingCopies = true;
// the pointer as one into global memory (only HIP on AMD GPUs tells the compiler so)
template <typename T>
DEVICE_DEVICEFUNC T* asGlobal(T* pointer) {
  return pointer;
}
template <typename T>
DEVICE_DEVICEFUNC void ntstore(T* location, T value) {
  *location = value;
}

template <typename T>
DEVICE_DEVICEFUNC T ntload(const T* location) {
  return *location;
}

template <typename F>
int blockcount(F&& func, int blocksize) {
  return 1;
}

struct LocalInt4 {
  int data[4];
};
struct LocalInt2 {
  int data[2];
};
#endif

template <typename T, bool OnlyFull>
DEVICE_DEVICEFUNC std::size_t iimemcpy(void* dst,
                                       const void* src,
                                       std::size_t offset,
                                       std::size_t count,
                                       int local,
                                       std::size_t stride) {
  T* cdst = reinterpret_cast<T*>(dst);
  const T* csrc = reinterpret_cast<const T*>(src);
  const auto start = offset / sizeof(T);
  const auto end1 = (count - offset) / sizeof(T);
  const auto end = OnlyFull ? ((end1 / stride) * stride) : end1;
#pragma unroll 4
  for (std::size_t i = local; i < end; i += stride) {
    const auto data = ntload<T>(reinterpret_cast<const T*>(csrc + start + i));
    ntstore<T>(reinterpret_cast<T*>(cdst + start + i), data);
  }
  return end * sizeof(T);
}

/**
 * Returns the address bits that keep the given pointers from being 16-byte aligned; zero means
 * both of them are. A null pointer contributes nothing, which is how the single-pointer case is
 * asked.
 *
 * The copy and fill routines below step down from 16-byte accesses to single bytes. Batched
 * buffers are addressed through a pointer table and an element stride, so their elements are not
 * guaranteed to sit on a 16-byte boundary, and a vector access to an address that is not aligned
 * to its own width faults.
 */
DEVICE_DEVICEFUNC std::size_t unalignedBits(const void* first, const void* second) {
  const auto bits =
      reinterpret_cast<std::uintptr_t>(first) | reinterpret_cast<std::uintptr_t>(second);
  return static_cast<std::size_t>(bits & 15U);
}

DEVICE_DEVICEFUNC void
    imemcpy(void* dst, const void* src, std::size_t count, int local, std::size_t stride) {
  const auto lowBits = unalignedBits(dst, src);
  std::size_t offset = 0;
  if (lowBits % sizeof(LocalInt4) == 0) {
    offset += iimemcpy<LocalInt4, true>(dst, src, offset, count, local, stride);
  }
  if (lowBits % sizeof(LocalInt2) == 0) {
    offset += iimemcpy<LocalInt2, true>(dst, src, offset, count, local, stride);
  }
  if (lowBits % sizeof(int) == 0) {
    offset += iimemcpy<int, false>(dst, src, offset, count, local, stride);
  }
  offset += iimemcpy<char, false>(dst, src, offset, count, local, stride);
}

template <typename T, bool OnlyFull>
DEVICE_DEVICEFUNC std::size_t
    iimemset(void* dst, std::size_t offset, std::size_t count, int local, std::size_t stride) {
  T* cdst = reinterpret_cast<T*>(dst);
  const auto start = offset / sizeof(T);
  const auto end1 = (count - offset) / sizeof(T);
  const auto end = OnlyFull ? ((end1 / stride) * stride) : end1;
#pragma unroll 4
  for (std::size_t i = local; i < end; i += stride) {
    const T data{};
    ntstore<T>(reinterpret_cast<T*>(cdst + start + i), data);
  }
  return end * sizeof(T);
}

DEVICE_DEVICEFUNC void imemset(void* dst, std::size_t count, int local, std::size_t stride) {
  const auto lowBits = unalignedBits(dst, nullptr);
  std::size_t offset = 0;
  if (lowBits % sizeof(LocalInt4) == 0) {
    offset += iimemset<LocalInt4, true>(dst, offset, count, local, stride);
  }
  if (lowBits % sizeof(LocalInt2) == 0) {
    offset += iimemset<LocalInt2, true>(dst, offset, count, local, stride);
  }
  if (lowBits % sizeof(int) == 0) {
    offset += iimemset<int, false>(dst, offset, count, local, stride);
  }
  offset += iimemset<char, false>(dst, offset, count, local, stride);
}

/*
 * The batched algorithms let a group of threads work on one element, not a whole block.
 *
 * Most batched elements are small: a face trace of SeisSol is a few hundred bytes, a time integral
 * about 2 KiB. With a block per element, a block has one element in flight at a time, so a launch
 * runs at the latency of an element per block (the pointer load, then the data) instead of at the
 * bandwidth; and below DefaultBlockDim * 16 bytes, a block cannot fill one round of 16-byte
 * accesses, so imemcpy takes 4-byte accesses. A group of 32 threads per element keeps
 * DefaultBlockDim / 32 elements in flight per block; large elements keep larger groups.
 *
 * A lane of a group loads a chunk of its values before it stores any of them. In a loop that
 * stores each value right after its load, the next load has to wait for the store, since the
 * destination may alias the source; an element then takes a memory round trip per step of the
 * group, and the lines of an element arrive one after another. Under CUDA and HIP, the loads of a
 * chunk are not guarded: a lane past the end of the element loads its last value again, and only
 * the stores check the end (with guarded loads, nvcc issued them one by one in some variants).
 *
 * Under SYCL, the loads are guarded (ClampChunkLoads), and the copies take neither chunks nor
 * non-temporal hints (StreamingCopies): a group as large as the 16-byte words of its element (up
 * to a block) copies one plain value per lane and round. On a PVC, the hints become accesses
 * uncached in L1 and L3, so lanes loading the last value again went to memory every time (a copy
 * of 2016 floats per element took 3.9x the time of a work-group per element), and 4-byte or
 * partial-line copies stayed slow without them (8193 floats: 4.3 against 16.9 ms with plain
 * accesses); and IGC turns each guarded value of a chunk into a divergent branch of its own, whose
 * conditions spilled the flag registers.
 */
constexpr std::size_t WarpElementBytes = 4096;
constexpr std::size_t MediumElementBytes = 32768;
constexpr int MediumGroupSize = 256;

// calls launch with the group size as an integral_constant: the least power of two from Size up
// that is at least size (a block at most)
template <int Size, typename F>
void launchWithGroupSize(int size, F&& launch) {
  if constexpr (Size >= internals::DefaultBlockDim) {
    std::forward<F>(launch)(std::integral_constant<int, internals::DefaultBlockDim>());
  } else {
    if (size <= Size) {
      std::forward<F>(launch)(std::integral_constant<int, Size>());
    } else {
      launchWithGroupSize<Size * 2>(size, std::forward<F>(launch));
    }
  }
}

// the group size for a batch of numElements elements of the given size. The size sets the smallest
// group: a warp up to 4 KiB, 256 threads up to 32 KiB, a block above; under SYCL, a copy takes at
// least as many lanes as its element has 16-byte words (StreamingCopies). A batch with too few
// elements to fill the blocks the device keeps resident with such groups takes larger ones, so
// that it still spreads over the device: the largest power of two up to a block that keeps every
// element in flight at once, i.e. at most DefaultBlockDim * resident / numElements threads per
// element (with warps alone, a small batch would sit on a few multiprocessors, each lane working
// through several chunks).
inline int groupSizeFor(std::size_t elementBytes,
                        std::size_t numElements,
                        std::size_t resident,
                        bool copy) {
  int size = 32;
  if (elementBytes > MediumElementBytes) {
    size = internals::DefaultBlockDim;
  } else if (elementBytes > WarpElementBytes) {
    size = MediumGroupSize;
  }
  if (copy && !StreamingCopies) {
    while (size < internals::DefaultBlockDim &&
           static_cast<std::size_t>(size) * 16 < elementBytes) {
      size *= 2;
    }
  }
  const std::size_t spread = static_cast<std::size_t>(internals::DefaultBlockDim) * resident /
                             std::max<std::size_t>(1, numElements);
  while (size < internals::DefaultBlockDim && static_cast<std::size_t>(size) * 2 <= spread) {
    size *= 2;
  }
  return size;
}

// calls launch with the group size of a batch (groupSizeFor), as an integral_constant
template <typename F>
void withGroupSize(std::size_t elementBytes,
                   std::size_t numElements,
                   std::size_t resident,
                   F&& launch) {
  launchWithGroupSize<32>(groupSizeFor(elementBytes, numElements, resident, false),
                          std::forward<F>(launch));
}

// the same for a batch of copies (groupCopy)
template <typename F>
void withCopyGroupSize(std::size_t elementBytes,
                       std::size_t numElements,
                       std::size_t resident,
                       F&& launch) {
  launchWithGroupSize<32>(groupSizeFor(elementBytes, numElements, resident, true),
                          std::forward<F>(launch));
}

// the groups in a block (a work-group) of DefaultBlockDim threads (host and device: under CUDA,
// device code may otherwise only call it with --expt-relaxed-constexpr)
template <int GroupSize>
DEVICE_HOSTDEVICEFUNC constexpr std::size_t groupsPerBlock() {
  static_assert(internals::DefaultBlockDim % GroupSize == 0,
                "a block holds a whole number of groups");
  return internals::DefaultBlockDim / GroupSize;
}

// the position of value k of a chunk for a lane
template <int GroupSize>
DEVICE_DEVICEFUNC std::size_t chunkIndex(std::size_t base, int k, int lane) {
  return base + static_cast<std::size_t>(k) * GroupSize + lane;
}

// where a lane loads value k of a chunk: past the end of the element, the last value again
template <int GroupSize>
DEVICE_DEVICEFUNC std::size_t chunkLoadIndex(std::size_t base, int k, int lane, std::size_t count) {
  const auto index = chunkIndex<GroupSize>(base, k, lane);
  return index < count ? index : count - 1;
}

// a load and a store, non-temporal if Streaming (the CUDA and HIP kernels have always streamed, the
// SYCL ones only in their copies, up to StreamingCopies)
template <bool Streaming, typename P>
DEVICE_DEVICEFUNC auto groupLoad(P location) {
  if constexpr (Streaming) {
    return ntload(location);
  } else {
    return *location;
  }
}

template <bool Streaming, typename P, typename T>
DEVICE_DEVICEFUNC void groupStore(P location, T value) {
  if constexpr (Streaming) {
    ntstore(location, value);
  } else {
    *location = value;
  }
}

// copies count values of T within a group, a chunk of them per lane at a time
template <typename T, int GroupSize, int Chunk>
DEVICE_DEVICEFUNC void groupCopyAs(void* dst, const void* src, std::size_t count, int lane) {
  auto target = asGlobal(reinterpret_cast<T*>(dst));
  auto source = asGlobal(reinterpret_cast<const T*>(src));
  for (std::size_t base = 0; base < count; base += static_cast<std::size_t>(GroupSize) * Chunk) {
    T values[Chunk];
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      if constexpr (ClampChunkLoads) {
        values[k] =
            groupLoad<StreamingCopies>(&source[chunkLoadIndex<GroupSize>(base, k, lane, count)]);
      } else {
        // (no zero for the lanes past the end: IGC made the next loads wait for those writes)
        const auto index = chunkIndex<GroupSize>(base, k, lane);
        if (index < count) {
          values[k] = groupLoad<StreamingCopies>(&source[index]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      const auto index = chunkIndex<GroupSize>(base, k, lane);
      if (index < count) {
        groupStore<StreamingCopies>(&target[index], values[k]);
      }
    }
  }
}

// copies bytes within a group, in the widest access that both addresses and the size allow
// (batched elements are arrays of floats or doubles: there is no tail of narrower accesses); a
// chunk is up to 64 bytes per lane, one value under SYCL (StreamingCopies)
template <int GroupSize>
DEVICE_DEVICEFUNC void groupCopy(void* dst, const void* src, std::size_t bytes, int lane) {
  constexpr int Chunk16 = StreamingCopies ? 4 : 1;
  constexpr int Chunk8 = StreamingCopies ? 8 : 1;
  const auto bits = unalignedBits(dst, src) | (bytes & 15U);
  if (bits % sizeof(LocalInt4) == 0) {
    groupCopyAs<LocalInt4, GroupSize, Chunk16>(dst, src, bytes / sizeof(LocalInt4), lane);
  } else if (bits % sizeof(LocalInt2) == 0) {
    groupCopyAs<LocalInt2, GroupSize, Chunk8>(dst, src, bytes / sizeof(LocalInt2), lane);
  } else if (bits % sizeof(int) == 0) {
    groupCopyAs<int, GroupSize, Chunk8>(dst, src, bytes / sizeof(int), lane);
  } else {
    groupCopyAs<char, GroupSize, Chunk8>(dst, src, bytes, lane);
  }
}

// adds count values of src to those of dst within a group, a chunk of 32 bytes per lane and
// operand at a time
template <typename T, int GroupSize, bool Streaming>
DEVICE_DEVICEFUNC void groupAccumulate(T* dst, const T* src, std::size_t count, int lane) {
  auto target = asGlobal(dst);
  auto source = asGlobal(src);
  constexpr int Chunk = sizeof(T) >= 32 ? 1 : static_cast<int>(32 / sizeof(T));
  for (std::size_t base = 0; base < count; base += static_cast<std::size_t>(GroupSize) * Chunk) {
    T targets[Chunk];
    T sources[Chunk];
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      if constexpr (ClampChunkLoads) {
        const auto index = chunkLoadIndex<GroupSize>(base, k, lane, count);
        targets[k] = groupLoad<Streaming>(&target[index]);
        sources[k] = groupLoad<Streaming>(&source[index]);
      } else {
        const auto index = chunkIndex<GroupSize>(base, k, lane);
        if (index < count) {
          targets[k] = groupLoad<Streaming>(&target[index]);
          sources[k] = groupLoad<Streaming>(&source[index]);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < Chunk; ++k) {
      const auto index = chunkIndex<GroupSize>(base, k, lane);
      if (index < count) {
        groupStore<Streaming>(&target[index], targets[k] + sources[k]);
      }
    }
  }
}

// sets count values of dst to value within a group
template <typename T, int GroupSize, bool Streaming>
DEVICE_DEVICEFUNC void groupFill(T* dst, T value, std::size_t count, int lane) {
  auto target = asGlobal(dst);
#pragma unroll 4
  for (std::size_t index = lane; index < count; index += GroupSize) {
    groupStore<Streaming>(&target[index], value);
  }
}

} // namespace device

#endif // SEISSOLDEVICE_ALGORITHMS_COMMON_H_
