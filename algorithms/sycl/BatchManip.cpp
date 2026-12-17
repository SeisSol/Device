// SPDX-FileCopyrightText: 2021 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#include "AbstractAPI.h"
#include "algorithms/Common.h"
#include "algorithms/Instantiations.h"
#include "interfaces/sycl/Internals.h"

#include <algorithm>
#include <cstddef>
#include <device.h>
#include <sycl/sycl.hpp>

using namespace device::internals;

namespace device {
namespace {
// (the groups of work-items per element and how they copy: algorithms/Common.h)

// the work-groups of a launch: one group per element, all at once (SYCL has no occupancy query to
// bound them by)
template <int GroupSize>
sycl::nd_range<1> groupRange(std::size_t numElements) {
  constexpr auto PerBlock = groupsPerBlock<GroupSize>();
  const std::size_t blocks = (numElements + PerBlock - 1) / PerBlock;
  return sycl::nd_range<1>{blocks * DefaultBlockDim, DefaultBlockDim};
}

// the work-groups the device keeps resident, as the group size of a launch asks for them: SYCL has
// no occupancy query, so the compute units of the device stand in (the devices of a node are the
// same model)
std::size_t residentGroups(void* streamPtr) {
  static const std::size_t count = std::max<std::size_t>(
      1, ((sycl::queue*)streamPtr)->get_device().get_info<sycl::info::device::max_compute_units>());
  return count;
}

// the element of the calling work-item's group, and its lane
template <int GroupSize>
std::size_t groupElement(const sycl::nd_item<1>& item) {
  return item.get_global_id(0) / GroupSize;
}

template <int GroupSize>
int groupLane(const sycl::nd_item<1>& item) {
  return static_cast<int>(item.get_local_id(0) % GroupSize);
}
} // namespace

void Algorithms::streamBatchedDataI(const void** baseSrcPtr,
                                    void** baseDstPtr,
                                    size_t elementSize,
                                    size_t numElements,
                                    void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withCopyGroupSize(elementSize, numElements, residentGroups(streamPtr), [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
      cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
        const auto element = groupElement<GroupSize>(item);
        if (element < numElements) {
          const void* srcElement = baseSrcPtr[element];
          void* dstElement = baseDstPtr[element];
          if (srcElement != nullptr && dstElement != nullptr) {
            groupCopy<GroupSize>(dstElement, srcElement, elementSize, groupLane<GroupSize>(item));
          }
        }
      });
    });
  });
}

template <typename T>
void Algorithms::accumulateBatchedData(
    const T** baseSrcPtr, T** baseDstPtr, size_t elementSize, size_t numElements, void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withGroupSize(
      elementSize * sizeof(T), numElements, residentGroups(streamPtr), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
          cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
            const auto element = groupElement<GroupSize>(item);
            if (element < numElements) {
              const T* srcElement = baseSrcPtr[element];
              T* dstElement = baseDstPtr[element];
              if (srcElement != nullptr && dstElement != nullptr) {
                groupAccumulate<T, GroupSize, false>(
                    dstElement, srcElement, elementSize, groupLane<GroupSize>(item));
              }
            }
          });
        });
      });
}

DEVICE_ALGORITHMS_FLOATING_TYPES(DEVICE_ALGORITHMS_INSTANTIATE_ACCUMULATE_BATCHED_DATA)

void Algorithms::touchBatchedMemoryI(
    void** basePtr, size_t elementSize, size_t numElements, bool clean, void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withCopyGroupSize(elementSize, numElements, residentGroups(streamPtr), [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
      cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
        const auto element = groupElement<GroupSize>(item);
        if (element < numElements) {
          void* data = basePtr[element];
          if (data != nullptr) {
            const int lane = groupLane<GroupSize>(item);
            if (clean) {
              imemset(data, elementSize, lane, GroupSize);
            } else {
              groupCopy<GroupSize>(data, data, elementSize, lane);
            }
          }
        }
      });
    });
  });
}

template <typename T>
void Algorithms::setToValue(
    T** out, T value, size_t elementSize, size_t numElements, void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withGroupSize(
      elementSize * sizeof(T), numElements, residentGroups(streamPtr), [&](auto groupSize) {
        constexpr int GroupSize = decltype(groupSize)::value;
        ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
          cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
            const auto element = groupElement<GroupSize>(item);
            if (element < numElements) {
              T* data = out[element];
              if (data != nullptr) {
                groupFill<T, GroupSize, false>(
                    data, value, elementSize, groupLane<GroupSize>(item));
              }
            }
          });
        });
      });
}

DEVICE_ALGORITHMS_VALUE_TYPES(DEVICE_ALGORITHMS_INSTANTIATE_SET_TO_VALUE)

void Algorithms::copyUniformToScatterI(const void* src,
                                       void** dst,
                                       size_t srcOffset,
                                       size_t copySize,
                                       size_t numElements,
                                       void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withCopyGroupSize(copySize, numElements, residentGroups(streamPtr), [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
      cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
        const auto element = groupElement<GroupSize>(item);
        if (element < numElements) {
          const void* srcElement = reinterpret_cast<const void*>(
              &reinterpret_cast<const char*>(src)[element * srcOffset]);
          void* dstElement = dst[element];
          if (dstElement != nullptr) {
            groupCopy<GroupSize>(dstElement, srcElement, copySize, groupLane<GroupSize>(item));
          }
        }
      });
    });
  });
}

void Algorithms::copyScatterToUniformI(const void** src,
                                       void* dst,
                                       size_t dstOffset,
                                       size_t copySize,
                                       size_t numElements,
                                       void* streamPtr) {
  // an empty range is not a valid launch configuration
  if (numElements == 0) {
    return;
  }

  withCopyGroupSize(copySize, numElements, residentGroups(streamPtr), [&](auto groupSize) {
    constexpr int GroupSize = decltype(groupSize)::value;
    ((sycl::queue*)streamPtr)->submit([&](sycl::handler& cgh) {
      cgh.parallel_for(groupRange<GroupSize>(numElements), [=](sycl::nd_item<1> item) {
        const auto element = groupElement<GroupSize>(item);
        if (element < numElements) {
          const void* srcElement = src[element];
          void* dstElement =
              reinterpret_cast<void*>(&reinterpret_cast<char*>(dst)[element * dstOffset]);
          if (srcElement != nullptr) {
            groupCopy<GroupSize>(dstElement, srcElement, copySize, groupLane<GroupSize>(item));
          }
        }
      });
    });
  });
}

} // namespace device
