// SPDX-FileCopyrightText: 2020 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef SEISSOLDEVICE_INTERFACES_SYCL_SYCLWRAPPEDAPI_H_
#define SEISSOLDEVICE_INTERFACES_SYCL_SYCLWRAPPEDAPI_H_

#include "AbstractAPI.h"
#include "Common.h"
#include "DeviceContext.h"
#include "Statistics.h"

#include <optional>
#include <stack>
#include <string>
#include <sycl/sycl.hpp>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(DEVICE_USE_GRAPH_CAPTURING) && defined(SYCL_EXT_ONEAPI_GRAPH)
#define DEVICE_USE_GRAPH_CAPTURING_ONEAPI_EXT
#endif

// FIXME: suboptimal, too preprocessor-heavy for now
#if defined(ACPP_EXT_ENQUEUE_CUSTOM_OPERATION)
#define DEVICE_SYCL_SUPPORTS_DIRECT_OPERATION
#define DEVICE_SYCL_DIRECT_OPERATION_NAME AdaptiveCpp_enqueue_custom_operation
#elif defined(HIPSYCL_EXT_ENQUEUE_CUSTOM_OPERATION)
#define DEVICE_SYCL_SUPPORTS_DIRECT_OPERATION
#define DEVICE_SYCL_DIRECT_OPERATION_NAME hipSYCL_enqueue_custom_operation
#elif defined(SYCL_EXT_ACPP_ENQUEUE_CUSTOM_OPERATION)
#define DEVICE_SYCL_SUPPORTS_DIRECT_OPERATION
#define DEVICE_SYCL_DIRECT_OPERATION_NAME ext_acpp_enqueue_custom_operation
#elif defined(SYCL_EXT_ONEAPI_ENQUEUE_CUSTOM_OPERATION)
#define DEVICE_SYCL_SUPPORTS_DIRECT_OPERATION
#define DEVICE_SYCL_DIRECT_OPERATION_NAME ext_oneapi_enqueue_custom_operation
#endif

#ifdef DEVICE_SYCL_SUPPORTS_DIRECT_OPERATION
#define DEVICE_SYCL_EMPTY_OPERATION(handle) handle.DEVICE_SYCL_DIRECT_OPERATION_NAME([=](...) {});
#define DEVICE_SYCL_EMPTY_OPERATION_WITH_EVENT(handle, event)                                      \
  handle.depends_on(event);                                                                        \
  handle.DEVICE_SYCL_DIRECT_OPERATION_NAME([=](...) {});
#elif defined(SYCL_EXT_ONEAPI_ENQUEUE_BARRIER)
#define DEVICE_SYCL_EMPTY_OPERATION(handle) handle.ext_oneapi_barrier();
// State the event as a dependency, too: the scheduler of DPC++ (all releases until 2026) does not
// see the wait list of a barrier. If a host task holds back the work of the event, the runtime then
// enqueues that work at once and waits for the host task, while it holds a lock which the thread
// of the host tasks needs to go on: a deadlock.
#define DEVICE_SYCL_EMPTY_OPERATION_WITH_EVENT(handle, event)                                      \
  handle.depends_on(event);                                                                        \
  handle.ext_oneapi_barrier({event});
#else
#define DEVICE_SYCL_EMPTY_OPERATION(handle) handle.single_task([=]() {});
#define DEVICE_SYCL_EMPTY_OPERATION_WITH_EVENT(handle, event)                                      \
  handle.depends_on(event);                                                                        \
  handle.single_task([=]() {});
#endif

namespace device {
class ConcreteAPI : public AbstractAPI {

  public:
  ConcreteAPI() { this->initDevices(); }

  void setDevice(int deviceId) override;

  int getDeviceId() override;
  int getNumDevices() override;
  unsigned getGlobMemAlignment() override;
  std::string getDeviceInfoAsText(int deviceId) override;
  void syncDevice() override;

  void* allocGlobMem(size_t size, bool compress) override;
  void* allocUnifiedMem(size_t size, bool compress, Destination hint) override;
  void* allocPinnedMem(size_t size, bool compress, Destination hint) override;
  void freeGlobMem(void* devPtr) override;
  void freeUnifiedMem(void* devPtr) override;
  void freePinnedMem(void* devPtr) override;
  std::string getMemLeaksReport() override;

  void* allocMemAsync(size_t size, void* streamPtr) override;
  void freeMemAsync(void* devPtr, void* streamPtr) override;

  void pinMemory(void* ptr, size_t size) override;
  void unpinMemory(void* ptr) override;
  void* devicePointer(void* ptr) override;

  std::string getApiName() override;
  std::string getDeviceName(int deviceId) override;
  std::string getPciAddress(int deviceId) override;

  void copyTo(void* dst, const void* src, size_t count) override;
  void copyFrom(void* dst, const void* src, size_t count) override;
  void copyBetween(void* dst, const void* src, size_t count) override;
  void copy2dArrayTo(void* dst,
                     size_t dpitch,
                     const void* src,
                     size_t spitch,
                     size_t width,
                     size_t height) override;
  void copy2dArrayFrom(void* dst,
                       size_t dpitch,
                       const void* src,
                       size_t spitch,
                       size_t width,
                       size_t height) override;
  void prefetchUnifiedMemTo(Destination type,
                            const void* devPtr,
                            size_t count,
                            void* streamPtr) override;

  void copyToAsync(void* dst, const void* src, size_t count, void* streamPtr) override;
  void copyFromAsync(void* dst, const void* src, size_t count, void* streamPtr) override;
  void copyBetweenAsync(void* dst, const void* src, size_t count, void* streamPtr) override;

  size_t getMaxAvailableMem() override;
  size_t getCurrentlyOccupiedMem() override;
  size_t getCurrentlyOccupiedUnifiedMem() override;

  void* getDefaultStream() override;
  void syncDefaultStreamWithHost() override;

  bool isCapableOfGraphCapturing() override;
  DeviceGraphHandle streamBeginCapture(const std::vector<void*>& streamPtrs) override;
  void streamEndCapture(const DeviceGraphHandle& handle) override;
  void launchGraph(const DeviceGraphHandle& graphHandle, void* streamPtr) override;

  bool isCapableOfGraphNodes() override;
  DeviceGraphHandle graphCreate() override;
  void graphBeginNode(const DeviceGraphHandle& graphHandle,
                      const std::vector<DeviceGraphNodeHandle>& dependencies,
                      void* streamPtr) override;
  DeviceGraphNodeHandle graphEndNode(const DeviceGraphHandle& graphHandle,
                                     void* streamPtr) override;
  void graphInstantiate(const DeviceGraphHandle& graphHandle) override;

  void* createStream(double priority) override;
  void destroyGenericStream(void* streamPtr) override;
  void syncStreamWithHost(void* streamPtr) override;
  bool isStreamWorkDone(void* streamPtr) override;
  void syncStreamWithEvent(void* streamPtr, void* eventPtr) override;
  void streamHostFunction(void* streamPtr, const std::function<void()>& function) override;

  void streamWaitMemory(void* streamPtr, uint32_t* location, uint32_t value) override;

  void* createEvent(bool withTiming) override;
  void destroyEvent(void* eventPtr) override;
  void syncEventWithHost(void* eventPtr) override;
  bool isEventCompleted(void* eventPtr) override;
  void recordEventOnHost(void* eventPtr) override;
  void recordEventOnStream(void* eventPtr, void* streamPtr) override;
  double timespanEvents(void* eventPtrStart, void* eventPtrEnd) override;
  bool isCapableOfEventTiming() override;

  void initialize() override;
  void finalize() override;
  void profilingMessage(const std::string& message) override;
  void putProfilingMark(const std::string& name, ProfilingColors color) override;
  void popLastProfilingMark() override;

  bool isUnifiedMemoryDefault() override;

  void setupPrinting(int rank) override;

  private:
  std::vector<DeviceContext*> availableDevices;

  DeviceContext* currentContext() { return this->availableDevices[getDeviceId()]; }
  sycl::queue& currentDefaultQueue() { return this->currentQueueBuffer().getDefaultQueue(); }
  DeviceQueues& currentQueueBuffer() { return this->currentContext()->queueBuffer; }
  Statistics& currentStatistics() { return this->currentContext()->statistics; }
  std::unordered_map<void*, size_t>& currentMemoryToSizeMap() {
    return this->currentContext()->memoryToSizeMap;
  }

  void freeMem(void* devPtr, bool unified = false);

  void initDevices();

  std::string getCurrentDeviceInfoAsText();
  std::string getDeviceInfoAsTextInternal(sycl::device& dev);

  bool deviceInitialized{false};
};
} // namespace device

#endif // SEISSOLDEVICE_INTERFACES_SYCL_SYCLWRAPPEDAPI_H_
