// SPDX-FileCopyrightText: 2020 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#include "utils/env.h"
#include "utils/logger.h"

#include <atomic>
#include <cuda.h>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#ifdef PROFILING_ENABLED
#include <nvtx3/nvToolsExt.h>
#endif

#include "CudaWrappedAPI.h"
#include "Driver.h"
#include "Internals.h"

namespace {
// `static` is a bit out of place here; but we treat the whole class as an effective singleton
// anyways

#ifdef DEVICE_CONTEXT_GLOBAL
int currentDeviceId = 0;
#else
// The runtime keeps the selected device per thread, so a thread that has not selected one works
// on device 0 - which is the wrong card whenever the process picked another one. The device the
// process selected is kept here and picked up on the first request from a thread that has none.
std::atomic<int> selectedDeviceId{0};
thread_local int currentDeviceId = -1;
#endif
} // namespace

using namespace device;

ConcreteAPI::ConcreteAPI() {
  DRVWRAP(internals::driver().init(0));

  CHECK_ERR;

  int numDevices{};
  APIWRAP(cudaGetDeviceCount(&numDevices));

  properties.resize(numDevices);
  for (int i = 0; i < numDevices; ++i) {
    APIWRAP(cudaGetDeviceProperties(&properties[i], i));
  }

  status[StatusID::DriverApiInitialized] = true;
}

void ConcreteAPI::setDevice(int deviceId) {

  currentDeviceId = deviceId;
#ifndef DEVICE_CONTEXT_GLOBAL
  selectedDeviceId.store(deviceId, std::memory_order_relaxed);
#endif

  APIWRAP(cudaSetDevice(deviceId));

  // Note: the following sets the initial CUDA context
  APIWRAP(cudaFree(nullptr));

  status[StatusID::DeviceSelected] = true;
}

bool ConcreteAPI::isUnifiedMemoryDefault() { return usmDefault; }

void ConcreteAPI::initialize() {
  if (!status[StatusID::DeviceSelected]) {
    logError() << "Device has not been selected. Please, select device before calling initialize";
  }
  if (!status[StatusID::InterfaceInitialized]) {
    status[StatusID::InterfaceInitialized] = true;
    APIWRAP(cudaStreamCreateWithFlags(&defaultStream, cudaStreamNonBlocking));

    allowedConcurrentManagedAccess = properties[getDeviceId()].concurrentManagedAccess != 0;

    usmDefault = properties[getDeviceId()].directManagedMemAccessFromHost != 0;

    APIWRAP(cudaDeviceGetStreamPriorityRange(&priorityLeast, &priorityGreatest));

    int canCompressProto = 0;
    DRVWRAP(internals::driver().deviceGetAttribute(
        &canCompressProto, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED, getDeviceId()));
    canCompress = canCompressProto != 0;
  } else {
    logWarning() << "Device Interface has already been initialized";
  }
}

void ConcreteAPI::finalize() {
  const std::lock_guard<std::mutex> lock(apiMutex);
  if (status[StatusID::InterfaceInitialized]) {
    CHECK_ERR;

    APIWRAP(cudaStreamDestroy(defaultStream));
    defaultStream = nullptr;

    if (!genericStreams.empty()) {
      logInfo() << "DEVICE::WARNING:" << genericStreams.size()
                << "device generic stream(s) were not deleted.";
      for (auto stream : genericStreams) {
        APIWRAP(cudaStreamDestroy(stream));
      }
      genericStreams.clear();
    }
    status[StatusID::InterfaceInitialized] = false;
  }
  m_isFinalized = true;
}

int ConcreteAPI::getNumDevices() { return properties.size(); }

int ConcreteAPI::getDeviceId() {
  if (!status[StatusID::DeviceSelected]) {
    logError() << "Device has not been selected. Please, select device before requesting device Id";
  }
#ifndef DEVICE_CONTEXT_GLOBAL
  if (currentDeviceId < 0) {
    currentDeviceId = selectedDeviceId.load(std::memory_order_relaxed);
    APIWRAP(cudaSetDevice(currentDeviceId));
  }
#endif
  return currentDeviceId;
}

unsigned ConcreteAPI::getGlobMemAlignment() {
  // TODO: use cuDeviceGetAttribute
  return 128;
}

void ConcreteAPI::syncDevice() {
  isFlagSet<DeviceSelected>(status);

  CHECK_ERR;

  APIWRAP(cudaDeviceSynchronize());
}

std::string ConcreteAPI::getDeviceInfoAsText(int deviceId) {
  const auto& property = properties[deviceId];

  std::ostringstream info;
  info << "Name: " << property.name << '\n';
  info << "totalGlobalMem: " << property.totalGlobalMem << '\n';
  info << "sharedMemPerBlock: " << property.sharedMemPerBlock << '\n';
  info << "regsPerBlock: " << property.regsPerBlock << '\n';
  info << "warpSize: " << property.warpSize << '\n';
  info << "memPitch: " << property.memPitch << '\n';
  info << "maxThreadsPerBlock: " << property.maxThreadsPerBlock << '\n';
  info << "totalConstMem: " << property.totalConstMem << '\n';
  info << "multiProcessorCount: " << property.multiProcessorCount << '\n';
  info << "integrated: " << property.integrated << '\n';
  info << "canMapHostMemory: " << property.canMapHostMemory << '\n';
  info << "concurrentKernels: " << property.concurrentKernels << '\n';
  info << "pciBusID: " << property.pciBusID << '\n';
  info << "pciDeviceID: " << property.pciDeviceID << '\n';

  return info.str();
}

std::string ConcreteAPI::getApiName() { return "CUDA"; }

std::string ConcreteAPI::getDeviceName(int deviceId) { return properties[deviceId].name; }

std::string ConcreteAPI::getPciAddress(int deviceId) {
  const auto& property = properties[deviceId];

  std::ostringstream str;
  str << std::setfill('0') << std::setw(4) << std::hex << property.pciDomainID << ":"
      << std::setw(2) << property.pciBusID << ":" << property.pciDeviceID << "." << "0";
  return str.str();
}

void ConcreteAPI::profilingMessage(const std::string& message) {
#ifdef PROFILING_ENABLED
  isFlagSet<DeviceSelected>(status);
  nvtxMark(message.c_str());
#endif
}

void ConcreteAPI::putProfilingMark(const std::string& name, ProfilingColors color) {
#ifdef PROFILING_ENABLED
  isFlagSet<DeviceSelected>(status);
  nvtxEventAttributes_t eventAttrib = {0};
  eventAttrib.version = NVTX_VERSION;
  eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  eventAttrib.colorType = NVTX_COLOR_ARGB;
  eventAttrib.color = static_cast<uint32_t>(color);
  eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
  eventAttrib.message.ascii = name.c_str();
  nvtxRangePushEx(&eventAttrib);
#endif
}

void ConcreteAPI::popLastProfilingMark() {
#ifdef PROFILING_ENABLED
  isFlagSet<DeviceSelected>(status);
  nvtxRangePop();
#endif
}

void ConcreteAPI::setupPrinting(int rank) {}
