// SPDX-FileCopyrightText: 2026 SeisSol Group
//
// SPDX-License-Identifier: BSD-3-Clause

#include "BaseTestSuite.h"
#include "device.h"

#include "gtest/gtest.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

using namespace device;
using namespace ::testing;

namespace {
constexpr std::size_t ArraySize = 1 << 14;

// Enough queued work that the host is certain to run ahead of the producing stream. Without it,
// an ordering test passes whenever the producer happens to finish first, so a missing dependency
// shows up as an occasional failure rather than as a verdict.
constexpr int EnqueueDepth = 64;
} // namespace

class Streams : public BaseTestSuite {
  public:
  void SetUp() override {
    BaseTestSuite::SetUp();
    devArray = static_cast<float*>(device->api().allocGlobMem(ArraySize * sizeof(float)));
    streamA = device->api().createStream();
    streamB = device->api().createStream();
  }

  void TearDown() override {
    device->api().destroyGenericStream(streamB);
    device->api().destroyGenericStream(streamA);
    device->api().freeGlobMem(devArray);
  }

  protected:
  std::vector<float> download(void* stream) {
    std::vector<float> host(ArraySize, -1);
    device->api().copyFromAsync(host.data(), devArray, ArraySize * sizeof(float), stream);
    device->api().syncStreamWithHost(stream);
    return host;
  }

  float* devArray{nullptr};
  void* streamA{nullptr};
  void* streamB{nullptr};
};

TEST_F(Streams, anEventOrdersTwoStreams) {
  auto* event = device->api().createEvent();

  for (int i = 0; i < EnqueueDepth; ++i) {
    device->algorithms().fillArray(devArray, 2.0F, ArraySize, streamA);
  }
  device->api().recordEventOnStream(event, streamA);

  device->api().syncStreamWithEvent(streamB, event);
  device->algorithms().scaleArray(devArray, 7.0F, ArraySize, streamB);

  device->api().syncStreamWithHost(streamB);

  // a 7 here means the scale read the array before the fills wrote it
  for (const auto value : download(streamB)) {
    ASSERT_EQ(14.0F, value);
  }

  device->api().destroyEvent(event);
}

TEST_F(Streams, anEventCanBeRecordedAgain) {
  // the stream runtime hands the same event out repeatedly, so re-recording one that has already
  // been waited upon has to keep working
  auto* event = device->api().createEvent();

  for (int round = 1; round <= 4; ++round) {
    for (int i = 0; i < EnqueueDepth; ++i) {
      device->algorithms().fillArray(devArray, static_cast<float>(round), ArraySize, streamA);
    }
    device->api().recordEventOnStream(event, streamA);
    device->api().syncStreamWithEvent(streamB, event);
    device->algorithms().scaleArray(devArray, 2.0F, ArraySize, streamB);
    device->api().syncStreamWithHost(streamB);

    // twice the previous round's value means the scale overtook this round's fills
    for (const auto value : download(streamB)) {
      ASSERT_EQ(2.0F * static_cast<float>(round), value)
          << "in round " << round << " (twice the previous round's value would be "
          << 4.0F * static_cast<float>(round - 1) << ")";
    }
  }

  device->api().destroyEvent(event);
}

TEST_F(Streams, anEventIsCompleteOnceItsStreamIs) {
  auto* event = device->api().createEvent();

  device->algorithms().fillArray(devArray, 1.0F, ArraySize, streamA);
  device->api().recordEventOnStream(event, streamA);
  device->api().syncStreamWithHost(streamA);

  // only the direction after synchronizing is deterministic; whether the event is already
  // complete beforehand depends on timing
  EXPECT_TRUE(device->api().isEventCompleted(event));
  EXPECT_TRUE(device->api().isStreamWorkDone(streamA));

  device->api().destroyEvent(event);
}

TEST_F(Streams, timingEventsTakeTheTimeOfTheWorkBetweenThem) {
  if (!device->api().isCapableOfEventTiming()) {
    GTEST_SKIP() << "the backend cannot time events";
  }
  auto* start = device->api().createEvent(true);
  auto* end = device->api().createEvent(true);

  device->api().recordEventOnStream(start, streamA);
  for (int i = 0; i < EnqueueDepth; ++i) {
    device->algorithms().fillArray(devArray, static_cast<float>(i), ArraySize, streamA);
  }
  device->api().recordEventOnStream(end, streamA);
  device->api().syncEventWithHost(end);

  // the fills take some time, but not too much; and the order of the events counts
  const auto time = device->api().timespanEvents(start, end);
  EXPECT_GT(time, 0.0);
  EXPECT_LT(time, 10.0);

  device->api().destroyEvent(end);
  device->api().destroyEvent(start);
}

TEST_F(Streams, aHostFunctionRunsInStreamOrder) {
  std::vector<float> staging(ArraySize, -1);
  std::atomic<bool> sawFilledData{false};
  std::atomic<bool> ran{false};

  device->algorithms().fillArray(devArray, 9.0F, ArraySize, streamA);
  device->api().copyFromAsync(staging.data(), devArray, ArraySize * sizeof(float), streamA);
  device->api().streamHostFunction(streamA, [&]() {
    ran = true;
    sawFilledData = (staging.front() == 9.0F) && (staging.back() == 9.0F);
  });

  device->api().syncStreamWithHost(streamA);

  EXPECT_TRUE(ran.load());
  // the callback must not observe the staging buffer before the copy that precedes it
  EXPECT_TRUE(sawFilledData.load());
}

TEST_F(Streams, asyncAllocationsLiveOnTheStream) {
  auto* scratch =
      static_cast<float*>(device->api().allocMemAsync(ArraySize * sizeof(float), streamA));
  ASSERT_NE(nullptr, scratch);

  // enough queued work that the free is issued while the stream still uses the memory
  for (int i = 0; i < EnqueueDepth; ++i) {
    device->algorithms().fillArray(scratch, 4.0F, ArraySize, streamA);
  }

  std::vector<float> host(ArraySize, -1);
  device->api().copyFromAsync(host.data(), scratch, ArraySize * sizeof(float), streamA);

  // the free is ordered behind the copy on the same stream
  device->api().freeMemAsync(scratch, streamA);
  device->api().syncStreamWithHost(streamA);

  for (const auto value : host) {
    ASSERT_EQ(4.0F, value);
  }
}

TEST_F(Streams, aDestroyedStreamIsForgotten) {
  // A device-wide synchronization walks every stream the backend knows about. A stream that was
  // destroyed therefore has to be off that list, or the walk runs into freed memory - long after
  // the code that destroyed it, which is what makes this kind of fault hard to place.
  auto* scratch = device->api().createStream();
  device->algorithms().fillArray(devArray, 1.0F, ArraySize, scratch);
  device->api().syncStreamWithHost(scratch);
  device->api().destroyGenericStream(scratch);

  device->api().syncDevice();

  for (const auto value : download(streamA)) {
    ASSERT_EQ(1.0F, value);
  }
}

TEST_F(Streams, workOnSeparateStreamsStaysSeparate) {
  auto* other = static_cast<float*>(device->api().allocGlobMem(ArraySize * sizeof(float)));

  device->algorithms().fillArray(devArray, 1.0F, ArraySize, streamA);
  device->algorithms().fillArray(other, 2.0F, ArraySize, streamB);

  device->api().syncStreamWithHost(streamA);
  device->api().syncStreamWithHost(streamB);

  std::vector<float> hostOther(ArraySize, -1);
  device->api().copyFromAsync(hostOther.data(), other, ArraySize * sizeof(float), streamB);
  device->api().syncStreamWithHost(streamB);

  for (const auto value : download(streamA)) {
    ASSERT_EQ(1.0F, value);
  }
  for (const auto value : hostOther) {
    ASSERT_EQ(2.0F, value);
  }

  device->api().freeGlobMem(other);
}

TEST_F(Streams, streamsCanBeGivenAPriority) {
  // 0 is the lowest priority the device offers, 1 the highest, and the default is whatever the
  // runtime picks; all three have to give a stream that works
  for (const double priority : {0.0, 0.5, 1.0}) {
    auto* stream = device->api().createStream(priority);
    ASSERT_NE(nullptr, stream) << "at priority " << priority;

    device->algorithms().fillArray(devArray, 6.0F, ArraySize, stream);
    device->api().syncStreamWithHost(stream);

    for (const auto value : download(stream)) {
      ASSERT_EQ(6.0F, value) << "at priority " << priority;
    }

    device->api().destroyGenericStream(stream);
  }
}

TEST_F(Streams, hostFunctionRunsAfterPrecedingWork) {
  // large enough that the copies are still running when the host function is enqueued
  constexpr std::size_t Count = std::size_t{1} << 24;

  auto* source = static_cast<int*>(device->api().allocPinnedMem(Count * sizeof(int)));
  auto* target = static_cast<int*>(device->api().allocPinnedMem(Count * sizeof(int)));
  auto* buffer = static_cast<int*>(device->api().allocGlobMem(Count * sizeof(int)));
  std::fill(source, source + Count, 1904);
  std::fill(target, target + Count, 0);

  void* stream = device->api().createStream();
  device->api().copyToAsync(buffer, source, Count * sizeof(int), stream);
  device->api().copyFromAsync(target, buffer, Count * sizeof(int), stream);

  int seen = 0;
  device->api().streamHostFunction(stream, [&]() { seen = target[Count - 1]; });
  device->api().syncStreamWithHost(stream);

  EXPECT_EQ(1904, seen);

  device->api().destroyGenericStream(stream);
  device->api().freeGlobMem(buffer);
  device->api().freePinnedMem(target);
  device->api().freePinnedMem(source);
}

TEST_F(Streams, streamsWaitForWorkBehindHostFunctions) {
  // Two streams that wait for each other, each with a host function of its own still to come, while
  // timed events get recorded: neither the runtime nor the device may come to a standstill.
  constexpr int Rounds = 50;

  auto* other = static_cast<float*>(device->api().allocGlobMem(ArraySize * sizeof(float)));
  auto* done = device->api().createEvent();
  auto* start = device->api().createEvent(true);
  auto* end = device->api().createEvent(true);

  // the calls on each stream, and those that did not come in the order of the stream
  int calls[2] = {0, 0};
  int outOfOrder[2] = {0, 0};
  const auto work = [&](int number, void* stream, float* array, int round) {
    device->api().recordEventOnStream(start, stream);
    device->algorithms().fillArray(array, -1.0F, ArraySize, stream);
    device->api().streamHostFunction(stream, [&calls, &outOfOrder, number, round]() {
      // slow enough that the host is certain to run ahead of the functions
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      outOfOrder[number] += calls[number] == round ? 0 : 1;
      ++calls[number];
    });
    device->algorithms().fillArray(array, static_cast<float>(round), ArraySize, stream);
    device->api().recordEventOnStream(end, stream);
  };

  for (int round = 0; round < Rounds; ++round) {
    work(0, streamB, other, round);
    device->api().recordEventOnStream(done, streamB);

    work(1, streamA, devArray, round);
    device->api().syncStreamWithEvent(streamA, done);
    device->algorithms().fillArray(devArray, static_cast<float>(round + 1), ArraySize, streamA);
    device->api().recordEventOnStream(done, streamA);

    device->api().syncStreamWithEvent(streamB, done);
  }
  device->api().syncStreamWithHost(streamA);
  device->api().syncStreamWithHost(streamB);

  for (int number = 0; number < 2; ++number) {
    EXPECT_EQ(Rounds, calls[number]);
    EXPECT_EQ(0, outOfOrder[number]);
  }
  for (const auto value : download(streamA)) {
    ASSERT_EQ(static_cast<float>(Rounds), value);
  }

  device->api().destroyEvent(end);
  device->api().destroyEvent(start);
  device->api().destroyEvent(done);
  device->api().freeGlobMem(other);
}

TEST_F(Streams, streamWorkIsDoneAfterSync) {
  constexpr std::size_t Count = 1024;

  auto* source = static_cast<int*>(device->api().allocPinnedMem(Count * sizeof(int)));
  auto* buffer = static_cast<int*>(device->api().allocGlobMem(Count * sizeof(int)));
  std::fill(source, source + Count, 1904);

  void* stream = device->api().createStream();
  device->api().copyToAsync(buffer, source, Count * sizeof(int), stream);
  device->api().syncStreamWithHost(stream);

  // a bounded number of polls, so that a stream that never reports as done fails the test instead
  // of hanging it
  bool done = false;
  for (int poll = 0; poll < 1000 && !done; ++poll) {
    done = device->api().isStreamWorkDone(stream);
  }
  EXPECT_TRUE(done);

  device->api().destroyGenericStream(stream);
  device->api().freeGlobMem(buffer);
  device->api().freePinnedMem(source);
}
