// include/basalt/core/read_ahead.hpp - mapped ranges asked of the OS ahead of their reads, on a thread of their own.
//
// platform::advise_willneed starts the reads of a mapped file's range without waiting for them, but the asking itself
// takes the caller's time: the kernel takes the pages and sends the reads before it returns. A caller on a hot path
// (a decode layer about to read experts from the file) hands its ranges here and goes on at once; this thread asks for
// them in the order given, so the caller's own reads of a range wait only for the disk, behind large reads already out,
// instead of faulting the range in a page window at a time. A hint: what does not fit the queue is dropped.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

class ReadAhead {
public:
    /// Ranges waiting to be asked for at most; past it a range is dropped (a hint is late by then anyway).
    static constexpr size_t kMaxQueued = 512;

    ReadAhead();
    ~ReadAhead();
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

    /// Queues the n ranges [addrs[i], addrs[i] + sizes[i]) of mapped views and returns. A null or empty range is skipped.
    void ask(const void* const* addrs, const uint64_t* sizes, size_t n);
    /// Returns once every range queued so far was asked of the OS.
    void drain();
    /// The ranges asked of the OS so far, and those dropped from a full queue.
    uint64_t asked() const { return asked_.load(std::memory_order_relaxed); }
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

private:
    void run();

    std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::vector<std::pair<const void*, uint64_t>> q_;
    bool stop_ = false, busy_ = false;
    std::atomic<uint64_t> asked_{0}, dropped_{0};
    std::thread th_;
};

}  // namespace basalt::core
