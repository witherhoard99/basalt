// src/core/read_ahead.cpp - see include/basalt/core/read_ahead.hpp.
#include "basalt/core/read_ahead.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <exception>

namespace basalt::core {

ReadAhead::ReadAhead() {
    try {
        th_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {   // no thread, no hints: the reads still fault their pages in
        basalt::log::warn("basalt", "file read-ahead off: cannot start its thread (%s)", e.what());
    }
}

ReadAhead::~ReadAhead() {
    if (!th_.joinable()) return;
    {
        std::lock_guard<std::mutex> g(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    th_.join();
}

void ReadAhead::ask(const void* const* addrs, const uint64_t* sizes, size_t n) {
    if (!th_.joinable() || addrs == nullptr || sizes == nullptr || n == 0) return;
    uint64_t dropped = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        for (size_t i = 0; i < n; ++i) {
            if (addrs[i] == nullptr || sizes[i] == 0) continue;
            if (q_.size() >= kMaxQueued) {
                ++dropped;
                continue;
            }
            q_.emplace_back(addrs[i], sizes[i]);
        }
    }
    if (dropped) dropped_.fetch_add(dropped, std::memory_order_relaxed);
    cv_.notify_one();
}

void ReadAhead::drain() {
    if (!th_.joinable()) return;
    std::unique_lock<std::mutex> lk(mu_);
    idle_.wait(lk, [&] { return q_.empty() && !busy_; });
}

void ReadAhead::run() {
    std::vector<std::pair<const void*, uint64_t>> batch;
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (stop_) return;
        batch.swap(q_);
        busy_ = true;
        lk.unlock();
        for (const auto& [p, bytes] : batch) platform::advise_willneed(p, bytes);
        asked_.fetch_add(batch.size(), std::memory_order_relaxed);
        batch.clear();
        lk.lock();
        busy_ = false;
        if (q_.empty()) idle_.notify_all();
    }
}

}  // namespace basalt::core
