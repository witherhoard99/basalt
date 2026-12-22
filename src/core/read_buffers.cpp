// src/core/read_buffers.cpp - see include/basalt/core/read_buffers.hpp.
#include "basalt/core/read_buffers.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::core {

ReadBuffers::~ReadBuffers() {
    std::string landed;
    (void) reads_.wait(landed);   // they land in the buffers
    platform::free_aligned(mem_);
}

bool ReadBuffers::open(const std::string& path, int fd, uint64_t max_bytes, int count, std::string& err) {
    constexpr uint64_t kAlign = platform::DirectFile::alignment();   // whole pages: a page-aligned blob lands without a copy
    stride_ = (max_bytes + kAlign - 1) / kAlign * kAlign;
    count_ = std::max(count, 2);
    mem_ = (uint8_t*) platform::alloc_aligned(stride_ * (uint64_t) count_, kAlign);
    if (!mem_) {
        err = "cannot allocate the buffers of the experts read from the pack";
        return false;
    }
    buf_ = std::make_unique<Buffer[]>((size_t) count_);
    return reads_.open(path, fd, err);
}

int ReadBuffers::find(uint64_t off) const {
    for (int b = 0; b < count_; ++b)
        if (buf_[(size_t) b].off == off) return b;
    return -1;
}

int ReadBuffers::pick() const {
    int best = -1;
    for (int b = 0; b < count_; ++b) {
        const Buffer& c = buf_[(size_t) b];
        if (c.in_use || c.held) continue;
        if (best >= 0) {
            const Buffer& o = buf_[(size_t) best];
            if (c.released != o.released ? !c.released : c.taken <= o.taken) continue;
        }
        best = b;
    }
    return best;
}

void ReadBuffers::begin(const Want* want, int n) {
    want_ = want;
    slot_.assign((size_t) n, kWaiting);
    left_ = n;
    which_.clear();
    at_.clear();
    round();
    collect();
}

// Buffers for as many of the waiting blobs as there are, and their reads. The round before was handed over whole.
void ReadBuffers::round() {
    std::string landed;
    (void) reads_.wait(landed);
    blobs_.clear();
    {
        std::lock_guard<std::mutex> g(mu_);
        for (int b = 0; b < count_; ++b) buf_[(size_t) b].in_use = false;
        const auto take = [&](size_t i, int b) {
            Buffer& c = buf_[(size_t) b];
            c.in_use = true;
            c.released = false;
            c.taken = ++clock_;
            slot_[i] = b;
        };
        for (size_t i = 0; i < slot_.size(); ++i)   // the ones in memory first, so no other blob takes their buffers
            if (const int b = slot_[i] == kWaiting ? find(want_[i].off) : -1; b >= 0) take(i, b);
        for (size_t i = 0; i < slot_.size(); ++i) {
            if (slot_[i] != kWaiting) continue;
            const int b = pick();
            if (b < 0) break;
            Buffer& c = buf_[(size_t) b];
            c.off = want_[i].off;
            c.state.store(FileReads::State::Pending, std::memory_order_relaxed);
            take(i, b);
            bytes_read_ += want_[i].bytes;
            blobs_.push_back({want_[i].off, want_[i].bytes, at(b), nullptr, nullptr, &c.state});
        }
    }
    if (!blobs_.empty()) reads_.start(blobs_);
}

// The blobs that landed since the last group.
void ReadBuffers::collect() {
    which_.clear();
    at_.clear();
    for (size_t i = 0; i < slot_.size(); ++i) {
        const int b = slot_[i];
        if (b < 0 || buf_[(size_t) b].state.load(std::memory_order_acquire) != FileReads::State::Ready) continue;
        which_.push_back((int) i);
        at_.push_back(at(b));
        slot_[i] = kHanded;
        --left_;
    }
}

bool ReadBuffers::next(std::string& err) {
    for (;;) {
        collect();
        if (!which_.empty()) return true;
        const auto out = std::find_if(slot_.begin(), slot_.end(), [](int b) { return b >= 0; });
        if (out == slot_.end()) {
            round();
        } else if (!reads_.wait_one(buf_[(size_t) *out].state, err)) {
            drop();
            return false;
        }
    }
}

// The reads still out land, and a buffer whose read failed holds no blob.
void ReadBuffers::drop() {
    std::string landed;
    (void) reads_.wait(landed);
    std::lock_guard<std::mutex> g(mu_);
    for (int b = 0; b < count_; ++b) {
        Buffer& c = buf_[(size_t) b];
        if (c.off == kNone || c.state.load(std::memory_order_acquire) == FileReads::State::Ready) continue;
        c.off = kNone;
        c.released = true;
    }
}

const uint8_t* ReadBuffers::hold(uint64_t off) {
    std::lock_guard<std::mutex> g(mu_);
    const int b = find(off);
    if (b < 0 || buf_[(size_t) b].state.load(std::memory_order_acquire) != FileReads::State::Ready) return nullptr;
    Buffer& c = buf_[(size_t) b];
    if (!c.held) {
        if (held_ >= count_ / 2) return nullptr;
        c.held = true;
        ++held_;
    }
    return at(b);
}

void ReadBuffers::release(uint64_t off) {
    std::lock_guard<std::mutex> g(mu_);
    const int b = find(off);
    if (b < 0) return;
    Buffer& c = buf_[(size_t) b];
    if (c.held) {
        c.held = false;
        --held_;
    }
    c.released = true;
}

}  // namespace basalt::core
