// include/basalt/core/read_buffers.hpp - expert blobs only the pack holds, read into host buffers for the CPU to compute from.
//
// `run` sends a layer's reads out together (FileReads: whole, around the file cache where the platform allows it) and hands
// each blob to the caller as it lands, so the CPU computes the experts it has while the disk brings the rest. A blob stays
// in its buffer after the layer: wanted again it costs no read, and the RAM tier's refill copies it from there (`hold`)
// instead of reading the disk a second time. `release` says the refill is done with it.
//
// With more blobs than buffers nothing waits for a refill: a layer takes the released buffers first, then the ones read
// last, and goes on in as many rounds as it needs. The refills run in the order of the reads, so the blobs read first are
// the ones worth keeping; one that lost its buffer is read from the file again.
//
// One thread calls `run`; `hold` and `release` may come from another one meanwhile.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class ReadBuffers {
public:
    /// A blob of the file; its offset names it.
    struct Want {
        uint64_t off = 0, bytes = 0;
    };

    ReadBuffers() = default;
    ~ReadBuffers();
    ReadBuffers(const ReadBuffers&) = delete;
    ReadBuffers& operator=(const ReadBuffers&) = delete;

    /// `count` buffers (at least 2) for blobs of up to `max_bytes` of the file `path`, `fd` a descriptor of it that reads
    /// through the file cache. A buffer takes memory when a blob first lands in it.
    bool open(const std::string& path, int fd, uint64_t max_bytes, int count, std::string& err);

    /// Calls `compute(which, at, n)` on this thread until each of the `n_want` distinct blobs was handed over once: want[which[i]]
    /// is in memory at at[i], for i < n. The first call comes as soon as the reads are out, with the blobs already in a
    /// buffer (maybe none). The bytes stay until `compute` returns. False (with `err`) when a blob could not be read: the
    /// others of the run may then not have been handed over, and the next `run` starts clean.
    template <class Compute>
    bool run(const Want* want, int n_want, Compute&& compute, std::string& err) {
        begin(want, n_want);
        compute(which_.data(), at_.data(), (int) which_.size());
        while (left_ > 0) {
            if (!next(err)) return false;
            compute(which_.data(), at_.data(), (int) which_.size());
        }
        return true;
    }

    /// Where the blob at `off` is in memory, which no `run` overwrites until its `release`; null when no buffer has it, or
    /// when half of them are held already (`run` always finds a buffer).
    const uint8_t* hold(uint64_t off);
    /// The blob at `off` is needed no more: its buffer is the first to take another. No-op when no buffer has it.
    void release(uint64_t off);

    /// The bytes asked of the file so far.
    uint64_t bytes_read() const { return bytes_read_; }

private:
    struct Buffer {
        uint64_t off = kNone;
        uint64_t taken = 0;       ///< when a `run` last took it, by clock_
        bool in_use = false;      ///< the round under way reads or computes it
        bool held = false;
        bool released = true;
        FileReads::ReadState state{FileReads::State::Failed};
    };
    static constexpr uint64_t kNone = ~0ull;
    static constexpr int kWaiting = -1, kHanded = -2;   // slot_: no buffer yet, handed over

    void begin(const Want* want, int n);
    bool next(std::string& err);
    void round();
    void collect();
    void drop();
    int find(uint64_t off) const;
    int pick() const;
    uint8_t* at(int b) const { return mem_ + (size_t) b * stride_; }

    uint8_t* mem_ = nullptr;
    uint64_t stride_ = 0;
    int count_ = 0;
    std::mutex mu_;                      ///< the buffers' fields but `state`
    std::unique_ptr<Buffer[]> buf_;
    uint64_t clock_ = 0;
    int held_ = 0;
    // the run under way: each blob's buffer (or kWaiting, kHanded), the group handed over next, the blobs still to hand over
    const Want* want_ = nullptr;
    std::vector<int> slot_, which_;
    std::vector<const uint8_t*> at_;
    int left_ = 0;
    std::vector<FileReads::Blob> blobs_;
    uint64_t bytes_read_ = 0;
    FileReads reads_;
};

}  // namespace basalt::core
