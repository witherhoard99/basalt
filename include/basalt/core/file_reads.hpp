// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: an aligned piece lands straight in its slot, a misaligned one through a staging buffer,
// so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not compete with
// the RAM tier for memory; on Windows, where the pack is also mapped, that is the tier's choice (see open). A file
// system that refuses unbuffered reads is read through the file cache instead. A blob that names where a mapping of the
// file holds its bytes (`cached`) is copied from there, a piece at a time, where the file cache already holds them: an
// expert the CPU just read through the mapping is then not read from the disk a second time. One the process holds in
// memory of its own (`held`) is copied from there whole. With `set_give_back`, the file's pages of a landed batch go back
// to the OS, so the cache's copy of a blob a place now holds does not keep memory from the blobs no place holds. A blob
// can carry a state that says when it alone has landed, so a caller uses each one while the rest are still being read.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    enum class State : uint8_t { Pending, Ready, Failed };
    using ReadState = std::atomic<State>;

    /// `bytes` of the file at `off` go to `dst`. `cached`, when set, is where a mapping of the same file holds those
    /// bytes: each piece whose pages are all in memory (platform::pages_resident) is copied from it instead of read.
    /// `held`, when set, is memory of the process's own with those bytes: the blob is copied from it and nothing is read.
    /// An optional `state` is published once every piece of the blob has landed, or one could not be read.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        const uint8_t* cached = nullptr;
        const uint8_t* held = nullptr;
        ReadState* state = nullptr;
    };

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true);
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }
    /// Once a batch has landed (after `wait` returns), the reader asks the OS to let go of its blobs' pages: the
    /// mapping's (`cached`, platform::drop_mapped_view) and the file cache's (platform::advise_dontneed). For places that
    /// keep the bytes; a hint, so a blob read again later is read from the file. A `held` blob has no pages there to give
    /// back. Set before the first `start`.
    void set_give_back(bool on) { give_back_ = on; }

    /// Starts reading `blobs` (the previous batch was waited for). Until `wait` their destinations stay untouched by the
    /// caller, and their sources and states stay as they are. A destination may be read earlier, once its blob's state is
    /// Ready (acquire).
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);
    /// The blob of the current batch with this state has landed; false (with `err`) when it could not be read. The batch
    /// still needs its `wait`.
    bool wait_one(const ReadState& state, std::string& err);
    /// The bytes the batches so far landed, and of those the bytes copied from memory (`cached`, `held`).
    uint64_t bytes_landed() const { return landed_.load(std::memory_order_relaxed); }
    uint64_t bytes_from_cache() const { return from_cache_.load(std::memory_order_relaxed); }
    /// bytes_from_cache over bytes_landed (0 before anything landed).
    double cache_share() const {
        const uint64_t n = bytes_landed();
        return n ? (double) bytes_from_cache() / (double) n : 0.0;
    }

private:
    struct Piece {
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (offset, length and dst are 4096-aligned)
        size_t blob = 0;          ///< the blob of the batch it belongs to
    };
    struct Copy {                 ///< a piece the file cache holds, copied from the mapping, or a held blob
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        uint64_t bytes = 0;
        size_t blob = 0;
    };
    struct Progress {             ///< a blob's pieces still out, and whether every one so far landed
        size_t pending = 0;
        bool ok = true;
    };
    void run();
    bool read_direct(const std::vector<Blob>& blobs);
    bool read_buffered(const std::vector<Blob>& blobs);
    void complete(const Blob& blob, bool ok);
    void give_back(const std::vector<Blob>& blobs) const;

    platform::DirectFile direct_;
    int fd_ = -1;
    uint8_t* stage_ = nullptr;    ///< kDepth aligned buffers of one piece each
    std::vector<Piece> pieces_;
    std::vector<Copy> copies_;
    std::vector<Progress> progress_;
    std::atomic<uint64_t> landed_{0}, from_cache_{0};
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    std::vector<Blob> landed_blobs_;   ///< the reader's copy of a landed batch, for give_back after the caller is told
    bool give_back_ = false;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
