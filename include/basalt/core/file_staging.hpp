// include/basalt/core/file_staging.hpp - expert blobs only the pack holds, read into pinned buffers and copied to a card.
//
// A prompt reads the experts that neither the card nor the RAM tier holds from the pack, in batches through FileReads
// into two pinned buffers: one fills while the other's copies to the card run, and a buffer is refilled once its copies
// have landed. Copying from the pack's mapping instead would fault it in a page at a time; but where the file cache
// already holds an expert (`cached`, FileReads::Blob), its pieces are copied from the mapping rather than read again.
#pragma once

#include "basalt/core/file_reads.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

class FileStaging {
public:
    /// `bytes` of the file at `off` go to `dst` in device memory; `cached`, when set, is where the pack's mapping holds them.
    struct Copy {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        const uint8_t* cached = nullptr;
    };
    static constexpr int kCards = 2;

    FileStaging() = default;
    ~FileStaging() { close(); }
    FileStaging(const FileStaging&) = delete;
    FileStaging& operator=(const FileStaging&) = delete;

    /// Pins two buffers of `batch` blobs `stride` bytes apart and opens the reader on `path` (`fd` reads it through the
    /// file cache, see FileReads::open). A stride that is a multiple of platform::DirectFile::alignment() lets an aligned
    /// blob land without a staging copy. Once open, it stays open until close.
    bool open(const std::string& path, int fd, uint64_t stride, int batch, std::string& err);
    bool is_open() const { return host_[0] != nullptr && reads_.is_open(); }
    /// Whether the reads go around the file cache (FileReads::unbuffered).
    bool unbuffered() const { return reads_.unbuffered(); }
    /// Reads `to` and queues its copies on `s`, a stream of card `card` (0 or 1; a buffer's earlier copies are waited for
    /// on either card). A blob longer than the stride is an error. Returns once the last batch's copies are queued.
    bool copy(const std::vector<Copy>& to, cudaStream_t s, int card, std::string& err);
    /// Waits for the queued copies and frees the buffers and events. The reader stays open.
    void close();

private:
    FileReads reads_;
    uint8_t* host_[2] = {};
    cudaEvent_t copied_[kCards][2] = {};   // [card][buffer]: an event may only be recorded on a stream of its own card
    int device_[kCards] = {-1, -1};
    uint64_t stride_ = 0;
    int batch_ = 0, next_ = 0;
    std::vector<FileReads::Blob> blobs_;
};

}  // namespace basalt::core
