// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 4u << 20;      // one aligned unbuffered read (fits a whole expert blob)
constexpr uint32_t kStagePiece = 1u << 20; // one staged unaligned piece
constexpr int kDepth = 64;                 // pieces in flight (NVMe QD64)
constexpr int kReaders = 8;                // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kStagePiece + kAlign;   // a staged piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere) {
    fd_ = fd;
    ask_residency_ = platform::residency_visible(fd);
    std::string why;
    if (!direct_.open(path, why, kReaders, mapped_elsewhere)) {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        for (const Blob& blob : batch_)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_ || state.load(std::memory_order_acquire) != State::Pending; });
    if (state.load(std::memory_order_acquire) == State::Ready) return true;
    err = "cannot read an expert from the pack";
    return false;
}

void FileReads::complete(const Blob& blob, bool ok) {
    if (!blob.state) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        blob.state->store(ok ? State::Ready : State::Failed, std::memory_order_release);
    }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        if (ok) {
            uint64_t bytes = 0;
            for (const Blob& b : batch_) bytes += b.bytes;
            landed_.fetch_add(bytes, std::memory_order_relaxed);
        }
        const bool give = ok && give_back_;
        if (give) landed_blobs_ = batch_;   // the caller may start the next batch once told
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
        if (give) {   // off the caller's wait: the places hold the bytes already
            lk.unlock();
            give_back(landed_blobs_);
            lk.lock();
        }
    }
}

void FileReads::give_back(const std::vector<Blob>& blobs) const {
    // the cache keeps a page a process still maps, so the mapping lets go of it first
    for (const Blob& b : blobs) {
        if (b.bytes == 0 || b.held) continue;   // advise_dontneed reads 0 as the rest of the file
        if (b.cached) (void) platform::drop_mapped_view(b.cached, b.bytes, 0, b.bytes);
        platform::advise_dontneed(fd_, b.off, b.bytes);
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) {
        bool landed = true;
        if (b.held) {
            std::memcpy(b.dst, b.held, (size_t) b.bytes);
            from_cache_.fetch_add(b.bytes, std::memory_order_relaxed);
        } else if (b.bytes > 0) {
            landed = platform::pread_all(fd_, b.dst, b.bytes, b.off);
        }
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in aligned pieces; a landed piece's wanted bytes are copied to their place and its buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the unbuffered read fails goes through the file cache.
// A piece the file cache holds whole, where the blob names a mapping of it (`cached`), is copied from the mapping while the
// reads are out instead: the same bytes, no disk read. So is a blob the process holds itself (`held`).
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    pieces_.clear();
    copies_.clear();
    for (size_t i = 0; i < blobs.size(); ++i) {
        const Blob& b = blobs[i];
        if (b.bytes == 0) { complete(b, true); continue; }
        if (b.held) {
            copies_.push_back({b.held, b.dst, b.bytes, i});
            ++progress[i].pending;
            continue;
        }
        const uint64_t end = b.off + b.bytes;
        const bool dst_aligned = (b.off % kAlign) == 0 && (reinterpret_cast<uintptr_t>(b.dst) % kAlign) == 0;
        const bool probe = b.cached && ask_residency_;
        bool prev_copy = false;
        bool prev_direct = false;
        for (uint64_t at = b.off / kAlign * kAlign; at < end;) {
            const uint64_t avail_hi = std::min(at + kPiece, end);
            const uint64_t lo = std::max(at, b.off);
            const bool whole_direct = !probe && dst_aligned && at == lo && (avail_hi % kAlign) == 0;
            const uint64_t step = whole_direct ? kPiece : kStagePiece;
            const uint64_t hi = std::min(at + step, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = b.dst + (lo - b.off);
            if (probe && platform::pages_resident(b.cached + (lo - b.off), hi - lo)) {
                if (prev_copy) {
                    copies_.back().bytes += hi - lo;
                } else {
                    copies_.push_back({b.cached + (lo - b.off), dst, hi - lo, i});
                    ++progress[i].pending;
                }
                prev_copy = true;
                prev_direct = false;
                at += step;
                continue;
            }
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
            const uint32_t length = (uint32_t) (stop - at);
            if (direct && prev_direct && pieces_.back().length + length <= kPiece) {
                pieces_.back().length += length;
                pieces_.back().copy += (uint32_t) (hi - lo);
            } else {
                pieces_.push_back({at, length, (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct, i});
                ++progress[i].pending;
            }
            prev_copy = false;
            prev_direct = direct;
            at += step;
        }
    }
    bool ok = true;
    const auto landed = [&](size_t blob, bool success) {
        Progress& b = progress[blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[blob], b.ok);
    };
    const auto by_cache = [&](const Piece& p) { landed(p.blob, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::vector<platform::ReadRequest> reqs;
    std::vector<size_t> req_pieces;
    reqs.reserve(kDepth);
    req_pieces.reserve(kDepth);
    std::string err;
    const auto ensure_stage = [&]() {
        if (stage_ != nullptr) return true;
        stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
        return stage_ != nullptr;
    };
    const auto refill = [&]() {
        while (next < pieces_.size()) {
            reqs.clear();
            req_pieces.clear();
            for (int buf = 0; buf < kDepth && next < pieces_.size(); ++buf) {
                if (active[buf]) continue;
                while (next < pieces_.size()) {
                    const size_t i = next++;
                    const Piece& pc = pieces_[i];
                    if (!pc.direct && !ensure_stage()) {
                        by_cache(pc);
                        continue;
                    }
                    uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                    reqs.push_back(platform::ReadRequest{pc.at, into, pc.length, (uint64_t) buf});
                    req_pieces.push_back(i);
                    break;
                }
            }
            if (reqs.empty()) return;
            const size_t accepted = direct_.submit_batch(reqs.data(), reqs.size(), err);
            for (size_t k = 0; k < accepted; ++k) {
                const int buf = (int) reqs[k].tag;
                piece_of[buf] = (int) req_pieces[k];
                active[buf] = true;
                ++in_flight;
            }
            for (size_t k = accepted; k < reqs.size(); ++k) by_cache(pieces_[req_pieces[k]]);
            if (accepted > 0 || in_flight > 0) return;
        }
    };
    refill();
    // a page that left the cache since it was asked about faults back in here: slower, the same bytes
    uint64_t copied = 0;
    for (const Copy& c : copies_) {
        std::memcpy(c.dst, c.src, (size_t) c.bytes);
        copied += c.bytes;
        landed(c.blob, true);
    }
    from_cache_.fetch_add(copied, std::memory_order_relaxed);
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p.blob, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                landed(p.blob, true);
            }
            else by_cache(p);
        }
        refill();
    }
    return ok;
}

}  // namespace basalt::core
