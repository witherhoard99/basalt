// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment, and copies the
// pieces a mapping holds in memory instead of reading them (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    CHECK(reads.open(path, fd, err));
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    // a state belongs to one whole blob: one of several pieces that cannot be read fails alone, the others are ready with
    // their bytes, the batch's wait reports it, and the next batch uses the state again
    {
        FileReads::ReadState good_state{}, bad_state{}, empty_state{};
        std::vector<uint8_t> short_blob((2u << 20) + 1), good_blob((2u << 20) + 1);
        reads.start({{1, good_blob.size(), good_blob.data(), nullptr, nullptr, &good_state},
                     {kBytes - (2u << 20), short_blob.size(), short_blob.data(), nullptr, nullptr, &bad_state},
                     {0, 0, nullptr, nullptr, nullptr, &empty_state}});
        CHECK(reads.wait_one(empty_state, err));
        CHECK(reads.wait_one(good_state, err));
        CHECK(std::memcmp(good_blob.data(), data.data() + 1, good_blob.size()) == 0);
        CHECK(!reads.wait_one(bad_state, err));
        CHECK(bad_state.load() == FileReads::State::Failed);
        CHECK(!reads.wait(err));
        reads.start({{10, again.size(), again.data(), nullptr, nullptr, &bad_state}});
        CHECK(reads.wait_one(bad_state, err));
        CHECK(std::memcmp(again.data(), data.data() + 10, again.size()) == 0);
        CHECK(reads.wait(err));
    }
    // `held`: copied whole from the process's own memory, whatever the file has there, with nothing read, and left alone by
    // the give-back; a blob beside it is read as ever
    {
        FileReads h;
        CHECK(h.open(path, fd, err));
        h.set_give_back(true);
        const uint64_t off = 4095, len = (2u << 20) + 333;
        std::vector<uint8_t> own(len), got(len, 0), beside(len, 0);
        for (uint8_t& b : own) b = (uint8_t) rng();
        const std::vector<uint8_t> before = own;
        FileReads::ReadState own_state{}, beside_state{};
        h.start({{off, len, got.data(), nullptr, own.data(), &own_state}, {off, len, beside.data(), nullptr, nullptr, &beside_state}});
        CHECK(h.wait_one(own_state, err));
        CHECK(std::memcmp(got.data(), before.data(), len) == 0);
        CHECK(h.wait_one(beside_state, err));
        CHECK(std::memcmp(beside.data(), data.data() + off, len) == 0);
        CHECK(h.wait(err));
        CHECK(h.bytes_from_cache() == len && h.bytes_landed() == 2 * len);
        h.start({});   // ends after the last batch gave its pages back
        CHECK(h.wait(err));
        CHECK(own == before);
    }
    // destroyed with a batch out: the reads land before the destructor returns, so their destinations may go after it
    {
        std::vector<uint8_t> late(5000000, 0);
        FileReads::ReadState late_state{};
        {
            FileReads gone;
            CHECK(gone.open(path, fd, err));
            gone.start({{77, late.size(), late.data(), nullptr, nullptr, &late_state}});
        }
        CHECK(late_state.load() == FileReads::State::Ready);
        CHECK(std::memcmp(late.data(), data.data() + 77, late.size()) == 0);
    }

    // the same blobs read around the file cache, as a split stage or a peer tier sized by itself refills them (on
    // Windows too): the misaligned pieces go through the staging buffer and the last one is a short read at the end of
    // the file
    {
        FileReads around;
        CHECK(around.open(path, fd, err, /*mapped_elsewhere=*/false));
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }

    // `cached`: a piece whose pages are in memory is copied from there, any other piece is read. To see which way each
    // piece came, the stand-in "mapping" holds bytes the file does not. A touched heap buffer is in memory where the OS
    // answers the question (Linux; on Windows nothing is copied), and a sparse file's never-read hole is in memory nowhere.
    {
        const uint64_t off = 4095, len = (2u << 20) + 333;   // three pieces, unaligned at both ends
        std::vector<uint8_t> other(len);
        for (uint8_t& b : other) b = (uint8_t) ~rng();
        std::vector<uint8_t> got(len, 0);
        const uint64_t landed = reads.bytes_landed(), from_cache = reads.bytes_from_cache();
        const bool copies = reads.unbuffered() && basalt::platform::pages_resident(other.data(), len);
        reads.start({{off, len, got.data(), other.data()}});
        CHECK(reads.wait(err));
        CHECK(reads.bytes_landed() == landed + len);
        CHECK(std::memcmp(got.data(), copies ? other.data() : data.data() + off, len) == 0);
        CHECK(reads.bytes_from_cache() == from_cache + (copies ? len : 0));
        std::printf("file_reads_test: a blob held in memory was %s\n", copies ? "copied from it" : "read (no residency answer here)");

        const std::string hpath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_hole.bin";
        {
            std::FILE* f = std::fopen(hpath.c_str(), "wb");   // an 8 MiB hole, then one byte
            CHECK(f && std::fseek(f, 8l << 20, SEEK_SET) == 0 && std::fputc(1, f) == 1);
            if (f) std::fclose(f);
        }
        std::optional<basalt::platform::MappedFile> hole = basalt::platform::MappedFile::open_ro(hpath, &err);
        CHECK(hole.has_value());
        if (hole && basalt::platform::pages_resident(hole->data() + 123, len)) {
            std::printf("file_reads_test: the file system cached a sparse file's hole; that case is SKIPPED\n");
        } else if (hole) {
            std::vector<uint8_t> got2(len, 0);
            const uint64_t fc = reads.bytes_from_cache();
            reads.start({{off, len, got2.data(), hole->data() + 123}});
            CHECK(reads.wait(err));
            CHECK(std::memcmp(got2.data(), data.data() + off, len) == 0);
            CHECK(reads.bytes_from_cache() == fc);
        }
        hole.reset();
        std::remove(hpath.c_str());
    }

    // set_give_back: once a batch has landed, its blobs' pages leave memory, and a reader without it leaves them. A sparse
    // file's hole read through a mapping sits in the file cache like any page read (where the OS answers residency).
    {
        const std::string gpath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_give.bin";
        {
            std::FILE* f = std::fopen(gpath.c_str(), "wb");   // an 8 MiB hole, then one byte
            CHECK(f && std::fseek(f, 8l << 20, SEEK_SET) == 0 && std::fputc(1, f) == 1);
            if (f) std::fclose(f);
        }
        const int gfd = basalt::platform::open_fd_utf8(gpath);
        std::optional<basalt::platform::MappedFile> view = basalt::platform::MappedFile::open_ro(gpath, &err);
        CHECK(gfd >= 0 && view.has_value());
        const uint64_t goff = 1u << 20, glen = 3u << 20;
        for (const bool give : {false, true}) {
            if (gfd < 0 || !view) break;
            const uint8_t* at = view->data() + goff;
            unsigned sum = 0;
            for (uint64_t i = 0; i < glen; i += 4096) sum += at[i];   // read in: the hole reads as zeros
            CHECK(sum == 0);
            if (!basalt::platform::pages_resident(at, glen)) {
                std::printf("file_reads_test: no residency answer for a read hole; the give-back case is SKIPPED\n");
                break;
            }
            FileReads g;
            CHECK(g.open(gpath, gfd, err));
            g.set_give_back(give);
            std::vector<uint8_t> got(glen, 0xff);
            g.start({{goff, glen, got.data(), at}});
            CHECK(g.wait(err));
            g.start({});   // one batch after another: this one ends after the last one gave its pages back
            CHECK(g.wait(err));
            bool zeros = true;
            for (uint8_t b : got) zeros = zeros && b == 0;
            CHECK(zeros);
            const bool kept = basalt::platform::pages_resident(at, glen);
            CHECK(kept == !give);
            std::printf("file_reads_test: %s give-back, a landed blob's pages %s\n", give ? "with" : "without",
                        kept ? "stayed in memory" : "went back to the OS");
        }
        view.reset();
        if (gfd >= 0) basalt::platform::close_fd(gfd);
        std::remove(gpath.c_str());
    }

    // the direct path: 4096-aligned offsets, lengths and destinations land in place, no staging copy
    const std::string apath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_aligned.bin";
    constexpr size_t kABytes = 6u << 20;   // a whole number of pages: every blob can go direct
    std::vector<uint8_t> adata(kABytes);
    for (uint8_t& b : adata) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(apath.c_str(), "wb");
        CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
        if (f) std::fclose(f);
    }
    const int afd = basalt::platform::open_fd_utf8(apath);
    CHECK(afd >= 0);
    FileReads areads;
    CHECK(areads.open(apath, afd, err, /*mapped_elsewhere=*/false));   // direct on Windows too
    const uint64_t aoffs[] = {0, 4096, 1u << 20, kABytes - (2u << 20)};
    const uint64_t alens[] = {4096, (1u << 20) + 4096, 2u << 20, 2u << 20};   // multiples of 4096; the last ends at EOF
    std::vector<uint8_t*> adst;
    for (size_t i = 0; i < sizeof(alens) / sizeof(alens[0]); ++i)
        adst.push_back((uint8_t*) basalt::platform::alloc_aligned(alens[i], 4096));
    std::vector<FileReads::Blob> ablobs;
    for (size_t i = 0; i < adst.size(); ++i) ablobs.push_back({aoffs[i], alens[i], adst[i]});
    areads.start(ablobs);
    CHECK(areads.wait(err));
    for (size_t i = 0; i < adst.size(); ++i) {
        CHECK(std::memcmp(adst[i], adata.data() + aoffs[i], alens[i]) == 0);
        basalt::platform::free_aligned(adst[i]);
    }
    // a direct candidate past the end of the file fails the batch, and the next batch works again
    uint8_t* past_al = (uint8_t*) basalt::platform::alloc_aligned(8192, 4096);
    FileReads::ReadState past_state{};
    areads.start({{kABytes - 4096, 8192, past_al, nullptr, nullptr, &past_state}});
    CHECK(!areads.wait_one(past_state, err));
    CHECK(!areads.wait(err));
    basalt::platform::free_aligned(past_al);
    uint8_t* again_al = (uint8_t*) basalt::platform::alloc_aligned(4096, 4096);
    areads.start({{0, 4096, again_al}});
    CHECK(areads.wait(err));
    CHECK(std::memcmp(again_al, adata.data(), 4096) == 0);
    basalt::platform::free_aligned(again_al);
    // an empty batch completes at once
    areads.start({});
    CHECK(areads.wait(err));

    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
