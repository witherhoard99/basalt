// tests/core/read_buffers_test.cpp - ReadBuffers hands every blob over once and whole, in rounds when there are more blobs
// than buffers, keeps the ones held and the ones read first, and comes back from a failed read (no GPU).
#include "basalt/core/read_buffers.hpp"

#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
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

using basalt::core::ReadBuffers;
using Want = ReadBuffers::Want;

namespace {

constexpr int kBlobs = 40;
std::vector<uint8_t> g_data;

bool same(const uint8_t* got, const Want& w) { return std::memcmp(got, g_data.data() + w.off, (size_t) w.bytes) == 0; }

// Runs `want` and checks that each blob was handed over once with the file's bytes; how many the first call had.
int run_all(ReadBuffers& rb, const std::vector<Want>& want) {
    std::vector<int> seen(want.size(), 0);
    int calls = 0, first = 0;
    std::string err;
    const bool ok = rb.run(want.data(), (int) want.size(), [&](const int* which, const uint8_t* const* at, int n) {
        if (calls++ == 0) first = n;
        else CHECK(n > 0);
        for (int i = 0; i < n; ++i) {
            ++seen[(size_t) which[i]];
            CHECK(same(at[i], want[(size_t) which[i]]));
        }
    }, err);
    CHECK(ok);
    CHECK(calls >= 1);
    for (int s : seen) CHECK(s == 1);
    return first;
}

}  // namespace

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/read_buffers_test.bin";
    for (const uint64_t bytes : {(uint64_t) (1u << 20) + 8192, (uint64_t) (1u << 20) + 12345}) {   // page-aligned blobs and not
        const auto blob = [&](int i) { return Want{bytes * (uint64_t) i, bytes}; };
        g_data.resize((size_t) bytes * kBlobs);
        uint64_t x = bytes;
        for (uint8_t& b : g_data) b = (uint8_t) ((x = x * 6364136223846793005ull + 1442695040888963407ull) >> 56);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(g_data.data(), 1, g_data.size(), f) == g_data.size());
        if (f) std::fclose(f);
        const int fd = basalt::platform::open_fd_utf8(path);
        CHECK(fd >= 0);
        std::string err;

        {   // none, one, as many as there are buffers, and several rounds of them
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 4, err));
            for (const int n : {0, 1, 4, 5, 23, kBlobs}) {
                std::vector<Want> want;
                for (int i = 0; i < n; ++i) want.push_back(blob((i * 7 + n) % kBlobs));
                run_all(rb, want);
            }
        }
        {   // a blob still in its buffer costs no read and comes with the first call
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 6, err));
            run_all(rb, {blob(1), blob(2), blob(3)});
            const uint64_t read = rb.bytes_read();
            CHECK(read == 3 * bytes);
            CHECK(run_all(rb, {blob(3), blob(1)}) == 2);
            CHECK(rb.bytes_read() == read);
            CHECK(run_all(rb, {blob(2), blob(9)}) >= 1);
        }
        {   // a held blob keeps its buffer through any number of rounds, at most half can be held, and runs go on beside them
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 4, err));
            CHECK(rb.hold(blob(0).off) == nullptr);
            run_all(rb, {blob(0), blob(1), blob(2)});
            const uint8_t* a = rb.hold(blob(0).off);
            const uint8_t* b = rb.hold(blob(1).off);
            CHECK(a && b && same(a, blob(0)) && same(b, blob(1)));
            CHECK(rb.hold(blob(0).off) == a);
            CHECK(rb.hold(blob(2).off) == nullptr);
            std::vector<Want> rest;
            for (int i = 3; i < kBlobs; ++i) rest.push_back(blob(i));
            run_all(rb, rest);
            CHECK(same(a, blob(0)) && same(b, blob(1)));
            std::vector<Want> every;   // the held ones wanted too
            for (int i = 0; i < kBlobs; ++i) every.push_back(blob(i));
            run_all(rb, every);
            CHECK(same(a, blob(0)) && same(b, blob(1)));
            rb.release(blob(0).off);
            rb.release(blob(5).off);   // in no buffer, or in one nobody holds
            run_all(rb, rest);
            CHECK(rb.hold(blob(0).off) == nullptr && same(b, blob(1)));
        }
        {   // out of released buffers, a run takes the one read last: what was read first stays for the refills
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 4, err));
            for (int i = 0; i < 7; ++i) run_all(rb, {blob(i)});
            uint64_t read = rb.bytes_read();
            run_all(rb, {blob(0), blob(1), blob(2), blob(6)});
            CHECK(rb.bytes_read() == read);
            // and a released one before any other
            rb.release(blob(1).off);
            run_all(rb, {blob(20)});
            read = rb.bytes_read();
            run_all(rb, {blob(0), blob(2), blob(6), blob(20)});
            CHECK(rb.bytes_read() == read);
        }
        {   // a blob the file does not have whole fails the run, is in no buffer after it, and the next run is clean
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 4, err));
            const Want past{bytes * (kBlobs - 1) + 4096, bytes};
            for (int round = 0; round < 2; ++round) {
                const std::vector<Want> want{blob(1), past, blob(2), blob(3), blob(4), blob(5)};
                err.clear();
                CHECK(!rb.run(want.data(), (int) want.size(), [&](const int* which, const uint8_t* const* at, int n) {
                    for (int i = 0; i < n; ++i) CHECK(which[i] != 1 && same(at[i], want[(size_t) which[i]]));
                }, err));
                CHECK(!err.empty());
                CHECK(rb.hold(past.off) == nullptr);
                run_all(rb, {blob(7), blob(1), blob(8), blob(9), blob(2)});
            }
            const std::vector<Want> last{past, blob(11)};   // destroyed right after a failed run
            CHECK(!rb.run(last.data(), 2, [](const int*, const uint8_t* const*, int) {}, err));
        }
        {   // another thread holds, reads and releases while runs take buffers
            ReadBuffers rb;
            CHECK(rb.open(path, fd, bytes, 6, err));
            std::atomic<bool> stop{false};
            std::atomic<int> held{0}, wrong{0};
            std::thread refills([&] {
                for (int i = 0; !stop.load(); i = (i + 1) % kBlobs)
                    if (const uint8_t* p = rb.hold(blob(i).off)) {
                        std::this_thread::yield();
                        if (!same(p, blob(i))) ++wrong;
                        ++held;
                        rb.release(blob(i).off);
                    }
            });
            for (int w = 0; w < 60; ++w) {
                std::vector<Want> want;
                for (int i = 0; i < 9; ++i) want.push_back(blob((w * 5 + i * 3) % kBlobs));
                run_all(rb, want);
            }
            stop.store(true);
            refills.join();
            CHECK(held.load() > 0 && wrong.load() == 0);
        }
        basalt::platform::close_fd(fd);
        std::remove(path.c_str());
    }
    if (g_fail) return 1;
    std::printf("read_buffers_test: ok\n");
    return 0;
}
