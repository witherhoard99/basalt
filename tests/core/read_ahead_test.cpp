// tests/core/read_ahead_test.cpp - ReadAhead asks the OS for the ranges it is given, off the caller's thread, skips
// empty ones and drops what does not fit its queue (no GPU). That the asking brings a file's pages in is the platform's
// part: tests/platform/memory_test.cpp evicts a view and watches advise_willneed bring it back.
#include "basalt/core/read_ahead.hpp"

#include "basalt/platform/mapped_file.hpp"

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
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

using basalt::core::ReadAhead;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/read_ahead_test.bin";
    constexpr size_t kBytes = 8u << 20;
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(11);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    std::string err;
    std::optional<basalt::platform::MappedFile> mf = basalt::platform::MappedFile::open_ro(path, &err);
    CHECK(mf.has_value());
    if (!mf) return 1;
    const uint8_t* base = mf->data();

    ReadAhead ra;
    // the whole file in two ranges, an unaligned interior one, and a null and an empty one (skipped, not asked)
    const void* at[] = {base, base + (4u << 20), base + 12345, nullptr, base};
    const uint64_t n[] = {4u << 20, 4u << 20, 1000, 4096, 0};
    ra.ask(at, n, 5);
    ra.drain();
    CHECK(ra.asked() == 3);
    CHECK(ra.dropped() == 0);
    // the view still reads back as written
    CHECK(std::memcmp(base, data.data(), kBytes) == 0);

    // one call past the queue's bound: the first kMaxQueued are kept, the rest counted as dropped
    {
        const size_t many = ReadAhead::kMaxQueued + 88;
        std::vector<const void*> ats(many, base);
        std::vector<uint64_t> ns(many, 4096);
        const uint64_t asked0 = ra.asked();
        ra.ask(ats.data(), ns.data(), many);
        ra.drain();
        CHECK(ra.dropped() == 88);   // drained just before: the queue was empty, and the call holds it whole
        CHECK(ra.asked() - asked0 + ra.dropped() == many);
    }
    // nothing queued: drain returns at once, and a destroyed ReadAhead with work still queued joins cleanly
    ra.drain();
    {
        ReadAhead quick;
        const void* one[] = {base};
        const uint64_t len[] = {kBytes};
        quick.ask(one, len, 1);
    }

    mf.reset();
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("read_ahead_test: ok\n");
    return 0;
}
