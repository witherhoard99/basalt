// tests/platform/memory_resident_test.cpp - whether a mapped range is in memory: the pages_resident cases of
// platform_memory_test (CPU only, no GPU, no model; one temp file).
#include "basalt/platform/memory.hpp"

#include "memory_test_fixture.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace memory_test {

// pages_resident: nothing for a null or empty range; on Linux an anonymous region is resident once touched, not
// before, not where one page was given back, and not once unmapped. Windows always answers false.
int resident_cases() {
    using namespace basalt::platform;
    int fail = 0;
    auto expect = [&](const char* what, bool got, bool want) {
        std::printf("pages_resident %-50s -> %d%s\n", what, (int) got, got == want ? "" : "   <-- WRONG");
        fail |= got != want;
    };
    uint8_t byte = 1;
    expect("null pointer", pages_resident(nullptr, 4096), false);
    expect("zero length", pages_resident(&byte, 0), false);
#if defined(_WIN32)
    std::vector<uint8_t> touched(1u << 20, 1);
    expect("touched heap memory (no query on Windows)", pages_resident(touched.data(), touched.size()), false);
#else
    const size_t pg = (size_t) sysconf(_SC_PAGE_SIZE), span = 64 * pg;
    void* v = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (v == MAP_FAILED) {
        std::printf("pages_resident %-50s   <-- cannot map\n", "anonymous region");
        return 1;
    }
    uint8_t* r = (uint8_t*) v;
    expect("untouched anonymous region", pages_resident(r, span), false);
    std::memset(r, 7, span);
    expect("touched anonymous region", pages_resident(r, span), true);
    expect("page-unaligned interior range", pages_resident(r + 123, 5 * pg), true);
    (void) madvise(r + 40 * pg, pg, MADV_DONTNEED);   // that page goes back: untouched again
    expect("range over a page given back", pages_resident(r + 30 * pg, 20 * pg), false);
    expect("range beside it", pages_resident(r, 40 * pg), true);
    munmap(r, span);
    expect("unmapped range", pages_resident(r, span), false);
    // a file view: out of the file cache before it is mapped (where the file system lets clean pages go), nobody touches
    // it, and advise_willneed brings it back in on its own
    // the build folder, not the temp folder: a tmpfs temp folder never lets a file's pages go
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/basalt_resident_cases.bin";
    {
        std::vector<uint8_t> bytes(4u << 20, 3);
        std::ofstream(path, std::ios::binary).write((const char*) bytes.data(), (std::streamsize) bytes.size());
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    void* fv = MAP_FAILED;
    // the kernel answers for a file of our own, and not for one only another user may write
    expect("residency_visible: our own file", residency_visible(fd), true);
    expect("residency_visible: no file", residency_visible(-1), false);
    if (const int other = ::open("/proc/version", O_RDONLY); other >= 0) {
        expect("residency_visible: root's file", residency_visible(other), geteuid() == 0);
        ::close(other);
    }
    if (fd >= 0) {
        (void) fdatasync(fd);
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        fv = mmap(nullptr, 4u << 20, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
    }
    if (fv == MAP_FAILED) {
        std::printf("pages_resident %-50s   <-- cannot map %s\n", "file view", path.c_str());
        fail |= 1;
    } else if (pages_resident(fv, 4u << 20)) {
        std::printf("pages_resident %-50s -> SKIPPED (the file system kept the pages)\n", "evicted file view");
    } else {
        expect("evicted file view", false, false);
        advise_willneed(fv, 4u << 20);
        bool in = false;
        for (int i = 0; i < 500 && !in; ++i) {
            in = pages_resident(fv, 4u << 20);
            if (!in) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        expect("the same view after advise_willneed, untouched", in, true);
    }
    if (fv != MAP_FAILED) munmap(fv, 4u << 20);
    std::error_code ec;
    std::filesystem::remove(path, ec);
#endif
    return fail;
}

}  // namespace memory_test
