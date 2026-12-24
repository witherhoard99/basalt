// src/models/mistral5/experts_jobs_test.cpp - a doorbell visit's experts on the CPU pool, some in memory and some read from
// the file as the visit runs (no GPU): every pair's row is bitwise what its expert gives that row alone, whatever the
// window beside it, which experts the file holds, the read buffers and the order the reads land in.
#include "models/mistral5/experts_jobs.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace cpu = basalt::kernels::cpu;
using basalt::core::ReadBuffers;
using basalt::models::mistral5::VisitJobs;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    constexpr int kExperts = 24, kSlots = 10, kRowsMax = 20, kWidth = 768, kFf = 1024, kPairs = kRowsMax * kSlots;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kWidth, kFf, f, err)) {
        std::printf("FAIL the expert format: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, 10.f);

    std::mt19937 rng(5);
    std::vector<uint8_t> experts(f.bytes * kExperts);
    for (uint8_t& b : experts) b = (uint8_t) rng();
    for (size_t i = 0; i < experts.size(); i += 17) experts[i] = (uint8_t) (118 + experts[i] % 10);   // the blocks' scales
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_experts_jobs_test.bin";
    std::FILE* file = std::fopen(path.c_str(), "wb");
    check(file && std::fwrite(experts.data(), 1, experts.size(), file) == experts.size(), "the experts' file is written");
    if (file) std::fclose(file);
    const int fd = basalt::platform::open_fd_utf8(path);

    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<uint8_t> acts((size_t) kRowsMax * cpu::kNativeActBytes);
    std::vector<float> x(kWidth);
    for (int r = 0; r < kRowsMax; ++r) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), acts.data() + (size_t) r * cpu::kNativeActBytes);
    }
    cpu::ExpertPool pool(3);
    const auto expert = [&](int e) { return experts.data() + f.bytes * (size_t) e; };
    const auto at = [&](int e) { return ReadBuffers::Want{f.bytes * (uint64_t) e, f.bytes}; };

    // each (expert, row) alone
    std::vector<float> alone((size_t) kExperts * kRowsMax * kWidth);
    for (int e = 0; e < kExperts; ++e)
        for (int r = 0; r < kRowsMax; ++r) {
            cpu::ExpertJobMulti j;
            j.blob = expert(e);
            j.nt = 1;
            j.nact[0] = acts.data() + (size_t) r * cpu::kNativeActBytes;
            j.out[0] = alone.data() + (size_t) (e * kRowsMax + r) * kWidth;
            pool.run_split_multi_native(f, &j, 1);
        }

    std::vector<float> out((size_t) kPairs * kWidth);
    std::vector<int> ids(kPairs), order(kExperts);
    for (int e = 0; e < kExperts; ++e) order[(size_t) e] = e;
    // one visit: rows of distinct experts, the experts below `in_file` of a random order in the file, the ones of `card`
    // left out as the card's; how many rows were wrong
    const auto visit = [&](VisitJobs& jobs, int rows, int in_file, bool card, bool& ran) {
        std::fill(out.begin(), out.end(), -1.f);
        std::vector<int> place(kExperts);
        std::shuffle(order.begin(), order.end(), rng);
        for (int i = 0; i < kExperts; ++i) place[(size_t) order[(size_t) i]] = i < in_file ? 1 : card && i % 5 == 0 ? 2 : 0;
        jobs.clear();
        for (int r = 0; r < rows; ++r) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int s = 0; s < kSlots; ++s) {
                const int p = r * kSlots + s, e = ids[(size_t) p] = order[(size_t) s];
                const uint8_t* act = acts.data() + (size_t) r * cpu::kNativeActBytes;
                float* o = out.data() + (size_t) p * kWidth;
                if (place[(size_t) e] == 1) jobs.add_file(e, at(e), act, o);
                else if (place[(size_t) e] == 0) jobs.add(e, expert(e), act, o);
            }
        }
        ran = jobs.run(pool, f, err);
        int wrong = 0;
        for (int p = 0; p < kPairs; ++p) {
            const float* got = out.data() + (size_t) p * kWidth;
            if (p < rows * kSlots && place[(size_t) ids[(size_t) p]] != 2) {
                const float* want = alone.data() + (size_t) (ids[(size_t) p] * kRowsMax + p / kSlots) * kWidth;
                wrong += std::memcmp(got, want, kWidth * sizeof(float)) != 0;
            } else {
                wrong += std::any_of(got, got + kWidth, [](float v) { return v != -1.f; });
            }
        }
        return wrong;
    };

    bool ran = false;
    {   // every expert in memory: no buffers, no reads
        VisitJobs jobs;
        jobs.reserve(kPairs, kExperts, nullptr);
        int wrong = 0;
        for (const int rows : {1, 4, kRowsMax}) wrong += visit(jobs, rows, 0, true, ran) + !ran;
        check(wrong == 0, "a visit without file experts needs no read buffers");
    }
    for (const int buffers : {2, 5, 40}) {   // several rounds a visit, and all at once
        ReadBuffers from;
        check(from.open(path, fd, f.bytes, buffers, err), "the read buffers open");
        VisitJobs jobs;
        jobs.reserve(kPairs, kExperts, &from);
        int wrong = 0;
        for (int i = 0; i < 12; ++i)
            for (const int rows : {1, 4, kRowsMax})
                for (const int in_file : {0, 1, 7, kExperts}) wrong += visit(jobs, rows, in_file, in_file < 10, ran) + !ran;
        check(wrong == 0, "every pair's row is bitwise its expert's for that row alone");

        // an expert the file does not hold whole: the visit reports it, and the next one is clean
        jobs.clear();
        jobs.add(0, expert(0), acts.data(), out.data());
        jobs.add_file(1, {f.bytes * (kExperts - 1) + 4096, f.bytes}, acts.data(), out.data() + kWidth);
        jobs.add_file(2, at(2), acts.data(), out.data() + 2 * kWidth);
        err.clear();
        check(!jobs.run(pool, f, err) && !err.empty(), "a visit whose read fails says so");
        check(visit(jobs, 4, 7, true, ran) == 0 && ran, "and the next visit is right");
    }
    {   // a drafter's visits leave a window's buffers alone: every expert of the window stays in memory for its refill
        ReadBuffers from;
        check(from.open(path, fd, f.bytes, 4, err), "the read buffers open");
        VisitJobs jobs;
        jobs.reserve(kPairs, kExperts, &from);
        const auto one = [&](int e) {
            jobs.clear();
            jobs.add_file(e, at(e), acts.data(), out.data());
            return jobs.run(pool, f, err);
        };
        bool all = true;
        for (const int e : {0, 1}) {
            all = one(e) && all;
            jobs.release();
        }
        for (const int e : {2, 3, 4, 5}) all = one(e) && all;
        const uint64_t read = from.bytes_read();
        for (const int e : {2, 3, 4, 5}) all = one(e) && all;
        check(all && from.bytes_read() == read, "a released visit's buffers are the first to be taken");
    }
    if (fd >= 0) basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    std::printf("mistral5_experts_jobs_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
