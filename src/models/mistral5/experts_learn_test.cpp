// src/models/mistral5/experts_learn_test.cpp - TierExperts learn/refill/drain ordering (CPU only):
// pins per-group merge fencing under file-backed refills, final async-read completion before draining promotions,
// and that a failed last-layer read (or earlier read / merge fence failure) latches the error without draining
// queued promotions. And that a refill's read buffers stay as they are until the tier has copied them, while the next
// window's visits read into buffers of their own.
#include "models/mistral5/experts_learn.hpp"

#include "basalt/core/read_buffers.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

namespace {
using basalt::core::ReadBuffers;
using basalt::models::mistral5::learn_and_issue_ordered;
using basalt::models::mistral5::learn_layers_ordered;
using basalt::models::mistral5::RefillLoans;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

struct Trace {
    std::vector<std::string> events;
    std::vector<std::pair<int, int>> issued;
    std::string failed_err;
    int fail_calls = 0;
    int await_calls = 0;
    int sync_calls = 0;
    int queued_promotions = 0;
};

// 1. Overlapped refill happy path with both per-layer events (layers_per_event=1) and grouped events (layers_per_event=4):
// each group fences once before its first active layer's lookup, empty layers skip the fence, and await_reads completes
// after the last active layer and strictly before any promotion drains via issue_after.
void test_overlapped_happy_path(int layers_per_event) {
    constexpr int kLayers = 6;
    Trace tr;
    bool read_in_flight = false;
    const bool ok = learn_and_issue_ordered(
        kLayers, layers_per_event,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, layers_per_event, /*refill=*/true, /*wait_merge=*/true,
                [](int l) { return l != 2; },   // layer 2 has no choices
                [&](int group, std::string&) {
                    ++tr.sync_calls;
                    tr.events.push_back("sync:" + std::to_string(group));
                    return true;
                },
                [&](int l, std::string&) {
                    if (read_in_flight) tr.events.push_back("await_prev:" + std::to_string(l));
                    tr.events.push_back("learn:" + std::to_string(l));
                    read_in_flight = true;
                    ++tr.queued_promotions;
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    read_in_flight = false;
                    tr.events.push_back("await_final");
                    return true;
                },
                err);
        },
        [&](int l, int group) {
            check(!read_in_flight, "issue_after never runs while a file read is still in flight");
            tr.issued.emplace_back(l, group);
            tr.events.push_back("issue:" + std::to_string(l));
        },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(ok && tr.fail_calls == 0 && tr.await_calls == 1, "happy path completes with one final await_reads");
    check(tr.issued.size() == (size_t) kLayers, "happy path drains promotions for every layer");
    if (layers_per_event == 1) {
        check(tr.sync_calls == 5, "per-layer events sync once per non-empty layer (5 of 6)");
    } else {
        check(tr.sync_calls == 2, "grouped events (4) sync once per non-empty group (groups 0 and 1)");
    }
    // Verify causal order: sync(g) < learn(l) < await_final < issue(0).
    auto pos = [&](const std::string& tag) -> int {
        for (size_t i = 0; i < tr.events.size(); ++i)
            if (tr.events[i] == tag) return (int) i;
        return -1;
    };
    const int p_await = pos("await_final");
    const int p_issue0 = pos("issue:0");
    check(p_await >= 0 && p_issue0 > p_await, "final await_reads lands before the first issue_after");
    for (int l = 0; l < kLayers; ++l) {
        if (l == 2) continue;
        const int p_sync = pos("sync:" + std::to_string(l / layers_per_event));
        const int p_learn = pos("learn:" + std::to_string(l));
        check(p_sync >= 0 && p_sync < p_learn && p_learn < p_await,
              "layer lookup runs after its merge group fence and before final await_reads");
    }
}

// 2. Failed last-layer read before promotions are drained:
// earlier layers and the last layer succeed in lookup() (starting the last layer's async read and queuing promotions),
// then final await_reads() fails. The error must latch via fail_fn and zero issue_after calls may run.
void test_failed_last_layer_read_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, /*layers_per_event=*/1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [&](int, std::string&) {
                    ++tr.sync_calls;
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    ++tr.queued_promotions;   // including layer kLayers-1 queuing a promotion on its reading slot
                    return true;
                },
                [&](std::string& e) {
                    ++tr.await_calls;
                    e = "cannot read an expert from the pack";
                    return false;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok, "failed last-layer read fails learn_and_issue_ordered");
    check(tr.queued_promotions == kLayers, "all layers including the last queued promotions before the final await");
    check(tr.await_calls == 1, "final await_reads was called after the last layer");
    check(tr.fail_calls == 1 && tr.failed_err == "cannot read an expert from the pack",
          "failed last-layer read latches the read error");
    check(tr.issued.empty(), "failed last-layer read drains zero promotions");
}

// 3. Failed mid-loop lookup (e.g. awaiting the previous layer's async read inside read_misses) stops immediately
// and drains zero promotions.
void test_failed_mid_loop_read_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [](int, std::string&) { return true; },
                [&](int l, std::string& e) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    if (l == 2) {
                        e = "cannot read an expert from the pack";
                        return false;
                    }
                    ++tr.queued_promotions;
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok && tr.events.size() == 3, "mid-loop read failure stops before layer 3");
    check(tr.await_calls == 0, "mid-loop read failure returns without calling trailing await_reads");
    check(tr.fail_calls == 1 && tr.failed_err == "cannot read an expert from the pack",
          "mid-loop read failure latches the read error");
    check(tr.issued.empty(), "mid-loop read failure drains zero promotions");
}

// 4. Failed merge fence stops before lookup() can overwrite any RAM slot in that group and drains zero promotions.
void test_failed_merge_fence_blocks_drain() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 1,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 1, /*refill=*/true, /*wait_merge=*/true, [](int) { return true; },
                [&](int group, std::string& e) {
                    if (group == 1) {
                        e = "merge fence: invalid event";
                        return false;
                    }
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(!ok && tr.events.size() == 1 && tr.events[0] == "learn:0",
          "failed merge fence stops before running lookup on layer 1");
    check(tr.fail_calls == 1 && tr.failed_err == "merge fence: invalid event", "failed merge fence latches error");
    check(tr.issued.empty(), "failed merge fence drains zero promotions");
}

// 5. Non-refill path (all experts in GPU/RAM): zero merge fences and zero await_reads inside learn.
void test_no_refill_skips_fences_and_await() {
    constexpr int kLayers = 4;
    Trace tr;
    const bool ok = learn_and_issue_ordered(
        kLayers, 4,
        [&](std::string& err) {
            return learn_layers_ordered(
                kLayers, 4, /*refill=*/false, /*wait_merge=*/true, [](int) { return true; },
                [&](int, std::string&) {
                    ++tr.sync_calls;
                    return true;
                },
                [&](int l, std::string&) {
                    tr.events.push_back("learn:" + std::to_string(l));
                    return true;
                },
                [&](std::string&) {
                    ++tr.await_calls;
                    return true;
                },
                err);
        },
        [&](int l, int group) { tr.issued.emplace_back(l, group); },
        [&](const std::string& e) {
            ++tr.fail_calls;
            tr.failed_err = e;
        });

    check(ok && tr.sync_calls == 0 && tr.await_calls == 0, "non-refill path skips merge fences and await_reads");
    check(tr.issued.size() == (size_t) kLayers && tr.fail_calls == 0, "non-refill path drains all layers");
}

// 6. prompt_begin path (wait_merge=false, refill=true): skips merge fences, awaits the final read, and fails cleanly
// before ready()/settle() if the last-layer read fails.
void test_prompt_begin_no_merge_fence_and_last_read_failure() {
    constexpr int kLayers = 3;
    int syncs = 0, awaits = 0;
    std::string err;
    const bool ok = learn_layers_ordered(
        kLayers, 1, /*refill=*/true, /*wait_merge=*/false, [](int) { return true; },
        [&](int, std::string&) {
            ++syncs;
            return true;
        },
        [](int, std::string&) { return true; },
        [&](std::string& e) {
            ++awaits;
            e = "cannot read an expert from the pack";
            return false;
        },
        err);
    check(!ok && syncs == 0 && awaits == 1 && err == "cannot read an expert from the pack",
          "prompt_begin path skips merge fences and surfaces failed last-layer read");
}

// A tier whose refills copy as late as lookup allows: when the next lookup or await_reads comes. A buffer that went back
// any sooner holds another blob by then.
struct LateTier {
    struct Refill {
        uint64_t off;
        const uint8_t* held;
    };
    const std::vector<uint8_t>& file;
    size_t bytes;
    std::vector<Refill> out;
    int copied = 0, read = 0, wrong = 0;

    bool await_reads() {
        for (const Refill& r : out) {
            if (r.held && std::memcmp(r.held, file.data() + r.off, bytes) != 0) ++wrong;
            ++(r.held ? copied : read);
        }
        out.clear();
        return true;
    }
    void lookup(const std::vector<uint64_t>& offs, const std::vector<const uint8_t*>& held) {
        await_reads();
        for (size_t i = 0; i < offs.size(); ++i) out.push_back({offs[i], held[i]});
    }
};

// 7. The refills of window N copy from the read buffers while window N+1's visits, a layer ahead of the learning, take
// buffers for theirs; there are fewer buffers than a window's experts. Then a prompt's learning, with no window beside it,
// and a window whose merge fails, after which visits go on until the engine stops and the tier's last wait comes.
void test_refills_copy_from_buffers_no_visit_takes() {
    constexpr int kLayers = 5, kPerLayer = 8, kMisses = 3, kWindows = 12;
    constexpr size_t kBytes = 3 * 4096;
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/mistral5_experts_learn_test.bin";
    std::vector<uint8_t> file(kBytes * kLayers * kPerLayer);
    for (size_t i = 0; i < file.size(); ++i) file[i] = (uint8_t) (i / kBytes * 31 + i % 251);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    check(f && std::fwrite(file.data(), 1, file.size(), f) == file.size(), "the refill test's file is written");
    if (f) std::fclose(f);
    const int fd = basalt::platform::open_fd_utf8(path);
    const auto misses = [&](int window, int l) {
        std::vector<uint64_t> offs;
        for (int i = 0; i < kMisses; ++i) offs.push_back(kBytes * (size_t) (l * kPerLayer + (window * 2 + i) % kPerLayer));
        return offs;
    };
    // the ones a window's learning finds in no place yet: the window before gave the others theirs
    const auto refills = [&](int window, int l) {
        std::vector<uint64_t> offs = misses(window, l);
        if (window > 0)
            for (const uint64_t had : misses(window - 1, l)) std::erase(offs, had);
        return offs;
    };
    for (const int buffers : {4, 9, 40}) {
        ReadBuffers from;
        std::string err;
        check(from.open(path, fd, kBytes, buffers, err), "the read buffers open");
        RefillLoans<ReadBuffers> loans(from);
        LateTier tier{file, kBytes, {}, 0, 0, 0};
        int visits_wrong = 0, wanted = 0;
        const auto visit = [&](int window, int l) {
            std::vector<ReadBuffers::Want> want;
            for (const uint64_t off : misses(window, l)) want.push_back({off, kBytes});
            const bool ok = from.run(want.data(), (int) want.size(), [&](const int* which, const uint8_t* const* at, int n) {
                for (int i = 0; i < n; ++i)
                    visits_wrong += std::memcmp(at[i], file.data() + want[(size_t) which[i]].off, kBytes) != 0;
            }, err);
            visits_wrong += !ok;
        };
        const auto learn = [&](int window, bool wait_merge, int fail_at) {
            int visited = 0;
            const bool ok = learn_layers_ordered(
                kLayers, 1, /*refill=*/true, wait_merge, [](int) { return true; },
                [&](int l, std::string& e) {
                    for (; visited < kLayers && visited <= l + 1; ++visited) visit(window + 1, visited);
                    if (l == fail_at) e = "merge fence";
                    return l != fail_at;
                },
                [&](int l, std::string&) {
                    const std::vector<uint64_t> offs = refills(window, l);
                    wanted += (int) offs.size();
                    std::vector<const uint8_t*> held;
                    for (const uint64_t off : offs) held.push_back(loans.lend(off));
                    tier.lookup(offs, held);
                    loans.looked_up();
                    return true;
                },
                [&](std::string&) {
                    tier.await_reads();
                    loans.landed();
                    return true;
                },
                err);
            return ok;
        };
        for (int l = 0; l < kLayers; ++l) visit(0, l);
        bool ok = true;
        for (int w = 0; w < kWindows; ++w) ok = learn(w, /*wait_merge=*/true, -1) && ok;
        ok = learn(kWindows, /*wait_merge=*/false, -1) && ok;
        check(ok && tier.wrong == 0 && visits_wrong == 0, "each refill copies its expert's bytes, and so does each visit read them");
        check(tier.copied > 0 && tier.copied + tier.read == wanted, "every miss is refilled once, from a buffer or the file");
        if (buffers == 40) check(tier.read == 0, "with buffers for two windows no refill reads the file");
        for (int l = 0; l < kLayers; ++l) visit(kWindows + 1, l);
        check(!learn(kWindows + 1, /*wait_merge=*/true, 3), "a failed merge ends the learning");
        check(!tier.out.empty(), "with a refill still out");
        for (int l = 0; l < kLayers; ++l) visit(kWindows + 3, l);
        tier.await_reads();
        check(tier.wrong == 0 && visits_wrong == 0, "which still copies its experts' bytes when the engine stops");
    }
    if (fd >= 0) basalt::platform::close_fd(fd);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    test_overlapped_happy_path(/*layers_per_event=*/1);
    test_overlapped_happy_path(/*layers_per_event=*/4);
    test_failed_last_layer_read_blocks_drain();
    test_failed_mid_loop_read_blocks_drain();
    test_failed_merge_fence_blocks_drain();
    test_no_refill_skips_fences_and_await();
    test_prompt_begin_no_merge_fence_and_last_read_failure();
    test_refills_copy_from_buffers_no_visit_takes();
    std::printf("mistral5_experts_learn_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
