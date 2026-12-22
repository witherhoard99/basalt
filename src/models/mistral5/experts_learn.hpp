// src/models/mistral5/experts_learn.hpp - layer-by-layer learn, refill fence and promotion-drain ordering for TierExperts.
//
// Factored out of experts.cpp so CPU tests can pin merge-event fencing, final async-read completion, how long a refill
// keeps the read buffers it copies from and failure handling (including a failed last-layer read before promotions drain)
// without a CUDA device.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// The read buffers (core::ReadBuffers) a window's refills copy from. The tier starts a layer's refills in its lookup and has
// waited for them only when its next lookup or await_reads returns, so a buffer goes back then and no sooner: the next
// window's visits, which take buffers of their own meanwhile, never read into one that is still being copied.
template <class Buffers>
class RefillLoans {
public:
    explicit RefillLoans(Buffers& from) : from_(from) {}
    /// The bytes of the blob at `off` for the lookup about to start, or null (the refill reads the file).
    const uint8_t* lend(uint64_t off) {
        next_.push_back(off);
        return from_.hold(off);
    }
    /// That lookup returned: the refills of the one before have landed.
    void looked_up() {
        landed();
        out_.swap(next_);
    }
    /// Every refill has landed (await_reads returned).
    void landed() {
        for (const uint64_t off : out_) from_.release(off);
        out_.clear();
    }

private:
    Buffers& from_;
    std::vector<uint64_t> next_, out_;
};

// Runs the pending window's per-layer lookups/promotions. When file-backed refills are active (`refill`), each layer
// with choices waits for its merge group (`wait_merge`) before lookup() can overwrite a victim RAM slot in place, and
// any trailing async file read completes (`await_reads`) before returning.
template <class HasLayer, class SyncMerge, class LearnLayer, class AwaitReads>
bool learn_layers_ordered(int learn_layers, int layers_per_event, bool refill, bool wait_merge, HasLayer&& has_layer,
                          SyncMerge&& sync_merge, LearnLayer&& learn_layer, AwaitReads&& await_reads, std::string& err) {
    int synced_group = -1;
    for (int l = 0; l < learn_layers; ++l) {
        if (!has_layer(l)) continue;
        if (refill && wait_merge) {
            const int group = l / layers_per_event;
            if (group != synced_group) {
                if (!sync_merge(group, err)) return false;
                synced_group = group;
            }
        }
        if (!learn_layer(l, err)) return false;
    }
    if (refill && !await_reads(err)) return false;
    return true;
}

// Runs `learn_fn` (which awaits all file-backed reads when active) and drains queued promotions via `issue_after` only
// if it succeeds. Any failure latches via `fail_fn` and skips draining promotions.
template <class LearnFn, class IssueAfterFn, class FailFn>
bool learn_and_issue_ordered(int learn_layers, int layers_per_event, LearnFn&& learn_fn, IssueAfterFn&& issue_after,
                             FailFn&& fail_fn) {
    std::string err;
    if (!learn_fn(err)) {
        fail_fn(err);
        return false;
    }
    for (int l = 0; l < learn_layers; ++l) issue_after(l, l / layers_per_event);
    return true;
}

}  // namespace basalt::models::mistral5
