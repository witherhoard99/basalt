// src/core/expert_tier_exclusive.cpp - what exclusive copies (ExpertTierSpec::exclusive_copies) do before the slots
// beside the base arena close.
#include "basalt/core/expert_tier.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::core {

void ExpertTier::save_sole_copies() {
    const int64_t nb = base_slots();
    std::vector<int32_t> sole;
    std::vector<size_t> saved;   // [layer * n_expert + e]
    cudaError_t ce = cudaSuccess;
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * n_expert_;
        const uint16_t* looks = ram_looks(l);
        const auto yields = [&](int a, int b) {
            return core::policy::yields_before(looks ? looks[a] : 0, stamp_[base + (size_t) a], looks ? looks[b] : 0, stamp_[base + (size_t) b]);
        };
        sole.clear();
        for (int64_t s = nb + (int64_t) l * ext_per_layer_; s < nb + (int64_t) (l + 1) * ext_per_layer_; ++s)
            if (sole_copy(l, (int32_t) s)) sole.push_back((int32_t) s);
        std::stable_sort(sole.begin(), sole.end(), [&](int32_t a, int32_t b) { return yields(owner_[(size_t) b], owner_[(size_t) a]); });
        for (const int32_t s : sole) {
            const int e = owner_[(size_t) s];
            const int v = core::policy::pick_victim(&ram_idx_[base], &stamp_[base], n_expert_, nullptr, 0, looks);
            if (v < 0 || !yields(v, e)) break;
            std::swap(ram_idx_[base + (size_t) e], ram_idx_[base + (size_t) v]);
            saved.push_back(base + (size_t) e);
            if (ce == cudaSuccess)
                ce = cudaMemcpyAsync(ram_ptr(l, e), slot_ptr(s), blob_bytes_at(l, e), cudaMemcpyDeviceToHost, out_stream_);
        }
    }
    if (saved.empty()) return;
    if (const cudaError_t sync = cudaStreamSynchronize(out_stream_); ce == cudaSuccess) ce = sync;
    if (ce == cudaSuccess) return;
    basalt::log::error(s_.area.c_str(), "tier save of the closing slots: %s", cudaGetErrorString(ce));
    for (const size_t i : saved) ram_idx_[i] = -1;   // their places may hold part of the bytes: the file has them whole
    tier_failed_ = true;
}

}  // namespace basalt::core
