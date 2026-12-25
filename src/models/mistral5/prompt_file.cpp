// src/models/mistral5/prompt_file.cpp - the prompt path's experts only the pack holds, read into pinned buffers and copied to
// their staging slots (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"

namespace basalt::models::mistral5 {

// The experts only the pack holds go through pinned buffers in batches. If those cannot open, they are copied from the
// pack's mapping: the same bytes, only slower.
void PromptPath::open_file_reads(int from_pack, uint64_t slot) {
    file_reads_ = false;
    if (from_pack <= 0) return;
    // the experts sit this far apart in a pinned buffer: aligned, so a read can land without a staging copy
    const uint64_t a = platform::DirectFile::alignment(), stride = (slot + a - 1) / a * a;
    std::string why;
    if (pack_reads_.open(m_.flags().paths.front(), m_.fd(), stride, kFileExperts, why)) {
        file_reads_ = true;
        basalt::log::info("basalt mistral5", "prompt path: %d experts read from the pack in batches of %d (%s)", from_pack,
                          kFileExperts, pack_reads_.unbuffered() ? "around the file cache" : "through the file cache");
    } else {
        basalt::log::warn("basalt mistral5", "prompt path: %d experts copied from the pack's mapping (%s)", from_pack,
                          why.c_str());
    }
}

// Layer l's experts only the pack holds (file_copies_), read in batches into pinned buffers and copied to their staging slots
// of half b on the copy stream. A failed read copies the layer's file experts from the pack's mapping instead, as without
// the buffers (a slot already written gets the same bytes again), and the rest of the read does so too.
void PromptPath::file_from_pack(int l, int b) {
    std::string err;
    const bool ok = pack_reads_.copy(file_copies_, copy_, 0, err);
    file_copies_.clear();
    if (ok) return;
    basalt::log::warn("basalt mistral5", "prompt path: reading layer %d's experts from the pack failed (%s); copying them from "
                      "its mapping", l, err.c_str());
    file_reads_ = false;
    const uint64_t slot = m_.stage_slot();
    for (const Staged& x : ram_[(size_t) l])
        if (x.host && x.file)
            cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
}

}  // namespace basalt::models::mistral5
