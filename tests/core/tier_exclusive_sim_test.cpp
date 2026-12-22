// tests/core/tier_exclusive_sim_test.cpp - RAM and the main card's copies holding different experts, against copies beside
// RAM's: one layer's placement rules on a synthetic routing stream (a simulation of the rules, not of time).
#include "basalt/core/tier_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using namespace basalt::core::policy;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

namespace {

// One layer of a tier with homes on the main card and experts in the file, on a synthetic routing stream: the lookups,
// refills, promotions and prompt loans in the order ExpertTier runs them. A simulation of the placement rules, not of time.
struct TierSim {
    static constexpr int kExperts = 512, kHomes = 30, kCopies = 95, kPicks = 8, kRows = 3;
    static constexpr int kAdmitUses = 2, kAdmitMargin = 2, kHalfLife = 256;
    struct Move { int in, slot, out, place; };
    bool exclusive;
    int ram, spare;
    uint64_t tick = 0, token = 0;
    std::vector<int32_t> idx, res, owner;   // [expert] RAM place, landed slot; [slot] expert, the homes' slots first
    std::vector<uint64_t> stamp;
    std::vector<uint16_t> looks, uses;
    std::vector<Move> moves;                // claimed in this window, landed before the next
    int64_t misses = 0, swaps = 0, refused = 0, saved = 0;

    // `rank`: the routing order the start deals the homes and the RAM places by
    TierSim(bool exclusive_, int ram_, const std::vector<int>& rank)
        : exclusive(exclusive_), ram(ram_), spare(ram_), idx(kExperts, -1), res(kExperts, -1), owner(kHomes + kCopies, -1),
          stamp(kExperts, 0), looks(kExperts, 0), uses(kExperts, 0) {
        for (int i = 0; i < kHomes; ++i) res[(size_t) (owner[(size_t) i] = rank[(size_t) i])] = i;
        for (int i = 0; i < ram; ++i) idx[(size_t) rank[(size_t) (kHomes + i)]] = i;
        grow(rank);
    }
    const uint16_t* ram_looks() const { return exclusive ? looks.data() : nullptr; }
    bool yields(int a, int b) const { return yields_before(looks[(size_t) a], stamp[(size_t) a], looks[(size_t) b], stamp[(size_t) b]); }
    bool sole(int slot) const { return slot < kHomes || (exclusive && owner[(size_t) slot] >= 0 && idx[(size_t) owner[(size_t) slot]] < 0); }

    void grow(const std::vector<int>& order) {
        int slot = kHomes;
        for (int e : order) {
            if (slot == kHomes + kCopies) break;
            if (idx[(size_t) e] < 0 || res[(size_t) e] >= 0) continue;
            owner[(size_t) slot] = e;
            res[(size_t) e] = slot++;
            stamp[(size_t) e] = ++tick;
        }
    }
    void land() {
        for (const Move& m : moves) {
            res[(size_t) m.in] = m.slot;
            if (m.out < 0) continue;
            idx[(size_t) m.out] = m.place;
            spare = idx[(size_t) m.in];
            idx[(size_t) m.in] = -1;
        }
        moves.clear();
    }
    int oldest_slot() const {
        int best = -1;
        for (int s = 0; s < kHomes + kCopies; ++s) {
            bool busy = false;
            for (const Move& m : moves) busy = busy || m.slot == s;
            if (busy || (spare < 0 && sole(s))) continue;
            const int o = owner[(size_t) s];
            if (o < 0) return s;
            if (stamp[(size_t) o] != tick && (best < 0 || yields(o, owner[(size_t) best]))) best = s;
        }
        return best;
    }
    void window(const std::vector<int>& picks) {
        if (use_half_life(token, kRows))
            for (uint16_t& u : uses) u >>= 1;
        if (crosses(token, kRows, kHalfLife))
            for (uint16_t& u : looks) u >>= 1;
        token += kRows;
        land();
        ++tick;
        std::vector<int> ids;
        for (int e : picks)
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        for (int e : ids) {
            if (res[(size_t) e] >= 0 || idx[(size_t) e] >= 0) continue;
            ++misses;
            int v = exclusive ? pick_doubled(idx.data(), res.data(), stamp.data(), kExperts, ram_looks()) : -1;
            if (v < 0) v = pick_victim(idx.data(), stamp.data(), kExperts, ids.data(), (int) ids.size(), ram_looks());
            std::swap(idx[(size_t) e], idx[(size_t) v]);
        }
        std::vector<int> earned;
        for (int e : ids) {
            stamp[(size_t) e] = tick;
            count_look(looks[(size_t) e]);
            if (res[(size_t) e] < 0 && count_use(uses[(size_t) e], kAdmitUses)) earned.push_back(e);
        }
        for (int e : earned) {
            const int s = oldest_slot();
            if (s < 0) {
                ++refused;
                continue;
            }
            const int o = owner[(size_t) s];
            if (looks[(size_t) e] < (o >= 0 ? looks[(size_t) o] : 0) + kAdmitMargin) continue;
            Move m{e, s, -1, -1};
            if (sole(s)) {
                m.out = o;
                m.place = spare;
                spare = -1;
                ++swaps;
            }
            if (o >= 0) res[(size_t) o] = -1;
            owner[(size_t) s] = e;
            moves.push_back(m);
        }
        for (size_t i = 0; i < picks.size(); ++i) stamp[(size_t) picks[i]] = tick + 1 + i / kPicks;
        tick += kRows;
    }
    // a long prompt borrows the copies' room: they close, and open again from RAM
    void prompt(const std::vector<int>& rank) {
        land();
        std::vector<int> held, alone;
        for (int s = kHomes; s < kHomes + kCopies; ++s) {
            const int e = owner[(size_t) s];
            if (e < 0) continue;
            held.push_back(e);
            if (sole(s)) alone.push_back(e);
        }
        std::stable_sort(alone.begin(), alone.end(), [&](int a, int b) { return yields(b, a); });
        for (int e : alone) {
            const int v = pick_victim(idx.data(), stamp.data(), kExperts, nullptr, 0, ram_looks());
            if (!yields(v, e)) break;
            std::swap(idx[(size_t) e], idx[(size_t) v]);
            ++saved;
        }
        std::stable_sort(held.begin(), held.end(), [&](int a, int b) { return stamp[(size_t) a] > stamp[(size_t) b]; });
        for (int e : held) res[(size_t) e] = -1;
        std::fill(owner.begin() + kHomes, owner.end(), -1);
        held.insert(held.end(), rank.begin(), rank.end());
        grow(held);
    }
    int distinct() const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += idx[(size_t) e] >= 0 || res[(size_t) e] >= 0;
        return n;
    }
    int doubled() const {
        int n = 0;
        for (int e = 0; e < kExperts; ++e) n += idx[(size_t) e] >= 0 && res[(size_t) e] >= 0;
        return n;
    }
    // every RAM place, the spare among them, has one use, and every slot's expert knows its slot
    bool consistent() const {
        std::vector<int> seen((size_t) ram + 1, 0);
        for (int32_t p : idx)
            if (p >= 0) ++seen[(size_t) p];
        if (spare >= 0) ++seen[(size_t) spare];
        for (const Move& m : moves)
            if (m.place >= 0) ++seen[(size_t) m.place];
        for (int n : seen)
            if (n != 1) return false;
        for (int e = 0; e < kExperts; ++e)
            if (res[(size_t) e] >= 0 && owner[(size_t) res[(size_t) e]] != e) return false;
        return true;
    }
};

// Skewed picks: each comes from a fixed popularity order or from a topic's order, both with weights 1 / rank; the topic
// drifts by a swap every row and changes whole every second turn.
struct SkewedStream {
    uint64_t state = 7;
    std::vector<int> popular, topic;
    std::vector<double> cdf;
    SkewedStream() : popular(TierSim::kExperts), topic(TierSim::kExperts) {
        double sum = 0;
        for (int i = 0; i < TierSim::kExperts; ++i) {
            popular[(size_t) i] = topic[(size_t) i] = i;
            cdf.push_back(sum += 1.0 / (i + 1));
        }
        for (double& c : cdf) c /= sum;
        shuffle(popular);
        shuffle(topic);
    }
    uint32_t next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (state >> 33);
    }
    void shuffle(std::vector<int>& v) {
        for (size_t i = v.size() - 1; i > 0; --i) std::swap(v[i], v[next() % (i + 1)]);
    }
    std::vector<int> window() {
        std::vector<int> out;
        for (int r = 0; r < TierSim::kRows; ++r) {
            std::swap(topic[next() % topic.size()], topic[next() % topic.size()]);
            const size_t row = out.size();
            while (out.size() < row + TierSim::kPicks) {
                const std::vector<int>& order = next() & 1 ? topic : popular;
                const double u = next() / 2147483648.0;
                const int e = order[(size_t) std::min<std::ptrdiff_t>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin(), TierSim::kExperts - 1)];
                if (std::find(out.begin() + (std::ptrdiff_t) row, out.end(), e) == out.end()) out.push_back(e);
            }
        }
        return out;
    }
};

void check_exclusive_copies() {
    constexpr int kTurns = 40, kWindows = 200;
    for (const int ram : {110, 155, 199}) {
        double misses[2] = {}, distinct[2] = {}, doubled[2] = {};
        for (const bool exclusive : {false, true}) {
            SkewedStream stream;
            TierSim sim(exclusive, ram, stream.popular);
            bool ok = true;
            for (int t = 0; t < kTurns; ++t) {
                if (t > 0) sim.prompt(stream.popular);
                if (t > 0 && t % 2 == 0) stream.shuffle(stream.topic);
                for (int w = 0; w < kWindows; ++w) {
                    sim.window(stream.window());
                    distinct[exclusive] += sim.distinct();
                    doubled[exclusive] += sim.doubled();
                    ok = ok && sim.consistent();
                }
            }
            CHECK(ok);
            const double n = kTurns * kWindows;
            misses[exclusive] = (double) sim.misses / n;
            distinct[exclusive] /= n;
            doubled[exclusive] /= n;
            std::printf("simulation, synthetic stream, one layer, %d homes / %d RAM / %d copies of %d, %s: %.1f distinct experts held, "
                        "%.1f copies doubled in RAM, %.2f file misses a window, %.2f swaps and %.2f refusals a window, %.0f copies saved a prompt\n",
                        TierSim::kHomes, ram, TierSim::kCopies, TierSim::kExperts, exclusive ? "exclusive copies" : "copies beside RAM's",
                        distinct[exclusive], doubled[exclusive], misses[exclusive], (double) sim.swaps / n, (double) sim.refused / n,
                        (double) sim.saved / (kTurns - 1));
        }
        CHECK(distinct[1] > distinct[0]);
        CHECK(doubled[1] < doubled[0]);
        CHECK(misses[1] < misses[0]);
    }
}

}  // namespace

int main() {
    check_exclusive_copies();
    std::printf("tier_exclusive_sim_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
