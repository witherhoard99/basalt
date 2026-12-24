// src/models/mistral5/experts_jobs.hpp - a doorbell visit's experts off the card as jobs of the CPU pool.
//
// An expert's rows go in jobs of up to cpu::MAXT. The experts in memory are computed at once, the ones only the pack holds as
// each lands in a read buffer. A job reads one expert and writes the rows of its own pairs, so neither the order the reads
// land in nor the batches they make reach a result. Apart from experts.cpp so a CPU test can hold it to that.
#pragma once

#include "basalt/core/read_buffers.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class VisitJobs {
public:
    /// Room for a visit of `pairs` (row, slot) pairs over `n_expert` experts. `from_file` reads the ones only the pack holds;
    /// null when there are none, and add_file is not called then.
    void reserve(int pairs, int n_expert, core::ReadBuffers* from_file) {
        from_file_ = from_file;
        jobs_.resize((size_t) pairs);
        job_of_.assign((size_t) n_expert, -1);
        if (!from_file) return;
        file_jobs_.resize((size_t) pairs);
        want_of_.resize((size_t) pairs);
        want_.resize((size_t) pairs);
    }

    void clear() {
        std::fill(job_of_.begin(), job_of_.end(), -1);
        n_ = n_file_ = n_want_ = 0;
    }

    /// A pair of expert `e`, whose bytes are at `blob`: the row's activation and where its output goes.
    void add(int e, const uint8_t* blob, const void* act, float* out) {
        int& j = job_of_[(size_t) e];
        if (j < 0 || jobs_[(size_t) j].nt == kernels::cpu::MAXT) {
            j = n_++;
            jobs_[(size_t) j] = kernels::cpu::ExpertJobMulti{};
            jobs_[(size_t) j].blob = blob;
        }
        put(jobs_[(size_t) j], act, out);
    }

    /// The same for an expert only the pack holds.
    void add_file(int e, const core::ReadBuffers::Want& at, const void* act, float* out) {
        int& j = job_of_[(size_t) e];
        if (j < 0 || file_jobs_[(size_t) j].nt == kernels::cpu::MAXT) {
            const int want = j < 0 ? n_want_++ : want_of_[(size_t) j];
            want_[(size_t) want] = at;
            j = n_file_++;
            file_jobs_[(size_t) j] = kernels::cpu::ExpertJobMulti{};
            want_of_[(size_t) j] = want;
        }
        put(file_jobs_[(size_t) j], act, out);
    }

    /// Computes the visit's jobs; false (with `err`) when an expert could not be read.
    bool run(kernels::cpu::ExpertPool& pool, const kernels::cpu::NativeFmt& f, std::string& err) {
        const auto batch = [&] {
            if (n_ > 0) {
                pool.start_split_multi_native(f, jobs_.data(), n_);
                pool.finish_split_multi_native();
            }
            n_ = 0;
        };
        if (n_want_ == 0) {
            batch();
            return true;
        }
        // the first group goes with the experts in memory, while the reads are out
        return from_file_->run(want_.data(), n_want_, [&](const int* which, const uint8_t* const* at, int n) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n_file_; ++j) {
                    if (want_of_[(size_t) j] != which[i]) continue;
                    jobs_[(size_t) n_] = file_jobs_[(size_t) j];
                    jobs_[(size_t) n_++].blob = at[i];
                }
            batch();
        }, err);
    }

    /// The visit's file experts are needed no more: for a visit no refill of the RAM tier follows, whose buffers would
    /// otherwise wait for one.
    void release() {
        for (int i = 0; i < n_want_; ++i) from_file_->release(want_[(size_t) i].off);
    }

private:
    static void put(kernels::cpu::ExpertJobMulti& job, const void* act, float* out) {
        job.nact[job.nt] = act;
        job.out[job.nt++] = out;
    }

    core::ReadBuffers* from_file_ = nullptr;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_, file_jobs_;   // of the experts in memory, and of the file's (no blob yet)
    std::vector<int> job_of_;                                      // [n_expert] the expert's last job, in its own list
    std::vector<int> want_of_;                                     // each file job's blob in want_
    std::vector<core::ReadBuffers::Want> want_;
    int n_ = 0, n_file_ = 0, n_want_ = 0;
};

}  // namespace basalt::models::mistral5
