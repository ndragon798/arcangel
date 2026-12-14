// Qwen4 tensor parallel across two cards (experimental, ARCANGEL_TP=2; docs/tensor_parallel.md): two shard engines
// (qwen4::Engine on a sliced qwen4::Model each) driven in lockstep. Every layer exchanges its attention / DeltaNet
// output and its MoE output (src/tp.h); everything outside the split matrices, the head included, runs on both
// shards, so both produce the same logits and tokens (the results come from shard 0). Shard 1 runs each call on a
// worker thread while shard 0 runs it on the caller's.
#pragma once

#include "qwen4.h"
#include "tp.h"

#include <sycl/sycl.hpp>

#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ink::qwen4 {

class TpPair : public Runner {
public:
    // devs: the Level Zero GPUs of the two shards (ARCANGEL_DEVICE numbering; the same twice = both on one card, a test
    // mode: each shard plans with half the free memory)
    TpPair(const std::string & path, int n_ctx, int chunk, int kv_bits, const std::vector<int> & devs);
    ~TpPair() override;
    TpPair(const TpPair &) = delete;
    TpPair & operator=(const TpPair &) = delete;
    std::string describe() const;

    const std::vector<float> & step(int32_t tok, int pos) override;
    int32_t step_argmax(int32_t tok, int pos) override;
    const std::vector<float> & prefill(const std::vector<int32_t> & toks, int pos0, bool all = false) override;
    int batch_cap() const override { return eng_[0]->batch_cap(); }
    const std::vector<float> & verify(const std::vector<int32_t> & toks, int pos0) override;
    std::vector<int32_t> verify_argmax(const std::vector<int32_t> & toks, int pos0) override;
    void commit(int keep) override;
    std::vector<int32_t> draft(int32_t y, int pos, int k) override;
    int32_t step_sample(int32_t tok, int pos, float temp, uint64_t seed) override;
    std::array<int, 2> verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed) override;
    int spec_max() const override { return eng_[0]->spec_max(); }
    bool has_mtp() const override { return eng_[0]->has_mtp(); }
    bool alive() const override { return !broken_; }
    void save(int id) override;
    int restore(int id) override;
    void drop(int id) override;
    void stash(int src, int dst) override;
    size_t stash_bytes_per_token() const override {
        return eng_[0]->stash_bytes_per_token() + eng_[1]->stash_bytes_per_token();
    }
    int restore_pos_probe() const override { return eng_[0]->restore_pos_probe(); }
    const Hp & hp() const override { return eng_[0]->hp(); }
    void reset() override;

private:
    // f(1) on the worker thread while f(0) runs here; shard 0's result; rethrows either's exception
    template <typename F> auto both(F && f) -> decltype(f(0));
    void post(std::function<void()> f);
    void join();

    std::vector<sycl::device> devs_;
    std::unique_ptr<sycl::context> ctx_;
    std::unique_ptr<sycl::queue> q_[2];
    std::unique_ptr<Model> model_[2];
    std::unique_ptr<Engine> eng_[2];
    TpLink link_;
    bool same_ = false, broken_ = false;
    std::vector<void *> raw_host_;                    // uncached pinned host memory (the exchanges without peer access)
    std::vector<std::pair<void *, int>> dev_allocs_;  // (pointer, shard): the exchanges with peer access

    std::thread worker_;
    std::atomic<uint32_t> job_seq_{0}, done_seq_{0};
    std::atomic<bool> quit_{false};
    std::function<void()> job_;
    std::exception_ptr job_err_;
};

}  // namespace ink::qwen4
