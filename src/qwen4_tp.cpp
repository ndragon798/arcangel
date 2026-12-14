#include "qwen4_tp.h"

#include "device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace ink::qwen4 {

TpPair::TpPair(const std::string & path, int n_ctx, int chunk, int kv_bits, const std::vector<int> & devs) {
    if (devs.size() != 2) throw std::runtime_error("tensor parallel: ARCANGEL_TP_DEVS needs two devices");
    std::vector<sycl::device> gpus = level_zero_gpus();
    for (int d : devs)
        if (d < 0 || d >= (int) gpus.size())
            throw std::runtime_error("tensor parallel: device " + std::to_string(d) + " does not exist (" + std::to_string(gpus.size()) +
                                     " Level Zero GPU(s))");
    same_ = devs[0] == devs[1];
    devs_ = same_ ? std::vector<sycl::device>{gpus[devs[0]]} : std::vector<sycl::device>{gpus[devs[0]], gpus[devs[1]]};
    ctx_ = std::make_unique<sycl::context>(devs_);
    for (int i = 0; i < 2; ++i) q_[i] = std::make_unique<sycl::queue>(make_queue_in(*ctx_, gpus[devs[i]]));

    // the weights, one shard after the other
    for (int i = 0; i < 2; ++i) model_[i] = std::make_unique<Model>(*q_[i], path, i, 2);

    // both on one card: each shard plans its cache and buffers with half of what is free now (shard 1 then leaves shard
    // 0's margin alone); the shards share the CPU's cores for the cache misses
    TpOpts o;
    if (same_) o.vram_cap = ::ink::describe(q_[0]->get_device()).free_bytes / 2;
    if (!getenv("Q4_CPU_THREADS")) o.cpu_threads = std::max(1, (int) std::thread::hardware_concurrency() / 4);
    eng_[0] = std::make_unique<Engine>(*q_[0], *model_[0], n_ctx, chunk, kv_bits, o);
    // the same prompt chunk on both (they exchange chunk by chunk)
    eng_[1] = std::make_unique<Engine>(*q_[1], *model_[1], n_ctx, eng_[0]->batch_cap(), kv_bits, o);
    if (eng_[1]->batch_cap() != eng_[0]->batch_cap()) throw std::runtime_error("tensor parallel: the shards chose different prompt chunks");

    const int D = model_[0]->hp.n_embd;
    link_.max_floats = (size_t) std::max(eng_[0]->batch_cap(), 512) * D;
    const size_t xb = link_.max_floats * sizeof(float);
    // peer-to-peer when both cards reach each other's memory (ARCANGEL_TP_P2P=0: never), else pinned host memory
    const char * pe = getenv("ARCANGEL_TP_P2P");
    link_.p2p = !same_ && !(pe && std::string(pe) == "0") && gpus[devs[0]].ext_oneapi_can_access_peer(gpus[devs[1]]) &&
                gpus[devs[1]].ext_oneapi_can_access_peer(gpus[devs[0]]);
    if (link_.p2p) {
        try {
            gpus[devs[0]].ext_oneapi_enable_peer_access(gpus[devs[1]]);
            gpus[devs[1]].ext_oneapi_enable_peer_access(gpus[devs[0]]);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "tensor parallel: peer-to-peer access refused (%s), exchanging through host memory\n", e.what());
            link_.p2p = false;
        }
    }
    for (int s = 0; s < 2; ++s) {
        float * buf;  // what shard s reads: the other shard's partials
        if (link_.p2p) {
            buf = (float *) sycl::malloc_device(2 * xb, *q_[s]);
            if (!buf) throw std::runtime_error("tensor parallel: device allocation for the exchanges failed");
            dev_allocs_.push_back({buf, s});
        } else {
            buf = (float *) host_alloc_uncached(*ctx_, 2 * xb);
            raw_host_.push_back(buf);
            std::memset(buf, 0, 2 * xb);
        }
        for (int pp = 0; pp < 2; ++pp) {
            link_.rd[s][pp] = buf + pp * link_.max_floats;
            link_.wr[1 - s][pp] = buf + pp * link_.max_floats;
        }
    }
    for (int i = 0; i < 2; ++i) {
        eng_[i]->set_link(&link_);
        eng_[i]->prepare();  // the decode buffers now, inside each shard's plan
    }

    worker_ = std::thread([this] {
        uint32_t seen = 0;
        for (;;) {
            for (int k = 0; k < 20000 && job_seq_.load(std::memory_order_acquire) == seen && !quit_.load(); ++k) __builtin_ia32_pause();
            job_seq_.wait(seen, std::memory_order_acquire);
            if (quit_.load()) return;
            seen = job_seq_.load(std::memory_order_acquire);
            try {
                job_();
            } catch (...) {
                job_err_ = std::current_exception();
            }
            done_seq_.store(seen, std::memory_order_release);
            done_seq_.notify_one();
        }
    });
    std::fprintf(stderr, "%s\n", describe().c_str());
}

TpPair::~TpPair() {
    quit_.store(true);
    job_seq_.fetch_add(1);
    job_seq_.notify_one();
    if (worker_.joinable()) worker_.join();
    for (int i = 1; i >= 0; --i) {
        if (eng_[i]) q_[i]->wait();
        eng_[i].reset();
        model_[i].reset();
    }
    for (void * p : raw_host_) host_free_raw(*ctx_, p);
    for (auto & [p, s] : dev_allocs_) sycl::free(p, *q_[s]);
}

std::string TpPair::describe() const {
    char buf[512];
    std::snprintf(buf, sizeof buf, "qwen4 tensor parallel (EXPERIMENTAL): 2 shards, exchanges %s, %s; weights %.0f + %.0f MiB, prompt chunk %d",
                  link_.p2p ? "peer-to-peer" : "through host memory", same_ ? "both on one card (test mode)" : "two cards",
                  model_[0]->device_bytes / 1048576.0, model_[1]->device_bytes / 1048576.0, eng_[0]->batch_cap());
    return buf;
}

void TpPair::post(std::function<void()> f) {
    job_ = std::move(f);
    job_err_ = nullptr;
    job_seq_.fetch_add(1, std::memory_order_release);
    job_seq_.notify_one();
}

void TpPair::join() {
    const uint32_t want = job_seq_.load();
    for (int k = 0; k < 20000 && done_seq_.load(std::memory_order_acquire) != want; ++k) __builtin_ia32_pause();
    for (uint32_t d = done_seq_.load(std::memory_order_acquire); d != want; d = done_seq_.load(std::memory_order_acquire)) done_seq_.wait(d);
}

template <typename F> auto TpPair::both(F && f) -> decltype(f(0)) {
    if (broken_) throw std::runtime_error("tensor parallel: a shard failed earlier; restart the engine");
    post([&] {
        try {
            f(1);
            q_[1]->wait();
        } catch (...) {
            link_.fail();  // shard 0 may be waiting for this shard's exchanges
            throw;
        }
    });
    std::exception_ptr e0;
    using R = decltype(f(0));
    std::optional<std::conditional_t<std::is_void_v<R>, bool,
                                     std::conditional_t<std::is_reference_v<R>, std::reference_wrapper<std::remove_reference_t<R>>, R>>>
        r;
    try {
        if constexpr (std::is_void_v<R>) {
            f(0);
            r.emplace(true);
        } else {
            r.emplace(f(0));
        }
        q_[0]->wait();
    } catch (...) {
        e0 = std::current_exception();
        link_.fail();
        broken_ = true;
    }
    join();
    if (job_err_) broken_ = true;
    if (e0) std::rethrow_exception(e0);
    if (job_err_) std::rethrow_exception(job_err_);
    if constexpr (std::is_void_v<R>) return;
    else if constexpr (std::is_reference_v<R>) return r->get();
    else return std::move(*r);
}

const std::vector<float> & TpPair::step(int32_t tok, int pos) {
    return both([&](int i) -> const std::vector<float> & { return eng_[i]->step(tok, pos); });
}
int32_t TpPair::step_argmax(int32_t tok, int pos) {
    return both([&](int i) { return eng_[i]->step_argmax(tok, pos); });
}
const std::vector<float> & TpPair::prefill(const std::vector<int32_t> & toks, int pos0, bool all) {
    return both([&](int i) -> const std::vector<float> & { return eng_[i]->prefill(toks, pos0, all); });
}
const std::vector<float> & TpPair::verify(const std::vector<int32_t> & toks, int pos0) {
    return both([&](int i) -> const std::vector<float> & { return eng_[i]->verify(toks, pos0); });
}
std::vector<int32_t> TpPair::verify_argmax(const std::vector<int32_t> & toks, int pos0) {
    return both([&](int i) { return eng_[i]->verify_argmax(toks, pos0); });
}
void TpPair::commit(int keep) {
    both([&](int i) { eng_[i]->commit(keep); });
}
std::vector<int32_t> TpPair::draft(int32_t y, int pos, int k) {
    return both([&](int i) { return eng_[i]->draft(y, pos, k); });
}
int32_t TpPair::step_sample(int32_t tok, int pos, float temp, uint64_t seed) {
    return both([&](int i) { return eng_[i]->step_sample(tok, pos, temp, seed); });
}
std::array<int, 2> TpPair::verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed) {
    return both([&](int i) { return eng_[i]->verify_sample(toks, pos0, temp, seed); });
}
void TpPair::save(int id) {
    both([&](int i) { eng_[i]->save(id); });
}
int TpPair::restore(int id) {
    return both([&](int i) { return eng_[i]->restore(id); });
}
void TpPair::stash(int src, int dst) {
    both([&](int i) { eng_[i]->stash(src, dst); });
}
void TpPair::drop(int id) {
    both([&](int i) { eng_[i]->drop(id); });
}
void TpPair::reset() {
    both([&](int i) { eng_[i]->reset(); });
}

}  // namespace ink::qwen4
