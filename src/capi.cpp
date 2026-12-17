// C API for the serving layer (server/inkling_server.py via ctypes): one engine per handle, prompt and
// decode calls returning logits, and prompt-cache snapshots. Errors return a negative value; ink_error()
// says why.
#include "device.h"
#include "dflash2.h"
#include "dspark.h"
#include "fast.h"
#include "gguf_file.h"
#include "model.h"
#include "qwen4.h"
#include "qwen4_tp.h"
#include "tp_engine.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace {

// ink_open_shared: engines on several cards in one SYCL context, sharing the lead model's host experts and n-gram
// table. Every handle holds it, so the handles close in any order; the lead model and the queues go with the last.
struct Shared {
    sycl::context ctx;
    std::vector<std::unique_ptr<sycl::queue>> qs;  // one a card (stable addresses: Model keeps a reference)
    std::unique_ptr<ink::qwen4::Model> lead;       // the model whose pinned host copies every engine reads
    explicit Shared(const sycl::context & c) : ctx(c) {}
    ~Shared() { lead.reset(); }
};

// One SYCL context per set of cards for the whole process. A new context loads the kernels into each card's memory
// again, and destroying it does not give all of that back: ~50 MiB a card lost per close and reopen (measured over
// repeated ink_open_shared / ink_close cycles). One engine uses the runtime's default context, which lives as long as
// the process; this does the same for ink_open_shared. Never freed (no SYCL teardown in static destructors at exit).
sycl::context shared_context(const std::vector<sycl::device> & dv) {
    static std::mutex mu;
    static auto * ctxs = new std::vector<std::pair<std::vector<sycl::device>, sycl::context>>();
    std::lock_guard<std::mutex> lk(mu);
    for (const auto & [d, c] : *ctxs)
        if (d == dv) return c;
    ctxs->emplace_back(dv, sycl::context(dv));
    return ctxs->back().second;
}

// The experts' shared memory, imported into this process's context (ink_open_card)
struct Imported {
    sycl::context ctx;
    std::vector<void *> ps;
    explicit Imported(const sycl::context & c) : ctx(c) {}
    void add(void * p, size_t bytes) {
        ink::host_import(ctx, p, bytes);
        ps.push_back(p);
    }
    ~Imported() {
        for (void * p : ps) ink::host_free_raw(ctx, p);
    }
};

struct Handle {
    std::unique_ptr<Imported> imported;  // declared first: the model and engine below read it
    std::shared_ptr<Shared> shared;  // ink_open_shared (declared first: outlives the model and engine below)
    std::unique_ptr<ink::GgufFile> file;
    sycl::queue q;
    std::unique_ptr<ink::Model> own_model;
    std::unique_ptr<ink::FastEngine> own_eng;
    // tensor parallel (ARCANGEL_TP=2, experimental): eng / model are the lead shard's, tp drives both shards
    std::unique_ptr<ink::TpEngine> tp;
    const ink::Model * model = nullptr;
    ink::FastEngine * eng = nullptr;
    std::map<int, ink::FastEngine::Snapshot> snaps;
    std::map<int, ink::FastEngine::Snapshot> snaps1;  // tensor parallel: shard 1's half of each snapshot
    std::unique_ptr<ink::GgufFile> dspark_file;
    std::unique_ptr<ink::DsparkModel> dspark_model;
    std::unique_ptr<ink::DsparkEngine> dspark;
    std::map<int, ink::DsparkEngine::Snapshot> dspark_snaps;
    std::unique_ptr<ink::Dflash2Model> dflash2_model;
    std::unique_ptr<ink::Dflash2Engine> dflash2;
    std::map<int, ink::Dflash2Engine::Snapshot> dflash2_snaps;
    // Qwen4 (GGUF architecture qwen4exp): its own model and engine (src/qwen4.h); eng stays null
    std::unique_ptr<ink::qwen4::Model> q4m;
    std::unique_ptr<ink::qwen4::Runner> q4;  // an Engine, or a TpPair (ARCANGEL_TP=2: both shards' models inside it)
};

int32_t argmax_of(const float * v, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; ++i)
        if (v[i] > v[b]) b = i;
    return (int32_t) b;
}

// times a decode call for the DFlash2 check-size policy (what a step or a check of n tokens costs here)
struct CostTimer {
    ink::Dflash2Engine * d;
    int n;    // tokens in the call (1 = a decode step)
    int pos;  // where it runs
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~CostTimer() {
        if (!d || n > 8) return;  // the drafter's checks are at most 8 tokens (longer ones: copy drafts)
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        d->note_cost(n == 1 ? ink::Dflash2Engine::STEP : n == 2 ? ink::Dflash2Engine::CHECK2
                     : n <= 4 ? ink::Dflash2Engine::CHECK4 : ink::Dflash2Engine::CHECK8, ms, pos);
    }
};

thread_local std::string g_error;

template <typename F> int guarded(F && f) {
    try {
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

}  // namespace

extern "C" {

const char * ink_error() { return g_error.c_str(); }

void * ink_open(const char * path, int n_ctx, int prompt_chunk, int kv_bits) {
    try {
        auto h = std::make_unique<Handle>();
        h->file = std::make_unique<ink::GgufFile>(path);
        // ARCANGEL_TP=2 (experimental): the model split across two cards. ARCANGEL_TP_DEVS=a,b (default:
        // tp_pick_devices; "0,0" = both shards on one card, a test mode)
        const char * tpe = getenv("ARCANGEL_TP");
        const bool tp_on = tpe && *tpe && std::string(tpe) != "0" && std::string(tpe) != "1";
        auto tp_devs = [&] {
            if (std::string(tpe) != "2") throw std::runtime_error("ARCANGEL_TP: only 2 cards are supported");
            const char * de = getenv("ARCANGEL_TP_DEVS");
            if (de && *de) {
                const std::string ds = de;
                const size_t comma = ds.find(',');
                if (comma == std::string::npos) throw std::runtime_error("ARCANGEL_TP_DEVS: two devices, e.g. 0,1");
                return std::vector<int>{std::atoi(ds.substr(0, comma).c_str()), std::atoi(ds.substr(comma + 1).c_str())};
            }
            return ink::tp_pick_devices();
        };
        if (h->file->find("general.architecture") && h->file->get("general.architecture").s == "qwen4exp") {
            h->file.reset();  // the Qwen4 model maps both shards itself
            if (tp_on) {
                h->q4 = std::make_unique<ink::qwen4::TpPair>(path, n_ctx, prompt_chunk, kv_bits == 8 || kv_bits == 4 ? kv_bits : 16, tp_devs());
                return h.release();
            }
            h->q = ink::make_queue();
            h->q4m = std::make_unique<ink::qwen4::Model>(h->q, path);
            h->q4 = std::make_unique<ink::qwen4::Engine>(h->q, *h->q4m, n_ctx, prompt_chunk, kv_bits == 8 || kv_bits == 4 ? kv_bits : 16);
            return h.release();
        }
        if (tp_on) {
            h->tp = std::make_unique<ink::TpEngine>(*h->file, n_ctx, prompt_chunk, kv_bits, tp_devs());
            h->q = h->tp->lead_queue();
            h->model = &h->tp->lead_model();
            h->eng = &h->tp->lead();
            return h.release();
        }
        h->q = ink::make_queue();
        h->own_model = std::make_unique<ink::Model>(h->q, *h->file, true);
        if (prompt_chunk > 0) {
            h->own_eng = std::make_unique<ink::FastEngine>(h->q, *h->own_model, n_ctx, true, prompt_chunk, kv_bits);
        } else {
            // auto: the largest prompt chunk whose buffers fit the free VRAM (bigger chunks read the prompt faster)
            // auto: the prompt chunk whose memory plan reads prompts fastest within the free VRAM (FastEngine::plan_memory)
            const std::vector<int> cs = ink::auto_prompt_chunks(h->q.get_device());
            const uint64_t fr = ink::describe(h->q.get_device()).free_bytes;
            int best = cs.back();
            double score = -1.0;
            for (int c : cs) {
                const double sc = ink::FastEngine::prompt_score(ink::FastEngine::plan_memory(*h->own_model, n_ctx, c, kv_bits, fr), c);
                if (sc > score) score = sc, best = c;
            }
            h->own_eng = std::make_unique<ink::FastEngine>(h->q, *h->own_model, n_ctx, true, best, kv_bits);
        }
        h->model = h->own_model.get();
        h->eng = h->own_eng.get();
        return h.release();
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

// Qwen4 on n cards in one process (n >= 1): one engine a card (devs: ARCANGEL_DEVICE numbering), each with its own
// context length and K/V bits, sharing one pinned host copy of the experts and one mapping of the n-gram table (the
// first card's model loads them; the others load only their VRAM weights). out[i] receives card i's handle, a normal
// engine handle (every ink_* call, ink_close). Returns n, or -1 (ink_error) with no handle left open.
int ink_open_shared(const char * path, int n, const int * devs, const int * n_ctx, int prompt_chunk, const int * kv_bits,
                    void ** out) {
    return guarded([&] {
        if (n < 1) throw std::runtime_error("ink_open_shared: no cards");
        const std::vector<sycl::device> gpus = ink::level_zero_gpus();
        std::vector<sycl::device> dv;
        for (int i = 0; i < n; ++i) {
            if (devs[i] < 0 || devs[i] >= (int) gpus.size())
                throw std::runtime_error("ink_open_shared: device " + std::to_string(devs[i]) + ": only " +
                                         std::to_string(gpus.size()) + " Level Zero GPU(s)");
            for (int j = 0; j < i; ++j)
                if (devs[j] == devs[i]) throw std::runtime_error("ink_open_shared: device " + std::to_string(devs[i]) + " twice");
            dv.push_back(gpus[devs[i]]);
        }
        {
            ink::GgufFile f(path);
            if (!f.find("general.architecture") || f.get("general.architecture").s != "qwen4exp")
                throw std::runtime_error("ink_open_shared: Qwen4 models only");
        }
        auto sh = std::make_shared<Shared>(shared_context(dv));
        for (int i = 0; i < n; ++i) sh->qs.push_back(std::make_unique<sycl::queue>(ink::make_queue_in(sh->ctx, dv[i])));
        sh->lead = std::make_unique<ink::qwen4::Model>(*sh->qs[0], path);
        std::vector<std::unique_ptr<Handle>> hs;
        for (int i = 0; i < n; ++i) {
            auto h = std::make_unique<Handle>();
            h->shared = sh;
            h->q = *sh->qs[i];
            const ink::qwen4::Model * m = sh->lead.get();
            if (i > 0) {
                h->q4m = std::make_unique<ink::qwen4::Model>(h->q, path, 0, 1, sh->lead.get());
                m = h->q4m.get();
            }
            const int kb = kv_bits[i] == 8 || kv_bits[i] == 4 ? kv_bits[i] : 16;
            h->q4 = std::make_unique<ink::qwen4::Engine>(h->q, *m, n_ctx[i], prompt_chunk, kb);
            hs.push_back(std::move(h));
        }
        for (int i = 0; i < n; ++i) out[i] = hs[i].release();
        return n;
    });
}

// One card of several, each in a process of its own (server/card_worker.py): a card the driver lost cannot be used again
// by the process that lost it, but a new process can. The experts lie in memory the processes share: mem, ink_pool_bytes
// long, from the caller (page-aligned); filled: 0 for the first process, which loads them, 1 once that one is open.
// The process must see only its own card (ZE_AFFINITY_MASK). Returns a normal engine handle, or null (ink_error).
long long ink_pool_bytes(const char * path) {
    long long n = -1;
    guarded([&] {
        n = (long long) ink::qwen4::Model::pool_bytes(path);
        return 0;
    });
    return n;
}

void * ink_open_card(const char * path, int n_ctx, int prompt_chunk, int kv_bits, void * mem, long long bytes, int filled) {
    void * out = nullptr;
    guarded([&] {
        const std::vector<sycl::device> gpus = ink::level_zero_gpus();
        if (gpus.size() != 1) throw std::runtime_error("ink_open_card: the process must see one card (ZE_AFFINITY_MASK), it sees " +
                                                       std::to_string(gpus.size()));
        auto h = std::make_unique<Handle>();
        h->q = ink::make_queue();
        ink::qwen4::HostPool pool;
        pool.base = (uint8_t *) mem;
        pool.bytes = (size_t) bytes;
        pool.filled = filled != 0;
        h->q4m = std::make_unique<ink::qwen4::Model>(h->q, path, 0, 1, nullptr, &pool);
        // imported once loaded (writing imported memory is slow), weight by weight (the driver refuses one 13 GiB piece,
        // and a copy never crosses from one import into the next)
        h->imported = std::make_unique<Imported>(h->q.get_context());
        for (const auto & [p, n] : pool.parts) h->imported->add(p, n);
        h->q4 = std::make_unique<ink::qwen4::Engine>(h->q, *h->q4m, n_ctx, prompt_chunk, kv_bits == 8 || kv_bits == 4 ? kv_bits : 16);
        out = h.release();
        return 0;
    });
    return out;
}

void ink_close(void * hp) { delete (Handle *) hp; }

int ink_n_vocab(void * hp) {
    Handle * h = (Handle *) hp;
    return h->q4 ? h->q4->hp().n_vocab : h->eng->hp().n_vocab;
}
int ink_chunk(void * hp) {
    Handle * h = (Handle *) hp;
    return h->q4 ? h->q4->batch_cap() : h->eng->prefill_chunk();
}
// 0: Inkling 2 Mini, 1: Qwen4 (qwen4exp)
int ink_arch(void * hp) { return ((Handle *) hp)->q4 ? 1 : 0; }
// 1 while the engine can still serve; 0 once it has failed for good ("tensor parallel: a shard failed
// earlier; restart the engine": every later call throws). Lets a server exit non-zero, so its supervisor restarts it.
int ink_alive(void * hp) {
    auto * h = (Handle *) hp;
    if (!h) return -1;
    if (h->q4 && !h->q4->alive()) return 0;
    if (h->tp && h->tp->broken()) return 0;
    return 1;
}
// Qwen4: k greedy MTP draft tokens after `token` at `pos` (the token the next check starts with); returns k
int ink_mtp_draft(void * hp, int32_t token, int pos, int k, int32_t * out_toks) {
    return guarded([&] {
        Handle * h = (Handle *) hp;
        if (!h->q4 || !h->q4->has_mtp()) throw std::runtime_error("no MTP drafter in this model");
        const auto d = h->q4->draft(token, pos, k);
        for (size_t i = 0; i < d.size(); ++i) out_toks[i] = d[i];
        return (int) d.size();
    });
}
// free device memory now (MiB), the whole card's (other processes included)
int ink_free_mb(void * hp) { return (int) (ink::describe(((Handle *) hp)->q.get_device()).free_bytes >> 20); }
// the most tokens a check runs on the fast path (longer ones go through the prompt path, far slower)
int ink_max_check(void * hp) {
    Handle * h = (Handle *) hp;
    if (h && h->q4) return h->q4->spec_max();
    return h && h->eng ? h->eng->max_check() : ink::FastEngine::VFAST;  // 8 with CPU experts (offload)
}

// Speculative decoding: run n tokens (<= 16) from pos0, logits after each of them into logits[n][vocab]; then
// ink_commit(keep) to keep the first `keep` (decoding continues at pos0 + keep).
int ink_verify(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->verify(std::vector<int32_t>(toks, toks + n), pos0);
            if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
            return 0;
        }
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto & l = h->tp ? h->tp->verify(t, pos0) : h->eng->verify(t, pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_verify_argmax(void * hp, const int32_t * toks, int n, int pos0, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto out = h->q4->verify_argmax(std::vector<int32_t>(toks, toks + n), pos0);
            if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
            return 0;
        }
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto out = h->tp ? h->tp->verify_argmax(t, pos0) : h->eng->verify_argmax(t, pos0);
        if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
        return 0;
    });
}

// Early-exit logits (n_pass loop passes) for the token at pos, state left unchanged; then call ink_step.
int ink_draft(void * hp, int32_t token, int pos, int n_pass, float * logits) {
    return guarded([&] {
        if (((Handle *) hp)->tp) throw std::runtime_error("early-exit drafts are not supported with tensor parallel");
        if (((Handle *) hp)->q4) throw std::runtime_error("early-exit drafts are an Inkling feature");
        const auto & l = ((Handle *) hp)->eng->draft(token, pos, n_pass);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_commit(void * hp, int keep) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            h->q4->commit(keep);
            return 0;
        }
        if (h->tp) h->tp->commit(keep);
        else h->eng->commit(keep);
        return 0;
    });
}

int ink_dspark_open(void * hp, const char * path) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) throw std::runtime_error("DSpark is an Inkling drafter (Qwen4 drafts with its MTP block)");
        if (h->tp) throw std::runtime_error("DSpark is not supported with tensor parallel (copy drafting and DFlash2 are)");
        h->dspark_file = std::make_unique<ink::GgufFile>(path);
        h->dspark_model = std::make_unique<ink::DsparkModel>(h->q, *h->dspark_file, *h->model);
        h->dspark = std::make_unique<ink::DsparkEngine>(h->q, *h->model, *h->dspark_model,
                                                        h->eng->n_ctx(), h->eng->kv_bits());
        h->eng->enable_taps([d = h->dspark.get()](const float * feats, int cap, int n, int pos0, int) {
            d->inject(feats, cap, n, pos0);
        });
        for (const auto & [id, snap] : h->snaps)
            if (snap.pos == 0) h->dspark->save(h->dspark_snaps[id], 0);
        return 0;
    });
}

int ink_dspark_inject(void * hp, int n, int pos0) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->dspark) h->dspark->inject(h->eng->tap_feats(), h->eng->tap_cap(), n, pos0);
        return 0;
    });
}

int ink_dspark_draft_greedy(void * hp, int32_t last_tok, int pos0, int k, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_greedy(last_tok, pos0, k, out_toks);
        return 0;
    });
}

int ink_dspark_backbone(void * hp, int32_t last_tok, int pos0, int k) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_backbone(last_tok, pos0, k);
        return 0;
    });
}

int ink_dspark_markov_step(void * hp, int slot, int32_t prev_tok, float * out_logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        h->dspark->draft_markov_step(slot, prev_tok, out_logits);
        return 0;
    });
}

int ink_prefill(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->prefill(std::vector<int32_t>(toks, toks + n), pos0);
            if (logits) std::memcpy(logits, l.data(), (size_t) h->q4->hp().n_vocab * sizeof(float));
            return 0;
        }
        const std::vector<int> t(toks, toks + n);
        const auto & l = h->tp ? h->tp->prefill(t, pos0) : h->eng->prefill(t, pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_step(void * hp, int32_t tok, int pos, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->step(tok, pos);
            if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
            return 0;
        }
        CostTimer ct{h->dflash2.get(), 1, pos};
        const auto & l = h->tp ? h->tp->step(tok, pos) : h->eng->step(tok, pos);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
    });
}

int ink_step_argmax(void * hp, int32_t tok, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_argmax(tok, pos);
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_argmax(tok, pos) : h->eng->step_argmax(tok, pos);
    });
}

// GPU sampling (temperature only, full vocabulary): a decode step returning a sampled token, and a check of
// toks[1..n) as point-mass drafts returning the accepted count, with the next token in *next.
int ink_step_sample(void * hp, int32_t tok, int pos, float temp, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_sample(tok, pos, temp, seed);
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_sample(tok, pos, temp, seed) : h->eng->step_sample(tok, pos, temp, seed);
    });
}

int ink_verify_sample(void * hp, const int32_t * toks, int n, int pos0, float temp, uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto r = h->q4->verify_sample(std::vector<int32_t>(toks, toks + n), pos0, temp, seed);
            *next = r[1];
            return r[0];
        }
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto r = h->tp ? h->tp->verify_sample(t, pos0, temp, seed) : h->eng->verify_sample(t, pos0, temp, seed);
        *next = r[1];
        return r[0];
    });
}

// DFlash2 drafter (a folder with config.json + model.safetensors). Mutually exclusive with DSpark (one tap consumer).
int ink_dflash2_open(void * hp, const char * dir) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) throw std::runtime_error("DFlash2 is an Inkling drafter (Qwen4 drafts with its MTP block)");
        if (h->dspark) throw std::runtime_error("DFlash2 and DSpark cannot both be open");
        try {
            h->dflash2_model = std::make_unique<ink::Dflash2Model>(h->q, dir, *h->model);
            h->dflash2 = std::make_unique<ink::Dflash2Engine>(h->q, *h->model, *h->dflash2_model);
        } catch (...) {  // leave the engine as it was (no drafter), e.g. when it does not fit in VRAM
            h->dflash2.reset();
            h->dflash2_model.reset();
            throw;
        }
        const int hz = ink::dflash2_tap_horizon(h->dflash2->hp().window);
        h->eng->enable_taps([d = h->dflash2.get(), hz](const float * feats, int cap, int n, int pos0, int end) {
            if (pos0 + n + hz > end) d->inject(feats, cap, n, pos0);  // older chunks are outside its window
        }, hz);
        for (const auto & [id, snap] : h->snaps)
            if (snap.pos == 0) h->dflash2->save(h->dflash2_snaps[id], 0);
        return (int) (h->dflash2_model->weight_bytes >> 20);
    });
}

// the drafter's context: the target taps of the n tokens just committed at pos0.. (after ink_step / ink_commit)
int ink_dflash2_inject(void * hp, int n, int pos0) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->dflash2) {
            h->dflash2->note_kept(n - 1);  // n = accepted + 1 after a check of its draft
            h->dflash2->inject(h->eng->tap_feats(), h->eng->tap_cap(), n, pos0);
        }
        return 0;
    });
}

// Draft after last_tok (at pos) and choose how many to check (<= max_k): returns that count (0: decode normally)
// with the tokens in out_toks[0..7). out_conf (optional): the selector's confidence per slot.
// recent: the tokens at pos - n_recent .. pos - 1 (lets the engine reuse the rest of its previous draft).
int ink_dflash2_draft(void * hp, int32_t last_tok, int pos, int max_k, const int32_t * recent, int n_recent, int32_t * out_toks,
                      float * out_conf) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        const int avail = h->dflash2->next_draft(last_tok, pos, recent, n_recent, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), 7 * sizeof(float));
        const int k = avail > 0 ? h->dflash2->pick(std::min(max_k, avail), pos) : 0;
        if (avail > 0) h->dflash2->note_pick(k);
        return k;
    });
}

int ink_save(void * hp, int id, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            if (pos != (int) h->q4->restore_pos_probe()) throw std::runtime_error("qwen4: snapshots are taken at the end of the sequence");
            h->q4->save(id);
            return 0;
        }
        if (h->tp) {
            ink::TpEngine::Snapshot s;
            h->tp->save(s, pos);
            h->snaps[id] = std::move(s[0]);
            h->snaps1[id] = std::move(s[1]);
        } else {
            h->eng->save(h->snaps[id], pos);
        }
        if (h->dspark) h->dspark->save(h->dspark_snaps[id], pos);
        if (h->dflash2) h->dflash2->save(h->dflash2_snaps[id], pos);
        return 0;
    });
}

// returns the snapshot's position, or -1 when there is none with this id
int ink_restore(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return h->q4->restore(id);
        auto it = h->snaps.find(id);
        if (it == h->snaps.end() || it->second.pos < 0) return -1;
        if (h->tp) {
            ink::TpEngine::Snapshot s;  // the halves, moved in and back out (restore only reads them)
            s[0] = std::move(it->second);
            s[1] = std::move(h->snaps1[id]);
            try {
                h->tp->restore(s);
            } catch (...) {
                it->second = std::move(s[0]);
                h->snaps1[id] = std::move(s[1]);
                throw;
            }
            it->second = std::move(s[0]);
            h->snaps1[id] = std::move(s[1]);
        } else {
            h->eng->restore(it->second);
        }
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(id);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) h->dspark->restore(dit->second);
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(id);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2->restore(dit->second);
        }
        return it->second.pos;
    });
}

// dst = snapshot src plus the full-attention KV up to src's position (the whole conversation at that point)
int ink_stash(void * hp, int src, int dst) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            h->q4->stash(src, dst);
            return 0;
        }
        auto it = h->snaps.find(src);
        if (it == h->snaps.end() || it->second.pos < 0) return -1;
        if (h->tp) {
            ink::TpEngine::Snapshot sv, dv;
            sv[0] = std::move(it->second);
            sv[1] = std::move(h->snaps1[src]);
            try {
                h->tp->stash(dv, sv);
            } catch (...) {
                it->second = std::move(sv[0]);
                h->snaps1[src] = std::move(sv[1]);
                throw;
            }
            h->snaps[src] = std::move(sv[0]);
            h->snaps1[src] = std::move(sv[1]);
            h->snaps[dst] = std::move(dv[0]);
            h->snaps1[dst] = std::move(dv[1]);
        } else {
            ink::FastEngine::Snapshot tmp;
            h->eng->stash(tmp, it->second);
            h->snaps[dst] = std::move(tmp);
        }
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(src);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) {
                ink::DsparkEngine::Snapshot dtmp;
                h->dspark->stash(dtmp, dit->second);
                h->dspark_snaps[dst] = std::move(dtmp);
            }
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(src);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2_snaps[dst] = dit->second;  // rings only
        }
        return 0;
    });
}

// Session cache on disk (Qwen4; server/session_cache.py). ink_kv_layout fills out[8] = {format, attention layers,
// bytes of one token's K and V (all layers), bytes of one pooled indexer block (all layers), pool, bytes of the
// recurrent state blob, kv_bits, n_ctx}; -1 (ink_error) where there is no session cache (Inkling, tensor parallel).
int ink_kv_layout(void * hp, long long * out) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4) throw std::runtime_error("session cache: Qwen4 models only");
        int64_t o[8];
        h->q4->kv_layout(o);
        for (int i = 0; i < 8; ++i) out[i] = (long long) o[i];
        return 0;
    });
}
// the live sequence's K/V rows [p0, p1) and pooled blocks [b0, b1) to dst, [layer][K rows | V rows | pooled]
int ink_rows_read(void * hp, int p0, int p1, int b0, int b1, void * dst) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4) throw std::runtime_error("session cache: Qwen4 models only");
        h->q4->rows_read(p0, p1, b0, b1, dst);
        return 0;
    });
}
int ink_rows_write(void * hp, int p0, int p1, int b0, int b1, const void * src) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4) throw std::runtime_error("session cache: Qwen4 models only");
        h->q4->rows_write(p0, p1, b0, b1, src);
        return 0;
    });
}
// snapshot `id`'s recurrent state as one blob (ink_kv_layout out[5] bytes), and back into snapshot `id` with its tokens
int ink_state_save(void * hp, int id, void * dst) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4) throw std::runtime_error("session cache: Qwen4 models only");
        h->q4->state_save(id, dst);
        return 0;
    });
}
int ink_state_load(void * hp, int id, const int32_t * toks, int n, const void * src) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4) throw std::runtime_error("session cache: Qwen4 models only");
        h->q4->state_load(id, toks, n, src);
        return 0;
    });
}
// host RAM a stashed conversation takes per token (Qwen4; 0: the caller's own estimate, Inkling)
long long ink_stash_bytes_per_token(void * hp) {
    auto * h = (Handle *) hp;
    return h && h->q4 ? (long long) h->q4->stash_bytes_per_token() : 0;
}
int ink_drop(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            h->q4->drop(id);
            return 0;
        }
        h->snaps.erase(id);
        h->snaps1.erase(id);
        h->dspark_snaps.erase(id);
        h->dflash2_snaps.erase(id);
        return 0;
    });
}

}  // extern "C"
