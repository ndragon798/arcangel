// Qwen4-35B-A3B (GGUF architecture "qwen4exp"): its own model and engine, separate from the Inkling code. Shares only
// the GGUF reader, the device layer and the weight formats (quant.h). Architecture: docs/qwen4.md.
#pragma once

#include "device.h"
#include "gguf_file.h"
#include "tp.h"

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ink::qwen4 {

class CpuMoe;

struct Hp {
    int n_embd = 2048, n_layer = 40, n_vocab = 248320;
    int n_head = 16, n_head_kv = 2, head_dim = 256, rope_dims = 64;
    float rope_base = 1e7f, eps = 1e-6f;
    int n_expert = 256, n_used = 8, n_ff_exp = 512, n_ff_shexp = 512;
    int hc = 4, hc_rank = 256;
    int ssm_conv = 4, ssm_state = 128, ssm_groups = 16, ssm_heads = 32;  // k heads 16, v heads 32, head dim 128
    int idx_heads = 4, idx_dim = 128, idx_top_k = 2048, idx_pool = 4;
    int ple_layer = 1, ple_ngram = 3, ple_heads_per_ngram = 8, ple_conv = 4, ple_dim = 128;
    int32_t ple_eos = 248044;
    int draft_special0 = 0;  // the first control token id (the chat's special tokens, at the end of the vocabulary)
    uint64_t ple_mult[3] = {};
    uint32_t ple_off[16] = {}, ple_vocab[16] = {};
    bool recurrent[41] = {};
    bool has_mtp = false;
    int tp_n = 1, tp_i = 0;  // tensor parallel: shard tp_i of tp_n (the head and FF counts above are the shard's)
    int key_dim() const { return ssm_state * ssm_groups; }    // 2048
    int value_dim() const { return ssm_state * ssm_heads; }   // 4096
    int conv_ch() const { return 2 * key_dim() + value_dim(); }  // 8192
};

// A weight: its bytes (device or pinned host memory) and its ggml format. ne[0] is the input width.
struct Wt {
    uint32_t type = 0;
    uint32_t ktype = 0;  // the layout the kernels read: type, or a repacked R layout (quant.h) with planes aux / aux2
    int64_t ne[3] = {1, 1, 1};
    const uint8_t * p = nullptr;
    size_t row_bytes = 0;
    const uint8_t * aux = nullptr, * aux2 = nullptr;
    size_t arb = 0, arb2 = 0;
    bool ok() const { return p != nullptr; }
    const float * f32() const { return (const float *) p; }
};

struct Layer {
    Wt hc_attn_norm, hc_attn_down, hc_attn_up, hc_ffn_norm, hc_ffn_down, hc_ffn_up;
    // DeltaNet
    Wt qkv_gate, conv1d, dt_bias, ssm_a, beta_alpha, ssm_norm, ssm_out;
    // QSA
    Wt wq, wk, wv, wo, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm;
    // PLE (layer 1)
    Wt ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    // MoE
    Wt gate_inp, gate_exps, up_exps, down_exps, gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
    // MTP (block 40)
    Wt eh_proj, enorm, hnorm, head_norm, head_down, head_up;
};

// Host memory for the experts that the caller owns (shared memory mapped into several processes, one a card, so they hold
// one copy; ink_open_card). The weights lie in it in load order, each from a 4 KiB boundary. filled: an earlier process
// put them there already, so only their addresses are needed.
struct HostPool {
    uint8_t * base = nullptr;
    size_t bytes = 0, used = 0;
    bool filled = false;
    std::vector<std::pair<uint8_t *, size_t>> parts;  // one a weight
    static size_t padded(size_t n) { return (n + 4095) & ~(size_t) 4095; }
    uint8_t * take(size_t n) {
        if (used + padded(n) > bytes) return nullptr;
        uint8_t * p = base + used;
        used += padded(n);
        parts.push_back({p, padded(n)});
        return p;
    }
};

class Model {
public:
    // path: the first shard; the second (the n-gram table) is found next to it. tp_n > 1: tensor-parallel shard tp_i of
    // tp_n (its part of every split weight; qwen4.cpp Model::Model)
    // host_from: another (whole) model of the same file in the same SYCL context (one context holding both cards): this
    // one loads only its VRAM weights and reads the experts (pinned host memory) and the n-gram table through it, so
    // two engines on two cards hold one copy of them (ink_open_shared). It must outlive this model.
    Model(sycl::queue & q, const std::string & path, int tp_i = 0, int tp_n = 1, const Model * host_from = nullptr,
          HostPool * pool = nullptr);
    // the pool a whole model needs (0: not a Qwen4 file)
    static size_t pool_bytes(const std::string & path);
    ~Model();
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;

    Hp hp;
    Wt tok_embd, output, out_hc_norm, out_hc_down, out_hc_up;
    std::vector<Layer> layers;  // n_layer + 1 (MTP)
    // the n-gram table stays in the mapping of the second shard: [128 values, rows], IQ4_NL
    const uint8_t * ple_table = nullptr;
    uint32_t ple_type = 0;
    size_t ple_row_bytes = 0;
    uint64_t device_bytes = 0, host_bytes = 0;  // host_bytes: 0 with host_from (the experts are the other model's)
    const sycl::queue & queue() const { return q_; }

private:
    sycl::queue & q_;
    std::unique_ptr<GgufFile> f0_, f1_;
    std::vector<void *> allocs_;
};

// What the C API drives: one Engine, or tensor parallel over two cards (TpPair, qwen4_tp.h)
class Runner {
public:
    virtual ~Runner() = default;
    virtual const std::vector<float> & step(int32_t tok, int pos) = 0;
    virtual int32_t step_argmax(int32_t tok, int pos) = 0;
    virtual const std::vector<float> & prefill(const std::vector<int32_t> & toks, int pos0, bool all = false) = 0;
    virtual int batch_cap() const = 0;
    virtual const std::vector<float> & verify(const std::vector<int32_t> & toks, int pos0) = 0;
    virtual std::vector<int32_t> verify_argmax(const std::vector<int32_t> & toks, int pos0) = 0;
    virtual void commit(int keep) = 0;
    virtual std::vector<int32_t> draft(int32_t y, int pos, int k) = 0;
    virtual int32_t step_sample(int32_t tok, int pos, float temp, uint64_t seed) = 0;
    virtual std::array<int, 2> verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed) = 0;
    virtual int spec_max() const = 0;
    virtual bool has_mtp() const = 0;
    virtual void save(int id) = 0;
    virtual int restore(int id) = 0;
    virtual void drop(int id) = 0;
    // Conversation stashes (host RAM): snapshot src plus the K/V rows and indexer keys below its position, kept as dst;
    // restore(dst) then brings the whole conversation back whatever ran since. stash_bytes_per_token: what that costs.
    virtual void stash(int src, int dst) = 0;
    virtual size_t stash_bytes_per_token() const = 0;
    // Session cache on disk (server/session_cache.py): the layout a saved conversation must match (out[8], see
    // SESSION_FORMAT), the live sequence's K/V rows [p0, p1) and pooled indexer blocks [b0, b1) as one blob
    // ([attention layer][K rows | V rows | pooled blocks]) and back, and a snapshot's recurrent state as one blob and
    // back into snapshot `id` (with its tokens; restore(id) then makes it live over the rows written).
    virtual void kv_layout(int64_t * out) const { (void) out; throw std::runtime_error("qwen4: no session cache here"); }
    virtual void rows_read(int p0, int p1, int b0, int b1, void * dst) {
        (void) p0, (void) p1, (void) b0, (void) b1, (void) dst;
        throw std::runtime_error("qwen4: no session cache here");
    }
    virtual void rows_write(int p0, int p1, int b0, int b1, const void * src) {
        (void) p0, (void) p1, (void) b0, (void) b1, (void) src;
        throw std::runtime_error("qwen4: no session cache here");
    }
    virtual void state_save(int id, void * dst) { (void) id, (void) dst; throw std::runtime_error("qwen4: no session cache here"); }
    virtual void state_load(int id, const int32_t * toks, int n, const void * src) {
        (void) id, (void) toks, (void) n, (void) src;
        throw std::runtime_error("qwen4: no session cache here");
    }
    virtual int restore_pos_probe() const = 0;
    virtual const Hp & hp() const = 0;
    virtual void reset() = 0;
    // False once the engine is permanently broken and every later call throws (nothing a retry heals): a
    // single engine is always alive; TpPair turns false when one of its shards dies (src/qwen4_tp.h).
    virtual bool alive() const { return true; }
};

// Tensor parallel options of one shard's engine
struct TpOpts {
    uint64_t vram_cap = 0;  // plan with at most this much free VRAM (two shards on one card: half each); 0: no cap
    int cpu_threads = 0;    // CpuMoe threads (the shards share the CPU); 0: the default
};

// Single-sequence engine: decode one token at a time (the prompt runs through the same path for now).
class Engine : public Runner {
  public:
    void check_cache();  // developer aid: cached expert bytes against the host copies
public:
    // chunk: tokens a prompt chunk (0: Q4_CHUNK or 1024)
    // kv_bits: K/V cache 16 (f16), 8 or 4 (Q4_KV overrides)
    Engine(sycl::queue & q, const Model & m, int n_ctx, int chunk = 0, int kv_bits = 16, const TpOpts & tp = {});
    int kv_bits() const { return kv_bits_; }
    // tensor parallel: the link to the other shard's engine (set before the first pass; every pass then exchanges
    // the attention / DeltaNet and the MoE outputs with it, twice a layer)
    void set_link(TpLink * l);
    void prepare();  // the lazily allocated decode buffers, now (two shards on one card: before either decodes)
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // run token `tok` at position `pos` (positions must be consecutive from 0); returns the logits (host)
    const std::vector<float> & step(int32_t tok, int pos) override;
    // greedy: the argmax only (the fused path takes it on the GPU and copies no logits)
    int32_t step_argmax(int32_t tok, int pos) override;
    void reset() override;
    const Hp & hp() const override { return m_.hp; }

    // Several tokens at positions pos0, pos0 + 1, ... (pos0 = the tokens so far) through the batched path, in chunks of
    // up to batch_cap() tokens. all = false: returns the logits after the last token; true (n <= 16): [n][vocab].
    const std::vector<float> & prefill(const std::vector<int32_t> & toks, int pos0, bool all = false) override;
    int batch_cap() const override { return std::max(TB_, bs_big_.tb); }  // the prompt chunk (bs_big_ is declared below)

    // Speculative decoding with the MTP block (greedy). verify(): tokens[0..n) (n <= spec_max()) at pos0 through the
    // trunk, logits after every one ([n][vocab]); the recurrent state after each token is kept so commit(keep) can
    // go back to the state after the first `keep` tokens. draft(): from the next token y at position pos (the last
    // accepted trunk rows feed the MTP block, see mtp_rows), k greedy draft tokens.
    const std::vector<float> & verify(const std::vector<int32_t> & toks, int pos0) override;
    std::vector<int32_t> verify_argmax(const std::vector<int32_t> & toks, int pos0) override;
    void commit(int keep) override;
    std::vector<int32_t> draft(int32_t y, int pos, int k) override;
    // GPU sampling at temperature temp (full vocabulary; sample.h): a decode step returning a sampled token, and a
    // check of toks[1..n) as point-mass drafts returning {accepted, next token}
    int32_t step_sample(int32_t tok, int pos, float temp, uint64_t seed) override;
    std::array<int, 2> verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed) override;
    int spec_max() const override { return SPEC_MAX_; }
    bool has_mtp() const override { return m_.hp.has_mtp; }

    // Prompt-cache snapshots (host memory): the state that is not positional (DeltaNet state, convolution histories,
    // the MTP input) at the current end of the sequence. The K/V caches stay valid below it, so restoring a snapshot
    // taken at position p lets a prompt that shares the first p tokens continue from p. restore() returns p or -1.
    void save(int id) override;
    int restore(int id) override;
    void drop(int id) override { snaps_.erase(id); }
    void stash(int src, int dst) override;
    size_t stash_bytes_per_token() const override;
    // bump when the rows' or the state's layout changes (kv_rb, Snap members, their order)
    static constexpr int SESSION_FORMAT = 1;
    void kv_layout(int64_t * out) const override;
    void rows_read(int p0, int p1, int b0, int b1, void * dst) override;
    void rows_write(int p0, int p1, int b0, int b1, const void * src) override;
    void state_save(int id, void * dst) override;
    void state_load(int id, const int32_t * toks, int n, const void * src) override;
    int restore_pos_probe() const override { return (int) toks_.size(); }  // the tokens the engine has processed

    // debugging: called with (name-layer, device pointer, floats) at each reference tensor (after a wait)
    std::function<void(const std::string &, const float *, int64_t)> hook;

private:
    void emit(const std::string & name, int il, const float * p, int64_t n);
    void hc_mix(const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject, int il, const char * tag);
    void hc_combine(float * res, const float * out, const float * inject);
    void deltanet(int il, const float * x, float * out);
    void qsa(int il, const float * x, float * out, int pos);
    void moe(int il, const float * x, float * out);
    void ple(const float * res_in, float * res, int pos);
    // batched path (T tokens from pos0)
    void forward_b(const int32_t * toks, int T, int pos0, bool all);
    void hc_mix_b(int T, const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject);
    void hc_combine_b(int T, float * res, const float * out, const float * inject);
    void ple_b(int T, int pos0, float * res);
    void deltanet_b(int il, int T, const float * x, float * out);
    void qsa_b(int il, int T, int pos0, const float * x, float * out);
    void moe_b(int il, int T, const float * x, float * out);
    void attend(int il, int T, int pos0, const float * qf, float * att);
    void attend_dec(int il, int T, int pos0, const float * qf, float * att, int toff = 0);
    void attend_xmx(int il, int T, int pos0, const float * qf, float * att);
    void attend_sx(int il, int T, int pos0, const float * qf, float * att);
    float * att_part_ = nullptr;
    // QSA indexer: raw keys [n_ctx][idx_dim] and pooled block keys [n_ctx / pool][idx_dim] per attention layer; the
    // per-query key lists when the selection is on (some query sees more than top_k / pool complete blocks)
    void index_step(int il, int T, int pos0, const float * x, bool update = true);
    static constexpr int SEL_MAX = 2052;  // top_k + pool - 1, rounded
    static constexpr int SQ = 64;         // queries a scoring pass
    std::vector<float *> kraw_, kpl_;  // kraw_: a ring of kring_ positions
    int kring_ = 0;
    float * kr_tmp_ = nullptr;
    float * iq_ = nullptr, * isc_ = nullptr, * ic_ = nullptr;  // ic_: the indexer's head products (long prompts)
    int32_t * sel_ = nullptr, * sel_n_ = nullptr;
    bool sel_on_ = false;
    int TB_ = 0;
    // MTP: rows (token x_p, trunk residual h_{p-1}) at positions pos0..; out: its residual rows (m_res_) and, when
    // nlog > 0, the logits of the last nlog rows (host, mtp_logits_)
    void mtp_b(int R, int pos0, const int32_t * toks, const float * hin, int nlog);
    float * m_res_ = nullptr, * m_hin_ = nullptr, * pending_h_ = nullptr;  // pending_h_: trunk residual of the last processed position
    std::vector<float> mtp_logits_;
    int32_t * m_am_ = nullptr, * m_am_h_ = nullptr;  // the argmax of each of those rows (device, pinned host)
    int MR_ = 0;  // MTP rows a pass
    // verify snapshots (save_on_): DeltaNet state / conv history after each token of the batch but the last; PLE history
    int SPEC_MAX_ = 4;
    bool save_on_ = false;
    int last_T_ = 0, last_pos0_ = 0;
    std::vector<float *> ssm_save_, conv_save_;
    float * ple_save_ = nullptr;
    // after commit: the accepted rows' trunk residuals (b_res_ rows) still to be fed to the MTP block, see draft()
    int catch_n_ = 0;
    struct Snap {
        std::vector<float> ssm, conv, ple, pending;
        std::vector<int32_t> toks;
        // the indexer's raw keys of the incomplete last block (the ring overwrites them once the sequence runs on
        // kring_ positions): [attention layer][pool] rows of idx_dim
        std::vector<float> ktail;
        // stashes only (stash()): K then V rows [0, pos) of each attention layer, and its pooled keys [0, pos / pool).
        // Shared, so copying a Snap is cheap; never written after stash() fills them.
        std::shared_ptr<uint8_t[]> kv;
        std::shared_ptr<float[]> kp;
        bool full = false;
    };
    std::map<int, Snap> snaps_;

    // fused path (qwen4.cpp "Fused decode path"): T <= 4 tokens at pos0 (toks_ already holds them); logits of every token
    // into f_logits_ and their argmax into f_am_host_ (host)
    void fforward(int T, int pos0, bool copy_logits);
    void fple_rows(int pos0, int T);
    bool verify_logits_ = true;  // verify(): copy every token's logits (verify_argmax: only the argmax)
    struct FGraph;  // a recorded fused pass: segments split at the QSA layers' host-driven indexer steps
    void fbody(int T, int pos0, bool copy_logits, bool sel, FGraph * rec);
    std::map<int, std::shared_ptr<FGraph>> fgraphs_;
    float * f_lhost_ = nullptr, * f_res2_ = nullptr, * f_uw_ = nullptr;
    int32_t * f_nu_ = nullptr;
    int32_t * f_miss_ = nullptr;  // pinned logits of the last fused pass [FT][n_vocab]
    void fused_alloc();
    void ftest();  // Q4_FTEST: fused kernel throughput
    bool fused_ = false;
    float * f_res_ = nullptr, * f_xn_ = nullptr, * f_qd_ = nullptr, * f_qs_ = nullptr, * f_lo_a_ = nullptr, * f_lo_f_ = nullptr;
    float * f_mixed_ = nullptr, * f_out_ = nullptr, * f_qkvz_ = nullptr, * f_ba_ = nullptr, * f_cv_ = nullptr, * f_gb_ = nullptr;
    float * f_qf_ = nullptr, * f_kf_ = nullptr, * f_vf_ = nullptr, * f_kr_ = nullptr, * f_lg_ = nullptr, * f_wts_ = nullptr;
    float * f_sg_ = nullptr, * f_ad_ = nullptr, * f_as_ = nullptr, * f_sd_ = nullptr, * f_ss_ = nullptr, * f_emb_ = nullptr;
    float * f_key_ = nullptr, * f_val_ = nullptr, * f_nrm_ = nullptr, * f_logits_ = nullptr, * f_emb_host_ = nullptr;
    int8_t * f_q_ = nullptr, * f_aq_ = nullptr, * f_sq_ = nullptr;
    int32_t * f_ids_ = nullptr, * f_tok_ = nullptr, * f_pos_ = nullptr, * f_am_ = nullptr, * f_tok_host_ = nullptr, * f_pos_host_ = nullptr,
            * f_am_host_ = nullptr;
    const uint8_t ** f_ptr_ = nullptr;
    std::vector<float> f_logits_host_;
    float * b_res_ = nullptr, * b_xn_ = nullptr, * b_mixed_ = nullptr, * b_inj_ = nullptr, * b_lo_ = nullptr;
    float * b_a_ = nullptr, * b_b_ = nullptr, * b_c_ = nullptr, * b_d_ = nullptr, * b_out_ = nullptr, * b_logits_ = nullptr;
    int8_t * b_q_ = nullptr;
    float * b_qd_ = nullptr, * b_qs_ = nullptr;
    int32_t * b_ids_ = nullptr, * b_meta_ = nullptr, * b_meta_host_ = nullptr;
    float * b_wts_ = nullptr;
    const uint8_t ** b_ptr_ = nullptr, ** b_ptr_host_ = nullptr;
    std::vector<float> b_emb_host_;
    const float * ple_pre_ = nullptr;  // the current chunk's n-gram rows, read ahead (prefill)
    void ple_rows(int pos0, int T, std::vector<float> & out) const;

    sycl::queue & q_;
    const Model & m_;
    int n_ctx_;
    // tensor parallel
    TpOpts tp_;
    TpLink * link_ = nullptr;
    uint64_t tpx_n_ = 0, mb_n_ = 0;  // exchanges so far (ping-pong half), link mailbox count
    void xchg(float * buf, size_t n);  // buf (n floats) += the other shard's partial of it
    uint64_t free_vram() const;      // the device's free memory, at most tp_.vram_cap
    std::vector<void *> allocs_;
    std::vector<int32_t> toks_;  // the sequence so far (n-gram hashing)
    // state
    float * res_ = nullptr;      // [hc][n_embd]
    std::vector<float *> conv_;   // DeltaNet conv history [3][8192] per linear layer
    std::vector<float *> ssm_;    // DeltaNet state [32][128][128] per linear layer
    std::vector<uint8_t *> kc_, vc_;  // QSA K / V rows [n_ctx][2] per attention layer (kv_rb(kv_bits_) bytes a row)
    int kv_bits_ = 16;
    void kv_write(int il, int T, int pos0, const float * kf, const float * vf);
    float * ple_hist_ = nullptr;  // PLE conv history [9][8192]
    // scratch
    float * x_ = nullptr, * mixed_ = nullptr, * inject_ = nullptr, * lo_ = nullptr, * gate_ = nullptr, * xn_ = nullptr;
    float * t0_ = nullptr, * t1_ = nullptr, * t2_ = nullptr, * t3_ = nullptr, * out_ = nullptr, * logits_ = nullptr;
    int32_t * ids_ = nullptr;
    float * wts_ = nullptr;
    // hot-expert cache: per layer `slots_` experts in VRAM ([gate | up | down] each), the rest in pinned host memory
    struct ExpertSizes { size_t g = 0, u = 0, d = 0, total = 0; };
    std::vector<ExpertSizes> esz_;
    size_t max_expert_ = 0;
    int slots_ = 0, since_refresh_ = 0;
    long hits_ = 0, misses_ = 0;
    std::vector<uint8_t *> cache_;  // per layer: slots [0, S1_) of the hot-expert cache
    // Lending: slots [S1_, slots_) of every layer live in one region (cache2_[il] into it) that a long prompt borrows
    // for its scratch and expert staging (they sit idle during decode); the slots are emptied first, refilled by the
    // cache refresh / decode's admissions after the prompt. Without lending S1_ == slots_.
    std::vector<uint8_t *> cache2_;
    int S1_ = 0;
    bool lend_ = false, lent_ = false;
    uint8_t * lend_base_ = nullptr;
    uint8_t * bstage_big_ = nullptr;
    int bstage_big_n_ = 0;
    struct BScratch {
        float * res = nullptr, * xn = nullptr, * mixed = nullptr, * inj = nullptr, * lo = nullptr, * a = nullptr, * b = nullptr;
        float * c = nullptr, * d = nullptr, * out = nullptr, * qd = nullptr, * qs = nullptr, * wts = nullptr;
        int8_t * q = nullptr;
        int32_t * ids = nullptr, * meta = nullptr;
        const uint8_t ** ptr = nullptr;
        int tb = 0;
    };
    BScratch bs_small_, bs_big_;
    size_t scratch_bytes(int tb) const;
    BScratch carve_scratch(uint8_t * base, int tb) const;  // base: scratch_bytes(tb) of device memory
    void set_scratch(const BScratch & s);
    void lend_begin();
    void lend_end();
    uint8_t * slot_ptr(int il, int sl) const {
        return sl < S1_ ? cache_[il] + (size_t) sl * esz_[il].total : cache2_[il] + (size_t) (sl - S1_) * esz_[il].total;
    }
    std::vector<std::vector<int>> cmap_, slot_e_;
    std::vector<std::vector<double>> cnt_;
    uint8_t * stage_ = nullptr;
    int stage_n_ = 8;
    uint8_t * bstage_ = nullptr;  // prompt staging: a layer's uncached experts
    int bstage_n_ = 0;
    // prompt: the next layer's uncached experts stream in on a second (copy) queue
    std::unique_ptr<sycl::queue> cq_;
    bool pf_on_ = false;
    std::vector<std::vector<int>> pf_idx_;  // [buffer][expert] -> staging index, -1: cached / not streamed
    sycl::event pf_ev_[2];
    const uint8_t ** ptr_dev_ = nullptr;
    const uint8_t ** ptr_host_ = nullptr;
    int32_t * ids_host_ = nullptr;
    void load_slot(int il, int sl, int e);
    void upload_cmap();
    void route_small(int il, int T, const float * x, float * out);
    void moe_shared_b(int il, int T, const float * x, float * out);
    void moe_shared(int il, int T, const float * x, float * dst);
    float * shb_ = nullptr, * sh_t_ = nullptr;
    int32_t * cmap_dev_ = nullptr, * r_ids_ = nullptr;
    const uint8_t ** hptr_dev_ = nullptr, ** r_ptr_ = nullptr;
    uint32_t * cnt_dev_ = nullptr;
    float * r_wts_ = nullptr;
    std::vector<int32_t> cmap_host_;
    void refresh_cache(bool trunk = true);
    // device-managed hot-expert cache of the trunk layers (fused path): the top-k kernel admits every missed expert
    // into the slot of the lowest-scored expert not in use (decayed counts on the device), k_fill copies it in
    bool dcache_ = false, dcache_dirty_ = false;
    int nld_ = 0;  // the device-managed layers: the trunk's, and the MTP block's (index n_layer) unless Q4_MTP_HOSTCACHE
    std::unique_ptr<sycl::queue> cq2_;  // fused path: the second compute queue (expert copies beside the kernels)
    int32_t * slote_dev_ = nullptr, * jobs_dev_ = nullptr, * f_ctr_ = nullptr;
    const uint8_t ** f_csrc_ = nullptr;
    float * score_dev_ = nullptr;
    void fill_layer(int il, int T);  // k_fill of the copy jobs k_ftopk2 left for layer il
    void pull_cache();  // device -> host (cmap_, slot_e_, cnt_) of the trunk layers
    void push_cache();  // host -> device
    // CPU mode (Q4_CPU, on by default with the K-quant experts): a pass's missing experts computed by the CPU (CpuMoe)
    // beside the GPU's cached ones; their cache slots filled afterwards on cq2_ (per-layer job lists), each layer's
    // fill finished before that layer's next top-k
    std::shared_ptr<CpuMoe> cpu_;
    int32_t * cpuj_host_ = nullptr, * jobsl_dev_ = nullptr;
    float * cxf_host_ = nullptr, * cy_host_ = nullptr;
    std::vector<sycl::event> fill_ev_;
    std::vector<char> fill_pend_;
    int32_t cpu_seq_ = 0;
    float * smp_lse_ = nullptr, * smp_tv_ = nullptr;
    int32_t * smp_ti_ = nullptr, * smp_io_ = nullptr;
    void ensure_sampler();
    std::unique_ptr<sycl::queue> fq_;  // CPU mode: the cache fills (copy engine)

    // deferred handoff (the trunk pass): layer il's add kernel queued behind a host event, the host computes il's
    // experts only after queuing layer il + 1's kernels up to its MoE, so the GPU goes on without waiting for them
    std::unique_ptr<HostEvents> hev_;
    bool cpu_defer_ = false;
    int cpu_pend_ = -1, cpu_pend_T_ = 0, cpu_pend_seq_ = 0, cpu_pend_sig_ = 0, hev_i_ = 0;
    sycl::event cpu_pend_rev_;
    void cpu_flush();  // the pending layer's CPU part (spin, compute, signal, fills)
    void cpu_host(int il, int T, int seq, const sycl::event * rev, int sig = -1);
    void fused_moe(int il, int T, int pos0, FGraph * rec, const std::function<void(const char *)> & MK);
    void drain_fills();  // every pending fill done (before the host reads or changes the cache)
    std::vector<float> logits_host_;
};

}  // namespace ink::qwen4
