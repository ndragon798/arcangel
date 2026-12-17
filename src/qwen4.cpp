// Qwen4-35B-A3B: model loading and a straightforward engine (correctness first). docs/qwen4.md.
#include "qwen4.h"
#include "qwen4_cpu.h"
#include "sample.h"

#include "device.h"
#include "kernels.h"
#include "model.h"
#include "quant.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <immintrin.h>
#include <sys/mman.h>
#include <chrono>
#include <future>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ink::qwen4 {

namespace {

constexpr int SG = 16;
constexpr int WG = 256;
constexpr int FT = 4;  // tokens a fused decode / verify pass (compile-time variants 1, 2, 4; FT = 8 measured slower in the server)

// Expert matrices repacked at load (lossless, same bytes): per matrix of R rows, planes of every row's blocks so a
// lane's reads are aligned and neighbouring lanes read neighbouring bytes.
//   IQ3_XXSR: [grid indices: R x nb x 8][sign/scale words: R x nb x 4][d: R x nsb x 2]
//   IQ3_SR:   [grid indices: R x nb x 8][signs: R x nb x 4][qh[8] scales[4] d: R x nsb x 14]
//   IQ4_XSR:  [nibbles: R x nb x 16][d, scales_h, scales_l[4]: R x nsb x 8]
// (nb: 32-value blocks a row, nsb: 256-value superblocks a row)
constexpr uint32_t IQ3_XXSR = 2018, IQ3_SR = 2021, IQ4_XSR = 2023;
// K-quant experts (Q4_K_XL) in the same way, the file's bytes:
//   Q4_KE: [nibbles: R x nb x 16 (byte k: values k, 16 + k)][d, dmin, scales[12]: R x nsb x 16]
//   Q5_KE: [nibbles as Q4_KE][high bits: R x nb x 4 (bit i: value i)][d, dmin, scales[12]: R x nsb x 16]
//   Q6_KE: as Q6_KP below, per expert matrix: [ql: R x nsb x 128][qh: R x nsb x 64][scales[16], d: R x nsb x 18]
constexpr uint32_t Q4_KE = 2032, Q5_KE = 2033, Q6_KE = 2034;
// Q6_K in planes (lossless, the file's bytes): [ql: R x nsb x 128][qh: R x nsb x 64][per superblock: scales[16], d]
constexpr uint32_t Q6_KP = 2014;

// K/V cache rows (one key's 256 values of one KV head): f16 (512 bytes); 8-bit: 256 int8 + 8 f16 scales (a scale per
// 32 values, symmetric, amax / 127), 272 bytes; 4-bit: 128 bytes of nibbles (q + 8, value d even in the low nibble) + 8
// f16 scales (amax / 7), 144 bytes. Rows stay 16-byte aligned.
inline constexpr size_t kv_rb(int bits) { return bits == 16 ? 512 : bits == 8 ? 272 : 144; }
inline float kv_get(const uint8_t * row, int bits, int d) {
    if (bits == 16) return (float) ((const sycl::half *) row)[d];
    if (bits == 8) return (float) (int8_t) row[d] * (float) ((const sycl::half *) (row + 256))[d / 32];
    const int q = ((row[d / 2] >> (4 * (d & 1))) & 0xF) - 8;
    return (float) q * (float) ((const sycl::half *) (row + 128))[d / 32];
}
// values d0 .. d0 + 15 (d0 a multiple of 16)
inline void kv_get16(const uint8_t * row, int bits, int d0, float * o) {
    if (bits == 16) {
        const sycl::half * kr = (const sycl::half *) row + d0;
        const sycl::vec<sycl::half, 8> a0 = *(const sycl::vec<sycl::half, 8> *) kr, a1 = *(const sycl::vec<sycl::half, 8> *) (kr + 8);
        for (int e = 0; e < 8; ++e) {
            o[e] = (float) a0[e];
            o[8 + e] = (float) a1[e];
        }
    } else if (bits == 8) {
        const sycl::vec<int8_t, 16> q = *(const sycl::vec<int8_t, 16> *) (row + d0);
        const float sc = (float) ((const sycl::half *) (row + 256))[d0 / 32];
        for (int e = 0; e < 16; ++e) o[e] = (float) q[e] * sc;
    } else {
        const sycl::vec<uint8_t, 8> q = *(const sycl::vec<uint8_t, 8> *) (row + d0 / 2);
        const float sc = (float) ((const sycl::half *) (row + 128))[d0 / 32];
        for (int e = 0; e < 8; ++e) {
            o[2 * e] = (float) ((int) (q[e] & 0xF) - 8) * sc;
            o[2 * e + 1] = (float) ((int) (q[e] >> 4) - 8) * sc;
        }
    }
}
// store a row: work-item l of a 256-wide work-group holds value d = l; tmp: 256 floats of local memory. Every
// work-item of the group must call it (barriers when quantized).
inline void kv_put(const sycl::nd_item<1> & it, float * tmp, float v, int l, uint8_t * row, int bits) {
    if (bits == 16) {
        ((sycl::half *) row)[l] = (sycl::half) v;
        return;
    }
    tmp[l] = v;
    sycl::group_barrier(it.get_group());
    const int b = l / 32;
    float am = 0.0f;
    for (int j = 0; j < 32; ++j) am = sycl::fmax(am, sycl::fabs(tmp[b * 32 + j]));
    const float d = am / (bits == 8 ? 127.0f : 7.0f), id = d > 0.0f ? 1.0f / d : 0.0f;
    if (bits == 8) {
        row[l] = (uint8_t) (int8_t) sycl::round(v * id);
    } else if ((l & 1) == 0) {
        const int q0 = sycl::clamp((int) sycl::round(v * id), -8, 7) + 8, q1 = sycl::clamp((int) sycl::round(tmp[l + 1] * id), -8, 7) + 8;
        row[l / 2] = (uint8_t) (q0 | (q1 << 4));
    }
    if ((l & 31) == 0) ((sycl::half *) (row + (bits == 8 ? 256 : 128)))[b] = (sycl::half) d;
    sycl::group_barrier(it.get_group());
}

// the fused decode / verify path (default; Q4_FAST=0: the per-op path, which the layer-by-layer reference test hooks)
bool fused_on() {
    const char * e = getenv("Q4_FAST");
    return !e || atoi(e) != 0;
}

const GgufTensor & need(const GgufFile & f, const std::string & n) {
    const GgufTensor * t = f.tensor(n);
    if (!t) throw std::runtime_error("qwen4: missing tensor " + n);
    return *t;
}

size_t row_bytes_of(uint32_t type, int64_t ne0) {
    const q::BlockShape bs = q::shape(type);
    if (!bs.elems) throw std::runtime_error("qwen4: unsupported weight format " + std::to_string(type));
    return (size_t) (ne0 / bs.elems) * bs.bytes;
}

// y[r] = alpha * w_r . x for r < rows (w rows of `cols` values in format T); with eid, rows of expert eid[r / rows_e]
// (row r % rows_e) and x of that slot (x + slot * xs)
template <uint32_t T>
void k_mv(sycl::queue & q, const uint8_t * w, size_t rb, int cols, int rows, const float * x, float * y, float alpha,
          const int32_t * eid = nullptr, int rows_e = 0, size_t xs = 0, size_t estride = 0, const uint8_t * const * ebase = nullptr) {
    constexpr q::BlockShape bs = q::shape(T);
    const size_t groups = ((size_t) rows + WG / SG - 1) / (WG / SG);
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int r = (int) (it.get_group(0) * (WG / SG) + sg.get_group_id()[0]);
        if (r >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const uint8_t * row;
        const float * xr = x;
        if (ebase) {
            const int slot = r / rows_e;
            row = ebase[slot] + (size_t) (r % rows_e) * rb;
            xr = x + (size_t) slot * xs;
        } else if (eid) {
            const int slot = r / rows_e;
            row = w + (size_t) eid[slot] * estride + (size_t) (r % rows_e) * rb;
            xr = x + (size_t) slot * xs;
        } else {
            row = w + (size_t) r * rb;
        }
        float acc = 0.0f;
        if constexpr (bs.elems == 1) {
            if (cols % (SG * 8) == 0) {  // 16-byte loads: 4 floats or 8 halves a lane a step
                if constexpr (T == q::F32) {
                    for (int c = lane * 4; c < cols; c += SG * 4) {
                        const sycl::float4 wv = *(const sycl::float4 *) (row + (size_t) c * 4);
                        const sycl::float4 xv = *(const sycl::float4 *) (xr + c);
                        acc += wv[0] * xv[0] + wv[1] * xv[1] + wv[2] * xv[2] + wv[3] * xv[3];
                    }
                } else {
                    for (int c = lane * 8; c < cols; c += SG * 8) {
                        const sycl::uint4 wv = *(const sycl::uint4 *) (row + (size_t) c * 2);
                        const sycl::float4 x0 = *(const sycl::float4 *) (xr + c), x1 = *(const sycl::float4 *) (xr + c + 4);
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t u = wv[k];
                            float a, b;
                            if constexpr (T == q::F16) {
                                a = (float) sycl::bit_cast<sycl::half>((uint16_t) (u & 0xFFFF));
                                b = (float) sycl::bit_cast<sycl::half>((uint16_t) (u >> 16));
                            } else {
                                a = sycl::bit_cast<float>(u << 16);
                                b = sycl::bit_cast<float>(u & 0xFFFF0000u);
                            }
                            const float xa = k < 2 ? x0[2 * k] : x1[2 * k - 4], xb = k < 2 ? x0[2 * k + 1] : x1[2 * k - 3];
                            acc += a * xa + b * xb;
                        }
                    }
                }
            } else {
                for (int c = lane; c < cols; c += SG) {
                    const uint8_t * p = row + (size_t) c * bs.bytes;
                    const float v = T == q::F32 ? sycl::bit_cast<float>(q::rd32(p)) : T == q::F16 ? q::f16(p) : q::bf16(p);
                    acc += v * xr[c];
                }
            }
        } else {
            const q::Tabs tb;
            for (int c = lane; c < cols / 32; c += SG) {
                const int e0 = c * 32;
                q::decode32f(T, row + (size_t) (e0 / bs.elems) * bs.bytes, (e0 % bs.elems) / 32,
                             [&](int j, float v) { acc += v * xr[e0 + j]; }, tb);
            }
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[r] = alpha * acc;
    });
}

template <typename F> void dispatch(uint32_t type, F && f) {
    switch (type) {
        case q::F32: f(std::integral_constant<uint32_t, q::F32>{}); break;
        case q::F16: f(std::integral_constant<uint32_t, q::F16>{}); break;
        case q::BF16: f(std::integral_constant<uint32_t, q::BF16>{}); break;
        case q::Q8_0: f(std::integral_constant<uint32_t, q::Q8_0>{}); break;
        case q::Q4_K: f(std::integral_constant<uint32_t, q::Q4_K>{}); break;
        case q::Q5_K: f(std::integral_constant<uint32_t, q::Q5_K>{}); break;
        case q::Q6_K: f(std::integral_constant<uint32_t, q::Q6_K>{}); break;
        case q::IQ3_XXS: f(std::integral_constant<uint32_t, q::IQ3_XXS>{}); break;
        case q::IQ3_S: f(std::integral_constant<uint32_t, q::IQ3_S>{}); break;
        case q::IQ4_XS: f(std::integral_constant<uint32_t, q::IQ4_XS>{}); break;
        case q::IQ4_NL: f(std::integral_constant<uint32_t, q::IQ4_NL>{}); break;
        default: throw std::runtime_error("qwen4: no kernel for weight format " + std::to_string(type));
    }
}

// llama.cpp's CPU matmuls round the activations to the weight format's dot type first (Q8_0 for Q8_0 / IQ4_NL weights,
// Q8_K for the K and IQ formats, bf16 / f16 for those weights); the reference engine does the same so it can be compared
// value for value (the fast kernels quantize activations to int8 anyway)
struct Q8 {
    int8_t * q = nullptr;
    float * d = nullptr, * s = nullptr;
};

// Scratch of the free functions below (mv's int8 activations, act_round's rounded activations, mm_lib's f16 copies),
// one set per queue: two engines in one process (tensor parallel, a shard per card or both on one) each have their
// own. Allocated on first use; qscratch_free (the engine's destructor) frees its queue's set.
struct QScratch {
    Q8 q8;
    float * actq = nullptr;
    sycl::half * dqw = nullptr, * dqx = nullptr;
    size_t dqw_n = 0, dqx_n = 0;
};
std::mutex g_qs_mu;
std::unordered_map<sycl::queue, QScratch> g_qs;
QScratch & qscratch(sycl::queue & q) {
    std::lock_guard<std::mutex> lk(g_qs_mu);
    QScratch & s = g_qs[q];
    if (!s.q8.q) {
        s.q8.q = sycl::malloc_device<int8_t>(16384, q);
        s.q8.d = sycl::malloc_device<float>(512, q);
        s.q8.s = sycl::malloc_device<float>(512, q);
        s.actq = sycl::malloc_device<float>(16384, q);
        if (!s.q8.q || !s.q8.d || !s.q8.s || !s.actq) throw std::runtime_error("qwen4: scratch allocation failed");
    }
    return s;
}
void qscratch_free(sycl::queue & q) {
    std::lock_guard<std::mutex> lk(g_qs_mu);
    auto it = g_qs.find(q);
    if (it == g_qs.end()) return;
    q.wait();
    QScratch & s = it->second;
    for (void * p : {(void *) s.q8.q, (void *) s.q8.d, (void *) s.q8.s, (void *) s.actq, (void *) s.dqw, (void *) s.dqx})
        if (p) sycl::free(p, q);
    g_qs.erase(it);
}
double g_wait_ms = 0.0;  // host time spent waiting for the GPU in decode (Q4_HOSTPROF)  // scratch for the rounded activations (16384 floats)

const float * act_round(sycl::queue & q, uint32_t wtype, const float * x, int n) {
    int mode;  // 0 none, 1 Q8_0, 2 Q8_K, 3 bf16, 4 f16
    switch (wtype) {
        case q::Q8_0: case q::IQ4_NL: mode = 1; break;
        case q::Q4_K: case q::Q5_K: case q::Q6_K: case q::IQ3_XXS: case q::IQ3_S: case q::IQ4_XS: mode = 2; break;
        case q::BF16: mode = 3; break;
        case q::F16: mode = 4; break;
        default: return x;
    }
    if (getenv("Q4_NO_ACTQ")) return x;
    float * y = qscratch(q).actq;
    if (mode >= 3) {
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            if (mode == 3) {
                const uint32_t b = sycl::bit_cast<uint32_t>(x[i]);
                const uint32_t r = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;  // round to nearest even
                y[i] = sycl::bit_cast<float>(r);
            } else {
                y[i] = (float) (sycl::half) x[i];
            }
        });
        return y;
    }
    const int B = mode == 1 ? 32 : 256;
    q.parallel_for(sycl::range<1>(n / B), [=](sycl::id<1> bi) {
        const float * xb = x + (size_t) bi[0] * B;
        float * yb = y + (size_t) bi[0] * B;
        if (mode == 1) {
            float amax = 0.0f;
            for (int j = 0; j < B; ++j) amax = sycl::fmax(amax, sycl::fabs(xb[j]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const float dh = (float) (sycl::half) d;  // stored as f16
            for (int j = 0; j < B; ++j) yb[j] = sycl::round(xb[j] * id) * dh;
        } else {
            float amax = 0.0f, mx = 0.0f;
            for (int j = 0; j < B; ++j)
                if (sycl::fabs(xb[j]) > amax) {
                    amax = sycl::fabs(xb[j]);
                    mx = xb[j];
                }
            if (amax == 0.0f) {
                for (int j = 0; j < B; ++j) yb[j] = 0.0f;
                return;
            }
            const float iscale = -127.0f / mx;
            for (int j = 0; j < B; ++j) {
                float v = sycl::rint(iscale * xb[j]);
                v = sycl::fmin(v, 127.0f);
                yb[j] = v / iscale;
            }
        }
    });
    return y;
}

inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float silu(float x) { return x * sigm(x); }

// ---------------------------------------------------------------------------------------------------------------
// int8-activation (DP4A) matrix-vector products: the activation quantized per 32 values (q8_1 style: int8, scale,
// float sum), the weights in a repacked R layout (dense) or their file layout (experts: IQ3_XXS, IQ3_S, IQ4_XS)

bool is_q8(uint32_t kt) {
    return kt == Q4_KE || kt == Q5_KE || kt == Q6_KE || kt == Q6_KP || kt == q::Q5_K || kt == q::Q6_K || kt == IQ3_XXSR || kt == IQ3_SR || kt == IQ4_XSR || kt == q::Q4_K || kt == q::Q8_0R || kt == q::Q4_KR || kt == q::Q5_KR || kt == q::Q6_KR || kt == q::IQ3_XXS || kt == q::IQ3_S ||
           kt == q::IQ4_XS;
}

void quant_x(sycl::queue & q, const float * x, int n, const Q8 & o) {
    const int nblk = n / 32;
    int8_t * xq = o.q;
    float * xd = o.d, * xs = o.s;
    q.parallel_for(sycl::nd_range<1>((size_t) (nblk + 15) / 16 * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int b = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]);
        if (b >= nblk) return;
        const int lane = (int) sg.get_local_id()[0];
        const float v0 = x[32 * b + 2 * lane], v1 = x[32 * b + 2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float sum = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        xq[32 * b + 2 * lane] = (int8_t) sycl::round(v0 * id);
        xq[32 * b + 2 * lane + 1] = (int8_t) sycl::round(v1 * id);
        if (lane == 0) {
            xd[b] = d;
            xs[b] = sum;
        }
    });
}

// codebooks in local memory
struct Cb {
    const uint32_t * g3xxs;
    const uint32_t * g3s;
};

// row r of an expert matrix [rows_e x cols] that starts at `base` (its planes for the repacked formats)
template <uint32_t T> inline RowRef exp_row(const uint8_t * base, int r, int rows_e, int cols, size_t rb) {
    const size_t nb = cols / 32, nsb = cols / 256;
    if constexpr (T == IQ3_XXSR) {
        return {base + (size_t) r * nb * 8, base + (size_t) rows_e * nb * 8 + (size_t) r * nb * 4,
                base + (size_t) rows_e * nb * 12 + (size_t) r * nsb * 2};
    } else if constexpr (T == IQ3_SR) {
        return {base + (size_t) r * nb * 8, base + (size_t) rows_e * nb * 8 + (size_t) r * nb * 4,
                base + (size_t) rows_e * nb * 12 + (size_t) r * nsb * 14};
    } else if constexpr (T == IQ4_XSR) {
        return {base + (size_t) r * nb * 16, base + (size_t) rows_e * nb * 16 + (size_t) r * nsb * 8, nullptr};
    } else if constexpr (T == Q4_KE) {
        return {base + (size_t) r * nb * 16, base + (size_t) rows_e * nb * 16 + (size_t) r * nsb * 16, nullptr};
    } else if constexpr (T == Q5_KE) {
        return {base + (size_t) r * nb * 16, base + (size_t) rows_e * nb * 16 + (size_t) r * nb * 4,
                base + (size_t) rows_e * nb * 20 + (size_t) r * nsb * 16};
    } else if constexpr (T == Q6_KE) {
        return {base + (size_t) r * nsb * 128, base + (size_t) rows_e * nsb * 128 + (size_t) r * nsb * 64,
                base + (size_t) rows_e * nsb * 192 + (size_t) r * nsb * 18};
    } else {
        return {base + (size_t) r * rb, nullptr, nullptr};
    }
}

struct BlkW {
    int32_t w[8];
    float s0, s1, mn;  // dot = xd * (s0 * isum(w0..3) + s1 * isum(w4..7)) - mn * xs
};

template <uint32_t T, bool SGN = false> inline BlkW load_blk(const RowRef rr, int ib, const Cb & cb) {
    BlkW o;
    o.mn = 0.0f;
    if constexpr (T == q::Q8_0R) {
        const sycl::int4 * wv = (const sycl::int4 *) (rr.p + 32 * ib);
        const sycl::int4 a = wv[0], b = wv[1];
        for (int k = 0; k < 4; ++k) {
            o.w[k] = a[k];
            o.w[4 + k] = b[k];
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) (rr.a + 2 * ib));
    } else if constexpr (T == q::Q4_KR) {
        const int b = ib / 8, j = ib % 8, g = j / 2, sh = (j & 1) ? 4 : 0;
        const uint32_t * wp = (const uint32_t *) (rr.p + b * 128 + g * 32);
        const uint16_t sm = *(const uint16_t *) (rr.a + ib * 2);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + b * 4);
        for (int k = 0; k < 8; ++k) o.w[k] = (int32_t) ((wp[k] >> sh) & 0x0F0F0F0Fu);
        o.s0 = o.s1 = h2f_bits((uint16_t) (dd & 0xFFFFu)) * (float) (sm & 0xFFu);
        o.mn = h2f_bits((uint16_t) (dd >> 16)) * (float) (sm >> 8);
    } else if constexpr (T == q::Q5_KR) {
        const uint32_t * wp = (const uint32_t *) (rr.p + 16 * ib);
        const uint32_t qh = *(const uint32_t *) (rr.a + 8 * ib);
        const uint16_t sm = *(const uint16_t *) (rr.a + 8 * ib + 4);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + (ib / 8) * 4);
        for (int k = 0; k < 4; ++k) {
            o.w[k] = (int32_t) ((wp[k] & 0x0F0F0F0Fu) | hi16x4((qh >> (4 * k)) & 0xFu));
            o.w[4 + k] = (int32_t) (((wp[k] >> 4) & 0x0F0F0F0Fu) | hi16x4((qh >> (16 + 4 * k)) & 0xFu));
        }
        o.s0 = o.s1 = h2f_bits((uint16_t) (dd & 0xFFFFu)) * (float) (sm & 0xFFu);
        o.mn = h2f_bits((uint16_t) (dd >> 16)) * (float) (sm >> 8);
    } else if constexpr (T == q::Q6_KR) {
        const sycl::int4 * wv = (const sycl::int4 *) (rr.p + 32 * ib);
        const sycl::int4 a = wv[0], b = wv[1];
        for (int k = 0; k < 4; ++k) {
            o.w[k] = a[k];
            o.w[4 + k] = b[k];
        }
        const float d = h2f_bits(*(const uint16_t *) (rr.a2 + (ib / 8) * 2));
        o.s0 = d * (float) (int8_t) rr.a[2 * ib];
        o.s1 = d * (float) (int8_t) rr.a[2 * ib + 1];
    } else if constexpr (T == Q4_KE) {
        const sycl::uint4 qv = *(const sycl::uint4 *) (rr.p + 16 * ib);
        for (int k = 0; k < 4; ++k) {
            o.w[k] = (int32_t) (qv[k] & 0x0F0F0F0Fu);
            o.w[4 + k] = (int32_t) ((qv[k] >> 4) & 0x0F0F0F0Fu);
        }
        const uint8_t * hd = rr.a + (ib / 8) * 16;
#ifdef Q4_KE_CONSTSC  // timing experiment only (wrong output)
        o.s0 = o.s1 = 0.01f;
        o.mn = 0.001f;
        (void) hd;
#else
        uint8_t sc, m;
        q::scale_min_k4(ib % 8, hd + 4, sc, m);
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) hd) * (float) sc;
        o.mn = h2f_bits(*(const uint16_t *) (hd + 2)) * (float) m;
#endif
    } else if constexpr (T == Q5_KE) {
        const sycl::uint4 qv = *(const sycl::uint4 *) (rr.p + 16 * ib);
        const uint32_t qh = *(const uint32_t *) (rr.a + 4 * ib);
        for (int k = 0; k < 4; ++k) {
            o.w[k] = (int32_t) ((qv[k] & 0x0F0F0F0Fu) | hi16x4((qh >> (4 * k)) & 0xFu));
            o.w[4 + k] = (int32_t) (((qv[k] >> 4) & 0x0F0F0F0Fu) | hi16x4((qh >> (16 + 4 * k)) & 0xFu));
        }
        const uint8_t * hd = rr.a2 + (ib / 8) * 16;
        uint8_t sc, m;
        q::scale_min_k4(ib % 8, hd + 4, sc, m);
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) hd) * (float) sc;
        o.mn = h2f_bits(*(const uint16_t *) (hd + 2)) * (float) m;
    } else if constexpr (T == Q6_KP || T == Q6_KE) {
        const int sb = ib / 8, j = ib % 8, n = j / 4, qq = j % 4, sh = (qq >> 1) * 4;
        const sycl::uint4 * lp = (const sycl::uint4 *) (rr.p + sb * 128 + n * 64 + (qq & 1) * 32);
        const sycl::uint4 * hp = (const sycl::uint4 *) (rr.a + sb * 64 + n * 32);
        const sycl::uint4 l0 = lp[0], l1 = lp[1], h0 = hp[0], h1 = hp[1];
        for (int k = 0; k < 8; ++k) {
            const uint32_t lw = k < 4 ? l0[k] : l1[k - 4], hw = k < 4 ? h0[k] : h1[k - 4];
            const uint32_t qv = ((lw >> sh) & 0x0F0F0F0Fu) | (((hw >> (2 * qq)) & 0x03030303u) << 4);
            o.w[k] = (int32_t) ((((qv | 0x80808080u) - 0x20202020u)) ^ 0x80808080u);  // q - 32 a byte, no borrows
        }
        const uint8_t * ms = rr.a2 + sb * 18;
        const float d = h2f_bits(*(const uint16_t *) (ms + 16));
        o.s0 = d * (float) (int8_t) ms[n * 8 + qq * 2];
        o.s1 = d * (float) (int8_t) ms[n * 8 + qq * 2 + 1];
    } else if constexpr (T == q::IQ3_XXS) {
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 98;
        const int c = ib % 8;
        const uint8_t * qs = b + 2 + 8 * c;
        const uint32_t a = (uint32_t) *(const uint16_t *) (b + 66 + 4 * c) | ((uint32_t) *(const uint16_t *) (b + 68 + 4 * c) << 16);
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = q::ksign8((a >> (7 * l)) & 127);
            o.w[2 * l] = signed4(cb.g3xxs[qs[2 * l]], byte_mask4(signs & 0xF));
            o.w[2 * l + 1] = signed4(cb.g3xxs[qs[2 * l + 1]], byte_mask4(signs >> 4));
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) b) * (0.5f + (float) (a >> 28)) * 0.5f;
    } else if constexpr (T == q::IQ3_S) {
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 110;
        const int c = ib % 8;
        const uint8_t * qs = b + 2 + 8 * c;
        const uint32_t qh = b[66 + c];
        const uint8_t * sg = b + 74 + 4 * c;
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = sg[l];
            o.w[2 * l] = signed4(cb.g3s[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], byte_mask4(signs & 0xF));
            o.w[2 * l + 1] = signed4(cb.g3s[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)], byte_mask4(signs >> 4));
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) b) * (float) (1 + 2 * ((b[106 + c / 2] >> (4 * (c % 2))) & 0xF));
    } else if constexpr (T == q::IQ4_XS) {
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 136;
        const int c = ib % 8;
        const uint32_t sh = *(const uint16_t *) (b + 2);
        const int ls = ((b[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4);
        const uint32_t * qw = (const uint32_t *) (b + 8 + 16 * c);
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = qw[k];
            int32_t lo = 0, hi = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t by = (w >> (8 * j)) & 0xFF;
                lo |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by & 0xF] << (8 * j));
                hi |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by >> 4] << (8 * j));
            }
            o.w[k] = lo;
            o.w[4 + k] = hi;
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) b) * (float) (ls - 32);
    } else if constexpr (T == IQ3_XXSR) {
        const uint64_t qs = *(const uint64_t *) (rr.p + 8 * ib);
        const uint32_t a = *(const uint32_t *) (rr.a + 4 * ib);
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = q::ksign8((a >> (7 * l)) & 127);
            if constexpr (SGN) {  // signed codebook: entry (index << 4 | 4 sign bits)
                o.w[2 * l] = (int32_t) cb.g3xxs[(((uint32_t) (qs >> (16 * l)) & 0xFF) << 4) | (signs & 0xF)];
                o.w[2 * l + 1] = (int32_t) cb.g3xxs[(((uint32_t) (qs >> (16 * l + 8)) & 0xFF) << 4) | (signs >> 4)];
            } else {
                o.w[2 * l] = signed4(cb.g3xxs[(qs >> (16 * l)) & 0xFF], byte_mask4(signs & 0xF));
                o.w[2 * l + 1] = signed4(cb.g3xxs[(qs >> (16 * l + 8)) & 0xFF], byte_mask4(signs >> 4));
            }
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) (rr.a2 + 2 * (ib / 8))) * (0.5f + (float) (a >> 28)) * 0.5f;
    } else if constexpr (T == IQ3_SR) {
        const uint64_t qs = *(const uint64_t *) (rr.p + 8 * ib);
        const uint32_t sg = *(const uint32_t *) (rr.a + 4 * ib);
        const uint8_t * mt = rr.a2 + 14 * (ib / 8);
        const int c = ib % 8;
        const uint32_t qh = mt[c];
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = (sg >> (8 * l)) & 0xFF;
            const uint32_t i0 = (uint32_t) ((qs >> (16 * l)) & 0xFF), i1 = (uint32_t) ((qs >> (16 * l + 8)) & 0xFF);
            if constexpr (SGN) {
                o.w[2 * l] = (int32_t) cb.g3s[((i0 | ((qh << (8 - 2 * l)) & 256)) << 4) | (signs & 0xF)];
                o.w[2 * l + 1] = (int32_t) cb.g3s[((i1 | ((qh << (7 - 2 * l)) & 256)) << 4) | (signs >> 4)];
            } else {
                o.w[2 * l] = signed4(cb.g3s[i0 | ((qh << (8 - 2 * l)) & 256)], byte_mask4(signs & 0xF));
                o.w[2 * l + 1] = signed4(cb.g3s[i1 | ((qh << (7 - 2 * l)) & 256)], byte_mask4(signs >> 4));
            }
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) (mt + 12)) * (float) (1 + 2 * ((mt[8 + c / 2] >> (4 * (c % 2))) & 0xF));
    } else if constexpr (T == IQ4_XSR) {
        const sycl::uint4 qw = *(const sycl::uint4 *) (rr.p + 16 * ib);
        const uint8_t * mt = rr.a + 8 * (ib / 8);
        const int c = ib % 8;
        const uint32_t sh = *(const uint16_t *) (mt + 2);
        const int ls = ((mt[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4);
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = qw[k];
            int32_t lo = 0, hi = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t by = (w >> (8 * j)) & 0xFF;
                lo |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by & 0xF] << (8 * j));
                hi |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by >> 4] << (8 * j));
            }
            o.w[k] = lo;
            o.w[4 + k] = hi;
        }
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) mt) * (float) (ls - 32);
    } else if constexpr (T == q::Q4_K) {
        // raw 144-byte blocks: d, dmin, 12 scale bytes, 128 bytes of nibbles (32-value block j: bytes 32 (j / 2).., low
        // nibbles for even j, high for odd)
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 144;
        const int j = ib % 8, sh = (j & 1) ? 4 : 0;
        const uint32_t * qw = (const uint32_t *) (b + 16 + 32 * (j / 2));
        for (int k = 0; k < 8; ++k) o.w[k] = (int32_t) ((qw[k] >> sh) & 0x0F0F0F0Fu);
        uint8_t sc, m;
        q::scale_min_k4(j, b + 4, sc, m);
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) b) * (float) sc;
        o.mn = h2f_bits(*(const uint16_t *) (b + 2)) * (float) m;
    } else if constexpr (T == q::Q5_K) {
        // raw 176-byte blocks: d, dmin, 12 scale bytes, qh[32] (bit j: 32-value block j), qs[128] as Q4_K
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 176;
        const int j = ib % 8, sh = (j & 1) ? 4 : 0;
        const uint32_t * qw = (const uint32_t *) (b + 48 + 32 * (j / 2));
        const uint32_t * hw = (const uint32_t *) (b + 16);
        for (int k = 0; k < 8; ++k) o.w[k] = (int32_t) (((qw[k] >> sh) & 0x0F0F0F0Fu) | (((hw[k] >> j) & 0x01010101u) << 4));
        uint8_t sc, m;
        q::scale_min_k4(j, b + 4, sc, m);
        o.s0 = o.s1 = h2f_bits(*(const uint16_t *) b) * (float) sc;
        o.mn = h2f_bits(*(const uint16_t *) (b + 2)) * (float) m;
    } else if constexpr (T == q::Q6_K) {
        // raw 210-byte blocks (2-byte aligned): ql[128], qh[64], int8 scales[16], d; values q - 32
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 210;
        const int j = ib % 8, n = j / 4, qq = j % 4, sh = (qq >> 1) * 4;
        const uint16_t * lp = (const uint16_t *) (b + n * 64 + (qq & 1) * 32);
        const uint16_t * hp = (const uint16_t *) (b + 128 + n * 32);
        for (int k = 0; k < 8; ++k) {
            const uint32_t lw = (uint32_t) lp[2 * k] | ((uint32_t) lp[2 * k + 1] << 16);
            const uint32_t hw = (uint32_t) hp[2 * k] | ((uint32_t) hp[2 * k + 1] << 16);
            const uint32_t qv = ((lw >> sh) & 0x0F0F0F0Fu) | (((hw >> (2 * qq)) & 0x03030303u) << 4);
            o.w[k] = (int32_t) (((qv | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const float d = h2f_bits(*(const uint16_t *) (b + 208));
        o.s0 = d * (float) (int8_t) b[192 + n * 8 + qq * 2];
        o.s1 = d * (float) (int8_t) b[192 + n * 8 + qq * 2 + 1];
    }
    return o;
}


// one 32-value block ib of a row . the matching int8 activation block (x0: values 0-15, x1: 16-31)
template <uint32_t T>
inline float unit(const RowRef rr, int ib, const sycl::int4 x0, const sycl::int4 x1, float xdb, float xsb, const Cb & cb) {
    if constexpr (T == q::Q8_0R) {
        const sycl::int4 * wv = (const sycl::int4 *) (rr.p + 32 * ib);
        const sycl::int4 w0 = wv[0], w1 = wv[1];
        int32_t is = 0;
        for (int k = 0; k < 4; ++k) is = dp4a(w0[k], x0[k], is);
        for (int k = 0; k < 4; ++k) is = dp4a(w1[k], x1[k], is);
        return h2f_bits(*(const uint16_t *) (rr.a + 2 * ib)) * xdb * (float) is;
    } else if constexpr (T == q::Q4_KR) {
        const int b = ib / 8, j = ib % 8, g = j / 2, sh = (j & 1) ? 4 : 0;
        const uint32_t * wp = (const uint32_t *) (rr.p + b * 128 + g * 32);
        const uint16_t sm = *(const uint16_t *) (rr.a + ib * 2);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + b * 4);
        const float d = h2f_bits((uint16_t) (dd & 0xFFFFu)), dmin = h2f_bits((uint16_t) (dd >> 16));
        int32_t isum = 0;
        for (int k = 0; k < 4; ++k) isum = dp4a((int32_t) ((wp[k] >> sh) & 0x0F0F0F0Fu), x0[k], isum);
        for (int k = 0; k < 4; ++k) isum = dp4a((int32_t) ((wp[4 + k] >> sh) & 0x0F0F0F0Fu), x1[k], isum);
        return d * (float) (sm & 0xFFu) * xdb * (float) isum - dmin * (float) (sm >> 8) * xsb;
    } else if constexpr (T == q::Q5_KR) {
        const uint32_t * wp = (const uint32_t *) (rr.p + 16 * ib);
        const uint32_t qh = *(const uint32_t *) (rr.a + 8 * ib);
        const uint16_t sm = *(const uint16_t *) (rr.a + 8 * ib + 4);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + (ib / 8) * 4);
        const float d = h2f_bits((uint16_t) (dd & 0xFFFFu)), dmin = h2f_bits((uint16_t) (dd >> 16));
        const int32_t isum = q5_q8_isum(wp, qh, x0, x1);
        return d * (float) (sm & 0xFFu) * xdb * (float) isum - dmin * (float) (sm >> 8) * xsb;
    } else if constexpr (T == q::Q6_KR) {
        const sycl::int4 * wv = (const sycl::int4 *) (rr.p + 32 * ib);
        int32_t s0 = 0, s1 = 0;
        for (int k = 0; k < 4; ++k) s0 = dp4a(wv[0][k], x0[k], s0);
        for (int k = 0; k < 4; ++k) s1 = dp4a(wv[1][k], x1[k], s1);
        const float df = h2f_bits(*(const uint16_t *) (rr.a2 + (ib / 8) * 2)) * xdb;
        return df * ((float) (int8_t) rr.a[2 * ib] * (float) s0 + (float) (int8_t) rr.a[2 * ib + 1] * (float) s1);
    } else if constexpr (T == q::IQ3_XXS) {
        // 98-byte blocks: d, 64 grid indices, 8 x (signs, scale) words
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 98;
        const int c = ib % 8;
        const uint8_t * qs = b + 2 + 8 * c;
        const uint32_t a = (uint32_t) *(const uint16_t *) (b + 66 + 4 * c) | ((uint32_t) *(const uint16_t *) (b + 68 + 4 * c) << 16);
        const uint32_t q01 = (uint32_t) *(const uint16_t *) qs | ((uint32_t) *(const uint16_t *) (qs + 2) << 16);
        const uint32_t q23 = (uint32_t) *(const uint16_t *) (qs + 4) | ((uint32_t) *(const uint16_t *) (qs + 6) << 16);
        int32_t isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = q::ksign8((a >> (7 * l)) & 127);
            const uint32_t qw = l < 2 ? q01 : q23, sh = 16 * (l & 1);
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            isum = dp4a(signed4(cb.g3xxs[(qw >> sh) & 0xFF], byte_mask4(signs & 0xF)), xa, isum);
            isum = dp4a(signed4(cb.g3xxs[(qw >> (sh + 8)) & 0xFF], byte_mask4(signs >> 4)), xb, isum);
        }
        return xdb * h2f_bits(*(const uint16_t *) b) * (0.5f + (float) (a >> 28)) * 0.5f * (float) isum;
    } else if constexpr (T == q::IQ3_S) {
        // 110-byte blocks: d, qs[64], qh[8], signs[32], scales[4]
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 110;
        const int c = ib % 8;
        const uint8_t * qs = b + 2 + 8 * c;
        const uint32_t qh = b[66 + c];
        const uint8_t * sg = b + 74 + 4 * c;
        int32_t isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = cb.g3s[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g2 = cb.g3s[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            const uint32_t signs = sg[l];
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            isum = dp4a(signed4(g1, byte_mask4(signs & 0xF)), xa, isum);
            isum = dp4a(signed4(g2, byte_mask4(signs >> 4)), xb, isum);
        }
        const float db = h2f_bits(*(const uint16_t *) b) * (float) (1 + 2 * ((b[106 + c / 2] >> (4 * (c % 2))) & 0xF));
        return xdb * db * (float) isum;
    } else if constexpr (T == q::IQ4_XS) {
        // 136-byte blocks: d, scales_h (u16), scales_l[4], qs[128]
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 136;
        const int c = ib % 8;
        const uint32_t sh = *(const uint16_t *) (b + 2);
        const int ls = ((b[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4);
        const float dl = h2f_bits(*(const uint16_t *) b) * (float) (ls - 32);
        const uint32_t * qw = (const uint32_t *) (b + 8 + 16 * c);
        int32_t isum = 0;
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = qw[k];
            int32_t lo = 0, hi = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t by = (w >> (8 * j)) & 0xFF;
                lo |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by & 0xF] << (8 * j));
                hi |= (int32_t) ((uint32_t) (uint8_t) tables::kvalues_iq4nl[by >> 4] << (8 * j));
            }
            isum = dp4a(lo, x0[k], isum);
            isum = dp4a(hi, x1[k], isum);
        }
        return xdb * dl * (float) isum;
    } else {
        const BlkW b = load_blk<T>(rr, ib, cb);
        int32_t i0 = 0, i1 = 0;
        for (int k = 0; k < 4; ++k) i0 = dp4a(b.w[k], x0[k], i0);
        for (int k = 0; k < 4; ++k) i1 = dp4a(b.w[4 + k], x1[k], i1);
        return xdb * (b.s0 * (float) i0 + b.s1 * (float) i1) - b.mn * xsb;
    }
}

// y[r] = alpha * row r . x, a sub-group per row; experts: row r of slot r / rows_e at base[slot], x of that slot at
// block offset slot * xblk
template <uint32_t T>
void k_mvq(sycl::queue & q, const Wt & w, int cols, int rows, const Q8 & x, float * y, float alpha,
           const uint8_t * const * base = nullptr, int rows_e = 0, int xblk = 0, int xdiv = 1) {
    const size_t groups = ((size_t) rows + WG / SG - 1) / (WG / SG);
    const uint8_t * wp = w.p, * wa = w.aux, * wa2 = w.aux2;
    const size_t rb = w.row_bytes, arb = w.arb, arb2 = w.arb2;
    const int8_t * xq = x.q;
    const float * xd = x.d, * xs = x.s;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            Cb cb{nullptr, nullptr};
            if constexpr (cbk) {
                const int l = (int) it.get_local_id(0);
                uint32_t * gp = &g[0];
                if constexpr (T == q::IQ3_XXS || T == IQ3_XXSR) {
                    for (int i = l; i < 256; i += WG) gp[i] = tables::iq3xxs_grid[i];
                    cb.g3xxs = gp;
                } else {
                    for (int i = l; i < 512; i += WG) gp[i] = tables::iq3s_grid[i];
                    cb.g3s = gp;
                }
                sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int r = (int) (it.get_group(0) * (WG / SG) + sg.get_group_id()[0]);
            if (r >= rows) return;
            const int lane = (int) sg.get_local_id()[0];
            RowRef rr;
            int xo = 0;
            if (base) {
                const int slot = r / rows_e;
                rr = exp_row<T>(base[slot], r % rows_e, rows_e, cols, rb);
                xo = (slot / xdiv) * xblk;
            } else {
                rr = {wp + (size_t) r * rb, wa ? wa + (size_t) r * arb : nullptr, wa2 ? wa2 + (size_t) r * arb2 : nullptr};
            }
            float acc = 0.0f;
            for (int ib = lane; ib < cols / 32; ib += SG) {
                const sycl::int4 * xv = (const sycl::int4 *) (xq + 32 * (size_t) (xo + ib));
                acc += unit<T>(rr, ib, xv[0], xv[1], xd[xo + ib], xs[xo + ib], cb);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) y[r] = alpha * acc;
        });
    });
}

template <typename F> void dispatch_q8(uint32_t kt, F && f) {
    switch (kt) {
        case q::Q8_0R: f(std::integral_constant<uint32_t, q::Q8_0R>{}); break;
        case q::Q4_KR: f(std::integral_constant<uint32_t, q::Q4_KR>{}); break;
        case q::Q5_KR: f(std::integral_constant<uint32_t, q::Q5_KR>{}); break;
        case q::Q6_KR: f(std::integral_constant<uint32_t, q::Q6_KR>{}); break;
        case q::IQ3_XXS: f(std::integral_constant<uint32_t, q::IQ3_XXS>{}); break;
        case q::IQ3_S: f(std::integral_constant<uint32_t, q::IQ3_S>{}); break;
        case q::IQ4_XS: f(std::integral_constant<uint32_t, q::IQ4_XS>{}); break;
        case q::Q4_K: f(std::integral_constant<uint32_t, q::Q4_K>{}); break;  // raw (experts: the MTP block, Q4_K_XL)
        case q::Q5_K: f(std::integral_constant<uint32_t, q::Q5_K>{}); break;  // raw experts
        case q::Q6_K: f(std::integral_constant<uint32_t, q::Q6_K>{}); break;  // raw experts
        case IQ3_XXSR: f(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
        case IQ3_SR: f(std::integral_constant<uint32_t, IQ3_SR>{}); break;
        case IQ4_XSR: f(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
        case Q6_KP: f(std::integral_constant<uint32_t, Q6_KP>{}); break;
        case Q4_KE: f(std::integral_constant<uint32_t, Q4_KE>{}); break;
        case Q5_KE: f(std::integral_constant<uint32_t, Q5_KE>{}); break;
        case Q6_KE: f(std::integral_constant<uint32_t, Q6_KE>{}); break;
        default: throw std::runtime_error("qwen4: no int8 kernel for format " + std::to_string(kt));
    }
}


// the activation (n values) quantized, then the product
void mvq(sycl::queue & q, const Wt & w, const float * x, float * y, float alpha = 1.0f) {
    const Q8 & g_q8 = qscratch(q).q8;
    quant_x(q, x, (int) w.ne[0], g_q8);
    dispatch_q8(w.ktype, [&](auto tag) { k_mvq<decltype(tag)::value>(q, w, (int) w.ne[0], (int) w.ne[1], g_q8, y, alpha); });
}

void mv(sycl::queue & q, const Wt & w, const float * x, float * y, float alpha = 1.0f) {
    if (is_q8(w.ktype) && !getenv("Q4_FLOAT_MV")) return mvq(q, w, x, y, alpha);
    const float * xr = act_round(q, w.type, x, (int) w.ne[0]);
    dispatch(w.type, [&](auto tag) {
        k_mv<decltype(tag)::value>(q, w.p, w.row_bytes, (int) w.ne[0], (int) w.ne[1], xr, y, alpha);
    });
}

// the experts eid[0..n) of an expert tensor [cols, rows_e, n_expert]; x per slot (xs) or shared (xs = 0)
void mv_experts(sycl::queue & q, const Wt & w, const int32_t * eid, int n, const float * x, size_t xs, float * y) {
    const int rows_e = (int) w.ne[1];
    const float * xr = act_round(q, w.type, x, (int) (xs ? xs * n : w.ne[0]));
    dispatch(w.type, [&](auto tag) {
        k_mv<decltype(tag)::value>(q, w.p, w.row_bytes, (int) w.ne[0], rows_e * n, xr, y, 1.0f, eid, rows_e, xs,
                                   (size_t) rows_e * w.row_bytes);
    });
}

// the same with each slot's expert at its own base pointer (a hot-expert cache slot or a staging buffer)
void mv_slots(sycl::queue & q, const Wt & w, const uint8_t * const * base, int n, const float * x, size_t xs, float * y) {
    const int rows_e = (int) w.ne[1];
    if (!getenv("Q4_FLOAT_MV")) {
        const Q8 & g_q8 = qscratch(q).q8;
        quant_x(q, x, (int) (xs ? xs * n : w.ne[0]), g_q8);
        dispatch_q8(w.ktype, [&](auto tag) {
            k_mvq<decltype(tag)::value>(q, w, (int) w.ne[0], rows_e * n, g_q8, y, 1.0f, base, rows_e, (int) (xs / 32));
        });
        return;
    }
    const float * xr = act_round(q, w.type, x, (int) (xs ? xs * n : w.ne[0]));
    dispatch(w.type, [&](auto tag) {
        k_mv<decltype(tag)::value>(q, w.p, w.row_bytes, (int) w.ne[0], rows_e * n, xr, y, 1.0f, nullptr, rows_e, xs, 0, base);
    });
}

// y[r][i] = x[r][i] / rms(x[r]) * (w ? w[r * len + i] or w[i] : 1); per-row (wstride = len) or shared (0) weights
void rms(sycl::queue & q, const float * x, const float * w, size_t wstride, float * y, int len, int rows, float eps, int wrows = 0) {
    q.parallel_for(sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int r = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const float * xr = x + (size_t) r * len;
        float s = 0.0f;
        for (int i = l; i < len; i += WG) s += xr[i] * xr[i];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>());
        const float sc = 1.0f / sycl::sqrt(s / (float) len + eps);
        for (int i = l; i < len; i += WG) y[(size_t) r * len + i] = xr[i] * sc * (w ? w[(size_t) (wrows ? r % wrows : r) * wstride + i] : 1.0f);
    });
}



// ---------------------------------------------------------------------------------------------------------------
// batched (prompt / verify) kernels: a 32-value weight block decoded once into int8 words + scales, then dotted with
// the int8 activations of up to NT tokens

inline float blk_dot(const BlkW & b, const int8_t * xq, float xd, float xs) {
    const sycl::int4 * xv = (const sycl::int4 *) xq;
    const sycl::int4 x0 = xv[0], x1 = xv[1];
    int32_t i0 = 0, i1 = 0;
    for (int k = 0; k < 4; ++k) i0 = dp4a(b.w[k], x0[k], i0);
    for (int k = 0; k < 4; ++k) i1 = dp4a(b.w[4 + k], x1[k], i1);
    return xd * (b.s0 * (float) i0 + b.s1 * (float) i1) - b.mn * xs;
}

template <uint32_t T> inline Cb stage_cb(const sycl::nd_item<1> & it, uint32_t * gp) {
    Cb cb{nullptr, nullptr};
    if constexpr (T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR) {
        const int l = (int) it.get_local_id(0);
        if constexpr (T == q::IQ3_XXS || T == IQ3_XXSR) {
            for (int i = l; i < 256; i += WG) gp[i] = tables::iq3xxs_grid[i];
            cb.g3xxs = gp;
        } else {
            for (int i = l; i < 512; i += WG) gp[i] = tables::iq3s_grid[i];
            cb.g3s = gp;
        }
        sycl::group_barrier(it.get_group());
    }
    return cb;
}

// the codebook with the signs applied: entry (index << 4 | s) = the 4 values of grid[index] negated where bit k of s is set
template <uint32_t T> inline Cb stage_cbs(const sycl::nd_item<1> & it, uint32_t * gp) {
    Cb cb{nullptr, nullptr};
    if constexpr (T == IQ3_XXSR || T == IQ3_SR) {
        const int l = (int) it.get_local_id(0), n = (int) it.get_local_range(0);
        constexpr int NE = T == IQ3_XXSR ? 256 : 512;
        for (int i = l; i < NE * 16; i += n) {
            const uint32_t g = T == IQ3_XXSR ? tables::iq3xxs_grid[i >> 4] : tables::iq3s_grid[i >> 4];
            gp[i] = (uint32_t) signed4(g, byte_mask4((uint32_t) i & 0xF));
        }
        if constexpr (T == IQ3_XXSR) cb.g3xxs = gp;
        else cb.g3s = gp;
        sycl::group_barrier(it.get_group());
    }
    return cb;
}
template <uint32_t T> constexpr int cbx_words() { return T == IQ3_XXSR ? 256 * 16 : T == IQ3_SR ? 512 * 16 : 1; }

constexpr int NT = 16;  // tokens per batched tile

// dense: Y[t][r] = alpha * row r . X[t] for t < ntok (X quantized [ntok][cols]), Y row stride ldy
template <uint32_t T>
void k_mmq(sycl::queue & q, const Wt & w, int cols, int rows, int ntok, const Q8 & x, float * y, size_t ldy, float alpha) {
    const size_t rg = ((size_t) rows + 15) / 16, tg = ((size_t) ntok + NT - 1) / NT;
    const uint8_t * wp = w.p, * wa = w.aux, * wa2 = w.aux2;
    const size_t rb = w.row_bytes, arb = w.arb, arb2 = w.arb2;
    const int8_t * xq = x.q;
    const float * xd = x.d, * xs = x.s;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    const int nb = cols / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(rg * tg * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const Cb cb = stage_cb<T>(it, &g[0]);
            const auto sg = it.get_sub_group();
            const int grp = (int) it.get_group(0);
            const int r = (grp % (int) rg) * 16 + (int) sg.get_group_id()[0], t0 = (grp / (int) rg) * NT;
            if (r >= rows) return;
            const int lane = (int) sg.get_local_id()[0];
            const int nt = sycl::min(NT, ntok - t0);
            const RowRef rr{wp + (size_t) r * rb, wa ? wa + (size_t) r * arb : nullptr, wa2 ? wa2 + (size_t) r * arb2 : nullptr};
            float acc[NT];
            for (int j = 0; j < NT; ++j) acc[j] = 0.0f;
            for (int ib = lane; ib < nb; ib += SG) {
                const BlkW b = load_blk<T>(rr, ib, cb);
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    if (j < nt) {
                        const size_t xb = (size_t) (t0 + j) * nb + ib;
                        acc[j] += blk_dot(b, xq + 32 * xb, xd[xb], xs[xb]);
                    }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float v = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
                if (lane == 0 && j < nt) y[(size_t) (t0 + j) * ldy + r] = alpha * v;
            }
        });
    });
}

// float weights (F32 / F16 / BF16), X float [ntok][cols]
template <uint32_t T>
void k_mmf(sycl::queue & q, const Wt & w, int cols, int rows, int ntok, const float * x, float * y, size_t ldy, float alpha) {
    const size_t rg = ((size_t) rows + 15) / 16, tg = ((size_t) ntok + NT - 1) / NT;
    const uint8_t * wp = w.p;
    const size_t rb = w.row_bytes;
    q.parallel_for(sycl::nd_range<1>(rg * tg * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int grp = (int) it.get_group(0);
        const int r = (grp % (int) rg) * 16 + (int) sg.get_group_id()[0], t0 = (grp / (int) rg) * NT;
        if (r >= rows) return;
        const int lane = (int) sg.get_local_id()[0];
        const int nt = sycl::min(NT, ntok - t0);
        const uint8_t * row = wp + (size_t) r * rb;
        float acc[NT];
        for (int j = 0; j < NT; ++j) acc[j] = 0.0f;
        for (int c = lane; c < cols; c += SG) {
            const uint8_t * p = row + (size_t) c * (T == q::F32 ? 4 : 2);
            const float v = T == q::F32 ? sycl::bit_cast<float>(q::rd32(p)) : T == q::F16 ? q::f16(p) : q::bf16(p);
#pragma unroll
            for (int j = 0; j < NT; ++j)
                if (j < nt) acc[j] += v * x[(size_t) (t0 + j) * cols + c];
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const float s = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
            if (lane == 0 && j < nt) y[(size_t) (t0 + j) * ldy + r] = alpha * s;
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------
// XMX (matrix unit) products for the batched path: a work-group computes XT tokens x XR rows; per k-step of XK
// values the activations go to local memory as f16 and the weight tile is decoded (load_blk) into the packed f16
// B layout. Tiles: dense = consecutive tokens; experts = (first pair, count) of one expert with its own base pointer,
// the activation row of pair p at xrow[p]. Rows >= split read base2 (the up half of a gate-up pair).
namespace xmx = sycl::ext::oneapi::experimental::matrix;
#ifndef Q4_XMT
#define Q4_XMT 2
#endif
constexpr int XMT = Q4_XMT, XT = 32 * XMT, XR = 64, XK = 128;
constexpr int ETILE = XT;  // pairs per expert tile

struct XArgs {
    // weights: dense (base == nullptr: w + aux planes) or per tile
    const uint8_t * w = nullptr, * wa = nullptr, * wa2 = nullptr;
    size_t rb = 0, arb = 0, arb2 = 0;
    const uint8_t * const * base = nullptr, * const * base2 = nullptr;
    int split = 1 << 30;
    int cols = 0, rows = 0;
    // tiles: tp = [p0, count] per tile, or dense (tp == nullptr): ntok tokens
    const int32_t * tp = nullptr;
    int ntok = 0;
    const float * x = nullptr;
    const sycl::half * xh = nullptr;  // the activations already in f16 (preferred when set)
    size_t ldx = 0;
    const int32_t * xrow = nullptr;
    float * y = nullptr;
    size_t ldy = 0;
    float alpha = 1.0f;
};

template <uint32_t T> void k_xmm(sycl::queue & q, const XArgs a, int ntiles) {
    const int rtiles = (a.rows + XR - 1) / XR;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sA(XT * XK, cgh);
        constexpr int SB = XK * XR > XT * XR * 2 ? XK * XR : XT * XR * 2;  // halves: the B tile, then the float C tile
        using Half2 = sycl::vec<sycl::half, 2>;
        sycl::local_accessor<Half2, 1> sB(SB / 2, cgh);
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rtiles * ntiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const Cb cb = stage_cb<T>(it, &g[0]);
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), t = (int) it.get_local_id(0), sgid = (int) sg.get_group_id()[0];
            const int rt = gi % rtiles, ti = gi / rtiles;
            const int row_base = rt * XR;
            int p0, cnt;
            if (a.tp) {
                p0 = a.tp[2 * ti];
                cnt = a.tp[2 * ti + 1];
            } else {
                p0 = ti * XT;
                cnt = sycl::min(XT, a.ntok - p0);
            }
            const int sm = sgid / 4, sn = sgid % 4;  // tokens [sm * 8 * XMT, ...), rows [sn * 16, sn * 16 + 16)
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[XMT];
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto * sb_h = reinterpret_cast<sycl::half *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sb_h);
            // this thread's weight row in the tile and its 32-value block within the k-step
            const int n = t % XR, stp = t / XR;  // XK / 32 = 4 blocks a row a k-step: WG = XR * 4
            const int r = row_base + n;
            RowRef rr{nullptr, nullptr, nullptr};
            if (r < a.rows) {
                if (a.base) {
                    const bool hi = r >= a.split;
                    rr = exp_row<T>(hi ? a.base2[ti] : a.base[ti], hi ? r - a.split : r, a.split < a.rows ? a.split : a.rows, a.cols, a.rb);
                } else {
                    rr = {a.w + (size_t) r * a.rb, a.wa ? a.wa + (size_t) r * a.arb : nullptr, a.wa2 ? a.wa2 + (size_t) r * a.arb2 : nullptr};
                }
            }
            for (int k0 = 0; k0 < a.cols; k0 += XK) {
                for (int i = t; i < XT * XK / 8; i += WG) {
                    const int u = i / (XK / 8), c = k0 + (i % (XK / 8)) * 8;
                    sycl::vec<sycl::half, 8> v8(0.0f);
                    if (u < cnt && a.xh) {
                        const int row = a.xrow ? a.xrow[p0 + u] : p0 + u;
                        v8 = *(const sycl::vec<sycl::half, 8> *) (a.xh + (size_t) row * a.ldx + c);
                    } else if (u < cnt) {
                        const int row = a.xrow ? a.xrow[p0 + u] : p0 + u;
                        const float * xr = a.x + (size_t) row * a.ldx + c;
                        const sycl::float4 a0 = *(const sycl::float4 *) xr, a1 = *(const sycl::float4 *) (xr + 4);
                        for (int e = 0; e < 4; ++e) {
                            v8[e] = (sycl::half) a0[e];
                            v8[4 + e] = (sycl::half) a1[e];
                        }
                    }
                    *(sycl::vec<sycl::half, 8> *) &sA[u * XK + (i % (XK / 8)) * 8] = v8;
                }
                {
                    const int ib = k0 / 32 + stp;
                    if (r < a.rows) {
                        const BlkW b = load_blk<T>(rr, ib, cb);
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float sc = k < 4 ? b.s0 : b.s1;
                            const uint32_t w = (uint32_t) b.w[k];
                            const float v0 = sc * (float) (int8_t) (w & 0xFF) - b.mn, v1 = sc * (float) (int8_t) ((w >> 8) & 0xFF) - b.mn;
                            const float v2 = sc * (float) (int8_t) ((w >> 16) & 0xFF) - b.mn, v3 = sc * (float) (int8_t) (w >> 24) - b.mn;
                            const int c = stp * 32 + 4 * k;  // within the k-step
                            sB[(c / 2) * XR + n] = Half2((sycl::half) v0, (sycl::half) v1);
                            sB[(c / 2 + 1) * XR + n] = Half2((sycl::half) v2, (sycl::half) v3);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) sB[((stp * 32) / 2 + k) * XR + n] = Half2(0.0f);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < XK; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + kk * XR + sn * 32, 2 * XR);
                    for (int m = 0; m < XMT; ++m) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + (sm * XMT + m) * 8 * XK + kk, XK);
                        xmx::joint_matrix_mad(sg, acc[m], ma, mb, acc[m]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            float * sCg = reinterpret_cast<float *>(sb_h);
            auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCg);
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * XMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int i = t; i < XT * XR; i += WG) {
                const int u = i / XR, nn = i % XR;
                const int rr2 = row_base + nn;
                const int sgo = (u / (8 * XMT)) * 4 + nn / 16, m = (u / 8) % XMT;
                if (u < cnt && rr2 < a.rows) a.y[(size_t) (p0 + u) * a.ldy + rr2] = a.alpha * sCg[(sgo * XMT + m) * 128 + (u % 8) * 16 + nn % 16];
            }
        });
    });
}

void xmm(sycl::queue & q, uint32_t kt, const XArgs & a, int ntiles) {
    dispatch_q8(kt, [&](auto tag) { k_xmm<decltype(tag)::value>(q, a, ntiles); });
}


#ifdef INK_MKL
// oneMKL path for big batches: the weight dequantized to f16 (load_blk), the activations converted, one GEMM

template <uint32_t T> void k_dequant(sycl::queue & q, const Wt & w, int rows, int cols, sycl::half * out) {
    const size_t nblk = (size_t) rows * (cols / 32);
    const uint8_t * wp = w.p, * wa = w.aux, * wa2 = w.aux2;
    const size_t rb = w.row_bytes, arb = w.arb, arb2 = w.arb2;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((nblk + WG - 1) / WG * WG, WG), [=](sycl::nd_item<1> it) {
            const Cb cb = stage_cb<T>(it, &g[0]);
            const size_t i = it.get_global_id(0);
            if (i >= nblk) return;
            const int r = (int) (i / (cols / 32)), ib = (int) (i % (cols / 32));
            const RowRef rr{wp + (size_t) r * rb, wa ? wa + (size_t) r * arb : nullptr, wa2 ? wa2 + (size_t) r * arb2 : nullptr};
            const BlkW b = load_blk<T>(rr, ib, cb);
            sycl::vec<sycl::half, 8> o[4];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float sc = k < 4 ? b.s0 : b.s1;
                const uint32_t wv = (uint32_t) b.w[k];
#pragma unroll
                for (int j = 0; j < 4; ++j) o[k / 2][(k % 2) * 4 + j] = (sycl::half) (sc * (float) (int8_t) ((wv >> (8 * j)) & 0xFF) - b.mn);
            }
            sycl::vec<sycl::half, 8> * dst = (sycl::vec<sycl::half, 8> *) (out + (size_t) r * cols + (size_t) ib * 32);
            for (int k = 0; k < 4; ++k) dst[k] = o[k];
        });
    });
}

// BF16 weights: the activations rounded to bf16, one bf16 GEMM (f32 accumulation)
void mm_lib_bf16(sycl::queue & q, const Wt & w, const float * x, int ntok, float * y, size_t ldy, float alpha) {
    const int cols = (int) w.ne[0], rows = (int) w.ne[1];
    const size_t xn = (size_t) ntok * cols;
    QScratch & qs = qscratch(q);
    sycl::half *& g_dqx = qs.dqx;
    size_t & g_dqx_n = qs.dqx_n;
    if (xn > g_dqx_n) {
        q.wait();
        if (g_dqx) sycl::free(g_dqx, q);
        g_dqx = sycl::malloc_device<sycl::half>(xn, q);
        g_dqx_n = xn;
    }
    if (!g_dqx) throw std::runtime_error("qwen4: dequant scratch: out of device memory");
    uint16_t * xb = (uint16_t *) g_dqx;
    q.parallel_for(sycl::range<1>(xn), [=](sycl::id<1> i) {
        const uint32_t b = sycl::bit_cast<uint32_t>(x[i]);
        xb[i] = (uint16_t) ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
    });
    using namespace oneapi::mkl;
    blas::row_major::gemm(q, transpose::nontrans, transpose::trans, ntok, rows, cols, alpha, (const oneapi::mkl::bfloat16 *) xb, cols,
                          (const oneapi::mkl::bfloat16 *) w.p, cols, 0.0f, y, (int64_t) ldy);
}

void mm_lib(sycl::queue & q, const Wt & w, const float * x, int ntok, float * y, size_t ldy, float alpha) {
    const int cols = (int) w.ne[0], rows = (int) w.ne[1];
    const size_t wn = (size_t) rows * cols, xn = (size_t) ntok * cols;
    QScratch & qs = qscratch(q);
    sycl::half *& g_dqw = qs.dqw, *& g_dqx = qs.dqx;
    size_t & g_dqw_n = qs.dqw_n, & g_dqx_n = qs.dqx_n;
    if (w.ktype != q::F16 && wn > g_dqw_n) {
        q.wait();
        if (g_dqw) sycl::free(g_dqw, q);
        g_dqw = sycl::malloc_device<sycl::half>(wn, q);
        g_dqw_n = wn;
    }
    if (xn > g_dqx_n) {
        q.wait();
        if (g_dqx) sycl::free(g_dqx, q);
        g_dqx = sycl::malloc_device<sycl::half>(xn, q);
        g_dqx_n = xn;
    }
    if ((w.ktype != q::F16 && !g_dqw) || !g_dqx) throw std::runtime_error("qwen4: dequant scratch: out of device memory");
    sycl::half * xh = g_dqx;
    q.parallel_for(sycl::range<1>(xn / 4), [=](sycl::id<1> i) {
        const sycl::float4 v = ((const sycl::float4 *) x)[i];
        sycl::vec<sycl::half, 4> h;
        for (int e = 0; e < 4; ++e) h[e] = (sycl::half) v[e];
        ((sycl::vec<sycl::half, 4> *) xh)[i] = h;
    });
    const sycl::half * wh = (const sycl::half *) w.p;
    if (w.ktype != q::F16) {
        dispatch_q8(w.ktype, [&](auto tag) { k_dequant<decltype(tag)::value>(q, w, rows, cols, g_dqw); });
        wh = g_dqw;
    }
    using namespace oneapi::mkl;
    blas::row_major::gemm(q, transpose::nontrans, transpose::trans, ntok, rows, cols, alpha, g_dqx, cols, wh, cols, 0.0f, y,
                          (int64_t) ldy);
}
#endif


// int8 XMX for the expert formats (IQ3_XXS, IQ3_S, IQ4_XS: one scale per 32 values, no min): the decoded weight words are
// already 4 int8 values along k, the packed B layout; activations int8 per 32-value block (quant_x). Per block: an
// int32 product, rescaled by (activation scale x weight scale) into the float accumulator.
template <uint32_t T> void k_xmm8(sycl::queue & q, const XArgs a, int ntiles, const Q8 & x8) {
    static_assert(T == q::IQ3_XXS || T == q::IQ3_S || T == q::IQ4_XS || T == q::Q8_0R || T == IQ3_XXSR || T == IQ3_SR || T == IQ4_XSR,
                  "int8 XMX: single-scale formats");
    const int rtiles = (a.rows + XR - 1) / XR;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    const int8_t * xq = x8.q;
    const float * xd = x8.d;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int8_t, 1> sA(XT * XK, cgh);
        sycl::local_accessor<float, 1> sD(XT * 4, cgh);
        sycl::local_accessor<uint32_t, 1> sB(XK / 4 * XR, cgh);
        sycl::local_accessor<float, 1> sW(4 * XR, cgh);
        sycl::local_accessor<float, 1> sC(XT * XR, cgh);
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rtiles * ntiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const Cb cb = stage_cb<T>(it, &g[0]);
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), t = (int) it.get_local_id(0), sgid = (int) sg.get_group_id()[0];
            const int rt = gi % rtiles, ti = gi / rtiles;
            const int row_base = rt * XR;
            int p0, cnt;
            if (a.tp) {
                p0 = a.tp[2 * ti];
                cnt = a.tp[2 * ti + 1];
            } else {
                p0 = ti * XT;
                cnt = sycl::min(XT, a.ntok - p0);
            }
            const int sm = sgid / 4, sn = sgid % 4;
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[XMT];
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const int n = t % XR, stp = t / XR;
            const int r = row_base + n;
            RowRef rr{nullptr, nullptr, nullptr};
            if (r < a.rows) {
                if (a.base) {
                    const bool hi = r >= a.split;
                    rr = exp_row<T>(hi ? a.base2[ti] : a.base[ti], hi ? r - a.split : r, a.split < a.rows ? a.split : a.rows, a.cols, a.rb);
                } else {
                    rr = {a.w + (size_t) r * a.rb, a.wa ? a.wa + (size_t) r * a.arb : nullptr, nullptr};
                }
            }
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                reinterpret_cast<int8_t *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get()));
            const int nb = a.cols / 32;
            for (int k0 = 0; k0 < a.cols; k0 += XK) {
                // activations: XT rows x XK int8 (16 bytes an item) and their block scales
                for (int i = t; i < XT * XK / 16; i += WG) {
                    const int u = i / (XK / 16), c = k0 + (i % (XK / 16)) * 16;
                    sycl::int4 v(0);
                    if (u < cnt) {
                        const int row = a.xrow ? a.xrow[p0 + u] : p0 + u;
                        v = *(const sycl::int4 *) (xq + (size_t) row * a.cols + c);
                    }
                    *(sycl::int4 *) &sA[u * XK + (i % (XK / 16)) * 16] = v;
                }
                for (int i = t; i < XT * 4; i += WG) {
                    const int u = i / 4, kb = i % 4;
                    float d = 0.0f;
                    if (u < cnt) {
                        const int row = a.xrow ? a.xrow[p0 + u] : p0 + u;
                        d = xd[(size_t) row * nb + k0 / 32 + kb];
                    }
                    sD[i] = d;
                }
                // weights: one 32-value block a work-item, its 8 words in packed rows (k / 4) of the tile
                if (r < a.rows) {
                    const BlkW b = load_blk<T>(rr, k0 / 32 + stp, cb);
#pragma unroll
                    for (int k = 0; k < 8; ++k) sB[(stp * 8 + k) * XR + n] = (uint32_t) b.w[k];
                    sW[stp * XR + n] = b.s0;
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) sB[(stp * 8 + k) * XR + n] = 0u;
                    sW[stp * XR + n] = 0.0f;
                }
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int kb = 0; kb < XK / 32; ++kb) {
                    xmx::joint_matrix<sycl::sub_group, int8_t, xmx::use::b, 32, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + (size_t) kb * 8 * XR * 4 + sn * 64, 4 * XR);
#pragma unroll
                    for (int m = 0; m < XMT; ++m) {
                        const int tok0 = (sm * XMT + m) * 8;
                        xmx::joint_matrix<sycl::sub_group, int8_t, xmx::use::a, 8, 32, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + tok0 * XK + kb * 32, XK);
                        xmx::joint_matrix<sycl::sub_group, int32_t, xmx::use::accumulator, 8, 16> ai;
                        xmx::joint_matrix_fill(sg, ai, 0);
                        xmx::joint_matrix_mad(sg, ai, ma, mb, ai);
                        float tmp[8];
                        int j = 0;
                        sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, ai, [&](int32_t & v, size_t row, size_t col) {
                            tmp[j++] = (float) v * sD[(tok0 + (int) row) * 4 + kb] * sW[kb * XR + sn * 16 + (int) col];
                        });
                        j = 0;
                        xmx::joint_matrix_apply(sg, acc[m], [&](float & f) { f += tmp[j++]; });
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            auto pC = sC.template get_multi_ptr<sycl::access::decorated::no>();
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * XMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int i = t; i < XT * XR; i += WG) {
                const int u = i / XR, nn = i % XR;
                const int rr2 = row_base + nn;
                const int sgo = (u / (8 * XMT)) * 4 + nn / 16, m = (u / 8) % XMT;
                if (u < cnt && rr2 < a.rows) a.y[(size_t) (p0 + u) * a.ldy + rr2] = a.alpha * sC[(sgo * XMT + m) * 128 + (u % 8) * 16 + nn % 16];
            }
        });
    });
}

void xmm8(sycl::queue & q, uint32_t kt, const XArgs & a, int ntiles, const Q8 & x8) {
    switch (kt) {
        case q::IQ3_XXS: k_xmm8<q::IQ3_XXS>(q, a, ntiles, x8); break;
        case q::IQ3_S: k_xmm8<q::IQ3_S>(q, a, ntiles, x8); break;
        case q::IQ4_XS: k_xmm8<q::IQ4_XS>(q, a, ntiles, x8); break;
        case IQ3_XXSR: k_xmm8<IQ3_XXSR>(q, a, ntiles, x8); break;
        case IQ3_SR: k_xmm8<IQ3_SR>(q, a, ntiles, x8); break;
        case IQ4_XSR: k_xmm8<IQ4_XSR>(q, a, ntiles, x8); break;
        default: throw std::runtime_error("qwen4: int8 XMX format " + std::to_string(kt));
    }
}

// Y = W . X for ntok tokens (X [ntok][ne0] contiguous); q8: scratch for the quantized X (ntok * ne0 values)
void mm(sycl::queue & q, const Wt & w, const float * x, int ntok, float * y, size_t ldy, const Q8 & q8, float alpha = 1.0f) {
    const int cols = (int) w.ne[0], rows = (int) w.ne[1];
    static const int xmin = getenv("Q4_XMIN") ? atoi(getenv("Q4_XMIN")) : 8;
#ifdef INK_MKL
    static const int lmin = getenv("Q4_MKL_MIN") ? atoi(getenv("Q4_MKL_MIN")) : 256;
    if (w.ktype == q::F16 && lmin > 0 && ntok >= lmin && w.ne[1] > 1) {
        mm_lib(q, w, x, ntok, y, ldy, alpha);
        return;
    }
    if (w.ktype == q::BF16 && lmin > 0 && ntok >= lmin && w.ne[1] > 1) {
        mm_lib_bf16(q, w, x, ntok, y, ldy, alpha);
        return;
    }
    if (w.ktype == q::F32 && ntok >= 16 && w.ne[1] > 1) {
        using namespace oneapi::mkl;
        blas::row_major::gemm(q, transpose::nontrans, transpose::trans, ntok, (int64_t) w.ne[1], (int64_t) w.ne[0], alpha, x,
                              (int64_t) w.ne[0], w.f32(), (int64_t) w.ne[0], 0.0f, y, (int64_t) ldy);
        return;
    }
    if (is_q8(w.ktype) && lmin > 0 && ntok >= lmin && cols % 32 == 0 && (size_t) w.ne[1] * cols <= ((size_t) 64 << 20)) {
        mm_lib(q, w, x, ntok, y, ldy, alpha);
        return;
    }
#endif
    if (is_q8(w.ktype) && ntok >= xmin && cols % XK == 0) {
        XArgs a;
        a.w = w.p;
        a.wa = w.aux;
        a.wa2 = w.aux2;
        a.rb = w.row_bytes;
        a.arb = w.arb;
        a.arb2 = w.arb2;
        a.cols = cols;
        a.rows = rows;
        a.ntok = ntok;
        a.x = x;
        a.ldx = (size_t) cols;
        a.y = y;
        a.ldy = ldy;
        a.alpha = alpha;
        xmm(q, w.ktype, a, (ntok + XT - 1) / XT);
    } else if (is_q8(w.ktype)) {
        quant_x(q, x, ntok * cols, q8);
        dispatch_q8(w.ktype, [&](auto tag) { k_mmq<decltype(tag)::value>(q, w, cols, rows, ntok, q8, y, ldy, alpha); });
    } else if (w.ktype == q::F32) {
        k_mmf<q::F32>(q, w, cols, rows, ntok, x, y, ldy, alpha);
    } else if (w.ktype == q::F16) {
        k_mmf<q::F16>(q, w, cols, rows, ntok, x, y, ldy, alpha);
    } else if (w.ktype == q::BF16) {
        k_mmf<q::BF16>(q, w, cols, rows, ntok, x, y, ldy, alpha);
    } else {
        throw std::runtime_error("qwen4: no batched kernel for format " + std::to_string(w.ktype));
    }
}

// experts: tiles of up to NT (token, expert) pairs of one expert. tile i: pairs [tp[2i], tp[2i] + tp[2i+1]),
// weights at base[i]; X row of pair p: xrow[p] (xrow = nullptr: row p). gate-up mode: Y[p][r] = silu(g . x) * (u . x)
// with the up matrix at base2[i]; else Y[p][r] = w . x
template <uint32_t T, bool GU>
void k_mme(sycl::queue & q, int ntiles, const int32_t * tp, const uint8_t * const * base, const uint8_t * const * base2,
           size_t rb, int cols, int rows, const int32_t * xrow, const Q8 & x, float * y) {
    const size_t rg = ((size_t) rows + 15) / 16;
    const int8_t * xq = x.q;
    const float * xd = x.d, * xs = x.s;
    constexpr bool cbk = T == q::IQ3_XXS || T == q::IQ3_S || T == IQ3_XXSR || T == IQ3_SR;
    const int nb = cols / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> g(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(rg * ntiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const Cb cb = stage_cb<T>(it, &g[0]);
            const auto sg = it.get_sub_group();
            const int grp = (int) it.get_group(0), ti = grp / (int) rg;
            const int r = (grp % (int) rg) * 16 + (int) sg.get_group_id()[0];
            if (r >= rows) return;
            const int lane = (int) sg.get_local_id()[0];
            const int p0 = tp[2 * ti], nt = tp[2 * ti + 1];
            const RowRef rg_ = exp_row<T>(base[ti], r, rows, cols, rb);
            const RowRef ru = GU ? exp_row<T>(base2[ti], r, rows, cols, rb) : RowRef{nullptr, nullptr, nullptr};
            int xr[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) xr[j] = j < nt ? (xrow ? xrow[p0 + j] : p0 + j) : 0;
            float acc[NT], acu[NT];
            for (int j = 0; j < NT; ++j) acc[j] = acu[j] = 0.0f;
            for (int ib = lane; ib < nb; ib += SG) {
                const BlkW b = load_blk<T>(rg_, ib, cb);
                BlkW bu;
                if constexpr (GU) bu = load_blk<T>(ru, ib, cb);
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    if (j < nt) {
                        const size_t xb = (size_t) xr[j] * nb + ib;
                        acc[j] += blk_dot(b, xq + 32 * xb, xd[xb], xs[xb]);
                        if constexpr (GU) acu[j] += blk_dot(bu, xq + 32 * xb, xd[xb], xs[xb]);
                    }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const float a = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
                float u = 0.0f;
                if constexpr (GU) u = sycl::reduce_over_group(sg, acu[j], sycl::plus<float>());
                if (lane == 0 && j < nt) y[(size_t) (p0 + j) * rows + r] = GU ? silu(a) * u : a;
            }
        });
    });
}

template <bool GU>
void mm_experts(sycl::queue & q, uint32_t type, int ntiles, const int32_t * tp, const uint8_t * const * base,
                const uint8_t * const * base2, size_t rb, int cols, int rows, const int32_t * xrow, const Q8 & x, float * y) {
    dispatch_q8(type, [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == q::IQ3_XXS || T == q::IQ3_S || T == q::IQ4_XS || T == IQ3_XXSR || T == IQ3_SR || T == IQ4_XSR || T == q::Q4_K ||
                      T == q::Q5_K || T == q::Q6_K || T == Q4_KE || T == Q5_KE || T == Q6_KE)
            k_mme<T, GU>(q, ntiles, tp, base, base2, rb, cols, rows, xrow, x, y);
        else
            throw std::runtime_error("qwen4: expert format " + std::to_string(T));
    });
}



// Q4_PROF2: time the steps of a batched stage (waits after each), printed every `every` calls
struct StepTimer {
    sycl::queue & q;
    const char * name;
    const char * const * labels;
    int nl, every;
    double * acc;
    int * calls;
    bool on;
    std::chrono::steady_clock::time_point t;
    StepTimer(sycl::queue & q_, const char * n, const char * const * l, int k, int ev, double * a, int * c)
        : q(q_), name(n), labels(l), nl(k), every(ev), acc(a), calls(c), on(getenv("Q4_PROF2") != nullptr) {
        if (on) q.wait();
        t = std::chrono::steady_clock::now();
    }
    void tick(int k) {
        if (!on) return;
        q.wait();
        const auto n = std::chrono::steady_clock::now();
        acc[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    }
    ~StepTimer() {
        if (!on || ++*calls % every) return;
        std::fprintf(stderr, "%s x%d:", name, every);
        for (int k = 0; k < nl; ++k) std::fprintf(stderr, " %s %.1f", labels[k], acc[k]);
        std::fprintf(stderr, " ms\n");
        std::fill(acc, acc + nl, 0.0);
    }
};
}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// model


// the planes of the repacked expert formats (see IQ3_XXSR), every expert's matrix on its own; threads over experts
void repack_experts(uint32_t type, const uint8_t * src, uint8_t * dst, int cols, int rows, int n_exp) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const size_t bs = type == q::IQ3_XXS ? 98 : type == q::IQ3_S ? 110 : 136;
    const size_t mat = (size_t) rows * nsb * bs;
    auto one = [&](int e) {
        const uint8_t * s0 = src + (size_t) e * mat;
        uint8_t * d0 = dst + (size_t) e * mat;
        for (int r = 0; r < rows; ++r)
            for (size_t sb = 0; sb < nsb; ++sb) {
                const uint8_t * b = s0 + ((size_t) r * nsb + sb) * bs;
                for (int c = 0; c < 8; ++c) {
                    const size_t ib = sb * 8 + c;
                    if (type == q::IQ3_XXS) {
                        std::memcpy(d0 + ((size_t) r * nb + ib) * 8, b + 2 + 8 * c, 8);
                        std::memcpy(d0 + (size_t) rows * nb * 8 + ((size_t) r * nb + ib) * 4, b + 66 + 4 * c, 4);
                    } else if (type == q::IQ3_S) {
                        std::memcpy(d0 + ((size_t) r * nb + ib) * 8, b + 2 + 8 * c, 8);
                        std::memcpy(d0 + (size_t) rows * nb * 8 + ((size_t) r * nb + ib) * 4, b + 74 + 4 * c, 4);
                    } else {
                        std::memcpy(d0 + ((size_t) r * nb + ib) * 16, b + 8 + 16 * c, 16);
                    }
                }
                if (type == q::IQ3_XXS) {
                    std::memcpy(d0 + (size_t) rows * nb * 12 + ((size_t) r * nsb + sb) * 2, b, 2);
                } else if (type == q::IQ3_S) {
                    uint8_t * mt = d0 + (size_t) rows * nb * 12 + ((size_t) r * nsb + sb) * 14;
                    std::memcpy(mt, b + 66, 8);       // qh
                    std::memcpy(mt + 8, b + 106, 4);  // scales
                    std::memcpy(mt + 12, b, 2);       // d
                } else {
                    std::memcpy(d0 + (size_t) rows * nb * 16 + ((size_t) r * nsb + sb) * 8, b, 8);  // d, scales_h, scales_l
                }
            }
    };
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (int i = 0; i < nth; ++i)
        th.emplace_back([&] {
            for (int e; (e = next.fetch_add(1)) < n_exp;) one(e);
        });
    for (auto & x : th) x.join();
}

// K-quant experts into Q4_KE / Q5_KE / Q6_KE (lossless, the same bytes; layouts at the top)
void repack_experts_k(uint32_t type, const uint8_t * src, uint8_t * dst, int cols, int rows, int n_exp) {
    const size_t nb = cols / 32, nsb = cols / 256, R = rows;
    const size_t bs = type == q::Q4_K ? 144 : type == q::Q5_K ? 176 : 210;
    const size_t mat = R * nsb * bs;
    auto one = [&](int e) {
        const uint8_t * s0 = src + (size_t) e * mat;
        uint8_t * d0 = dst + (size_t) e * mat;
        for (size_t r = 0; r < R; ++r)
            for (size_t sb = 0; sb < nsb; ++sb) {
                const uint8_t * b = s0 + (r * nsb + sb) * bs;
                if (type == q::Q6_K) {
                    const size_t i = r * nsb + sb;
                    std::memcpy(d0 + i * 128, b, 128);
                    std::memcpy(d0 + R * nsb * 128 + i * 64, b + 128, 64);
                    std::memcpy(d0 + R * nsb * 192 + i * 18, b + 192, 18);
                    continue;
                }
                const uint8_t * qs = b + (type == q::Q4_K ? 16 : 48);
                for (int j = 0; j < 8; ++j) {
                    uint8_t v[32];
                    for (int i = 0; i < 32; ++i) {
                        const uint8_t byte = qs[32 * (j / 2) + i];
                        v[i] = (j & 1) ? byte >> 4 : byte & 15;
                    }
                    uint8_t * o = d0 + (r * nb + sb * 8 + j) * 16;
                    for (int k = 0; k < 16; ++k) o[k] = (uint8_t) (v[k] | (v[16 + k] << 4));
                    if (type == q::Q5_K) {
                        uint32_t hb = 0;
                        for (int i = 0; i < 32; ++i) hb |= (uint32_t) ((b[16 + i] >> j) & 1) << i;
                        std::memcpy(d0 + R * nb * 16 + (r * nb + sb * 8 + j) * 4, &hb, 4);
                    }
                }
                std::memcpy(d0 + R * nb * (type == q::Q4_K ? 16 : 20) + (r * nsb + sb) * 16, b, 16);  // d, dmin, scales
            }
    };
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (int i = 0; i < nth; ++i)
        th.emplace_back([&] {
            for (int e; (e = next.fetch_add(1)) < n_exp;) one(e);
        });
    for (auto & x : th) x.join();
}

namespace {
using Ranges = std::vector<std::pair<int64_t, int64_t>>;  // (first, count)

// The rows (ne[1], in every matrix of a 3-D tensor) or the input columns (ne[0], on block boundaries) of a weight, as
// a new tensor whose bytes are in buf
GgufTensor slice_tensor(const GgufTensor & t, const Ranges & rows, const Ranges & cols, std::vector<uint8_t> & buf) {
    GgufTensor o = t;
    const int64_t nmat = t.ne[2] * t.ne[3];
    const size_t rb = row_bytes_of(t.type, t.ne[0]);
    if (!rows.empty()) {
        int64_t nr = 0;
        for (auto & r : rows) nr += r.second;
        buf.resize((size_t) (nmat * nr) * rb);
        uint8_t * d = buf.data();
        for (int64_t m = 0; m < nmat; ++m)
            for (auto & [r0, cnt] : rows) {
                if (r0 < 0 || r0 + cnt > t.ne[1]) throw std::runtime_error("qwen4 tensor parallel: row slice outside " + t.name);
                std::memcpy(d, t.data + (size_t) (m * t.ne[1] + r0) * rb, (size_t) cnt * rb);
                d += (size_t) cnt * rb;
            }
        o.ne[1] = nr;
    } else {
        const TypeInfo * ti = type_info(t.type);
        if (!ti) throw std::runtime_error("qwen4 tensor parallel: unknown format of " + t.name);
        int64_t nc = 0;
        for (auto & [c0, cnt] : cols) {
            if (c0 % ti->block_elems || cnt % ti->block_elems || c0 + cnt > t.ne[0])
                throw std::runtime_error("qwen4 tensor parallel: a column slice of " + t.name + " is not on a block boundary");
            nc += cnt;
        }
        const size_t ob = (size_t) (nc / ti->block_elems) * ti->block_bytes;
        const int64_t R = t.ne[1] * nmat;
        buf.resize((size_t) R * ob);
        for (int64_t r = 0; r < R; ++r) {
            uint8_t * d = buf.data() + (size_t) r * ob;
            for (auto & [c0, cnt] : cols) {
                const size_t n = (size_t) (cnt / ti->block_elems) * ti->block_bytes;
                std::memcpy(d, t.data + (size_t) r * rb + (size_t) (c0 / ti->block_elems) * ti->block_bytes, n);
                d += n;
            }
        }
        o.ne[0] = nc;
    }
    o.n_bytes = buf.size();
    o.data = buf.data();
    return o;
}
}  // namespace

Model::Model(sycl::queue & q, const std::string & path, int tp_i, int tp_n, const Model * host_from, HostPool * pool) : q_(q) {
    if (pool && (host_from || tp_n != 1)) throw std::runtime_error("qwen4: a host memory pool is for one whole model");
    if (host_from && (tp_n != 1 || host_from->hp.tp_n != 1))
        throw std::runtime_error("qwen4: shared host experts are for whole models, not tensor-parallel shards");
    if (host_from && host_from->queue().get_context() != q.get_context())
        throw std::runtime_error("qwen4: shared host experts need one SYCL context holding both cards");
    f0_ = std::make_unique<GgufFile>(path);
    const GgufFile & f = *f0_;
    if (f.get("general.architecture").s != "qwen4exp") throw std::runtime_error("qwen4: not a qwen4exp model");
    std::string p1 = path;
    const size_t k = p1.find("-00001-of-00002.gguf");
    if (k == std::string::npos) throw std::runtime_error("qwen4: expected the first of two shards (...-00001-of-00002.gguf)");
    p1.replace(k, 20, "-00002-of-00002.gguf");
    if (!host_from) f1_ = std::make_unique<GgufFile>(p1);  // with host_from, its mapping holds the n-gram table

    const std::string a = "qwen4exp.";
    auto gi = [&](const std::string & n) { return (int) f.get(a + n).as_int(); };
    hp.n_embd = gi("embedding_length");
    const int blocks = gi("block_count");
    hp.has_mtp = f.find(a + "nextn_predict_layers") && gi("nextn_predict_layers") > 0;
    hp.n_layer = blocks - (hp.has_mtp ? 1 : 0);
    hp.n_head = gi("attention.head_count");
    hp.n_head_kv = gi("attention.head_count_kv");
    hp.head_dim = gi("attention.key_length");
    hp.rope_dims = gi("rope.dimension_count");
    hp.rope_base = (float) f.get(a + "rope.freq_base").as_float();
    hp.eps = (float) f.get(a + "attention.layer_norm_rms_epsilon").as_float();
    hp.n_expert = gi("expert_count");
    hp.n_used = gi("expert_used_count");
    hp.n_ff_exp = gi("expert_feed_forward_length");
    hp.n_ff_shexp = gi("expert_shared_feed_forward_length");
    hp.hc = gi("hyper_connection.count");
    hp.hc_rank = gi("hyper_connection.low_rank");
    hp.ssm_conv = gi("ssm.conv_kernel");
    hp.ssm_state = gi("ssm.state_size");
    hp.ssm_groups = gi("ssm.group_count");
    hp.ssm_heads = gi("ssm.time_step_rank");
    hp.idx_heads = gi("attention.indexer.head_count");
    hp.idx_dim = gi("attention.indexer.key_length");
    hp.idx_top_k = gi("attention.indexer.top_k");
    hp.ple_layer = (int) f.get(a + "ple.layers").arr.at(0).as_int();
    try {  // the control tokens' block (the draft head scores it beside the common ids)
        const auto & tt = f.get("tokenizer.ggml.token_type").arr;
        for (size_t i = tt.size() / 2; i < tt.size(); ++i)
            if (tt[i].as_int() == 3) {
                hp.draft_special0 = (int) i;
                break;
            }
    } catch (const std::exception &) {
    }
    hp.ple_ngram = gi("ple.ngram_size");
    hp.ple_heads_per_ngram = gi("ple.heads_per_ngram");
    hp.ple_conv = gi("ple.conv_kernel");
    hp.ple_eos = gi("ple.eos_token_id");
    hp.ple_dim = gi("embedding_length_per_layer_input");
    for (int i = 0; i < 3; ++i) hp.ple_mult[i] = (uint64_t) f.get(a + "ple.layer_multipliers").arr.at(i).as_int();
    for (int h = 0; h < 16; ++h) {
        hp.ple_off[h] = (uint32_t) f.get(a + "ple.head_offsets").arr.at(h).as_int();
        hp.ple_vocab[h] = (uint32_t) f.get(a + "ple.head_vocab_sizes").arr.at(h).as_int();
    }
    const auto & rec = f.get(a + "attention.recurrent_layers").arr;
    for (int i = 0; i < blocks && i < 41; ++i) hp.recurrent[i] = rec.at(i).as_int() != 0;
    const auto & cr = f.get(a + "attention.compress_ratios").arr;
    for (const auto & v : cr)
        if (v.as_int() > 0) hp.idx_pool = (int) v.as_int();
    hp.n_vocab = (int) need(f, "token_embd.weight").ne[1];

    // tensor parallel (tp_n shards, this is tp_i): DeltaNet split by key head (with the value heads that read it),
    // QSA by KV head (with its 8 query heads), the experts and the shared expert by FF rows; the matrices before an
    // exchange keep their output rows, the ones after it (ssm_out, wo, the downs) their input columns. Everything
    // else (hyper-connections, router, norms, indexer, embedding, head) is replicated. hp then holds the shard's sizes.
    if (tp_n < 1 || tp_i < 0 || tp_i >= tp_n) throw std::runtime_error("qwen4: bad tensor-parallel shard");
    if (tp_n > 1 && (hp.ssm_groups % tp_n || hp.ssm_heads % hp.ssm_groups || hp.n_head_kv % tp_n || hp.n_head % hp.n_head_kv ||
                     hp.n_ff_exp % (256 * tp_n) || hp.n_ff_shexp % (256 * tp_n)))
        throw std::runtime_error("qwen4: this model does not split across " + std::to_string(tp_n) + " cards");
    hp.tp_n = tp_n;
    hp.tp_i = tp_i;
    const int64_t S = hp.ssm_state, NKf = hp.ssm_groups, NVf = hp.ssm_heads, KDf = NKf * S, VDf = NVf * S, gl = NKf / tp_n;
    const int64_t c = tp_i, NHl = hp.n_head / tp_n, NKVl = hp.n_head_kv / tp_n, HDm = hp.head_dim;
    const int64_t FFl = hp.n_ff_exp / tp_n, FSl = hp.n_ff_shexp / tp_n;
    auto vheads = [&](int64_t base, int64_t unit) {  // the value heads of key heads [c gl, (c + 1) gl): kh + NKf j
        Ranges r;
        for (int64_t j = 0; j < NVf / NKf; ++j) r.push_back({base + (NKf * j + c * gl) * unit, gl * unit});
        return r;
    };
    auto plan = [&](const std::string & name, Ranges & rows, Ranges & cols) {
        rows.clear();
        cols.clear();
        if (tp_n == 1) return;
        const size_t dot = name.find('.', 4);
        const std::string n = name.compare(0, 4, "blk.") == 0 && dot != std::string::npos ? name.substr(dot + 1) : name;
        if (n == "attn_qkv_gate.weight" || n == "ssm_conv1d.weight") {
            rows = {{c * gl * S, gl * S}, {KDf + c * gl * S, gl * S}};
            for (auto & r : vheads(2 * KDf, S)) rows.push_back(r);
            if (n == "attn_qkv_gate.weight")
                for (auto & r : vheads(2 * KDf + VDf, S)) rows.push_back(r);
        } else if (n == "ssm_dt.bias" || n == "ssm_a") {
            cols = vheads(0, 1);
        } else if (n == "ssm_beta_alpha.weight") {
            rows = vheads(0, 1);
            for (auto & r : vheads(NVf, 1)) rows.push_back(r);
        } else if (n == "ssm_out.weight") {
            cols = vheads(0, S);
        } else if (n == "attn_q.weight") {
            rows = {{c * NHl * 2 * HDm, NHl * 2 * HDm}};
        } else if (n == "attn_k.weight" || n == "attn_v.weight") {
            rows = {{c * NKVl * HDm, NKVl * HDm}};
        } else if (n == "attn_output.weight") {
            cols = {{c * NHl * HDm, NHl * HDm}};
        } else if (n == "ffn_gate_exps.weight" || n == "ffn_up_exps.weight") {
            rows = {{c * FFl, FFl}};
        } else if (n == "ffn_down_exps.weight") {
            cols = {{c * FFl, FFl}};
        } else if (n == "ffn_gate_shexp.weight" || n == "ffn_up_shexp.weight") {
            rows = {{c * FSl, FSl}};
        } else if (n == "ffn_down_shexp.weight") {
            cols = {{c * FSl, FSl}};
        }
    };
    // the file's pages of a weight are dropped once loaded, by the last shard (the earlier ones leave them for it)
    const bool keep_pages = tp_i + 1 < tp_n;

    // placement: experts in pinned host memory (read by the GPU over PCIe), everything else in VRAM
    const bool repack = getenv("Q4_NO_REPACK") == nullptr;
    auto load = [&](const GgufTensor & t0, bool host) {
        Ranges rows, cols;
        plan(t0.name, rows, cols);
        std::vector<uint8_t> sbuf;
        const GgufTensor t = rows.empty() && cols.empty() ? t0 : slice_tensor(t0, rows, cols, sbuf);
        auto rel = [&] {
            if (!keep_pages) f.release(t0.data, t0.n_bytes);
        };
        Wt w;
        if (!host && repack && t.ne[1] > 1 && t.type == q::Q6_K && t.ne[0] % 256 == 0 && !getenv("Q4_Q6KR")) {
            // planar Q6_K (Q6_KP): the file's bytes, 6.56 bits a value (Q6_KR's int8 values read 8.6)
            const size_t rows = (size_t) t.ne[1], nsb = (size_t) t.ne[0] / 256;
            const size_t lb = rows * nsb * 128, hb = rows * nsb * 64, mb = rows * nsb * 18;
            uint8_t * dst = sycl::malloc_device<uint8_t>(lb + hb + mb, q_);
            if (!dst) throw std::runtime_error("qwen4: allocation failed for " + t.name);
            allocs_.push_back(dst);
            std::vector<uint8_t> hv(lb + hb + mb);
            uint8_t * pl = hv.data(), * ph = pl + lb, * pm = ph + hb;
            for (size_t r = 0; r < rows; ++r)
                for (size_t b = 0; b < nsb; ++b) {
                    const uint8_t * blk = t.data + (r * nsb + b) * 210;
                    const size_t i = r * nsb + b;
                    std::memcpy(pl + i * 128, blk, 128);
                    std::memcpy(ph + i * 64, blk + 128, 64);
                    std::memcpy(pm + i * 18, blk + 192, 18);
                }
            q_.memcpy(dst, hv.data(), hv.size()).wait();
            rel();
            device_bytes += hv.size();
            w.type = t.type;
            w.ktype = Q6_KP;
            for (int d = 0; d < 3; ++d) w.ne[d] = t.ne[d];
            w.p = dst;
            w.row_bytes = nsb * 128;
            w.aux = dst + lb;
            w.arb = nsb * 64;
            w.aux2 = dst + lb + hb;
            w.arb2 = nsb * 18;
            return w;
        }
        if (!host && repack && t.ne[1] > 1 && (t.type == q::Q8_0 || t.type == q::Q4_K || t.type == q::Q5_K || t.type == q::Q6_K)) {
            uint64_t tot = 0;
            const W k = load_weight(q_, &t, t.name, tot, allocs_, true);
            rel();
            device_bytes += tot;
            w.type = t.type;
            w.ktype = k.ktype;
            for (int d = 0; d < 3; ++d) w.ne[d] = t.ne[d];
            w.p = k.p;
            w.row_bytes = k.row_bytes;
            w.aux = k.aux;
            w.arb = k.aux_row_bytes;
            w.aux2 = k.aux2;
            w.arb2 = k.aux2_row_bytes;
            return w;
        }
        w.type = w.ktype = t.type;
        if (!host && t.type == q::BF16 && t.ne[1] > 1 && getenv("Q4_BF16_TO_F16")) {
            // BF16 matrices as F16 (the GEMM library and the f16 kernels take them directly) when the values fit
            const size_t n = (size_t) t.n_bytes / 2;
            std::vector<uint16_t> hv(n);
            const uint16_t * src = (const uint16_t *) t.data;
            float amax = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                const float v = sycl::bit_cast<float>((uint32_t) src[i] << 16);
                amax = std::max(amax, std::fabs(v));
                hv[i] = sycl::bit_cast<uint16_t>((sycl::half) v);
            }
            if (amax < 60000.0f) {
                for (int d = 0; d < 3; ++d) w.ne[d] = t.ne[d];
                w.type = w.ktype = q::F16;
                w.row_bytes = (size_t) t.ne[0] * 2;
                uint8_t * dst = sycl::malloc_device<uint8_t>(t.n_bytes, q_);
                if (!dst) throw std::runtime_error("qwen4: allocation failed for " + t.name);
                allocs_.push_back(dst);
                q_.memcpy(dst, hv.data(), t.n_bytes).wait();
                rel();
                device_bytes += t.n_bytes;
                w.p = dst;
                return w;
            }
        }
        for (int d = 0; d < 3; ++d) w.ne[d] = t.ne[d];
        w.row_bytes = row_bytes_of(t.type, t.ne[0]);
        uint8_t * dst = !host ? sycl::malloc_device<uint8_t>(t.n_bytes, q_) : pool ? pool->take(t.n_bytes) : sycl::malloc_host<uint8_t>(t.n_bytes, q_);
        if (!dst) throw std::runtime_error("qwen4: allocation failed for " + t.name);
        const bool there = host && pool && pool->filled;  // another process loaded it
        if (!host || !pool) allocs_.push_back(dst);
        const bool rp = host && t.ne[2] > 1 && t.ne[0] % 256 == 0 && !getenv("Q4_NO_EXP_REPACK") &&
                        (t.type == q::IQ3_XXS || t.type == q::IQ3_S || t.type == q::IQ4_XS);
        const bool rpk = host && t.ne[2] > 1 && t.ne[0] % 256 == 0 && !getenv("Q4_NO_EXP_REPACK") && !getenv("Q4_NO_KE") &&
                         (t.type == q::Q4_K || t.type == q::Q5_K || t.type == q::Q6_K);
        if (rp) {
            if (!there) repack_experts(t.type, t.data, dst, (int) t.ne[0], (int) t.ne[1], (int) t.ne[2]);
            w.ktype = t.type == q::IQ3_XXS ? IQ3_XXSR : t.type == q::IQ3_S ? IQ3_SR : IQ4_XSR;
        } else if (rpk) {
            if (!there) repack_experts_k(t.type, t.data, dst, (int) t.ne[0], (int) t.ne[1], (int) t.ne[2]);
            w.ktype = t.type == q::Q4_K ? Q4_KE : t.type == q::Q5_K ? Q5_KE : Q6_KE;
        } else if (host) {
            if (!there) std::memcpy(dst, t.data, t.n_bytes);
        } else {
            q_.memcpy(dst, t.data, t.n_bytes).wait();
        }
        rel();
        (host ? host_bytes : device_bytes) += t.n_bytes;
        w.p = dst;
        return w;
    };
    auto dev = [&](const std::string & n) { return load(need(f, n), false); };
    auto opt = [&](const std::string & n) { const GgufTensor * t = f.tensor(n); return t ? load(*t, false) : Wt{}; };
    tok_embd = dev("token_embd.weight");
    output = dev("output.weight");
    out_hc_norm = dev("output_hc_norm.weight");
    out_hc_down = dev("output_hc_down.weight");
    out_hc_up = dev("output_hc_up.weight");
    layers.resize(blocks);
    for (int il = 0; il < blocks; ++il) {
        Layer & L = layers[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        L.hc_attn_norm = dev(b + "hc_attn_norm.weight");
        L.hc_attn_down = dev(b + "hc_attn_down_inject.weight");
        L.hc_attn_up = dev(b + "hc_attn_up.weight");
        L.hc_ffn_norm = dev(b + "hc_ffn_norm.weight");
        L.hc_ffn_down = dev(b + "hc_ffn_down_inject.weight");
        L.hc_ffn_up = dev(b + "hc_ffn_up.weight");
        if (hp.recurrent[il]) {
            L.qkv_gate = dev(b + "attn_qkv_gate.weight");
            L.conv1d = dev(b + "ssm_conv1d.weight");
            L.dt_bias = dev(b + "ssm_dt.bias");
            L.ssm_a = dev(b + "ssm_a");
            L.beta_alpha = dev(b + "ssm_beta_alpha.weight");
            L.ssm_norm = dev(b + "ssm_norm.weight");
            L.ssm_out = dev(b + "ssm_out.weight");
        } else {
            L.wq = dev(b + "attn_q.weight");
            L.wk = dev(b + "attn_k.weight");
            L.wv = dev(b + "attn_v.weight");
            L.wo = dev(b + "attn_output.weight");
            L.q_norm = dev(b + "attn_q_norm.weight");
            L.k_norm = dev(b + "attn_k_norm.weight");
            L.idx_q = dev(b + "indexer.q_proj.weight");
            L.idx_k = dev(b + "indexer.k_proj.weight");
            L.idx_q_norm = dev(b + "indexer.q_norm.weight");
            L.idx_k_norm = dev(b + "indexer.k_norm.weight");
        }
        if (il == hp.ple_layer) {
            L.ple_key = dev(b + "ple_key.weight");
            L.ple_value = dev(b + "ple_value.weight");
            L.ple_norm_key = dev(b + "ple_norm_key.weight");
            L.ple_norm_query = dev(b + "ple_norm_query.weight");
            L.ple_norm_conv = dev(b + "ple_norm_conv.weight");
            L.ple_conv1d = dev(b + "ple_conv1d.weight");
        }
        L.gate_inp = dev(b + "ffn_gate_inp.weight");
        if (host_from) {  // the other model's pinned host copies (visible to this card: one context)
            const Layer & H = host_from->layers.at(il);
            L.gate_exps = H.gate_exps;
            L.up_exps = H.up_exps;
            L.down_exps = H.down_exps;
        } else {
            L.gate_exps = load(need(f, b + "ffn_gate_exps.weight"), true);
            L.up_exps = load(need(f, b + "ffn_up_exps.weight"), true);
            L.down_exps = load(need(f, b + "ffn_down_exps.weight"), true);
        }
        L.gate_inp_shexp = dev(b + "ffn_gate_inp_shexp.weight");
        L.gate_shexp = dev(b + "ffn_gate_shexp.weight");
        L.up_shexp = dev(b + "ffn_up_shexp.weight");
        L.down_shexp = dev(b + "ffn_down_shexp.weight");
        if (il == hp.n_layer) {
            L.eh_proj = dev(b + "nextn.eh_proj.weight");
            L.enorm = dev(b + "nextn.enorm.weight");
            L.hnorm = dev(b + "nextn.hnorm.weight");
            L.head_norm = dev(b + "nextn.hc_head_norm.weight");
            L.head_down = dev(b + "nextn.hc_head_down.weight");
            L.head_up = dev(b + "nextn.hc_head_up.weight");
        }
        (void) opt;
    }
    if (host_from) {  // the n-gram table: the other model's mapping
        ple_table = host_from->ple_table;
        ple_type = host_from->ple_type;
        ple_row_bytes = host_from->ple_row_bytes;
        return;
    }
    const GgufTensor & pt = need(*f1_, "per_layer_token_embd.weight");
    ple_table = pt.data;
    ple_type = pt.type;
    ple_row_bytes = row_bytes_of(pt.type, pt.ne[0]);
    if (!getenv("Q4_PLE_NOADV")) {  // looked up at random, a few rows a token: no readahead around each fault
        const uintptr_t pg = 4096, a = (uintptr_t) pt.data & ~(pg - 1), b = ((uintptr_t) pt.data + pt.n_bytes + pg - 1) & ~(pg - 1);
        madvise((void *) a, b - a, MADV_RANDOM);
    }
    if (pt.ne[0] != hp.ple_dim) throw std::runtime_error("qwen4: unexpected n-gram table width");
    if (tp_n > 1) {  // the shard's own sizes
        hp.n_head /= tp_n;
        hp.n_head_kv /= tp_n;
        hp.ssm_groups /= tp_n;
        hp.ssm_heads /= tp_n;
        hp.n_ff_exp /= tp_n;
        hp.n_ff_shexp /= tp_n;
    }
}

size_t Model::pool_bytes(const std::string & path) {
    const GgufFile f(path);
    if (!f.find("general.architecture") || f.get("general.architecture").s != "qwen4exp") return 0;
    size_t n = 0;
    const int blocks = (int) f.get("qwen4exp.block_count").as_int();
    for (int il = 0; il < blocks; ++il)
        for (const char * w : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            n += HostPool::padded(need(f, "blk." + std::to_string(il) + "." + w).n_bytes);
    return n;
}

Model::~Model() {
    q_.wait();
    for (void * p : allocs_) sycl::free(p, q_);
}

// ---------------------------------------------------------------------------------------------------------------
// engine

uint64_t Engine::free_vram() const {
    const uint64_t fr = describe(q_.get_device()).free_bytes;
    return tp_.vram_cap ? std::min(fr, tp_.vram_cap) : fr;
}

void Engine::set_link(TpLink * l) {
    link_ = l;
    tpx_n_ = mb_n_ = 0;
}

void Engine::prepare() {
    if (fused_on() && !fused_) fused_alloc();
    ensure_sampler();
    q_.wait();
}

// Tensor parallel: buf holds this shard's partial sum (n floats), afterwards both shards hold p0 + p1 (float addition
// commutes, so both get the same bits and route to the same experts). The partial goes to where the other shard
// reads it (its card's memory with peer-to-peer access, else pinned host memory); this host thread waits for its own
// copy, publishes it, and queues the add once the other shard has published too (src/tp.h). Ping-pong halves: a shard
// can only overwrite a half after the other has passed the exchange that read it.
void Engine::xchg(float * buf, size_t n) {
    if (!link_) return;
    if (cpu_pend_ >= 0) cpu_flush();  // the CPU's experts are part of this shard's MoE partial
    TpLink & L = *link_;
    const int me = m_.hp.tp_i, ot = 1 - me;
    if (n > L.max_floats) throw std::runtime_error("qwen4 tensor parallel: exchange bigger than the link's buffers");
    const int pp = (int) (tpx_n_++ & 1);
    const float * other = L.rd[me][pp];
    const sycl::event copy = q_.memcpy(L.wr[me][pp], buf, n * sizeof(float));
    L.put(me, mb_n_, copy);
    L.take(ot, mb_n_);
    ++mb_n_;
    q_.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { buf[i] += other[i]; });
}

Engine::Engine(sycl::queue & q, const Model & m, int n_ctx, int chunk, int kv_bits, const TpOpts & tp)
    : q_(q), m_(m), n_ctx_(n_ctx), tp_(tp) {
    kv_bits_ = getenv("Q4_KV") ? atoi(getenv("Q4_KV")) : kv_bits;
    if (kv_bits_ != 16 && kv_bits_ != 8 && kv_bits_ != 4) throw std::runtime_error("qwen4 engine: K/V bits 16, 8 or 4");
    const Hp & h = m.hp;
    if (chunk <= 0 && !getenv("Q4_CHUNK")) {
        // prompt chunk: 4096 (+8-9% over 2048 at 8k / 16k on a B580: half the PCIe expert traffic a token; the lent
        // cache slots hold its scratch, the cache keeps its size; 8192: +2% more, 90 MB left), 2048 (~25% faster prompts
        // than 1024) when the hot-expert cache still gets >= 64 slots with its larger scratch (~385 KB a chunk token),
        // else 1024, else 512. Estimated from the free VRAM before the engine's allocations (the same terms as the
        // cache sizing below).
        const int nL = h.n_layer + (h.has_mtp ? 1 : 0);
        size_t per_slot = 0, maxe = 0;
        int nattn = 0;
        for (int il = 0; il < nL; ++il) {
            const Layer & L = m.layers[il];
            const size_t t = ((size_t) L.gate_exps.ne[1] * L.gate_exps.row_bytes + (size_t) L.up_exps.ne[1] * L.up_exps.row_bytes +
                              (size_t) L.down_exps.ne[1] * L.down_exps.row_bytes + 255) / 256 * 256;
            per_slot += t;
            maxe = std::max(maxe, t);
            nattn += !h.recurrent[il];
        }
        const double fr = (double) free_vram();
        const double margin = (double) ((uint64_t) (getenv("Q4_MARGIN_MB") ? atoi(getenv("Q4_MARGIN_MB")) : 320) << 20);
        const double kv = (double) nattn * ((double) n_ctx * h.n_head_kv * kv_rb(kv_bits_) * 2 + (double) (n_ctx / h.idx_pool + 1) * h.idx_dim * 4) +
                          (double) SQ * (n_ctx / h.idx_pool + 1) * 4 + (double) n_ctx * h.n_head * 4;
        const double other = 450.0 * (1 << 20) + 24.0 * maxe;  // snapshots, MTP rows, attention partials, decode staging
        chunk = 512;
        // 4096 with lending (lend_begin): the cache's own slots (S0) hold the scratch and the staging areas in V of them
        const double S0 = (fr - margin - kv - other) / (double) per_slot;
        const double V4 = ((double) 4096 * 385 * 1024 + 2.0 * (h.n_expert - S0) * maxe) / ((double) per_slot - 2.0 * maxe);
        const bool lend4 = !getenv("Q4_NO_LEND") && S0 < h.n_expert && S0 >= 64 && S0 - V4 >= 32;
        for (int tb : {4096, 2048, 1024}) {
            const double avail = fr - margin - kv - other - (double) tb * 385 * 1024;
            const double S = (avail - 2.0 * h.n_expert * maxe) / ((double) per_slot - 2.0 * maxe);
            if (S >= 64 || S >= h.n_expert || (tb == 4096 && lend4)) {
                chunk = tb;
                break;
            }
        }
    }
    auto dev = [&](size_t n) {
        float * p = sycl::malloc_device<float>(n, q_);
        if (!p) throw std::runtime_error("qwen4 engine: allocation failed");
        allocs_.push_back(p);
        return p;
    };
    const int D = h.n_embd, HD = h.hc * D;
    res_ = dev(HD);
    for (int il = 0; il < h.n_layer + (h.has_mtp ? 1 : 0); ++il) {
        if (h.recurrent[il]) {
            conv_.push_back(dev((size_t) (h.ssm_conv - 1) * h.conv_ch()));
            ssm_.push_back(dev((size_t) h.ssm_heads * h.ssm_state * h.ssm_state));
            kc_.push_back(nullptr);
            vc_.push_back(nullptr);
        } else {
            conv_.push_back(nullptr);
            ssm_.push_back(nullptr);
            if (h.head_dim != 256) throw std::runtime_error("qwen4 engine: K/V rows of 256");
            const size_t n = (size_t) n_ctx * h.n_head_kv * kv_rb(kv_bits_);
            kc_.push_back(sycl::malloc_device<uint8_t>(n, q_));
            vc_.push_back(sycl::malloc_device<uint8_t>(n, q_));
            if (!kc_.back() || !vc_.back()) throw std::runtime_error("qwen4 engine: KV allocation failed");
            allocs_.push_back(kc_.back());
            allocs_.push_back(vc_.back());
        }
    }
    ple_hist_ = dev((size_t) (h.ple_conv - 1) * h.ple_ngram * HD);
    x_ = dev(HD);
    xn_ = dev(HD);
    mixed_ = dev(D);
    inject_ = dev(8);
    lo_ = dev(h.hc_rank + 8);
    gate_ = dev(HD);
    t0_ = dev(16384);
    t1_ = dev(16384);
    t2_ = dev(16384);
    t3_ = dev((size_t) std::max(16384, n_ctx * h.n_head));
    out_ = dev(D);
    qscratch(q_);
    logits_ = dev(h.n_vocab);
    ids_ = sycl::malloc_device<int32_t>(16, q_);
    wts_ = dev(16);
    allocs_.push_back(ids_);
    logits_host_.resize(h.n_vocab);
    att_part_ = dev((size_t) 16 * h.n_head_kv * 64 * 8 * 258);
    shb_ = dev((size_t) 16 * D);
    sh_t_ = dev((size_t) 16 * (3 * h.n_ff_shexp + 16) + 16);
    {
        // raw indexer keys are only read to pool their block: a ring over the last chunk (+ the block it starts in)
        const int tb = chunk > 0 ? chunk : getenv("Q4_CHUNK") ? std::max(16, atoi(getenv("Q4_CHUNK"))) : 1024;
        kring_ = (std::max(tb, 16) + 2 * h.idx_pool + 3) / h.idx_pool * h.idx_pool;
        kr_tmp_ = dev((size_t) std::max(tb, 16) * h.idx_dim);
    }
    for (int il = 0; il < h.n_layer + (h.has_mtp ? 1 : 0); ++il) {
        if (h.recurrent[il]) {
            kraw_.push_back(nullptr);
            kpl_.push_back(nullptr);
        } else {
            kraw_.push_back(dev((size_t) kring_ * h.idx_dim));
            kpl_.push_back(dev((size_t) (n_ctx / h.idx_pool + 1) * h.idx_dim));
        }
    }
    {
        const size_t TBs = chunk > 0 ? chunk : getenv("Q4_CHUNK") ? std::max(16, atoi(getenv("Q4_CHUNK"))) : 1024;
        iq_ = dev(TBs * h.idx_heads * h.idx_dim);
        isc_ = dev((size_t) SQ * (n_ctx / h.idx_pool + 1));
        sel_ = sycl::malloc_device<int32_t>(TBs * SEL_MAX, q_);
        sel_n_ = sycl::malloc_device<int32_t>(TBs, q_);
        allocs_.push_back(sel_);
        allocs_.push_back(sel_n_);
        if (h.idx_top_k + h.idx_pool - 1 > SEL_MAX) throw std::runtime_error("qwen4: indexer budget");
    }
    // speculative decoding: per-token snapshots of the recurrent state for SPEC_MAX_ - 1 tokens
    SPEC_MAX_ = getenv("Q4_SPEC_MAX") ? std::max(2, atoi(getenv("Q4_SPEC_MAX"))) : FT;  // checks up to the fused pass
    if (h.has_mtp && !getenv("Q4_NO_SPEC")) {
        const size_t SV = SPEC_MAX_ - 1;
        for (int il = 0; il < h.n_layer + 1; ++il) {
            if (il < h.n_layer && h.recurrent[il]) {
                ssm_save_.push_back(dev(SV * h.ssm_heads * h.ssm_state * h.ssm_state));
                conv_save_.push_back(dev(SV * (h.ssm_conv - 1) * h.conv_ch()));
            } else {
                ssm_save_.push_back(nullptr);
                conv_save_.push_back(nullptr);
            }
        }
        ple_save_ = dev(SV * (h.ple_conv - 1) * h.ple_ngram * HD);
    } else {
        SPEC_MAX_ = 0;
    }
    if (h.has_mtp) {
        MR_ = 512;
        m_res_ = dev((size_t) MR_ * HD);
        m_hin_ = dev((size_t) MR_ * HD);
        pending_h_ = dev(HD);
    }
    cq_ = std::make_unique<sycl::queue>(make_queue_in(q_.get_context(), q_.get_device()));
    // batched path scratch: a chunk of TB_ tokens (big: the prompt chunk; small: 128 rows for decode, checks, MTP rows
    // and short prompts; the big set may be lent from the expert cache, see lend_begin)
    const int big_tb = chunk > 0 ? chunk : getenv("Q4_CHUNK") ? std::max(16, atoi(getenv("Q4_CHUNK"))) : 1024;
    const int small_tb = std::min(128, big_tb);
    {
        b_logits_ = dev((size_t) 16 * h.n_vocab);
        const size_t NP = (size_t) big_tb * h.n_used, maxt = NP / NT + h.n_expert;
        b_meta_host_ = sycl::malloc_host<int32_t>(3 * NP + 2 * maxt, q_);
        b_ptr_host_ = sycl::malloc_host<const uint8_t *>(3 * maxt, q_);
        allocs_.insert(allocs_.end(), {(void *) b_meta_host_, (void *) b_ptr_host_});
        uint8_t * sb = sycl::malloc_device<uint8_t>(scratch_bytes(small_tb), q_);
        if (!b_meta_host_ || !b_ptr_host_ || !sb) throw std::runtime_error("qwen4 engine: allocation failed");
        allocs_.push_back(sb);
        bs_small_ = carve_scratch(sb, small_tb);
        set_scratch(bs_small_);
    }
    // hot-expert cache: every layer gets the same number of slots, from the VRAM left above a margin
    // (Q4_CACHE_SLOTS sets it); slot = [gate | up | down] of one expert
    for (int il = 0; il < h.n_layer + (h.has_mtp ? 1 : 0); ++il) {
        const Layer & L = m.layers[il];
        ExpertSizes es;
        es.g = (size_t) L.gate_exps.ne[1] * L.gate_exps.row_bytes;
        es.u = (size_t) L.up_exps.ne[1] * L.up_exps.row_bytes;
        es.d = (size_t) L.down_exps.ne[1] * L.down_exps.row_bytes;
        es.total = (es.g + es.u + es.d + 255) / 256 * 256;
        esz_.push_back(es);
        max_expert_ = std::max(max_expert_, es.total);
    }
    stage_n_ = getenv("Q4_STAGE") ? std::max(8, atoi(getenv("Q4_STAGE"))) : 24;  // experts a small batch can miss (staged)
    stage_ = sycl::malloc_device<uint8_t>((size_t) stage_n_ * max_expert_, q_);
    ptr_dev_ = sycl::malloc_device<const uint8_t *>(3 * h.n_used, q_);
    ids_host_ = sycl::malloc_host<int32_t>(16 * h.n_used, q_);
    ptr_host_ = sycl::malloc_host<const uint8_t *>(3 * 128, q_);
    allocs_.insert(allocs_.end(), {(void *) stage_, (void *) ptr_dev_, (void *) ids_host_, (void *) ptr_host_});
    size_t per_slot = 0;
    for (const auto & es : esz_) per_slot += es.total;
    const uint64_t margin = (uint64_t) (getenv("Q4_MARGIN_MB") ? atoi(getenv("Q4_MARGIN_MB")) : 320) << 20;  // measured: a long prompt uses ~90 MB of it (GEMM scratch)
    const uint64_t fr = free_vram();
    // the prompt staging areas (two: the next layer's uncached experts stream in while this layer runs) hold a
    // layer's uncached experts each: (n_expert - slots) of them
    const int64_t big_b = big_tb > small_tb ? (int64_t) scratch_bytes(big_tb) : 0;
    // without lending: the big scratch and the staging areas allocated beside the cache
    const int64_t avail = (int64_t) fr - (int64_t) margin - big_b - 2 * (int64_t) h.n_expert * (int64_t) max_expert_;
    const int64_t nolend = avail > 0 ? avail / (int64_t) (per_slot - 2 * max_expert_) : 0;
    // lending: every byte above the margin is cache; the last V slots of each layer double as the prompt's scratch and
    // staging (big_b + two areas for the experts outside slots [0, S1))
    int64_t S_total = std::min<int64_t>(h.n_expert, ((int64_t) fr - (int64_t) margin) / (int64_t) per_slot), V = 0;
    while (V < S_total && (int64_t) V * (int64_t) per_slot < big_b + 2 * (int64_t) (h.n_expert - (S_total - V)) * (int64_t) max_expert_) ++V;
    lend_ = big_b > 0 && !getenv("Q4_NO_LEND") && !getenv("Q4_CACHE_SLOTS") && nolend < h.n_expert && S_total - V >= 16 &&
            S_total > nolend;
    if (lend_) {
        slots_ = (int) S_total;
        S1_ = (int) (S_total - V);
        lend_base_ = sycl::malloc_device<uint8_t>((size_t) V * per_slot, q_);
        if (!lend_base_) throw std::runtime_error("qwen4 engine: expert cache allocation failed");
        allocs_.push_back(lend_base_);
        bs_big_ = carve_scratch(lend_base_, big_tb);
        bstage_big_ = lend_base_ + (scratch_bytes(big_tb) + 255) / 256 * 256;
        bstage_big_n_ = h.n_expert - S1_;
        bstage_n_ = 0;  // outside a lent prompt: no staging (short prompts read uncached experts from host memory)
    } else {
        slots_ = getenv("Q4_CACHE_SLOTS") ? atoi(getenv("Q4_CACHE_SLOTS")) : (int) nolend;
        slots_ = std::max(0, std::min(slots_, h.n_expert));
        S1_ = slots_;
        if (big_b) {
            uint8_t * bb = sycl::malloc_device<uint8_t>((size_t) big_b, q_);
            if (!bb) throw std::runtime_error("qwen4 engine: prompt scratch allocation failed");
            allocs_.push_back(bb);
            bs_big_ = carve_scratch(bb, big_tb);
            set_scratch(bs_big_);  // permanent
        }
        bstage_n_ = h.n_expert - slots_;
        if (bstage_n_) {
            bstage_ = sycl::malloc_device<uint8_t>((size_t) 2 * bstage_n_ * max_expert_, q_);
            if (!bstage_) throw std::runtime_error("qwen4 engine: staging allocation failed");
            allocs_.push_back(bstage_);
        }
    }
    pf_idx_.assign(2, std::vector<int>(h.n_expert, -1));
    if (getenv("Q4_COPYTEST") && bstage_n_) {  // host -> VRAM throughput of the expert copies
        const Layer & L0 = m.layers[0];
        const ExpertSizes & es = esz_[0];
        auto cq = make_queue_in(q_.get_context(), q_.get_device());
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int n = 0; n < bstage_n_; ++n) {
                uint8_t * st = bstage_ + (size_t) n * max_expert_;
                cq.memcpy(st, L0.gate_exps.p + (size_t) n * es.g, es.g);
                cq.memcpy(st + es.g, L0.up_exps.p + (size_t) n * es.u, es.u);
                cq.memcpy(st + es.g + es.u, L0.down_exps.p + (size_t) n * es.d, es.d);
            }
            cq.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "copy test: %d experts, %.1f MB in %.2f ms = %.2f GB/s\n", bstage_n_, bstage_n_ * es.total / 1e6, ms,
                         bstage_n_ * es.total / 1e6 / ms);
        }
    }
    const int nL = h.n_layer + (h.has_mtp ? 1 : 0);  // the MTP block's experts are cached like a layer's
    cmap_.assign(nL, std::vector<int>(h.n_expert, -1));
    slot_e_.assign(nL, std::vector<int>(slots_, -1));
    cnt_.assign(nL, std::vector<double>(h.n_expert, 0.0));
    {
        size_t lofs = 0;
        for (int il = 0; il < h.n_layer + (h.has_mtp ? 1 : 0); ++il) {
            cache_.push_back(S1_ ? sycl::malloc_device<uint8_t>((size_t) S1_ * esz_[il].total, q_) : nullptr);
            if (S1_ && !cache_.back()) throw std::runtime_error("qwen4 engine: expert cache allocation failed");
            if (cache_.back()) allocs_.push_back(cache_.back());
            cache2_.push_back(lend_ ? lend_base_ + lofs : nullptr);
            lofs += (size_t) (slots_ - S1_) * esz_[il].total;
            for (int sl = 0; sl < slots_; ++sl) load_slot(il, sl, sl);
        }
    }
    q_.wait();
    if (getenv("Q4_MVTEST")) {  // decode matrix-vector throughput per weight shape / format
        auto bytes_of = [&](const Wt & w) {
            return (double) w.row_bytes * w.ne[1] + (double) w.arb * w.ne[1] + (double) w.arb2 * w.ne[1];
        };
        const Layer & Ld = m.layers[0], & Lq = m.layers[3];
        struct T1 { const char * n; const Wt * w; } tests[] = {
            {"qkv_gate Q5_KR 2048x12288", &Ld.qkv_gate}, {"ssm_out Q8_0R 4096x2048", &Ld.ssm_out},
            {"hc_down Q8_0R 8192x260", &Ld.hc_attn_down}, {"hc_up Q8_0R 256x8192", &Ld.hc_attn_up},
            {"wq Q8_0R 2048x8192", &Lq.wq}, {"router F32 2048x256", &Ld.gate_inp}, {"shexp gate Q5_KR 2048x512", &Ld.gate_shexp},
            {"head Q6_KR 2048x248320", &m.output}};
        for (auto & tt : tests) {
            const Wt & w = *tt.w;
            for (int i = 0; i < 5; ++i) mv(q_, w, t0_, t1_);
            q_.wait();
            const int R = 50;
            const auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < R; ++i) mv(q_, w, t0_, t1_ == nullptr ? t2_ : (w.ne[1] > 16384 ? logits_ : t1_));
            q_.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / R;
            std::fprintf(stderr, "mvtest %-28s %8.1f us  %6.1f GB/s\n", tt.n, us, bytes_of(w) / us / 1e3);
        }
    }
#ifdef INK_MKL
    if (getenv("Q4_DQTEST") && slots_ >= 64) {  // decode throughput: gate matrices of 64 cached experts of layer 0
        const Layer & L0 = m.layers[0];
        sycl::half * out = sycl::malloc_device<sycl::half>((size_t) 512 * 2048, q_);
        Wt w = L0.gate_exps;
        for (int rep = 0; rep < 2; ++rep) {
            q_.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (int e = 0; e < 64; ++e) {
                w.p = cache_[0] + (size_t) e * esz_[0].total;
                dispatch_q8(w.ktype, [&](auto tag) { k_dequant<decltype(tag)::value>(q_, w, 512, 2048, out); });
            }
            q_.wait();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "dequant test: 64 x 1M values in %.2f ms = %.1f G values/s\n", ms, 64 * 1.048576e6 / ms / 1e6);
        }
        sycl::free(out, q_);
    }
#endif
    {
        // device-side routing tables (route_small): slot per (layer, expert), the pinned host copies, usage counters
        const int nL = (int) cmap_.size();
        cmap_dev_ = sycl::malloc_device<int32_t>((size_t) nL * h.n_expert, q_);
        hptr_dev_ = sycl::malloc_device<const uint8_t *>((size_t) nL * h.n_expert * 3, q_);
        cnt_dev_ = sycl::malloc_device<uint32_t>((size_t) nL * h.n_expert, q_);
        r_ids_ = sycl::malloc_device<int32_t>(16 * h.n_used, q_);
        r_wts_ = sycl::malloc_device<float>(16 * h.n_used, q_);
        r_ptr_ = sycl::malloc_device<const uint8_t *>(3 * 128, q_);
        allocs_.insert(allocs_.end(), {(void *) cmap_dev_, (void *) hptr_dev_, (void *) cnt_dev_, (void *) r_ids_, (void *) r_wts_, (void *) r_ptr_});
        std::vector<const uint8_t *> hp((size_t) nL * h.n_expert * 3);
        for (int il = 0; il < nL; ++il) {
            const Layer & L = m.layers[il];
            const ExpertSizes & es = esz_[il];
            for (int e = 0; e < h.n_expert; ++e) {
                hp[((size_t) il * h.n_expert + e) * 3] = L.gate_exps.p + (size_t) e * es.g;
                hp[((size_t) il * h.n_expert + e) * 3 + 1] = L.up_exps.p + (size_t) e * es.u;
                hp[((size_t) il * h.n_expert + e) * 3 + 2] = L.down_exps.p + (size_t) e * es.d;
            }
        }
        q_.memcpy(hptr_dev_, hp.data(), hp.size() * sizeof(void *));
        q_.fill(cnt_dev_, 0u, (size_t) nL * h.n_expert);
        upload_cmap();
        q_.wait();
    }
    std::fprintf(stderr, "qwen4: hot-expert cache %d of %d experts per layer (%.2f GiB), prompt chunk %d%s\n", slots_, h.n_expert,
                 (double) slots_ * per_slot / 1073741824.0, big_tb,
                 lend_ ? (", " + std::to_string(slots_ - S1_) + " slots lent to long prompts").c_str() : "");
    reset();
}

// the batched path's scratch for chunks of tb tokens, carved from one block (256-byte aligned pieces)
size_t Engine::scratch_bytes(int tb) const {
    const Hp & h = m_.hp;
    const size_t TB = tb, W = 16384, HD = (size_t) h.hc * h.n_embd, D = h.n_embd;
    const size_t NP = TB * h.n_used, maxt = NP / NT + h.n_expert;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    return al(TB * HD * 4) * 2 + al(TB * D * 4) * 2 + al(TB * h.hc * 4) + al(TB * (h.hc_rank + 8) * 4) + al(TB * W * 4) * 4 + al(TB * W) +
           al(TB * W / 32 * 4) * 2 + al(TB * h.n_used * 4) * 2 + al((3 * NP + 2 * maxt) * 4) + al(3 * maxt * sizeof(void *));
}

Engine::BScratch Engine::carve_scratch(uint8_t * base, int tb) const {
    const Hp & h = m_.hp;
    const size_t TB = tb, W = 16384, HD = (size_t) h.hc * h.n_embd, D = h.n_embd;
    const size_t NP = TB * h.n_used, maxt = NP / NT + h.n_expert;
    size_t o = 0;
    auto take = [&](size_t b) {
        uint8_t * p = base + o;
        o += (b + 255) / 256 * 256;
        return p;
    };
    BScratch s;
    s.tb = tb;
    s.res = (float *) take(TB * HD * 4);
    s.xn = (float *) take(TB * HD * 4);
    s.mixed = (float *) take(TB * D * 4);
    s.inj = (float *) take(TB * h.hc * 4);
    s.lo = (float *) take(TB * (h.hc_rank + 8) * 4);
    s.a = (float *) take(TB * W * 4);
    s.b = (float *) take(TB * W * 4);
    s.c = (float *) take(TB * W * 4);
    s.d = (float *) take(TB * W * 4);
    s.out = (float *) take(TB * D * 4);
    s.q = (int8_t *) take(TB * W);
    s.qd = (float *) take(TB * W / 32 * 4);
    s.qs = (float *) take(TB * W / 32 * 4);
    s.wts = (float *) take(TB * h.n_used * 4);
    s.ids = (int32_t *) take(TB * h.n_used * 4);
    s.meta = (int32_t *) take((3 * NP + 2 * maxt) * 4);
    s.ptr = (const uint8_t **) take(3 * maxt * sizeof(void *));
    return s;
}

void Engine::set_scratch(const BScratch & s) {
    b_res_ = s.res, b_xn_ = s.xn, b_mixed_ = s.mixed, b_inj_ = s.inj, b_lo_ = s.lo;
    b_a_ = s.a, b_b_ = s.b, b_c_ = s.c, b_d_ = s.d, b_out_ = s.out;
    b_q_ = s.q, b_qd_ = s.qd, b_qs_ = s.qs, b_wts_ = s.wts, b_ids_ = s.ids, b_meta_ = s.meta, b_ptr_ = s.ptr;
    TB_ = s.tb;
}

// a long prompt borrows the lendable slots: emptied (cache maps on the host and the device), then their region is the
// big scratch and the staging areas until lend_end
void Engine::lend_begin() {
    if (!lend_ || lent_) return;
    pull_cache();
    for (size_t il = 0; il < slot_e_.size(); ++il)
        for (int sl = S1_; sl < slots_; ++sl) {
            const int e = slot_e_[il][sl];
            if (e >= 0) cmap_[il][e] = -1;
            slot_e_[il][sl] = -1;
        }
    push_cache();
    q_.wait();
    set_scratch(bs_big_);
    bstage_ = bstage_big_;
    bstage_n_ = bstage_big_n_;
    lent_ = true;
}

// the region back to the cache: its slots stay empty until the refresh or decode's admissions fill them
void Engine::lend_end() {
    if (!lent_) return;
    q_.wait();
    set_scratch(bs_small_);
    bstage_ = nullptr;
    bstage_n_ = 0;
    lent_ = false;
}

void Engine::load_slot(int il, int sl, int e) {
    const Layer & L = m_.layers[il];
    const ExpertSizes & es = esz_[il];
    uint8_t * dst = slot_ptr(il, sl);
    q_.memcpy(dst, L.gate_exps.p + (size_t) e * es.g, es.g);
    q_.memcpy(dst + es.g, L.up_exps.p + (size_t) e * es.u, es.u);
    q_.memcpy(dst + es.g + es.u, L.down_exps.p + (size_t) e * es.d, es.d);
    if (slot_e_[il][sl] >= 0) cmap_[il][slot_e_[il][sl]] = -1;
    slot_e_[il][sl] = e;
    cmap_[il][e] = sl;
}

// the most-routed experts (decayed counts) into the slots; copies only the experts that change
void Engine::upload_cmap() {
    const int nL = (int) cmap_.size(), NE = m_.hp.n_expert;
    cmap_host_.resize((size_t) nL * NE);
    for (int il = 0; il < nL; ++il) std::copy(cmap_[il].begin(), cmap_[il].end(), cmap_host_.begin() + (size_t) il * NE);
    q_.memcpy(cmap_dev_, cmap_host_.data(), cmap_host_.size() * sizeof(int32_t));
}

void Engine::drain_fills() {
    if (cpu_ && fq_) {
        fq_->wait();
        std::fill(fill_pend_.begin(), fill_pend_.end(), 0);
    }
}

void Engine::pull_cache() {
    drain_fills();
    if (!dcache_ || !dcache_dirty_) return;
    const Hp & h = m_.hp;
    const int nL = nld_, NE = h.n_expert;
    std::vector<int32_t> cm((size_t) nL * NE), se((size_t) nL * std::max(slots_, 1));
    std::vector<float> sc((size_t) nL * NE);
    q_.memcpy(cm.data(), cmap_dev_, cm.size() * sizeof(int32_t));
    if (slots_) q_.memcpy(se.data(), slote_dev_, (size_t) nL * slots_ * sizeof(int32_t));
    q_.memcpy(sc.data(), score_dev_, sc.size() * sizeof(float)).wait();
    for (int il = 0; il < nL; ++il) {
        for (int e = 0; e < NE; ++e) {
            cmap_[il][e] = cm[(size_t) il * NE + e];
            cnt_[il][e] = sc[(size_t) il * NE + e];
        }
        for (int sl = 0; sl < slots_; ++sl) slot_e_[il][sl] = se[(size_t) il * slots_ + sl];
    }
    dcache_dirty_ = false;
}

// developer aid (Q4_CACHECHECK): every cached expert's slot bytes against its host copy
void Engine::check_cache() {
    drain_fills();
    pull_cache();
    const Hp & h = m_.hp;
    long bad = 0, n = 0;
    for (int il = 0; il < nld_; ++il) {
        const Layer & L = m_.layers[il];
        const ExpertSizes & es = esz_[il];
        std::vector<uint8_t> v(es.g + es.u + es.d);
        for (int sl = 0; sl < slots_; ++sl) {
            const int e = slot_e_[il][sl];
            if (e < 0) continue;
            q_.memcpy(v.data(), slot_ptr(il, sl), v.size()).wait();
            const bool ok = !std::memcmp(v.data(), L.gate_exps.p + (size_t) e * es.g, es.g) &&
                            !std::memcmp(v.data() + es.g, L.up_exps.p + (size_t) e * es.u, es.u) &&
                            !std::memcmp(v.data() + es.g + es.u, L.down_exps.p + (size_t) e * es.d, es.d);
            if (!ok && bad < 10) {
                size_t first = 0;
                const uint8_t * hp[3] = {L.gate_exps.p + (size_t) e * es.g, L.up_exps.p + (size_t) e * es.u, L.down_exps.p + (size_t) e * es.d};
                for (size_t i = 0; i < v.size(); ++i) {
                    const uint8_t hv = i < es.g ? hp[0][i] : i < es.g + es.u ? hp[1][i - es.g] : hp[2][i - es.g - es.u];
                    if (hv != v[i]) {
                        first = i;
                        break;
                    }
                }
                std::fprintf(stderr, "cache check: layer %d slot %d expert %d differs at byte %zu (g %zu u %zu d %zu)\n", il, sl, e, first, es.g, es.u, es.d);
            }
            bad += !ok;
            ++n;
        }
    }
    std::fprintf(stderr, "cache check: %ld of %ld cached experts differ\n", bad, n);
}

void Engine::push_cache() {
    drain_fills();
    upload_cmap();
    if (!dcache_) return;
    const Hp & h = m_.hp;
    const int nL = nld_, NE = h.n_expert;
    std::vector<int32_t> se((size_t) nL * std::max(slots_, 1));
    std::vector<float> sc((size_t) nL * NE);
    for (int il = 0; il < nL; ++il) {
        for (int e = 0; e < NE; ++e) sc[(size_t) il * NE + e] = (float) cnt_[il][e];
        for (int sl = 0; sl < slots_; ++sl) se[(size_t) il * slots_ + sl] = slot_e_[il][sl];
    }
    if (slots_) q_.memcpy(slote_dev_, se.data(), (size_t) nL * slots_ * sizeof(int32_t));
    q_.memcpy(score_dev_, sc.data(), sc.size() * sizeof(float)).wait();
}

void Engine::refresh_cache(bool trunk) {
    const Hp & h = m_.hp;
    if (!slots_) return;
    pull_cache();
    if (dcache_ && !trunk && nld_ == h.n_layer + (h.has_mtp ? 1 : 0)) return;  // every layer device-managed
    int loads = 0;
    const auto t0 = std::chrono::steady_clock::now();
    {
        const int nL = (int) cmap_.size();
        std::vector<uint32_t> c((size_t) nL * h.n_expert);
        q_.memcpy(c.data(), cnt_dev_, c.size() * sizeof(uint32_t)).wait();
        q_.fill(cnt_dev_, 0u, c.size());
        for (int il = 0; il < nL; ++il)
            for (int e = 0; e < h.n_expert; ++e) cnt_[il][e] += c[(size_t) il * h.n_expert + e];
    }
    for (int il = 0; il < h.n_layer + (h.has_mtp ? 1 : 0); ++il) {
        if (dcache_ && !trunk && il < nld_) continue;  // the device manages these layers between prompts
        std::vector<int> order(h.n_expert);
        for (int e = 0; e < h.n_expert; ++e) order[e] = e;
        const auto & c = cnt_[il];
        std::partial_sort(order.begin(), order.begin() + slots_, order.end(), [&](int a, int b) { return c[a] > c[b]; });
        std::vector<char> want(h.n_expert, 0);
        for (int i = 0; i < slots_; ++i) want[order[i]] = 1;
        std::vector<int> free_slots;
        for (int sl = 0; sl < slots_; ++sl)
            if (slot_e_[il][sl] < 0 || !want[slot_e_[il][sl]]) free_slots.push_back(sl);
        size_t f = 0;
        for (int i = 0; i < slots_ && f < free_slots.size(); ++i)
            if (cmap_[il][order[i]] < 0) {
                load_slot(il, free_slots[f++], order[i]);
                ++loads;
            }
        if (!dcache_ || il >= nld_) for (double & v : cnt_[il]) v *= 0.8;
    }
    push_cache();
    if (getenv("Q4_PROF")) {
        q_.wait();
        std::fprintf(stderr, "qwen4: cache refresh: %d experts loaded in %.1f ms\n", loads,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
}

Engine::~Engine() {
    q_.wait();
    if (cq_) cq_->wait();
    if (cq2_) cq2_->wait();
    if (fq_) fq_->wait();
    for (void * p : allocs_) sycl::free(p, q_);
    qscratch_free(q_);
}

void Engine::reset() {
    const Hp & h = m_.hp;
    for (size_t i = 0; i < conv_.size(); ++i)
        if (conv_[i]) {
            q_.fill(conv_[i], 0.0f, (size_t) (h.ssm_conv - 1) * h.conv_ch());
            q_.fill(ssm_[i], 0.0f, (size_t) h.ssm_heads * h.ssm_state * h.ssm_state);
        }
    q_.fill(ple_hist_, 0.0f, (size_t) (h.ple_conv - 1) * h.ple_ngram * h.hc * h.n_embd);
    if (pending_h_) q_.fill(pending_h_, 0.0f, (size_t) h.hc * h.n_embd);
    q_.wait();
    toks_.clear();
    catch_n_ = 0;
}

void Engine::emit(const std::string & name, int il, const float * p, int64_t n) {
    if (!hook) return;
    q_.wait();
    hook(il < 0 ? name : name + "-" + std::to_string(il), p, n);
}

// the hyper-connection mixer: per-stream RMSNorm, low-rank gate, gated mean of the streams; inject (4) if the down
// matrix has its 4 extra rows
void Engine::hc_mix(const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject, int il,
                    const char * tag) {
    const Hp & h = m_.hp;
    const int D = h.n_embd, hc = h.hc, rank = h.hc_rank;
    const std::string sfx = std::string(tag) == "ffn" ? "#1" : "";
    rms(q_, res, norm.f32(), D, xn_, D, hc, h.eps);
    if (il >= 0) emit("hc_norm-" + std::to_string(il) + sfx, -1, xn_, hc * D);
    mv(q_, down, xn_, lo_, 1.0f / (float) hc);
    float * lo = lo_;
    q_.parallel_for(sycl::range<1>(rank), [=](sycl::id<1> i) { lo[i] = silu(lo[i]); });
    mv(q_, up, lo_, gate_);
    if (il >= 0) emit("hc_gate-" + std::to_string(il) + sfx, -1, gate_, hc * D);
    if (il >= 0 && inject) emit("hc_inject-" + std::to_string(il) + sfx, -1, lo_ + rank, hc);
    const float * xn = xn_, * g = gate_;
    q_.parallel_for(sycl::range<1>(D), [=](sycl::id<1> i) {
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += xn[c * D + i] * sigm(g[c * D + i]);
        mixed[i] = s / (float) hc;
    });
    if (inject) {
        const float * src = lo_ + rank;
        q_.memcpy(inject, src, hc * sizeof(float));
    }
    (void) il;
    (void) tag;
}

void Engine::hc_combine(float * res, const float * out, const float * inject) {
    const int D = m_.hp.n_embd;
    q_.parallel_for(sycl::range<1>((size_t) m_.hp.hc * D), [=](sycl::id<1> i) {
        const int c = (int) i[0] / D, d = (int) i[0] % D;
        res[i] += out[d] * 2.0f * sigm(inject[c]);
    });
}

// PLE: the n-gram rows (host: hash + decode from the mapped table), key / value, gate, dilated causal conv
void Engine::ple(const float * res_in, float * res, int pos) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[h.ple_layer];
    const int D = h.n_embd, hc = h.hc, HD = hc * D, nh = (h.ple_ngram - 1) * h.ple_heads_per_ngram;
    std::vector<float> emb((size_t) nh * h.ple_dim);
    int64_t ctx[4];
    ctx[0] = toks_[pos];
    bool cut = false;
    for (int s = 1; s < h.ple_ngram; ++s) {
        const int64_t t = cut || pos - s < 0 ? -1 : toks_[pos - s];
        cut = cut || t < 0 || t == h.ple_eos;
        ctx[s] = cut ? h.ple_eos : t;
    }
    for (int n = 2; n <= h.ple_ngram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * h.ple_mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * h.ple_mult[j];
        for (int g = 0; g < h.ple_heads_per_ngram; ++g) {
            const int hi = (n - 2) * h.ple_heads_per_ngram + g;
            const uint64_t row = mixed % h.ple_vocab[hi] + h.ple_off[hi];
            const uint8_t * rp = m_.ple_table + row * m_.ple_row_bytes;
            const q::BlockShape bs = q::shape(m_.ple_type);
            for (int c = 0; c < h.ple_dim; c += 32)
                q::decode32(m_.ple_type, rp + (size_t) (c / bs.elems) * bs.bytes, (c % bs.elems) / 32, emb.data() + (size_t) hi * h.ple_dim + c);
        }
    }
    float * e = t0_;
    q_.memcpy(e, emb.data(), emb.size() * sizeof(float));
    emit("ple_embd", -1, e, (int64_t) emb.size());
    float * key = t1_, * val = t2_;
    mv(q_, L.ple_key, e, key);
    mv(q_, L.ple_value, e, val);
    rms(q_, key, L.ple_norm_key.f32(), D, key, D, hc, h.eps);
    float * qn = xn_;
    rms(q_, res_in, L.ple_norm_query.f32(), D, qn, D, hc, h.eps);
    float * gate = inject_;
    q_.parallel_for(sycl::nd_range<1>((size_t) hc * WG, WG), [=](sycl::nd_item<1> it) {
        const int c = (int) it.get_group(0), l = (int) it.get_local_id(0);
        float s = 0.0f;
        for (int i = l; i < D; i += WG) s += key[c * D + i] * qn[c * D + i];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / sycl::sqrt((float) D);
        if (l == 0) {
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
            gate[c] = sigm((s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f) * mag);
        }
    });
    emit("ple_gate", h.ple_layer, gate, hc);
    float * gated = t3_;
    q_.parallel_for(sycl::range<1>(HD), [=](sycl::id<1> i) { gated[i] = val[i % D] * gate[i / D]; });
    emit("ple_gated_value", h.ple_layer, gated, HD);
    float * nrm = t1_;
    rms(q_, gated, L.ple_norm_conv.f32(), D, nrm, D, hc, h.eps);
    // depthwise causal conv, kernel 4, dilation 3: taps at t - 9, t - 6, t - 3, t; history = the last 9 inputs
    const int K = h.ple_conv, dil = h.ple_ngram, hist = (K - 1) * dil;
    float * hs = ple_hist_, * co = t2_;
    const uint8_t * wp = L.ple_conv1d.p;
    const uint32_t wt = L.ple_conv1d.type;
    q_.parallel_for(sycl::range<1>(HD), [=](sycl::id<1> i) {
        const int c = (int) i[0];
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float w = wt == q::F16 ? q::f16(wp + 2 * (k + K * c)) : ((const float *) wp)[k + K * c];
            const int back = (K - 1 - k) * dil;  // tokens back
            const float x = back == 0 ? nrm[c] : hs[(size_t) (hist - back) * HD + c];
            s += w * x;
        }
        co[c] = silu(s);
        for (int j = 0; j + 1 < hist; ++j) hs[(size_t) j * HD + c] = hs[(size_t) (j + 1) * HD + c];
        hs[(size_t) (hist - 1) * HD + c] = nrm[c];
    });
    emit("ple_conv_out", h.ple_layer, co, HD);
    q_.parallel_for(sycl::range<1>(HD), [=](sycl::id<1> i) { res[i] = res_in[i] + gated[i] + co[i]; });
}

void Engine::deltanet(int il, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int CH = h.conv_ch(), KD = h.key_dim(), S = h.ssm_state, NV = h.ssm_heads, NK = h.ssm_groups, VD = h.value_dim();
    float * qkvz = t0_;
    mv(q_, L.qkv_gate, x, qkvz);
    emit("linear_attn_qkvz", il, qkvz, CH + VD);
    float * ba = t1_;
    mv(q_, L.beta_alpha, x, ba);
    // 4-tap causal conv over the q|k|v channels + silu, history updated
    float * hist = conv_[il], * cv = t2_;
    const float * cw = L.conv1d.f32();
    const int K = h.ssm_conv;
    q_.parallel_for(sycl::range<1>(CH), [=](sycl::id<1> i) {
        const int c = (int) i[0];
        float s = 0.0f;
        for (int k = 0; k < K - 1; ++k) s += cw[k + K * c] * hist[(size_t) k * CH + c];
        s += cw[K - 1 + K * c] * qkvz[c];
        cv[c] = silu(s);
        for (int k = 0; k + 1 < K - 1; ++k) hist[(size_t) k * CH + c] = hist[(size_t) (k + 1) * CH + c];
        hist[(size_t) (K - 2) * CH + c] = qkvz[c];
    });
    emit("conv_output_silu", il, cv, CH);
    // q, k: L2 norm per head (x / sqrt(sum x^2 + eps))
    const float eps = h.eps;
    q_.parallel_for(sycl::nd_range<1>((size_t) 2 * NK * S, S), [=](sycl::nd_item<1> it) {
        const int hh = (int) it.get_group(0), l = (int) it.get_local_id(0);
        float * v = cv + (size_t) hh * S;  // q heads, then k heads (contiguous)
        const float s = sycl::reduce_over_group(it.get_group(), v[l] * v[l], sycl::plus<float>());
        v[l] *= 1.0f / sycl::sqrt(s + eps);
    });
    emit("q_conv_predelta", il, cv, KD);
    emit("k_conv_predelta", il, cv + KD, KD);
    emit("v_conv_predelta", il, cv + 2 * KD, VD);
    float * g = t3_, * beta = t3_ + 64;
    const float * dt = L.dt_bias.f32(), * A = L.ssm_a.f32();
    q_.parallel_for(sycl::range<1>(NV), [=](sycl::id<1> i) {
        const int hh = (int) i[0];
        beta[hh] = sigm(ba[hh]);
        const float a = ba[NV + hh] + dt[hh];
        const float sp = a > 20.0f ? a : sycl::log1p(sycl::exp(a));
        g[hh] = sp * A[hh];
    });
    emit("gate", il, g, NV);
    emit("beta_sigmoid", il, beta, NV);
    // the delta rule, a work-group per value head, a thread per state column j: S[i][j] stored at st[j * S + i]
    float * st = ssm_[il], * o = t1_;
    const float scale = 1.0f / sycl::sqrt((float) S);
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sk(S, cgh), sq(S, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NV * S, S), [=](sycl::nd_item<1> it) {
            const int hh = (int) it.get_group(0), j = (int) it.get_local_id(0), kh = hh % NK;
            sk[j] = cv[KD + (size_t) kh * S + j];
            sq[j] = cv[(size_t) kh * S + j];
            sycl::group_barrier(it.get_group());
            float * col = st + ((size_t) hh * S + j) * S;
            const float decay = sycl::exp(g[hh]);
            float kv = 0.0f;
            for (int i = 0; i < S; ++i) {
                col[i] *= decay;
                kv += col[i] * sk[i];
            }
            const float delta = (cv[2 * KD + (size_t) hh * S + j] - kv) * beta[hh];
            float y = 0.0f;
            for (int i = 0; i < S; ++i) {
                col[i] += sk[i] * delta;
                y += col[i] * sq[i];
            }
            o[(size_t) hh * S + j] = y * scale;
        });
    });
    emit("attn_output", il, o, VD);
    // RMSNorm per head * ssm_norm * sigmoid(z)
    const float * nw = L.ssm_norm.f32(), * z = qkvz + CH;
    float * fo = t2_;
    q_.parallel_for(sycl::nd_range<1>((size_t) NV * S, S), [=](sycl::nd_item<1> it) {
        const int hh = (int) it.get_group(0), j = (int) it.get_local_id(0);
        const float v = o[(size_t) hh * S + j];
        const float s = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        fo[(size_t) hh * S + j] = v / sycl::sqrt(s / (float) S + eps) * nw[j] * sigm(z[(size_t) hh * S + j]);
    });
    emit("final_output", il, fo, VD);
    mv(q_, L.ssm_out, fo, out);
    emit("linear_attn_out", il, out, h.n_embd);
}

// full attention over every cached position (the indexer keeps every cell up to 2048 + 3 of context)
void Engine::qsa(int il, const float * x, float * out, int pos) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int NH = h.n_head, NKV = h.n_head_kv, HDm = h.head_dim, RD = h.rope_dims;
    float * qf = t0_, * kf = t1_, * vf = t2_;
    mv(q_, L.wq, x, qf);  // [q | gate] per head
    mv(q_, L.wk, x, kf);
    mv(q_, L.wv, x, vf);
    const float eps = h.eps, base = h.rope_base;
    const float * qn = L.q_norm.f32(), * kn = L.k_norm.f32();
    // per-head RMSNorm, then NeoX RoPE on the first RD dims (pairs i, i + RD / 2)
    auto norm_rope = [&](float * v, int heads, int stride, const float * w) {
        q_.parallel_for(sycl::nd_range<1>((size_t) heads * HDm, HDm), [=](sycl::nd_item<1> it) {
            const int hh = (int) it.get_group(0), l = (int) it.get_local_id(0);
            float * p = v + (size_t) hh * stride;
            const float a = p[l];
            const float s = sycl::reduce_over_group(it.get_group(), a * a, sycl::plus<float>());
            const float y = a / sycl::sqrt(s / (float) HDm + eps) * w[l];
            sycl::group_barrier(it.get_group());
            p[l] = y;
            sycl::group_barrier(it.get_group());
            if (l < RD / 2) {
                const float theta = (float) pos * sycl::pow(base, -2.0f * (float) l / (float) RD);
                const float c = sycl::cos(theta), sn = sycl::sin(theta);
                const float x0 = p[l], x1 = p[l + RD / 2];
                p[l] = x0 * c - x1 * sn;
                p[l + RD / 2] = x0 * sn + x1 * c;
            }
        });
    };
    norm_rope(qf, NH, 2 * HDm, qn);
    norm_rope(kf, NKV, HDm, kn);
    if (hook) {
        float * qc = gate_;  // the q halves, contiguous (the reference's Qcur)
        q_.parallel_for(sycl::range<1>((size_t) NH * HDm), [=](sycl::id<1> i) { qc[i] = qf[(i / HDm) * 2 * HDm + i % HDm]; });
        emit("Qcur", il, qc, NH * HDm);
        emit("Kcur-" + std::to_string(il) + "#1", -1, kf, NKV * HDm);
        emit("Vcur-" + std::to_string(il) + "#1", -1, vf, NKV * HDm);
    }
    kv_write(il, 1, pos, kf, vf);
    index_step(il, 1, pos, x);
    float * att = t1_;
    attend_dec(il, 1, pos, qf, att);
    emit("attn_gated", il, att, NH * HDm);
    mv(q_, L.wo, att, out);
    emit("attn_output", il, out, h.n_embd);
}

void Engine::moe(int il, const float * x, float * out) {
    route_small(il, 1, x, out);  // routed experts + the shared expert
    emit("ffn_out", il, out, m_.hp.n_embd);
}

const std::vector<float> & Engine::step(int32_t tok, int pos) {
    const auto step_t0 = std::chrono::steady_clock::now();
    const Hp & h = m_.hp;
    if (pos != (int) toks_.size()) throw std::runtime_error("qwen4 engine: positions must follow each other from 0");
    if (pos >= n_ctx_) throw std::runtime_error("qwen4 engine: context is full");
    toks_.push_back(tok);
    static const bool fast = fused_on();
    if (fast && !hook) {
        if (!fused_) {
            fused_alloc();
            if (getenv("Q4_FTEST")) ftest();
        }
        static const bool hp = getenv("Q4_HOSTPROF") != nullptr;
        const auto s0 = std::chrono::steady_clock::now();
        fforward(1, pos, true);
        const auto s1 = std::chrono::steady_clock::now();
        logits_host_ = f_logits_host_;
        if (++since_refresh_ >= 16) {
            refresh_cache(false);
            since_refresh_ = 0;
        }
        if (hp) {
            static double a = 0, b = 0;
            static int n = 0;
            a += std::chrono::duration<double, std::milli>(s1 - s0).count();
            b += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s1).count();
            if (++n % 32 == 0) {
                std::fprintf(stderr, "step: fforward %.2f ms, after %.3f ms\n", a / 32, b / 32);
                a = b = 0;
            }
        }
        return logits_host_;
    }
    const int D = h.n_embd, HD = h.hc * D;
    // embedding row (IQ4_NL) -> the 4 streams
    {
        const Wt & E = m_.tok_embd;
        const uint8_t * row = E.p + (size_t) tok * E.row_bytes;
        float * r = res_;
        const uint32_t et = E.type;
        q_.parallel_for(sycl::range<1>(D / 32), [=](sycl::id<1> c) {
            float v[32];
            const q::BlockShape bs = q::shape(et);
            const int e0 = (int) c[0] * 32;
            if (et == q::IQ4_NL) q::decode32(q::IQ4_NL, row + (e0 / bs.elems) * bs.bytes, (e0 % bs.elems) / 32, v);
            else q::decode32(et, row + (e0 / bs.elems) * bs.bytes, (e0 % bs.elems) / 32, v);
            for (int j = 0; j < 32; ++j)
                for (int s = 0; s < 4; ++s) r[s * D + e0 + j] = v[j];
        });
    }
    emit("hc_init", -1, res_, HD);
    // Q4_PROF: time per phase (waits at each phase boundary), printed every 16 steps
    static const bool prof = getenv("Q4_PROF") != nullptr;
    static double acc[8] = {};
    static int nprof = 0;
    auto t = std::chrono::steady_clock::now();
    auto tick = [&](int k) {
        if (!prof) return;
        q_.wait();
        const auto n = std::chrono::steady_clock::now();
        acc[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    tick(7);
    for (int il = 0; il < h.n_layer; ++il) {
        if (il == h.ple_layer) {
            q_.memcpy(x_, res_, HD * sizeof(float));
            ple(x_, res_, pos);
            tick(0);
        }
        const Layer & L = m_.layers[il];
        hc_mix(res_, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, mixed_, inject_, il, "attn");
        emit("hc_mixed", il, mixed_, D);
        tick(1);
        if (h.recurrent[il]) deltanet(il, mixed_, out_);
        else qsa(il, mixed_, out_, pos);
        tick(h.recurrent[il] ? 2 : 3);
        hc_combine(res_, out_, inject_);
        emit("hc_combine", il, res_, HD);
        hc_mix(res_, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, mixed_, inject_, il, "ffn");
        tick(1);
        moe(il, mixed_, out_);
        tick(4);
        hc_combine(res_, out_, inject_);
        emit("l_last", il, res_, HD);
    }
    if (pending_h_) q_.memcpy(pending_h_, res_, (size_t) HD * sizeof(float));
    hc_mix(res_, m_.out_hc_norm, m_.out_hc_down, m_.out_hc_up, mixed_, nullptr, -1, "out");
    emit("result_norm", -1, mixed_, D);
    mv(q_, m_.output, mixed_, logits_);
    {
        const auto w0 = std::chrono::steady_clock::now();
        q_.memcpy(logits_host_.data(), logits_, (size_t) h.n_vocab * sizeof(float)).wait();
        g_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    }
    static const bool hp = getenv("Q4_HOSTPROF") != nullptr;
    static double tot = 0;
    static int nst = 0;
    if (hp) {
        tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
        if (++nst % 32 == 0) {
            std::fprintf(stderr, "step: %.2f ms, of which waiting for the GPU %.2f ms (host busy %.2f)\n", tot / 32, g_wait_ms / 32, (tot - g_wait_ms) / 32);
            tot = 0;
            g_wait_ms = 0;
        }
    }
    tick(5);
    if (++since_refresh_ >= 16) {
        refresh_cache();
        since_refresh_ = 0;

    }
    if (prof && ++nprof % 16 == 0) {
        static const char * nm[8] = {"ple", "hc mixers", "deltanet", "qsa", "moe", "head", "", "embed"};
        std::fprintf(stderr, "qwen4 per token:");
        for (int k = 0; k < 8; ++k)
            if (acc[k] > 0) std::fprintf(stderr, " %s %.2f", nm[k], acc[k] / 16);
        std::fprintf(stderr, " ms\n");
        std::fill(acc, acc + 8, 0.0);
    }
    return logits_host_;
}

}  // namespace ink::qwen4

// ---------------------------------------------------------------------------------------------------------------
// batched path: the prompt (chunks of up to TB_ tokens) and verify batches

namespace ink::qwen4 {

const std::vector<float> & Engine::prefill(const std::vector<int32_t> & toks, int pos0, bool all) {
    if (pos0 != (int) toks_.size()) throw std::runtime_error("qwen4 engine: prefill must continue at the end of the sequence");
    const int n = (int) toks.size();
    if (n == 0) throw std::runtime_error("qwen4 engine: empty prefill");
    if (pos0 + n > n_ctx_) throw std::runtime_error("qwen4 engine: context is full");
    if (all && n > 16) throw std::runtime_error("qwen4 engine: all-logits batches are limited to 16 tokens");
    pull_cache();
    // a long prompt: the big scratch, borrowed from the cache if lending. Raw K-quant experts (Q4_K_XL) read badly from
    // host memory without staging (scattered blocks over PCIe), so with them every prompt past the decode path's 16
    // tokens borrows it (the repacked IQ layouts stream well: 128)
    const uint32_t gk = m_.layers[0].gate_exps.ktype;
    const bool repacked = gk == IQ3_XXSR || gk == IQ3_SR || gk == IQ4_XSR;
    if (n > (repacked ? bs_small_.tb : 16)) lend_begin();
    struct LendGuard {  // the region goes back to the cache also when the prompt throws
        Engine * e;
        ~LendGuard() { e->lend_end(); }
    } lend_guard{this};
    toks_.insert(toks_.end(), toks.begin(), toks.end());
    // the n-gram rows of the next chunk are read (host, file-backed) while the GPU runs this one
    std::vector<float> pb[2];
    std::future<void> fut = std::async(std::launch::async, [&] { ple_rows(pos0, std::min(TB_, n), pb[0]); });
    int k = 0;
    for (int i = 0; i < n; i += TB_, ++k) {
        const int T = std::min(TB_, n - i);
        fut.wait();
        ple_pre_ = pb[k % 2].data();
        if (i + TB_ < n) {
            const int i2 = i + TB_, T2 = std::min(TB_, n - i2);
            std::vector<float> & dst = pb[(k + 1) % 2];
            fut = std::async(std::launch::async, [this, &dst, pos0, i2, T2] { ple_rows(pos0 + i2, T2, dst); });
        }
        forward_b(toks.data() + i, T, pos0 + i, all && i + T == n);
        // the MTP block reads every prompt position (its KV): rows (x_p, h_{p-1})
        if (m_.hp.has_mtp && !all && !getenv("Q4_NO_MTP")) {
            const size_t HD = (size_t) m_.hp.hc * m_.hp.n_embd;
            for (int r0 = 0; r0 < T; r0 += MR_) {
                const int R = std::min(MR_, T - r0);
                if (r0 == 0) {
                    q_.memcpy(m_hin_, pending_h_, HD * sizeof(float));
                    if (R > 1) q_.memcpy(m_hin_ + HD, b_res_, (size_t) (R - 1) * HD * sizeof(float));
                } else {
                    q_.memcpy(m_hin_, b_res_ + (size_t) (r0 - 1) * HD, (size_t) R * HD * sizeof(float));
                }
                mtp_b(R, pos0 + i + r0, toks.data() + i + r0, m_hin_, 0);
            }
            q_.memcpy(pending_h_, b_res_ + (size_t) (T - 1) * HD, HD * sizeof(float));
        }
    }
    ple_pre_ = nullptr;
    lend_end();
    if (!all) {
        // the experts this prompt used into the cache (~250 ms for a full refresh); with the device-managed cache a
        // short prompt (a follow-up turn) leaves the trunk layers to decode's admissions
        static const int rmin = getenv("Q4_REFRESH_MIN") ? atoi(getenv("Q4_REFRESH_MIN")) : 1024;
        refresh_cache(!dcache_ || n >= rmin);
        since_refresh_ = 0;
    }
    return logits_host_;
}

void Engine::forward_b(const int32_t * toks, int T, int pos0, bool all) {
    const Hp & h = m_.hp;
    const int D = h.n_embd, HD = h.hc * D;
    static const bool prof = getenv("Q4_PROF") != nullptr;
    double acc[6] = {};
    auto t = std::chrono::steady_clock::now();
    auto tick = [&](int k) {
        if (!prof) return;
        q_.wait();
        const auto n = std::chrono::steady_clock::now();
        acc[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    // embedding rows -> the 4 streams
    {
        int32_t * dt = b_ids_;
        q_.memcpy(dt, toks, (size_t) T * sizeof(int32_t));
        const Wt & E = m_.tok_embd;
        const uint8_t * ep = E.p;
        const size_t erb = E.row_bytes;
        float * r = b_res_;
        q_.parallel_for(sycl::range<1>((size_t) T * D / 32), [=](sycl::id<1> c) {
            const int tt = (int) c[0] / (D / 32), e0 = ((int) c[0] % (D / 32)) * 32;
            float v[32];
            const uint8_t * row = ep + (size_t) dt[tt] * erb;
            q::decode32(q::IQ4_NL, row + (e0 / 32) * 18, 0, v);
            for (int j = 0; j < 32; ++j)
                for (int s = 0; s < 4; ++s) r[(size_t) tt * HD + s * D + e0 + j] = v[j];
        });
        if (E.type != q::IQ4_NL) throw std::runtime_error("qwen4: embedding format");
    }
    tick(0);
    static const int pf_min = getenv("Q4_PF_MIN") ? atoi(getenv("Q4_PF_MIN")) : 128;
    pf_on_ = bstage_n_ > 0 && T >= pf_min;
    // stream layer `l`'s uncached experts into staging buffer l % 2. The caller makes sure the kernels that read it two
    // layers ago are done, on the host: a copy queue waiting on a compute queue's event (a barrier) slowed the next
    // kernels by ~6 ms a layer (Level Zero), 7% of the prompt's time at 4k
    auto prefetch = [&](int l) {
        const Layer & Ll = m_.layers[l];
        const ExpertSizes & es = esz_[l];
        std::vector<int> & idx = pf_idx_[l % 2];
        int n = 0;
        for (int e = 0; e < h.n_expert; ++e) {
            idx[e] = -1;
            if (cmap_[l][e] >= 0 || n >= bstage_n_) continue;
            uint8_t * st = bstage_ + ((size_t) (l % 2) * bstage_n_ + n) * max_expert_;
            cq_->memcpy(st, Ll.gate_exps.p + (size_t) e * es.g, es.g);
            cq_->memcpy(st + es.g, Ll.up_exps.p + (size_t) e * es.u, es.u);
            cq_->memcpy(st + es.g + es.u, Ll.down_exps.p + (size_t) e * es.d, es.d);
            idx[e] = n++;
        }
        pf_ev_[l % 2] = cq_->ext_oneapi_submit_barrier();
    };
    if (pf_on_) prefetch(0);
    for (int il = 0; il < h.n_layer; ++il) {
        const Layer & L = m_.layers[il];
        // the next layer's experts into the buffer layer il - 1 read: once its kernels are done (waited for on the host
        // while this layer's attention runs)
        const bool pf = pf_on_ && il + 1 < h.n_layer;
        sycl::event prev_done;
        if (pf) prev_done = q_.ext_oneapi_submit_barrier();
        if (il == h.ple_layer) ple_b(T, pos0, b_res_);
        hc_mix_b(T, b_res_, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, b_mixed_, b_inj_);
        tick(1);
        if (h.recurrent[il]) deltanet_b(il, T, b_mixed_, b_out_);
        else qsa_b(il, T, pos0, b_mixed_, b_out_);
        xchg(b_out_, (size_t) T * D);
        tick(h.recurrent[il] ? 2 : 3);
        if (pf) {
            prev_done.wait();
            prefetch(il + 1);
        }
        hc_combine_b(T, b_res_, b_out_, b_inj_);
        hc_mix_b(T, b_res_, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, b_mixed_, b_inj_);
        tick(1);
        moe_b(il, T, b_mixed_, b_out_);
        xchg(b_out_, (size_t) T * D);
        tick(4);
        hc_combine_b(T, b_res_, b_out_, b_inj_);
    }
    const int nl = all ? T : 1;
    const float * rl = b_res_ + (size_t) (T - nl) * HD;
    hc_mix_b(nl, rl, m_.out_hc_norm, m_.out_hc_down, m_.out_hc_up, b_mixed_, nullptr);
    Q8 q8{b_q_, b_qd_, b_qs_};
    mm(q_, m_.output, b_mixed_, nl, b_logits_, (size_t) h.n_vocab, q8);
    logits_host_.resize((size_t) nl * h.n_vocab);
    q_.memcpy(logits_host_.data(), b_logits_, (size_t) nl * h.n_vocab * sizeof(float)).wait();
    // the last token's residual for decode (MTP) is in b_res_; the decode state (conv, ssm, KV) is up to date
    tick(5);
    if (prof) {
        static const char * nm[6] = {"embed", "hc", "deltanet", "qsa", "moe", "head"};
        std::fprintf(stderr, "qwen4 batch of %d:", T);
        for (int k = 0; k < 6; ++k) std::fprintf(stderr, " %s %.1f", nm[k], acc[k]);
        std::fprintf(stderr, " ms\n");
    }
}


namespace {
void k_argmax(sycl::queue & q, int T, const float * lg, int V, int32_t * out);
}

void Engine::mtp_b(int R, int pos0, const int32_t * toks, const float * hin, int nlog) {
    const Hp & h = m_.hp;
    const int D = h.n_embd, hc = h.hc, HD = hc * D, il = h.n_layer;
    const Layer & L = m_.layers[il];
    Q8 q8{b_q_, b_qd_, b_qs_};
    pf_on_ = false;
    static const bool mp = getenv("Q4_MTPPROF") != nullptr;  // where a draft's time goes (waits between stages)
    static double macc[6] = {};
    static int mn = 0;
    auto mt0 = std::chrono::steady_clock::now();
    auto MT = [&](int k) {
        if (!mp) return;
        q_.wait();
        const auto t = std::chrono::steady_clock::now();
        macc[k] += std::chrono::duration<double, std::micro>(t - mt0).count();
        mt0 = t;
    };
    // e = rmsnorm(embedding) * enorm, h = per-stream rmsnorm(h) * hnorm, x_s = eh_proj . [e ; h_s]
    int32_t * dt = b_ids_;
    q_.memcpy(dt, toks, (size_t) R * sizeof(int32_t));
    const uint8_t * ep = m_.tok_embd.p;
    const size_t erb = m_.tok_embd.row_bytes;
    float * e = b_mixed_;
    q_.parallel_for(sycl::range<1>((size_t) R * D / 32), [=](sycl::id<1> c) {
        const int r = (int) c[0] / (D / 32), e0 = ((int) c[0] % (D / 32)) * 32;
        q::decode32(q::IQ4_NL, ep + (size_t) dt[r] * erb + (e0 / 32) * 18, 0, e + (size_t) r * D + e0);
    });
    rms(q_, e, L.enorm.f32(), 0, e, D, R, h.eps);
    float * hn = b_xn_;
    rms(q_, hin, L.hnorm.f32(), D, hn, D, R * hc, h.eps, hc);
    float * cat = b_a_;
    q_.parallel_for(sycl::range<1>((size_t) R * hc * 2 * D), [=](sycl::id<1> i) {
        const size_t rs = i[0] / (2 * D), j = i[0] % (2 * D), r = rs / hc;
        cat[i] = j < (size_t) D ? e[r * D + j] : hn[rs * D + (j - D)];
    });
    float * res = m_res_;
    mm(q_, L.eh_proj, cat, R * hc, res, (size_t) D, q8);
    MT(0);
    hc_mix_b(R, res, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, b_mixed_, b_inj_);
    qsa_b(il, R, pos0, b_mixed_, b_out_);
    xchg(b_out_, (size_t) R * D);
    hc_combine_b(R, res, b_out_, b_inj_);
    MT(1);
    hc_mix_b(R, res, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, b_mixed_, b_inj_);
    if (dcache_ && nld_ > il && fused_ && R <= FT) {
        // a draft: the fused MoE (device-managed cache; CPU mode: the misses on the CPU) on the batch path's input
        q_.memcpy(f_mixed_, b_mixed_, (size_t) R * D * sizeof(float));
        quant_x(q_, f_mixed_, R * D, Q8{f_q_, f_qd_, f_qs_});
        fused_moe(il, R, pos0, nullptr, [](const char *) {});
        q_.memcpy(b_out_, f_out_, (size_t) R * D * sizeof(float));
    } else {
        moe_b(il, R, b_mixed_, b_out_);
    }
    xchg(b_out_, (size_t) R * D);
    hc_combine_b(R, res, b_out_, b_inj_);
    MT(2);
    if (nlog > 0) {
        hc_mix_b(nlog, res + (size_t) (R - nlog) * HD, L.head_norm, L.head_down, L.head_up, b_mixed_, nullptr);
        // the draft's head: the first Q4_DRAFT_VOCAB ids (default 98304: 99.8% of code and prose tokens) and the chat's
        // special tokens, 40% of the full head's reads (a missing id only costs a rejected draft)
        static const int dv = getenv("Q4_DRAFT_VOCAB") ? atoi(getenv("Q4_DRAFT_VOCAB")) : 98304;
        const Wt & O = m_.output;
        const int V = (int) h.n_vocab, sp0 = h.draft_special0 > 0 ? h.draft_special0 : V, nsp = V - sp0;
        int nv = V;
        if (dv > 0 && dv + nsp < V && O.ktype == Q6_KP && nlog == 1) {
            auto sub = [&](int r0, int nr) {
                Wt w = O;
                w.p = O.p + (size_t) r0 * O.row_bytes;
                w.aux = O.aux + (size_t) r0 * O.arb;
                w.aux2 = O.aux2 + (size_t) r0 * O.arb2;
                w.ne[1] = nr;
                return w;
            };
            mm(q_, sub(0, dv), b_mixed_, 1, b_logits_, (size_t) V, q8);
            if (nsp > 0) mm(q_, sub(sp0, nsp), b_mixed_, 1, b_logits_ + dv, (size_t) V, q8);
            nv = dv + nsp;
        } else {
            mm(q_, O, b_mixed_, nlog, b_logits_, (size_t) h.n_vocab, q8);
        }
        MT(3);
        // the argmax on the GPU (drafts are greedy): only the token ids cross to the host
        if (!m_am_) {
            m_am_ = sycl::malloc_device<int32_t>(16, q_);
            m_am_h_ = sycl::malloc_host<int32_t>(16, q_);
            allocs_.push_back(m_am_);
            allocs_.push_back(m_am_h_);
        }
        k_argmax(q_, nlog, b_logits_, nv, m_am_);  // (nv < V only with nlog == 1)
        q_.memcpy(m_am_h_, m_am_, (size_t) nlog * sizeof(int32_t)).wait();
        if (nv < V)
            for (int i = 0; i < nlog; ++i)
                if (m_am_h_[i] >= dv) m_am_h_[i] = sp0 + (m_am_h_[i] - dv);
        MT(4);
    }
    if (mp && ++mn % 64 == 0) {
        std::fprintf(stderr, "mtp draft (R=%d last): input %.0f us, attention %.0f, moe %.0f, head %.0f, argmax %.0f\n", R, macc[0] / 64,
                     macc[1] / 64, macc[2] / 64, macc[3] / 64, macc[4] / 64);
        for (double & v : macc) v = 0;
    }
}

static int32_t argmax_row(const float * v, size_t n);

int32_t Engine::step_argmax(int32_t tok, int pos) {
    static const bool fast = fused_on();
    if (!fast || hook) {
        const auto & l = step(tok, pos);
        return argmax_row(l.data(), l.size());
    }
    if (pos != (int) toks_.size()) throw std::runtime_error("qwen4 engine: positions must follow each other from 0");
    if (pos >= n_ctx_) throw std::runtime_error("qwen4 engine: context is full");
    if (!fused_) fused_alloc();
    toks_.push_back(tok);
    fforward(1, pos, false);
    if (++since_refresh_ >= 16) {
        refresh_cache(false);
        since_refresh_ = 0;
    }
    return f_am_host_[0];
}

void Engine::ensure_sampler() {
    if (smp_lse_) return;
    auto al = [&](size_t bytes) {
        void * p = sycl::malloc_device(bytes, q_);
        if (!p) throw std::runtime_error("qwen4 sampler: device allocation failed");
        allocs_.push_back(p);
        return p;
    };
    smp_lse_ = (float *) al(16 * sizeof(float));
    smp_tv_ = (float *) al(256 * sizeof(float));
    smp_ti_ = (int32_t *) al(256 * sizeof(int32_t));
    smp_io_ = (int32_t *) al(4 * sizeof(int32_t));  // [0] row, [1] token
}

int32_t Engine::step_sample(int32_t tok, int pos, float temp, uint64_t seed) {
    static const bool fast = fused_on();
    const int V = m_.hp.n_vocab;
    if (!fast || hook) {  // the host: the same Gumbel-max sample
        const auto & l = step(tok, pos);
        float bv = -INFINITY;
        int bi = 0;
        for (int i = 0; i < V; ++i) {
            const float v = l[i] / temp - std::log(std::max(-std::log1p(-sample_rng_u(seed, 0, (uint32_t) i)), 1e-30f));
            if (v > bv) bv = v, bi = i;
        }
        return bi;
    }
    if (pos != (int) toks_.size()) throw std::runtime_error("qwen4 engine: positions must follow each other from 0");
    if (pos >= n_ctx_) throw std::runtime_error("qwen4 engine: context is full");
    if (!fused_) fused_alloc();
    ensure_sampler();
    toks_.push_back(tok);
    fforward(1, pos, false);
    if (++since_refresh_ >= 16) {
        refresh_cache(false);
        since_refresh_ = 0;
    }
    q_.fill(smp_io_, (int32_t) 0, 1);
    sample_gumbel(q_, f_logits_, V, 1, nullptr, smp_io_, 1.0f / temp, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t t = 0;
    q_.memcpy(&t, smp_io_ + 1, sizeof(int32_t)).wait();
    return t;
}

std::array<int, 2> Engine::verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed) {
    static const bool fast = fused_on() && !getenv("Q4_OLD_VERIFY");
    const int n = (int) toks.size();
    const int V = m_.hp.n_vocab;
    const float inv_t = 1.0f / temp;
    if (!(fast && !hook && n <= FT)) {  // the host: the same rule on the copied logits
        const auto & vl = verify(toks, pos0);
        auto lse = [&](int r) {
            const float * l = vl.data() + (size_t) r * V;
            double m = -1e30, su = 0;
            for (int i = 0; i < V; ++i) m = std::max(m, (double) l[i] * inv_t);
            for (int i = 0; i < V; ++i) su += std::exp(l[i] * inv_t - m);
            return m + std::log(su);
        };
        int a = n - 1;
        for (int i = 0; i + 1 < n; ++i)
            if (!(sample_rng_u(seed, (uint32_t) i, 0xFFFFFFFFu) < std::exp(vl[(size_t) i * V + toks[i + 1]] * inv_t - lse(i)))) {
                a = i;
                break;
            }
        const int excl = a + 1 < n ? toks[a + 1] : -1;
        float bv = -INFINITY;
        int bi = 0;
        for (int i = 0; i < V; ++i) {
            if (i == excl) continue;
            const float v = vl[(size_t) a * V + i] * inv_t - std::log(std::max(-std::log1p(-sample_rng_u(seed, (uint32_t) a, (uint32_t) i)), 1e-30f));
            if (v > bv) bv = v, bi = i;
        }
        return {a, bi};
    }
    ensure_sampler();
    verify_logits_ = false;  // the logits stay on the device (f_logits_ [n][V]); f_tok_ holds the pass's tokens
    try {
        verify(toks, pos0);
    } catch (...) {
        verify_logits_ = true;
        throw;
    }
    verify_logits_ = true;
    sample_lse(q_, f_logits_, V, n, inv_t, smp_lse_);
    sample_accept(q_, f_logits_, V, n, f_tok_, smp_lse_, inv_t, seed, smp_io_);
    sample_gumbel(q_, f_logits_, V, n, f_tok_, smp_io_, inv_t, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t r[2];
    q_.memcpy(r, smp_io_, sizeof(r)).wait();
    return {r[0], r[1]};
}

std::vector<int32_t> Engine::verify_argmax(const std::vector<int32_t> & toks, int pos0) {
    static const bool fast = fused_on() && !getenv("Q4_OLD_VERIFY");
    const int n = (int) toks.size();
    std::vector<int32_t> out(n);
    if (fast && !hook && n <= FT) {
        verify_logits_ = false;
        try {
            verify(toks, pos0);
        } catch (...) {
            verify_logits_ = true;
            throw;
        }
        verify_logits_ = true;
        for (int i = 0; i < n; ++i) out[i] = f_am_host_[i];
        return out;
    }
    const auto & l = verify(toks, pos0);
    const size_t V = m_.hp.n_vocab;
    for (int i = 0; i < n; ++i) out[i] = argmax_row(l.data() + (size_t) i * V, V);
    return out;
}

const std::vector<float> & Engine::verify(const std::vector<int32_t> & toks, int pos0) {
    const int n = (int) toks.size();
    if (n > SPEC_MAX_) throw std::runtime_error("qwen4 engine: verify batch larger than spec_max()");
    save_on_ = true;
    last_T_ = n;
    last_pos0_ = pos0;
    static const bool fast = fused_on() && !getenv("Q4_OLD_VERIFY");
    try {
        if (fast && !hook && n <= FT) {
            if (pos0 != (int) toks_.size()) throw std::runtime_error("qwen4 engine: verify must continue at the end of the sequence");
            if (pos0 + n > n_ctx_) throw std::runtime_error("qwen4 engine: context is full");
            if (!fused_) fused_alloc();
            toks_.insert(toks_.end(), toks.begin(), toks.end());
            fforward(n, pos0, verify_logits_);
            if (verify_logits_) logits_host_ = f_logits_host_;
        } else {
            prefill(toks, pos0, true);
        }
    } catch (...) {
        save_on_ = false;
        throw;
    }
    save_on_ = false;
    since_refresh_ += n;
    if (since_refresh_ >= 16) {
        refresh_cache(false);
        since_refresh_ = 0;
    }
    return logits_host_;
}

void Engine::commit(int keep) {
    const Hp & h = m_.hp;
    if (keep < 1 || keep > last_T_) throw std::runtime_error("qwen4 engine: bad commit");
    const size_t HD = (size_t) h.hc * h.n_embd;
    if (keep < last_T_) {
        const int t = keep - 1;
        for (int il = 0; il < h.n_layer; ++il) {
            if (!h.recurrent[il]) continue;
            const size_t ns = (size_t) h.ssm_heads * h.ssm_state * h.ssm_state, nc = (size_t) (h.ssm_conv - 1) * h.conv_ch();
            q_.memcpy(ssm_[il], ssm_save_[il] + (size_t) t * ns, ns * sizeof(float));
            q_.memcpy(conv_[il], conv_save_[il] + (size_t) t * nc, nc * sizeof(float));
        }
        const size_t np = (size_t) (h.ple_conv - 1) * h.ple_ngram * HD;
        q_.memcpy(ple_hist_, ple_save_ + (size_t) t * np, np * sizeof(float));
        toks_.resize((size_t) last_pos0_ + keep);
    }
    // the accepted rows' trunk residuals feed the MTP block in the next draft()
    catch_n_ = keep;
    q_.memcpy(pending_h_, b_res_ + (size_t) (keep - 1) * HD, HD * sizeof(float));
    last_T_ = 0;
}

static int32_t argmax_row(const float * v, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; ++i)
        if (v[i] > v[b]) b = i;
    return (int32_t) b;
}

std::vector<int32_t> Engine::draft(int32_t y, int pos, int k) {
    const Hp & h = m_.hp;
    const size_t HD = (size_t) h.hc * h.n_embd;
    std::vector<int32_t> out;
    if (k <= 0) return out;
    // rows: the accepted tokens after the first of the last verify batch (with their trunk residuals: rows 0..), then
    // (y, the last accepted residual); positions pos - (catch_n_ - 1) ..
    std::vector<int32_t> rows;
    const float * hin;
    if (catch_n_ > 0) {
        // verify batch rows 1..catch_n_-1 were the accepted drafts at positions pos - catch_n_ + 1 .. pos - 1
        for (int i = 1; i < catch_n_; ++i) rows.push_back(toks_[(size_t) pos - catch_n_ + i]);
        rows.push_back(y);
        hin = b_res_;  // rows 0 .. catch_n_ - 1 of the verify batch: h_{pos - catch_n_} .. h_{pos - 1}
    } else {
        rows.push_back(y);
        hin = pending_h_;
    }
    const int R = (int) rows.size();
    mtp_b(R, pos - (R - 1), rows.data(), hin, 1);
    catch_n_ = 0;
    int32_t d = m_am_h_[0];
    out.push_back(d);
    for (int i = 1; i < k; ++i) {
        // the next row: (d, this MTP residual) at the next position
        q_.memcpy(m_hin_, m_res_ + (size_t) (R > 1 && i == 1 ? R - 1 : 0) * HD, HD * sizeof(float));
        mtp_b(1, pos + i, &d, m_hin_, 1);
        d = m_am_h_[0];
        out.push_back(d);
    }
    return out;
}


// MoE for a few tokens (decode, verify, MTP drafts) without host round trips: routing on the GPU, each (token, expert)
// pair reads its expert from the hot-expert cache or, on a miss, straight from pinned host memory (zero-copy);
// usage counts on the device (read at the cache refresh). out[T][D] = the routed experts' weighted sum.
void Engine::route_small(int il, int T, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int D = h.n_embd, NE = h.n_expert, NU = h.n_used, FF = h.n_ff_exp, NP = T * NU;
    Q8 q8{b_q_, b_qd_, b_qs_};
    static const char * lab[] = {"router", "topk", "sync+ptrs", "gate", "up", "act+q", "down", "combine"};
    static double acc[8] = {};
    static int calls = 0;
    StepTimer tm(q_, "route_small", lab, 8, 40 * 16, acc, &calls);
    float * lg = t0_;
    if (T == 1) mv(q_, L.gate_inp, x, lg);
    else mm(q_, L.gate_inp, x, T, lg, (size_t) NE, q8);
    tm.tick(0);
    int32_t * ids = r_ids_;
    float * wts = r_wts_;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> p(NE, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NE, NE), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0), e = (int) it.get_local_id(0);
            const float v = lg[(size_t) t * NE + e];
            const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
            const float ex = sycl::exp(v - mx);
            const float sum = sycl::reduce_over_group(grp, ex, sycl::plus<float>());
            p[e] = ex / sum;
            sycl::group_barrier(grp);
            float tot = 0.0f, mine_w = 0.0f;
            for (int k = 0; k < NU; ++k) {
                const float mine = p[e];
                const float best = sycl::reduce_over_group(grp, mine, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(grp, mine == best ? e : 1 << 30, sycl::minimum<int>());
                if (e == k) mine_w = best;
                if (e == 0) ids[t * NU + k] = idx;
                tot += best;
                sycl::group_barrier(grp);
                if (e == idx) p[e] = -1.0f;
                sycl::group_barrier(grp);
            }
            if (e < NU) wts[t * NU + e] = mine_w / tot;
        });
    });
    tm.tick(1);
    const uint8_t ** pg = r_ptr_, ** pu = r_ptr_ + 128, ** pd = r_ptr_ + 256;
    static const bool host_route = getenv("Q4_HOST_ROUTE") != nullptr;
    if (!host_route) {
        // on the GPU: each pair's expert from the hot-expert cache or straight from pinned host memory (zero-copy reads
        // are coalesced in the repacked layouts: ~11 GB/s, as fast as staging them by DMA); counts for the cache refresh
        moe_shared(il, T, x, shb_);
        const int32_t * cm = cmap_dev_ + (size_t) il * NE;
        const uint8_t * const * hp = hptr_dev_ + (size_t) il * NE * 3;
        uint32_t * cnt = cnt_dev_ + (size_t) il * NE;
        const uint8_t * cbase = cache_[il], * cbase2 = lend_ ? cache2_[il] : nullptr;
        const int s1 = S1_;
        const ExpertSizes es = esz_[il];
        q_.parallel_for(sycl::range<1>((size_t) NP), [=](sycl::id<1> i) {
            const int e = ids[i];
            const int sl = cm[e];
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> a(cnt[e]);
            a.fetch_add(1u);
            if (sl >= 0) {
                const uint8_t * g = sl < s1 ? cbase + (size_t) sl * es.total : cbase2 + (size_t) (sl - s1) * es.total;
                pg[i] = g;
                pu[i] = g + es.g;
                pd[i] = g + es.g + es.u;
            } else {
                pg[i] = hp[3 * e];
                pu[i] = hp[3 * e + 1];
                pd[i] = hp[3 * e + 2];
            }
        });
    } else {
    // the shared expert does not depend on the routing: the GPU runs it while the host reads the routed ids
    q_.memcpy(ids_host_, ids, (size_t) NP * sizeof(int32_t));
    moe_shared(il, T, x, shb_);
    const auto w0 = std::chrono::steady_clock::now();
    // the pairs' weight pointers: the cache slot, or a staging slot the expert is copied into (DMA; reading pinned host
    // memory directly from kernels is ~10x slower than the copy)
    q_.wait();
    g_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    const ExpertSizes & es = esz_[il];
    const uint8_t ** pg_h = ptr_host_, ** pu_h = ptr_host_ + 128, ** pd_h = ptr_host_ + 256;
    int staged[128], nst = 0;
    for (int i = 0; i < NP; ++i) {
        const int e = ids_host_[i];
        cnt_[il][e] += 1.0;
        const int sl = cmap_[il][e];
        const uint8_t * g;
        if (sl >= 0) {
            g = slot_ptr(il, sl);
        } else {
            int k = 0;
            while (k < nst && staged[k] != e) ++k;
            static const bool zc = getenv("Q4_ZC") != nullptr;  // misses read from pinned host memory directly (no staging)
            if (k == nst && nst < stage_n_ && !zc) {
                staged[nst++] = e;
                uint8_t * st = stage_ + (size_t) k * max_expert_;
                q_.memcpy(st, L.gate_exps.p + (size_t) e * es.g, es.g);
                q_.memcpy(st + es.g, L.up_exps.p + (size_t) e * es.u, es.u);
                q_.memcpy(st + es.g + es.u, L.down_exps.p + (size_t) e * es.d, es.d);
            }
            g = k < nst ? stage_ + (size_t) k * max_expert_ : nullptr;
            if (!g) {  // staging full: read the pinned copy directly
                pg_h[i] = L.gate_exps.p + (size_t) e * es.g;
                pu_h[i] = L.up_exps.p + (size_t) e * es.u;
                pd_h[i] = L.down_exps.p + (size_t) e * es.d;
                continue;
            }
        }
        pg_h[i] = g;
        pu_h[i] = g + es.g;
        pd_h[i] = g + es.g + es.u;
    }
    q_.memcpy(r_ptr_, ptr_host_, 3 * 128 * sizeof(void *));
    }
    float * gu = t1_, * up = t1_ + NP * FF, * act = t2_, * dn = t3_;
    if (T > 1) {
        gu = b_a_;
        up = b_a_ + (size_t) NP * FF;
        act = b_b_;
        dn = b_c_;
    }
    tm.tick(2);
    quant_x(q_, x, T * D, q8);
    dispatch_q8(L.gate_exps.ktype, [&](auto tag) {
        k_mvq<decltype(tag)::value>(q_, L.gate_exps, D, FF * NP, q8, gu, 1.0f, pg, FF, D / 32, NU);
    });
    tm.tick(3);
    dispatch_q8(L.up_exps.ktype, [&](auto tag) {
        k_mvq<decltype(tag)::value>(q_, L.up_exps, D, FF * NP, q8, up, 1.0f, pu, FF, D / 32, NU);
    });
    tm.tick(4);
    q_.parallel_for(sycl::range<1>((size_t) NP * FF), [=](sycl::id<1> i) { act[i] = silu(gu[i]) * up[i]; });
    quant_x(q_, act, NP * FF, q8);
    tm.tick(5);
    dispatch_q8(L.down_exps.ktype, [&](auto tag) {
        k_mvq<decltype(tag)::value>(q_, L.down_exps, FF, D * NP, q8, dn, 1.0f, pd, D, FF / 32, 1);
    });
    tm.tick(6);
    const float * shb = shb_;
    q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) {
        const int t = (int) i[0] / D, d = (int) i[0] % D;
        float s = shb[i];
        for (int k = 0; k < NU; ++k) s += wts[t * NU + k] * dn[(size_t) (t * NU + k) * D + d];
        out[i] = s;
    });
    tm.tick(7);
}

// the shared expert: dst[t] = down(silu(gate . x) * (up . x)) * sigmoid(gate_inp_shexp . x)
void Engine::moe_shared(int il, int T, const float * x, float * dst) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int D = h.n_embd, FS = h.n_ff_shexp;
    float * sg = sh_t_, * su = sh_t_ + (size_t) T * FS, * sgate = sh_t_ + (size_t) 2 * T * FS, * sa = sh_t_ + (size_t) 2 * T * FS + 16;
    if (T == 1) {
        mv(q_, L.gate_shexp, x, sg);
        mv(q_, L.up_shexp, x, su);
        mv(q_, L.gate_inp_shexp, x, sgate);
    } else {
        Q8 q8{b_q_, b_qd_, b_qs_};
        mm(q_, L.gate_shexp, x, T, sg, (size_t) FS, q8);
        mm(q_, L.up_shexp, x, T, su, (size_t) FS, q8);
        mm(q_, L.gate_inp_shexp, x, T, sgate, 1, q8);
    }
    q_.parallel_for(sycl::range<1>((size_t) T * FS), [=](sycl::id<1> i) { sa[i] = silu(sg[i]) * su[i]; });
    if (T == 1) {
        mv(q_, L.down_shexp, sa, dst);
    } else {
        Q8 q8{b_q_, b_qd_, b_qs_};
        mm(q_, L.down_shexp, sa, T, dst, (size_t) D, q8);
    }
    q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) { dst[i] *= sigm(sgate[i[0] / D]); });
}

void Engine::moe_shared_b(int il, int T, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int D = h.n_embd;
    Q8 q8{b_q_, b_qd_, b_qs_};
    // shared expert, gated by sigmoid(gate_inp_shexp . x)
    const int FS = h.n_ff_shexp;
    float * sg = b_a_, * su = b_a_ + (size_t) T * FS, * sgate = b_a_ + (size_t) 2 * T * FS, * sa = b_d_, * so = b_d_ + (size_t) T * FS;
    mm(q_, L.gate_shexp, x, T, sg, (size_t) FS, q8);
    mm(q_, L.up_shexp, x, T, su, (size_t) FS, q8);
    mm(q_, L.gate_inp_shexp, x, T, sgate, 1, q8);
    q_.parallel_for(sycl::range<1>((size_t) T * FS), [=](sycl::id<1> i) { sa[i] = silu(sg[i]) * su[i]; });
    mm(q_, L.down_shexp, sa, T, so, (size_t) D, q8);
    q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) { out[i] += so[i] * sigm(sgate[i[0] / D]); });
}


void Engine::save(int id) {
    const Hp & h = m_.hp;
    Snap & sn = snaps_[id];
    const size_t ns = (size_t) h.ssm_heads * h.ssm_state * h.ssm_state, nc = (size_t) (h.ssm_conv - 1) * h.conv_ch();
    const size_t HD = (size_t) h.hc * h.n_embd, np = (size_t) (h.ple_conv - 1) * h.ple_ngram * HD;
    int nr = 0;
    for (int il = 0; il < h.n_layer; ++il) nr += h.recurrent[il];
    sn.ssm.resize((size_t) nr * ns);
    sn.conv.resize((size_t) nr * nc);
    sn.ple.resize(np);
    sn.pending.resize(HD);
    int r = 0;
    for (int il = 0; il < h.n_layer; ++il) {
        if (!h.recurrent[il]) continue;
        q_.memcpy(sn.ssm.data() + (size_t) r * ns, ssm_[il], ns * sizeof(float));
        q_.memcpy(sn.conv.data() + (size_t) r * nc, conv_[il], nc * sizeof(float));
        ++r;
    }
    q_.memcpy(sn.ple.data(), ple_hist_, np * sizeof(float));
    if (pending_h_) q_.memcpy(sn.pending.data(), pending_h_, HD * sizeof(float));
    // the incomplete block's raw indexer keys, from the ring (restore() puts them back: a block completed after a
    // restore pools the right keys even when the ring has moved on since)
    const int P = h.idx_pool, ID = h.idx_dim, p = (int) toks_.size();
    int na = 0;
    for (float * kr : kraw_) na += kr != nullptr;
    sn.ktail.resize((size_t) na * P * ID);
    int a = 0;
    for (float * kr : kraw_) {
        if (!kr) continue;
        for (int t = p - p % P; t < p; ++t)
            q_.memcpy(sn.ktail.data() + ((size_t) a * P + (t % P)) * ID, kr + (size_t) (t % kring_) * ID, ID * sizeof(float));
        ++a;
    }
    sn.kv.reset();
    sn.kp.reset();
    sn.full = false;
    q_.wait();
    sn.toks = toks_;
}

size_t Engine::stash_bytes_per_token() const {
    const Hp & h = m_.hp;
    size_t na = 0;
    for (uint8_t * k : kc_) na += k != nullptr;
    return na * (2 * (size_t) h.n_head_kv * kv_rb(kv_bits_) + (size_t) h.idx_dim * sizeof(float) / h.idx_pool);
}

// ---------------------------------------------------------------------------------------------------------------
// session cache blobs (server/session_cache.py)

void Engine::kv_layout(int64_t * out) const {
    const Hp & h = m_.hp;
    int64_t na = 0, nr = 0;
    for (uint8_t * k : kc_) na += k != nullptr;
    for (int il = 0; il < h.n_layer; ++il) nr += h.recurrent[il];
    const int64_t rowb = (int64_t) h.n_head_kv * kv_rb(kv_bits_);
    const int64_t HD = (int64_t) h.hc * h.n_embd;
    const int64_t state = (nr * h.ssm_heads * h.ssm_state * h.ssm_state + nr * (h.ssm_conv - 1) * h.conv_ch() +
                           (int64_t) (h.ple_conv - 1) * h.ple_ngram * HD + HD + na * h.idx_pool * h.idx_dim) * (int64_t) sizeof(float);
    out[0] = SESSION_FORMAT;
    out[1] = na;
    out[2] = 2 * rowb * na;                          // K and V of one token, every attention layer
    out[3] = (int64_t) h.idx_dim * sizeof(float) * na;  // one pooled block, every attention layer
    out[4] = h.idx_pool;
    out[5] = state;
    out[6] = kv_bits_;
    out[7] = n_ctx_;
}

void Engine::rows_read(int p0, int p1, int b0, int b1, void * dst) {
    const Hp & h = m_.hp;
    if (p0 < 0 || p1 < p0 || p1 > (int) toks_.size() || b0 < 0 || b1 < b0 || b1 > (int) toks_.size() / h.idx_pool)
        throw std::runtime_error("qwen4: rows_read: range outside the sequence");
    const size_t rowb = (size_t) h.n_head_kv * kv_rb(kv_bits_), n = (size_t) (p1 - p0), nb = (size_t) (b1 - b0), ID = h.idx_dim;
    uint8_t * o = (uint8_t *) dst;
    for (size_t il = 0; il < kc_.size(); ++il) {
        if (!kc_[il]) continue;
        if (n) {
            q_.memcpy(o, kc_[il] + (size_t) p0 * rowb, n * rowb);
            q_.memcpy(o + n * rowb, vc_[il] + (size_t) p0 * rowb, n * rowb);
        }
        o += 2 * n * rowb;
        if (nb) q_.memcpy(o, kpl_[il] + (size_t) b0 * ID, nb * ID * sizeof(float));
        o += nb * ID * sizeof(float);
    }
    q_.wait();
}

void Engine::rows_write(int p0, int p1, int b0, int b1, const void * src) {
    const Hp & h = m_.hp;
    if (p0 < 0 || p1 < p0 || p1 > n_ctx_ || b0 < 0 || b1 < b0 || b1 > n_ctx_ / h.idx_pool + 1)
        throw std::runtime_error("qwen4: rows_write: range outside the context");
    const size_t rowb = (size_t) h.n_head_kv * kv_rb(kv_bits_), n = (size_t) (p1 - p0), nb = (size_t) (b1 - b0), ID = h.idx_dim;
    const uint8_t * s = (const uint8_t *) src;
    for (size_t il = 0; il < kc_.size(); ++il) {
        if (!kc_[il]) continue;
        if (n) {
            q_.memcpy(kc_[il] + (size_t) p0 * rowb, s, n * rowb);
            q_.memcpy(vc_[il] + (size_t) p0 * rowb, s + n * rowb, n * rowb);
        }
        s += 2 * n * rowb;
        if (nb) q_.memcpy(kpl_[il] + (size_t) b0 * ID, s, nb * ID * sizeof(float));
        s += nb * ID * sizeof(float);
    }
    q_.wait();
}

void Engine::state_save(int id, void * dst) {
    auto it = snaps_.find(id);
    if (it == snaps_.end()) throw std::runtime_error("qwen4: state_save: no snapshot " + std::to_string(id));
    const Snap & sn = it->second;
    int64_t lay[8];
    kv_layout(lay);
    const size_t want = (sn.ssm.size() + sn.conv.size() + sn.ple.size() + sn.pending.size() + sn.ktail.size()) * sizeof(float);
    if ((int64_t) want != lay[5]) throw std::runtime_error("qwen4: state_save: snapshot of an unexpected size");
    float * o = (float *) dst;
    for (const std::vector<float> * v : {&sn.ssm, &sn.conv, &sn.ple, &sn.pending, &sn.ktail}) {
        std::memcpy(o, v->data(), v->size() * sizeof(float));
        o += v->size();
    }
}

void Engine::state_load(int id, const int32_t * toks, int n, const void * src) {
    const Hp & h = m_.hp;
    if (n < 0 || n >= n_ctx_) throw std::runtime_error("qwen4: state_load: sequence longer than the context");
    int nr = 0, na = 0;
    for (int il = 0; il < h.n_layer; ++il) nr += h.recurrent[il];
    for (float * kr : kraw_) na += kr != nullptr;
    const size_t HD = (size_t) h.hc * h.n_embd;
    Snap sn;
    sn.ssm.resize((size_t) nr * h.ssm_heads * h.ssm_state * h.ssm_state);
    sn.conv.resize((size_t) nr * (h.ssm_conv - 1) * h.conv_ch());
    sn.ple.resize((size_t) (h.ple_conv - 1) * h.ple_ngram * HD);
    sn.pending.resize(HD);
    sn.ktail.resize((size_t) na * h.idx_pool * h.idx_dim);
    const float * s = (const float *) src;
    for (std::vector<float> * v : {&sn.ssm, &sn.conv, &sn.ple, &sn.pending, &sn.ktail}) {
        std::memcpy(v->data(), s, v->size() * sizeof(float));
        s += v->size();
    }
    sn.toks.assign(toks, toks + n);
    snaps_[id] = std::move(sn);
}

void Engine::stash(int src, int dst) {
    const Hp & h = m_.hp;
    auto it = snaps_.find(src);
    if (it == snaps_.end()) throw std::runtime_error("qwen4: stash: no snapshot " + std::to_string(src));
    Snap sn = it->second;  // the recurrent state (and, for a stash of a stash, its shared rows)
    if (!sn.full) {
        const size_t p = sn.toks.size(), rowb = (size_t) h.n_head_kv * kv_rb(kv_bits_);
        const size_t ID = h.idx_dim, nb = p / h.idx_pool;
        size_t na = 0;
        for (uint8_t * k : kc_) na += k != nullptr;
        sn.kv = std::shared_ptr<uint8_t[]>(new uint8_t[std::max<size_t>(1, na * 2 * p * rowb)]);
        sn.kp = std::shared_ptr<float[]>(new float[std::max<size_t>(1, na * nb * ID)]);
        size_t a = 0;
        for (size_t il = 0; il < kc_.size(); ++il) {
            if (!kc_[il]) continue;
            if (p) {
                q_.memcpy(sn.kv.get() + (2 * a) * p * rowb, kc_[il], p * rowb);
                q_.memcpy(sn.kv.get() + (2 * a + 1) * p * rowb, vc_[il], p * rowb);
            }
            if (nb) q_.memcpy(sn.kp.get() + a * nb * ID, kpl_[il], nb * ID * sizeof(float));
            ++a;
        }
        q_.wait();
        sn.full = true;
    }
    snaps_[dst] = std::move(sn);
}

int Engine::restore(int id) {
    const Hp & h = m_.hp;
    auto it = snaps_.find(id);
    if (it == snaps_.end()) return -1;
    const Snap & sn = it->second;
    const size_t ns = (size_t) h.ssm_heads * h.ssm_state * h.ssm_state, nc = (size_t) (h.ssm_conv - 1) * h.conv_ch();
    const size_t HD = (size_t) h.hc * h.n_embd, np = (size_t) (h.ple_conv - 1) * h.ple_ngram * HD;
    int r = 0;
    for (int il = 0; il < h.n_layer; ++il) {
        if (!h.recurrent[il]) continue;
        q_.memcpy(ssm_[il], sn.ssm.data() + (size_t) r * ns, ns * sizeof(float));
        q_.memcpy(conv_[il], sn.conv.data() + (size_t) r * nc, nc * sizeof(float));
        ++r;
    }
    q_.memcpy(ple_hist_, sn.ple.data(), np * sizeof(float));
    if (pending_h_) q_.memcpy(pending_h_, sn.pending.data(), HD * sizeof(float));
    // the incomplete block's raw indexer keys back into the ring (save() kept them)
    const int P = h.idx_pool, ID = h.idx_dim, p = (int) sn.toks.size();
    const size_t rowb = (size_t) h.n_head_kv * kv_rb(kv_bits_), nb = (size_t) p / P;
    size_t a = 0;
    for (size_t il = 0; il < kraw_.size(); ++il) {
        if (!kraw_[il]) continue;
        if (!sn.ktail.empty())
            for (int t = p - p % P; t < p; ++t)
                q_.memcpy(kraw_[il] + (size_t) (t % kring_) * ID, sn.ktail.data() + (a * P + (t % P)) * ID, ID * sizeof(float));
        if (sn.full) {  // a stashed conversation: its K/V rows and pooled keys too
            if (p) {
                q_.memcpy(kc_[il], sn.kv.get() + (2 * a) * p * rowb, (size_t) p * rowb);
                q_.memcpy(vc_[il], sn.kv.get() + (2 * a + 1) * p * rowb, (size_t) p * rowb);
            }
            if (nb) q_.memcpy(kpl_[il], sn.kp.get() + a * nb * ID, nb * ID * sizeof(float));
        }
        ++a;
    }
    q_.wait();
    toks_ = sn.toks;
    catch_n_ = 0;
    last_T_ = 0;
    return (int) toks_.size();
}

void Engine::hc_mix_b(int T, const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject) {
    const Hp & h = m_.hp;
    const int D = h.n_embd, hc = h.hc, rank = h.hc_rank, R = (int) down.ne[1];
    Q8 q8{b_q_, b_qd_, b_qs_};
    static const bool p2 = getenv("Q4_PROF2") != nullptr;
    static double pt[6] = {};
    static int calls = 0;
    if (p2) q_.wait();
    auto t = std::chrono::steady_clock::now();
    auto tk = [&](int k) {
        if (!p2) return;
        q_.wait();
        const auto n = std::chrono::steady_clock::now();
        pt[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    rms(q_, res, norm.f32(), D, b_xn_, D, T * hc, h.eps, hc);
    tk(0);
    mm(q_, down, b_xn_, T, b_lo_, (size_t) R, q8, 1.0f / (float) hc);
    tk(1);
    float * lo = b_lo_, * l2 = b_b_;
    q_.parallel_for(sycl::range<1>((size_t) T * rank), [=](sycl::id<1> i) {
        const int t = (int) i[0] / rank, j = (int) i[0] % rank;
        l2[i] = silu(lo[(size_t) t * R + j]);
    });
    if (inject) {
        q_.parallel_for(sycl::range<1>((size_t) T * hc), [=](sycl::id<1> i) {
            const int t = (int) i[0] / hc, c = (int) i[0] % hc;
            inject[i] = lo[(size_t) t * R + rank + c];
        });
    }
    float * g = b_c_;
    tk(2);
    mm(q_, up, l2, T, g, (size_t) hc * D, q8);
    tk(3);
    const float * xn = b_xn_;
    q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) {
        const int t = (int) i[0] / D, d = (int) i[0] % D;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t o = ((size_t) t * hc + c) * D + d;
            s += xn[o] * sigm(g[o]);
        }
        mixed[i] = s / (float) hc;
    });
    tk(4);
    if (p2 && ++calls % 81 == 0) {
        std::fprintf(stderr, "hc_mix_b x81 (T=%d): rms %.1f down %.1f silu %.1f up %.1f mix %.1f ms\n", T, pt[0], pt[1], pt[2], pt[3], pt[4]);
        std::fill(pt, pt + 6, 0.0);
    }
}

void Engine::hc_combine_b(int T, float * res, const float * out, const float * inject) {
    const int D = m_.hp.n_embd, hc = m_.hp.hc;
    q_.parallel_for(sycl::range<1>((size_t) T * hc * D), [=](sycl::id<1> i) {
        const int t = (int) (i[0] / ((size_t) hc * D)), c = (int) (i[0] / D) % hc, d = (int) (i[0] % D);
        res[i] += out[(size_t) t * D + d] * 2.0f * sigm(inject[t * hc + c]);
    });
}

// the n-gram rows of tokens [pos0, pos0 + T) (hash + decode from the memory-mapped table) into out [T][16 * 128]; many
// threads, since cold rows are page faults on a file (the disk serves them in parallel)
void Engine::ple_rows(int pos0, int T, std::vector<float> & out) const {
    const Hp & h = m_.hp;
    const int nh = (h.ple_ngram - 1) * h.ple_heads_per_ngram, E = nh * h.ple_dim;
    out.resize((size_t) T * E);
    const q::BlockShape bs = q::shape(m_.ple_type);
    // every row's page requested first (asynchronous reads), so rows not in the page cache load side by side
    static const bool adv = !getenv("Q4_PLE_NOADV");
    if (adv && T <= 64) {
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            int64_t ctx[4];
            ctx[0] = toks_[pos];
            bool cut = false;
            for (int s = 1; s < h.ple_ngram; ++s) {
                const int64_t tk = cut || pos - s < 0 ? -1 : toks_[pos - s];
                cut = cut || tk < 0 || tk == h.ple_eos;
                ctx[s] = cut ? h.ple_eos : tk;
            }
            for (int n = 2; n <= h.ple_ngram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * h.ple_mult[0];
                for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * h.ple_mult[j];
                for (int g = 0; g < h.ple_heads_per_ngram; ++g) {
                    const int hi = (n - 2) * h.ple_heads_per_ngram + g;
                    const uintptr_t rp = (uintptr_t) (m_.ple_table + (mixed % h.ple_vocab[hi] + h.ple_off[hi]) * m_.ple_row_bytes);
                    const uintptr_t a = rp & ~(uintptr_t) 4095, b = (rp + m_.ple_row_bytes + 4095) & ~(uintptr_t) 4095;
                    madvise((void *) a, b - a, MADV_WILLNEED);
                }
            }
        }
    }
    auto work = [&](int t) {
        const int pos = pos0 + t;
        int64_t ctx[4];
        ctx[0] = toks_[pos];
        bool cut = false;
        for (int s = 1; s < h.ple_ngram; ++s) {
            const int64_t tk = cut || pos - s < 0 ? -1 : toks_[pos - s];
            cut = cut || tk < 0 || tk == h.ple_eos;
            ctx[s] = cut ? h.ple_eos : tk;
        }
        float * emb = out.data() + (size_t) t * E;
        for (int n = 2; n <= h.ple_ngram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * h.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * h.ple_mult[j];
            for (int g = 0; g < h.ple_heads_per_ngram; ++g) {
                const int hi = (n - 2) * h.ple_heads_per_ngram + g;
                const uint64_t row = mixed % h.ple_vocab[hi] + h.ple_off[hi];
                const uint8_t * rp = m_.ple_table + row * m_.ple_row_bytes;
                for (int c = 0; c < h.ple_dim; c += 32)
                    q::decode32(m_.ple_type, rp + (size_t) (c / bs.elems) * bs.bytes, (c % bs.elems) / 32, emb + (size_t) hi * h.ple_dim + c);
            }
        }
    };
    const int nth = T >= 32 ? 32 : 1;
    if (nth == 1) {
        for (int t = 0; t < T; ++t) work(t);
        return;
    }
    std::vector<std::thread> th;
    std::atomic<int> next{0};
    for (int i = 0; i < nth; ++i)
        th.emplace_back([&] {
            for (int t; (t = next.fetch_add(1)) < T;) work(t);
        });
    for (auto & x : th) x.join();
}

void Engine::ple_b(int T, int pos0, float * res) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[h.ple_layer];
    const int D = h.n_embd, hc = h.hc, HD = hc * D, nh = (h.ple_ngram - 1) * h.ple_heads_per_ngram, E = nh * h.ple_dim;
    const float * emb_host = ple_pre_ ? ple_pre_ : (ple_rows(pos0, T, b_emb_host_), b_emb_host_.data());
    Q8 q8{b_q_, b_qd_, b_qs_};
    float * e = b_a_, * key = b_b_, * val = b_c_, * qn = b_xn_, * gate = b_lo_, * gated = b_d_;
    q_.memcpy(e, emb_host, (size_t) T * E * sizeof(float));
    mm(q_, L.ple_key, e, T, key, (size_t) HD, q8);
    mm(q_, L.ple_value, e, T, val, (size_t) D, q8);
    rms(q_, key, L.ple_norm_key.f32(), D, key, D, T * hc, h.eps, hc);
    rms(q_, res, L.ple_norm_query.f32(), D, qn, D, T * hc, h.eps, hc);
    q_.parallel_for(sycl::nd_range<1>((size_t) T * hc * WG, WG), [=](sycl::nd_item<1> it) {
        const int r = (int) it.get_group(0), l = (int) it.get_local_id(0);
        float s = 0.0f;
        for (int i = l; i < D; i += WG) s += key[(size_t) r * D + i] * qn[(size_t) r * D + i];
        s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / sycl::sqrt((float) D);
        if (l == 0) {
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
            gate[r] = sigm((s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f) * mag);
        }
    });
    q_.parallel_for(sycl::range<1>((size_t) T * HD), [=](sycl::id<1> i) {
        const size_t t = i[0] / HD, c = (i[0] / D) % hc, d = i[0] % D;
        gated[i] = val[t * D + d] * gate[t * hc + c];
    });
    float * nrm = b_b_;
    rms(q_, gated, L.ple_norm_conv.f32(), D, nrm, D, T * hc, h.eps, hc);
    const int K = h.ple_conv, dil = h.ple_ngram, hist = (K - 1) * dil;
    float * hs = ple_hist_, * co = b_c_;
    float * psave = save_on_ ? ple_save_ : nullptr;
    const uint8_t * wp = L.ple_conv1d.p;
    const uint32_t wt = L.ple_conv1d.type;
    q_.parallel_for(sycl::range<1>(HD), [=](sycl::id<1> i) {
        const int c = (int) i[0];
        float w[8];
        for (int k = 0; k < K; ++k) w[k] = wt == q::F16 ? q::f16(wp + 2 * (k + K * c)) : ((const float *) wp)[k + K * c];
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) {
                const int back = (K - 1 - k) * dil, src = t - back;
                const float x = src >= 0 ? nrm[(size_t) src * HD + c] : hs[(size_t) (hist + src) * HD + c];
                s += w[k] * x;
            }
            co[(size_t) t * HD + c] = silu(s);
        }
        if (psave)  // verify: the history after each token but the last
            for (int t = 0; t + 1 < T; ++t)
                for (int j = 0; j < hist; ++j) {
                    const int src = t - hist + 1 + j;
                    psave[((size_t) t * hist + j) * HD + c] = src >= 0 ? nrm[(size_t) src * HD + c] : hs[(size_t) (hist + src) * HD + c];
                }
        for (int j = 0; j < hist; ++j) {
            const int src = T - hist + j;
            hs[(size_t) j * HD + c] = src >= 0 ? nrm[(size_t) src * HD + c] : hs[(size_t) (j + T) * HD + c];
        }
    });
    q_.parallel_for(sycl::range<1>((size_t) T * HD), [=](sycl::id<1> i) { res[i] += gated[i] + co[i]; });
}

void Engine::deltanet_b(int il, int T, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int CH = h.conv_ch(), KD = h.key_dim(), S = h.ssm_state, NV = h.ssm_heads, NK = h.ssm_groups, VD = h.value_dim();
    const int QW = CH + VD;  // qkvz row
    Q8 q8{b_q_, b_qd_, b_qs_};
    static const char * lab[] = {"qkvz", "ba", "conv", "l2", "gb", "recur", "norm", "out"};
    static double acc[8] = {};
    static int calls = 0;
    StepTimer tm(q_, "deltanet_b", lab, 8, 30, acc, &calls);
    float * qkvz = b_a_, * ba = b_b_, * cv = b_c_;
    mm(q_, L.qkv_gate, x, T, qkvz, (size_t) QW, q8);
    tm.tick(0);
    mm(q_, L.beta_alpha, x, T, ba, 2 * (size_t) NV, q8);
    tm.tick(1);
    float * hist = conv_[il];
    const float * cw = L.conv1d.f32();
    const int K = h.ssm_conv, H = K - 1;
    q_.parallel_for(sycl::range<2>((size_t) T, (size_t) CH), [=](sycl::item<2> it) {
        const int t = (int) it[0], c = (int) it[1];
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int src = t - (K - 1 - k);
            s += cw[k + K * c] * (src >= 0 ? qkvz[(size_t) src * QW + c] : hist[(size_t) (H + src) * CH + c]);
        }
        cv[(size_t) t * CH + c] = silu(s);
    });
    float * csave = save_on_ ? conv_save_[il] : nullptr;
    q_.parallel_for(sycl::range<1>(CH), [=](sycl::id<1> i) {
        const int c = (int) i[0];
        if (csave)  // verify: the history after each token but the last
            for (int t = 0; t + 1 < T; ++t)
                for (int j = 0; j < H; ++j) {
                    const int src = t - H + 1 + j;
                    csave[((size_t) t * H + j) * CH + c] = src >= 0 ? qkvz[(size_t) src * QW + c] : hist[(size_t) (H + src) * CH + c];
                }
        for (int j = 0; j < H; ++j) {
            const int src = T - H + j;
            hist[(size_t) j * CH + c] = src >= 0 ? qkvz[(size_t) src * QW + c] : hist[(size_t) (j + T) * CH + c];
        }
    });
    tm.tick(2);
    const float eps = h.eps;
    q_.parallel_for(sycl::nd_range<1>((size_t) T * 2 * NK * S, S), [=](sycl::nd_item<1> it) {
        const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int t = gi / (2 * NK), hh = gi % (2 * NK);
        float * v = cv + (size_t) t * CH + (size_t) hh * S;
        const float s = sycl::reduce_over_group(it.get_group(), v[l] * v[l], sycl::plus<float>());
        v[l] *= 1.0f / sycl::sqrt(s + eps);
    });
    tm.tick(3);
    float * g = b_d_, * beta = b_d_ + (size_t) T * NV;
    const float * dt = L.dt_bias.f32(), * A = L.ssm_a.f32();
    q_.parallel_for(sycl::range<1>((size_t) T * NV), [=](sycl::id<1> i) {
        const int t = (int) i[0] / NV, hh = (int) i[0] % NV;
        beta[i] = sigm(ba[(size_t) t * 2 * NV + hh]);
        const float a = ba[(size_t) t * 2 * NV + NV + hh] + dt[hh];
        const float sp = a > 20.0f ? a : sycl::log1p(sycl::exp(a));
        g[i] = sp * A[hh];
    });
    tm.tick(4);
    // the delta rule over the T tokens: a work-group per value head, 4 work-items per state column j (32 rows each)
    float * st = ssm_[il], * o = b_xn_;
    const float scale = 1.0f / sycl::sqrt((float) S);
    constexpr int TK = 32;  // tokens staged in local memory at a time
    float * ssave = save_on_ ? ssm_save_[il] : nullptr;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sk(TK * 128, cgh), sq(TK * 128, cgh), sv(TK * 128, cgh), sgb(TK * 2, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NV * 4 * S, 4 * S), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int hh = (int) it.get_group(0), l = (int) it.get_local_id(0), j = l / 4, part = l % 4, kh = hh % NK;
            float * col = st + ((size_t) hh * S + j) * S + part * 32;
            float s[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) s[i] = col[i];
            for (int t0 = 0; t0 < T; t0 += TK) {
                const int tn = sycl::min(TK, T - t0);
                for (int i = l; i < tn * 128; i += 4 * S) {
                    const int tt = i / 128, d = i % 128;
                    const float * row = cv + (size_t) (t0 + tt) * CH;
                    sk[i] = row[KD + (size_t) kh * S + d];
                    sq[i] = row[(size_t) kh * S + d];
                    sv[i] = row[2 * KD + (size_t) hh * S + d];
                }
                for (int i = l; i < tn; i += 4 * S) {
                    sgb[2 * i] = sycl::exp(g[(size_t) (t0 + i) * NV + hh]);
                    sgb[2 * i + 1] = beta[(size_t) (t0 + i) * NV + hh];
                }
                sycl::group_barrier(it.get_group());
                for (int tt = 0; tt < tn; ++tt) {
                    const float * kv_ = &sk[tt * 128 + part * 32];
                    const float * qv = &sq[tt * 128 + part * 32];
                    const float decay = sgb[2 * tt];
                    float kv = 0.0f;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        s[i] *= decay;
                        kv += s[i] * kv_[i];
                    }
                    kv += sycl::permute_group_by_xor(sg, kv, 1);
                    kv += sycl::permute_group_by_xor(sg, kv, 2);
                    const float delta = (sv[tt * 128 + j] - kv) * sgb[2 * tt + 1];
                    float y = 0.0f;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        s[i] += kv_[i] * delta;
                        y += s[i] * qv[i];
                    }
                    y += sycl::permute_group_by_xor(sg, y, 1);
                    y += sycl::permute_group_by_xor(sg, y, 2);
                    if (part == 0) o[(size_t) (t0 + tt) * VD + (size_t) hh * S + j] = y * scale;
                    if (ssave && t0 + tt + 1 < T) {
                        float * dst = ssave + (size_t) (t0 + tt) * NV * S * S + ((size_t) hh * S + j) * S + part * 32;
#pragma unroll
                        for (int i = 0; i < 32; ++i) dst[i] = s[i];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) col[i] = s[i];
        });
    });
    tm.tick(5);
    const float * nw = L.ssm_norm.f32();
    float * fo = b_b_;
    q_.parallel_for(sycl::nd_range<1>((size_t) T * NV * S, S), [=](sycl::nd_item<1> it) {
        const int gi = (int) it.get_group(0), j = (int) it.get_local_id(0), t = gi / NV, hh = gi % NV;
        const float v = o[(size_t) t * VD + (size_t) hh * S + j];
        const float s = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        const float z = qkvz[(size_t) t * QW + CH + (size_t) hh * S + j];
        fo[(size_t) t * VD + (size_t) hh * S + j] = v / sycl::sqrt(s / (float) S + eps) * nw[j] * sigm(z);
    });
    tm.tick(6);
    mm(q_, L.ssm_out, fo, T, out, (size_t) h.n_embd, q8);
    tm.tick(7);
}

// K / V rows of T tokens at pos0 (kf, vf: [T][NKV][256] floats) into the cache, in its format
void Engine::kv_write(int il, int T, int pos0, const float * kf, const float * vf) {
    const int NKV = m_.hp.n_head_kv, bits = kv_bits_;
    const size_t rb = kv_rb(bits);
    uint8_t * kc = kc_[il] + (size_t) pos0 * NKV * rb, * vc = vc_[il] + (size_t) pos0 * NKV * rb;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> tmp(256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0);
            const int l = (int) it.get_local_id(0);
            kv_put(it, &tmp[0], kf[r * 256 + l], l, kc + r * rb, bits);
            kv_put(it, &tmp[0], vf[r * 256 + l], l, vc + r * rb, bits);
        });
    });
}

// causal attention for T queries at pos0.. (q: [T][NH][2 * HDm], the gate in the second half), online softmax: a
// work-group per (token, head), a key per work-item per chunk; att[T][NH][HDm] = softmax(q k) v * sigmoid(gate)
void Engine::attend(int il, int T, int pos0, const float * qf, float * att) {
    const Hp & h = m_.hp;
    const int NH = h.n_head, NKV = h.n_head_kv, HDm = h.head_dim;
    // causal attention, online softmax: a work-group per (token, head), a key per work-item per chunk
    const uint8_t * Kc = kc_[il], * Vc = vc_[il];
    const int bits = kv_bits_;
    const size_t rb = kv_rb(bits);
    const int32_t * sel = sel_on_ ? sel_ : nullptr, * seln = sel_n_;
    const int LM = SEL_MAX;
    const int ratio = NH / NKV;
    const float scale = 1.0f / sycl::sqrt((float) HDm);
    constexpr int AW = 256;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> qs(HDm, cgh), ps(AW, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NH * AW, AW), [=](sycl::nd_item<1> it) {
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0), t = gi / NH, hh = gi % NH, kvh = hh / ratio;
            const float * qv = qf + (size_t) t * NH * 2 * HDm + (size_t) hh * 2 * HDm;
            for (int d = l; d < HDm; d += AW) qs[d] = qv[d];
            sycl::group_barrier(it.get_group());
            const int n = sel ? seln[t] : pos0 + t + 1;
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            float m = -INFINITY, lsum = 0.0f, acc = 0.0f;
            for (int k0 = 0; k0 < n; k0 += AW) {
                const int k = k0 + l;
                float sc = -INFINITY;
                if (k < n) {
                    const uint8_t * kr = Kc + ((size_t) (sl ? sl[k] : k) * NKV + kvh) * rb;
                    float d = 0.0f;
                    for (int i = 0; i < HDm; i += 16) {
                        float kv16[16];
                        kv_get16(kr, bits, i, kv16);
                        for (int e = 0; e < 16; ++e) d += qs[i + e] * kv16[e];
                    }
                    sc = d * scale;
                }
                const float cm = sycl::reduce_over_group(it.get_group(), sc, sycl::maximum<float>());
                const float mn = sycl::fmax(m, cm);
                const float p = k < n ? sycl::exp(sc - mn) : 0.0f;
                const float corr = sycl::exp(m - mn);
                const float ps_sum = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
                ps[l] = p;
                sycl::group_barrier(it.get_group());
                lsum = lsum * corr + ps_sum;
                const int kn = sycl::min(AW, n - k0);
                if (l < HDm) {
                    float a = 0.0f;
                    for (int kk = 0; kk < kn; ++kk) a += ps[kk] * kv_get(Vc + ((size_t) (sl ? sl[k0 + kk] : k0 + kk) * NKV + kvh) * rb, bits, l);
                    acc = acc * corr + a;
                }
                m = mn;
                sycl::group_barrier(it.get_group());
            }
            if (l < HDm) att[((size_t) t * NH + hh) * HDm + l] = acc / lsum * sigm(qv[HDm + l]);
        });
    });
}

// decode / verify attention (T <= 16 queries at pos0..): split over key chunks; a work-group = one chunk x one KV head
// x one query, all of its query heads; partial (max, sum, acc) per chunk, then a combine pass
void Engine::attend_dec(int il, int T, int pos0, const float * qf, float * att, int toff) {
    const Hp & h = m_.hp;
    const int NH = h.n_head, NKV = h.n_head_kv, HDm = h.head_dim;
    constexpr int G = 8;  // query heads a KV head
    if (NH / NKV != G || HDm != 256) throw std::runtime_error("qwen4: attention shape");
    const int32_t * sel = sel_on_ ? sel_ + (size_t) toff * SEL_MAX : nullptr, * seln = sel_n_ + toff;
    const int LM = SEL_MAX;
    const int nmax = sel ? LM : pos0 + T;
    constexpr int MAXC = 64;
    int ck = 256;
    while ((nmax + ck - 1) / ck > MAXC) ck *= 2;
    const int nch = (nmax + ck - 1) / ck;
    const uint8_t * Kc = kc_[il], * Vc = vc_[il];
    const int bits = kv_bits_;
    const size_t rb = kv_rb(bits);
    float * part = att_part_;  // [T][NKV][nch][G][HDm + 2]
    const float scale = 1.0f / sycl::sqrt((float) HDm);
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> qs(G * 256, cgh), ps(G * 256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * nch * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0);
            const int c = gi % nch, kvh = (gi / nch) % NKV, t = gi / (nch * NKV);
            const int n = sel ? seln[t] : pos0 + t + 1;  // keys this query sees
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            const int kb = c * ck, ke = sycl::min(n, kb + ck);
            float * pp = part + ((((size_t) t * NKV + kvh) * nch + c) * G) * (256 + 2);
            for (int i = l; i < G * 256; i += 256) {
                const int hq = i / 256, d = i % 256;
                qs[i] = qf[(size_t) t * NH * 512 + (size_t) (kvh * G + hq) * 512 + d] * scale;
            }
            sycl::group_barrier(it.get_group());
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            float m[G], lsum[G], acc[G];
            for (int hq = 0; hq < G; ++hq) {
                m[hq] = -INFINITY;
                lsum[hq] = 0.0f;
                acc[hq] = 0.0f;
            }
            for (int k0 = kb; k0 < ke; k0 += 256) {
                const int kn = sycl::min(256, ke - k0);
                // scores: a sub-group per key, 16 dims per lane
                for (int kk = sgid; kk < kn; kk += 16) {
                    float kv[16];
                    kv_get16(Kc + ((size_t) (sl ? sl[k0 + kk] : k0 + kk) * NKV + kvh) * rb, bits, lane * 16, kv);
                    for (int hq = 0; hq < G; ++hq) {
                        float d = 0.0f;
                        for (int e = 0; e < 16; ++e) d += qs[hq * 256 + lane * 16 + e] * kv[e];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        if (lane == 0) ps[hq * 256 + kk] = d;
                    }
                }
                sycl::group_barrier(it.get_group());
                // softmax pieces: work-item l = key l
                float corr[G];
                for (int hq = 0; hq < G; ++hq) {
                    const float sc = l < kn ? ps[hq * 256 + l] : -INFINITY;
                    const float cm = sycl::reduce_over_group(it.get_group(), sc, sycl::maximum<float>());
                    const float mn = sycl::fmax(m[hq], cm);
                    const float p = l < kn ? sycl::exp(sc - mn) : 0.0f;
                    const float su = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
                    corr[hq] = sycl::exp(m[hq] - mn);
                    lsum[hq] = lsum[hq] * corr[hq] + su;
                    m[hq] = mn;
                    sycl::group_barrier(it.get_group());
                    ps[hq * 256 + l] = p;
                }
                sycl::group_barrier(it.get_group());
                // values: work-item l = dim l
                float a[G];
                for (int hq = 0; hq < G; ++hq) a[hq] = 0.0f;
                for (int kk = 0; kk < kn; ++kk) {
                    const float v = kv_get(Vc + ((size_t) (sl ? sl[k0 + kk] : k0 + kk) * NKV + kvh) * rb, bits, l);
                    for (int hq = 0; hq < G; ++hq) a[hq] += ps[hq * 256 + kk] * v;
                }
                for (int hq = 0; hq < G; ++hq) acc[hq] = acc[hq] * corr[hq] + a[hq];
                sycl::group_barrier(it.get_group());
            }
            for (int hq = 0; hq < G; ++hq) {
                pp[hq * 258 + l] = acc[hq];
                if (l == 0) {
                    pp[hq * 258 + 256] = m[hq];
                    pp[hq * 258 + 257] = lsum[hq];
                }
            }
        });
    });
    q_.parallel_for(sycl::nd_range<1>((size_t) T * NH * 256, 256), [=](sycl::nd_item<1> it) {
        const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0), t = gi / NH, hh = gi % NH, kvh = hh / G, hq = hh % G;
        const int n = sel ? seln[t] : pos0 + t + 1, nc = (n + ck - 1) / ck;
        const float * pb = part + (((size_t) t * NKV + kvh) * nch) * G * 258;
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = sycl::fmax(M, pb[((size_t) c * G + hq) * 258 + 256]);
        float num = 0.0f, den = 0.0f;
        for (int c = 0; c < nc; ++c) {
            const float * pc = pb + ((size_t) c * G + hq) * 258;
            const float w = sycl::exp(pc[256] - M);
            num += w * pc[l];
            den += w * pc[257];
        }
        const float gt = qf[(size_t) t * NH * 512 + (size_t) hh * 512 + 256 + l];
        att[((size_t) t * NH + hh) * 256 + l] = num / den * sigm(gt);
    });
}

// QSA indexer for T tokens at pos0 (x: their attention input [T][n_embd]): caches the raw keys, pools the blocks these
// tokens complete, and when some query sees more than top_k / pool complete blocks, builds every query's key list
// (the top blocks by score + the incomplete tail) and turns the list mode on (sel_on_)
// prompt attention on the matrix units: a work-group (2 sub-groups) per (query, KV head); the 8 query heads of the KV
// head are the 8 rows of the XMX tiles. Keys in tiles of 16 (the query's list or 0..pos), gathered into local memory
// as packed f16 (K for the scores, V for the values); online softmax; each sub-group owns 128 of the 256 value dims.
void Engine::attend_xmx(int il, int T, int pos0, const float * qf, float * att) {
    const Hp & h = m_.hp;
    const int NH = h.n_head, NKV = h.n_head_kv;
    if (NH / NKV != 8 || h.head_dim != 256) throw std::runtime_error("qwen4: attention shape");
    const sycl::half * Kc = (const sycl::half *) kc_[il], * Vc = (const sycl::half *) vc_[il];  // f16 cache only
    const int32_t * sel = sel_on_ ? sel_ : nullptr, * seln = sel_n_;
    const int LM = SEL_MAX;
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sq(8 * 256, cgh);       // q rows (8 heads x 256), scaled
        sycl::local_accessor<sycl::half, 1> sk(256 * 16, cgh);      // K tile, packed [dim / 2][16 keys][2]
        sycl::local_accessor<sycl::half, 1> sv(16 * 256, cgh);      // V tile, packed [key / 2][256 dims][2]
        sycl::local_accessor<float, 1> ss(2 * 8 * 16, cgh);         // scores per sub-group
        sycl::local_accessor<sycl::half, 1> sp(2 * 8 * 16, cgh);    // probabilities per sub-group
        sycl::local_accessor<int32_t, 1> skey(16, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), L = (int) it.get_local_id(0), lane = L % 16, half = L / 16;
            const int t = gi / NKV, kvh = gi % NKV;
            const int n = sel ? seln[t] : pos0 + t + 1;
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            const float * qrow = qf + (size_t) t * NH * 512 + (size_t) kvh * 8 * 512;
            for (int i = L; i < 8 * 256; i += 32) sq[i] = (sycl::half) (qrow[(i / 256) * 512 + i % 256] * scale);
            auto pq = sq.template get_multi_ptr<sycl::access::decorated::no>();
            auto pk = sk.template get_multi_ptr<sycl::access::decorated::no>();
            auto pv = sv.template get_multi_ptr<sycl::access::decorated::no>();
            auto pss = ss.template get_multi_ptr<sycl::access::decorated::no>();
            auto psp = sp.template get_multi_ptr<sycl::access::decorated::no>();
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> o[8];
            for (int j = 0; j < 8; ++j) xmx::joint_matrix_fill(sg, o[j], 0.0f);
            float m[8], lsum[8];
            for (int r = 0; r < 8; ++r) {
                m[r] = -INFINITY;
                lsum[r] = 0.0f;
            }
            for (int k0 = 0; k0 < n; k0 += 16) {
                const int kn = sycl::min(16, n - k0);
                if (L < 16) skey[L] = L < kn ? (sl ? sl[k0 + L] : k0 + L) : -1;
                sycl::group_barrier(it.get_group());
                // K tile: lane = key, half = which 128 dims
                {
                    const int key = skey[lane];
                    for (int d = half * 128; d < half * 128 + 128; d += 8) {
                        sycl::vec<sycl::half, 8> v(0.0f);
                        if (key >= 0) v = *(const sycl::vec<sycl::half, 8> *) (Kc + ((size_t) key * NKV + kvh) * 256 + d);
                        for (int e = 0; e < 8; e += 2) {
                            sk[((d + e) / 2 * 16 + lane) * 2] = v[e];
                            sk[((d + e) / 2 * 16 + lane) * 2 + 1] = v[e + 1];
                        }
                    }
                }
                // V tile: pairs of keys x dims
                for (int i = L; i < 8 * 256; i += 32) {
                    const int kp = i / 256, d = i % 256;
                    const int ka = skey[2 * kp], kb = skey[2 * kp + 1];
                    sv[(kp * 256 + d) * 2] = ka >= 0 ? Vc[((size_t) ka * NKV + kvh) * 256 + d] : sycl::half(0.0f);
                    sv[(kp * 256 + d) * 2 + 1] = kb >= 0 ? Vc[((size_t) kb * NKV + kvh) * 256 + d] : sycl::half(0.0f);
                }
                sycl::group_barrier(it.get_group());
                // scores (each sub-group computes all 8 x 16)
                xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> sc;
                xmx::joint_matrix_fill(sg, sc, 0.0f);
                for (int kk = 0; kk < 256; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                    xmx::joint_matrix_load(sg, ma, pq + kk, 256);
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pk + kk * 16, 32);
                    xmx::joint_matrix_mad(sg, sc, ma, mb, sc);
                }
                xmx::joint_matrix_store(sg, sc, pss + half * 128, 16, xmx::layout::row_major);
                sycl::group_barrier(sg);
                // online softmax: lane = key
                float corr[8];
                for (int r = 0; r < 8; ++r) {
                    const float v = lane < kn ? ss[half * 128 + r * 16 + lane] : -INFINITY;
                    const float mx = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const float mn = sycl::fmax(m[r], mx);
                    const float p = lane < kn ? sycl::exp(v - mn) : 0.0f;
                    const float su = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                    corr[r] = sycl::exp(m[r] - mn);
                    lsum[r] = lsum[r] * corr[r] + su;
                    m[r] = mn;
                    sp[half * 128 + r * 16 + lane] = (sycl::half) p;
                }
                sycl::group_barrier(sg);
                xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> pa;
                xmx::joint_matrix_load(sg, pa, psp + half * 128, 16);
                for (int j = 0; j < 8; ++j) {
                    sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, o[j], [&](float & x, size_t row, size_t) { x *= corr[row]; });
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pv + (half * 128 + j * 16) * 2, 512);
                    xmx::joint_matrix_mad(sg, o[j], pa, mb, o[j]);
                }
                sycl::group_barrier(it.get_group());
            }
            float inv[8];
            for (int r = 0; r < 8; ++r) inv[r] = 1.0f / lsum[r];
            for (int j = 0; j < 8; ++j) {
                const int d0 = half * 128 + j * 16;
                sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, o[j], [&](float & x, size_t row, size_t col) {
                    const float gt = qrow[(size_t) row * 512 + 256 + d0 + col];
                    x = x * inv[row] * (1.0f / (1.0f + sycl::exp(-gt)));
                });
                auto pa2 = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    att + ((size_t) t * NH + (size_t) kvh * 8) * 256 + d0);
                xmx::joint_matrix_store(sg, o[j], pa2, 256, xmx::layout::row_major);
            }
        });
    });
}

// prompt attention on the matrix units, any K/V format: a work-group of 2 sub-groups per (query, KV head), its 8 query
// heads the 8 rows of the XMX tiles (the query's own key list in list mode, so no tile is shared between queries);
// sub-group s owns dims [128 s, 128 s + 128): its part of Q.K (the two parts added through local memory) and of the
// output. 32 keys a step, a lane per key: its K / V rows unpacked 16 dims at a time into f16 rows in local memory
// (B col-major for K^T, row-major for V), the online softmax on the score registers (computed by both sub-groups).
// 256 registers a thread (the output accumulators). Against the scalar kernel (attend_dec in 16-query pieces), 8k
// prompt in 4096-token chunks: 1042 -> 790 ms a chunk in list mode, 288 -> 222 dense (one sub-group a pair: 880; 128
// registers: spills, 1870)
#ifndef SXGRF
#define SXGRF 256
#endif
void Engine::attend_sx(int il, int T, int pos0, const float * qf, float * att) {
    const Hp & h = m_.hp;
    const int NH = h.n_head, NKV = h.n_head_kv;
    if (NH / NKV != 8 || h.head_dim != 256) throw std::runtime_error("qwen4: attention shape");
    const uint8_t * Kc = kc_[il], * Vc = vc_[il];
    const int bits = kv_bits_;
    const size_t rb = kv_rb(bits);
    const int32_t * sel = sel_on_ ? sel_ : nullptr, * seln = sel_n_;
    const int LM = SEL_MAX;
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    namespace syclex = sycl::ext::oneapi::experimental;
    using H16 = sycl::vec<sycl::half, 16>;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sq(8 * 256, cgh);  // q rows, scaled
        sycl::local_accessor<H16, 1> skt(2 * 32, cgh);         // per sub-group: K [32 keys][16 dims] (B col-major)
        sycl::local_accessor<H16, 1> svt(2 * 32, cgh);         // per sub-group: V [32 keys][16 dims] (B row-major)
        sycl::local_accessor<float, 1> ss(2 * 2 * 128, cgh);   // per sub-group: its partial scores (2 tiles 8 x 16)
        sycl::local_accessor<sycl::half, 1> sp(2 * 8 * 32, cgh);  // per sub-group: probabilities
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * 32, 32), syclex::properties{sycl::ext::intel::experimental::grf_size<SXGRF>},
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const auto grp = it.get_group();
            const int gi = (int) it.get_group(0), L = (int) it.get_local_id(0), lane = L % 16, sgi = L / 16;
            const int t = gi / NKV, kvh = gi % NKV, dbase = sgi * 128;
            const int n = sel ? seln[t] : pos0 + t + 1;
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            const float * qrow = qf + (size_t) t * NH * 512 + (size_t) kvh * 8 * 512;
            for (int i = L; i < 8 * 256; i += 32) sq[i] = (sycl::half) (qrow[(i / 256) * 512 + i % 256] * scale);
            auto pq = sq.template get_multi_ptr<sycl::access::decorated::no>();
            auto pk = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>((sycl::half *) &skt[sgi * 32]);
            auto pv = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>((sycl::half *) &svt[sgi * 32]);
            auto pss = ss.template get_multi_ptr<sycl::access::decorated::no>();
            auto pp = sp.template get_multi_ptr<sycl::access::decorated::no>() + sgi * 256;
            sycl::group_barrier(grp);
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> o[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xmx::joint_matrix_fill(sg, o[j], 0.0f);
            float m[8], lsum[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                m[r] = -INFINITY;
                lsum[r] = 0.0f;
            }
            for (int k0 = 0; k0 < n; k0 += 32) {
                const bool va_ok = k0 + lane < n, vb_ok = k0 + 16 + lane < n;
                const int ka = va_ok ? (sl ? sl[k0 + lane] : k0 + lane) : 0;
                const int kb = vb_ok ? (sl ? sl[k0 + 16 + lane] : k0 + 16 + lane) : 0;
                const uint8_t * Ka = Kc + ((size_t) ka * NKV + kvh) * rb, * Kb = Kc + ((size_t) kb * NKV + kvh) * rb;
                const uint8_t * Va = Vc + ((size_t) ka * NKV + kvh) * rb, * Vb = Vc + ((size_t) kb * NKV + kvh) * rb;
                xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> sc0, sc1;
                xmx::joint_matrix_fill(sg, sc0, 0.0f);
                xmx::joint_matrix_fill(sg, sc1, 0.0f);
                for (int kk = 0; kk < 8; ++kk) {
                    float a[16], b[16];
                    kv_get16(Ka, bits, dbase + kk * 16, a);
                    kv_get16(Kb, bits, dbase + kk * 16, b);
                    H16 wa, wb;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        wa[e] = (sycl::half) (va_ok ? a[e] : 0.0f);
                        wb[e] = (sycl::half) (vb_ok ? b[e] : 0.0f);
                    }
                    skt[sgi * 32 + lane] = wa;
                    skt[sgi * 32 + 16 + lane] = wb;
                    sycl::group_barrier(sg);
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                    xmx::joint_matrix_load(sg, ma, pq + dbase + kk * 16, 256);
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::col_major> mb0, mb1;
                    xmx::joint_matrix_load(sg, mb0, pk, 16);
                    xmx::joint_matrix_load(sg, mb1, pk + 256, 16);
                    xmx::joint_matrix_mad(sg, sc0, ma, mb0, sc0);
                    xmx::joint_matrix_mad(sg, sc1, ma, mb1, sc1);
                    sycl::group_barrier(sg);
                }
                xmx::joint_matrix_store(sg, sc0, pss + sgi * 256, 16, xmx::layout::row_major);
                xmx::joint_matrix_store(sg, sc1, pss + sgi * 256 + 128, 16, xmx::layout::row_major);
                sycl::group_barrier(grp);
                float s0[8], s1[8];
                {
                    int r = 0;
                    xmx::joint_matrix_apply(sg, sc0, [&](float & x) { s0[r++] = x; });
                    r = 0;
                    xmx::joint_matrix_apply(sg, sc1, [&](float & x) { s1[r++] = x; });
                }
                const int oth = (1 - sgi) * 256;
#pragma unroll
                for (int r = 0; r < 8; ++r) {  // (the sub-groups add the two parts in the same order: identical scores)
                    const float o0 = ss[oth + r * 16 + lane], o1 = ss[oth + 128 + r * 16 + lane];
                    s0[r] = sgi == 0 ? s0[r] + o0 : o0 + s0[r];
                    s1[r] = sgi == 0 ? s1[r] + o1 : o1 + s1[r];
                }
                sycl::group_barrier(grp);  // ss is rewritten next step
                float al[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float x0 = va_ok ? s0[r] : -INFINITY, x1 = vb_ok ? s1[r] : -INFINITY;
                    const float mn = sycl::fmax(m[r], sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>()));
                    const float p0 = va_ok ? sycl::exp(x0 - mn) : 0.0f, p1 = vb_ok ? sycl::exp(x1 - mn) : 0.0f;
                    pp[r * 32 + lane] = (sycl::half) p0;
                    pp[r * 32 + 16 + lane] = (sycl::half) p1;
                    al[r] = m[r] == -INFINITY ? 0.0f : sycl::exp(m[r] - mn);
                    lsum[r] = lsum[r] * al[r] + sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                    m[r] = mn;
                }
                sycl::group_barrier(sg);
                xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> pa0, pa1;
                xmx::joint_matrix_load(sg, pa0, pp, 32);
                xmx::joint_matrix_load(sg, pa1, pp + 16, 32);
#pragma unroll
                for (int nn = 0; nn < 8; ++nn) {
                    float a[16], b[16];
                    kv_get16(Va, bits, dbase + nn * 16, a);
                    kv_get16(Vb, bits, dbase + nn * 16, b);
                    H16 wa, wb;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        wa[e] = (sycl::half) (va_ok ? a[e] : 0.0f);
                        wb[e] = (sycl::half) (vb_ok ? b[e] : 0.0f);
                    }
                    svt[sgi * 32 + lane] = wa;
                    svt[sgi * 32 + 16 + lane] = wb;
                    sycl::group_barrier(sg);
                    int r = 0;
                    xmx::joint_matrix_apply(sg, o[nn], [&](float & x) { x *= al[r++]; });
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::row_major> vb0, vb1;
                    xmx::joint_matrix_load(sg, vb0, pv, 16);
                    xmx::joint_matrix_load(sg, vb1, pv + 256, 16);
                    xmx::joint_matrix_mad(sg, o[nn], pa0, vb0, o[nn]);
                    xmx::joint_matrix_mad(sg, o[nn], pa1, vb1, o[nn]);
                    sycl::group_barrier(sg);
                }
            }
            float inv[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) inv[r] = lsum[r] > 0.0f ? 1.0f / lsum[r] : 0.0f;
#pragma unroll
            for (int nn = 0; nn < 8; ++nn) {
                const int d0 = dbase + nn * 16;
                sycl::ext::intel::experimental::matrix::joint_matrix_apply(sg, o[nn], [&](float & x, size_t row, size_t col) {
                    const float gt = qrow[(size_t) row * 512 + 256 + d0 + col];
                    x = x * inv[row] * (1.0f / (1.0f + sycl::exp(-gt)));
                });
                auto po = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    att + ((size_t) t * NH + (size_t) kvh * 8) * 256 + d0);
                xmx::joint_matrix_store(sg, o[nn], po, 256, xmx::layout::row_major);
            }
        });
    });
}

void fmvf_one(sycl::queue & q, const Wt & w, float * y, int ldy, int cols, int T, const float * x, int ldx);

void Engine::index_step(int il, int T, int pos0, const float * x, bool update) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int ID = h.idx_dim, NI = h.idx_heads, P = h.idx_pool, RD = h.rope_dims, topb = h.idx_top_k / P;
    Q8 q8{b_q_, b_qd_, b_qs_};
    float * kr = kraw_[il], * kp = kpl_[il];
    const int KR = kring_;
    if (update) {
        float * tmp = kr_tmp_;
        mm(q_, L.idx_k, x, T, tmp, (size_t) ID, q8);
        q_.parallel_for(sycl::range<1>((size_t) T * ID), [=](sycl::id<1> i) {
            const int t = (int) (i[0] / ID), d = (int) (i[0] % ID);
            kr[(size_t) ((pos0 + t) % KR) * ID + d] = tmp[i];
        });
    }
    const float eps = h.eps, base = h.rope_base;
    // blocks completed: 4b + 3 in [pos0, pos0 + T)
    const int b_lo = pos0 / P, b_hi = (pos0 + T - P) >= 0 ? (pos0 + T - P) / P : -1;
    if (update && b_hi >= b_lo) {
        const float * kn = L.idx_k_norm.f32();
        q_.parallel_for(sycl::nd_range<1>((size_t) (b_hi - b_lo + 1) * ID, ID), [=](sycl::nd_item<1> it) {
            const int b = b_lo + (int) it.get_group(0), l = (int) it.get_local_id(0);
            float v = 0.0f;
            for (int j = 0; j < P; ++j) v += kr[(size_t) ((b * P + j) % KR) * ID + l];
            v /= (float) P;
            const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            float * o = kp + (size_t) b * ID;
            o[l] = v / sycl::sqrt(ss / (float) ID + eps) * kn[l];
            sycl::group_barrier(it.get_group());
            if (l < RD / 2) {
                const float th = (float) (b * P) * sycl::pow(base, -2.0f * (float) l / (float) RD);
                const float c = sycl::cos(th), sn = sycl::sin(th), x0 = o[l], x1 = o[l + RD / 2];
                o[l] = x0 * c - x1 * sn;
                o[l + RD / 2] = x0 * sn + x1 * c;
            }
        });
    }
    // list mode when the last query sees more complete blocks than the budget
    const int nv_last = (pos0 + T) / P;
    sel_on_ = nv_last > topb && !getenv("Q4_DENSE");
    if (!sel_on_) return;
    static const bool ip = getenv("Q4_IDXPROF") != nullptr;  // where the selection's time goes (waits between stages)
    static double iacc[4] = {};
    static int icn = 0;
    auto it0 = std::chrono::steady_clock::now();
    auto IT = [&](int k) {
        if (!ip) return;
        q_.wait();
        const auto t = std::chrono::steady_clock::now();
        iacc[k] += std::chrono::duration<double, std::micro>(t - it0).count();
        it0 = t;
        if (k == 3 && ++icn % 352 == 0) {
            std::fprintf(stderr, "index step (T=%d, %d blocks): query %.0f us, scores %.0f, select %.0f\n", T, (pos0 + T) / P, iacc[0] / 352,
                         iacc[1] / 352, iacc[3] / 352);
            for (double & v : iacc) v = 0;
        }
    };
    IT(2);
    float * qi = iq_;
    static const bool oldq = getenv("Q4_OLD_IDXQ") != nullptr;
    if (T <= FT && !oldq && (L.idx_q.ktype == q::BF16 || L.idx_q.ktype == q::F16 || L.idx_q.ktype == q::F32)) {
        fmvf_one(q_, L.idx_q, qi, NI * ID, h.n_embd, T, x, h.n_embd);  // the fused matrix-vector kernel (decode, checks)
    } else {
        mm(q_, L.idx_q, x, T, qi, (size_t) NI * ID, q8);
    }
    const float * qn = L.idx_q_norm.f32();
    q_.parallel_for(sycl::nd_range<1>((size_t) T * NI * ID, ID), [=](sycl::nd_item<1> it) {
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0), t = g / NI;
        float * o = qi + (size_t) g * ID;
        const float v = o[l];
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        const float y = v / sycl::sqrt(ss / (float) ID + eps) * qn[l];
        sycl::group_barrier(it.get_group());
        o[l] = y;
        sycl::group_barrier(it.get_group());
        if (l < RD / 2) {
            const float th = (float) (pos0 + t) * sycl::pow(base, -2.0f * (float) l / (float) RD);
            const float c = sycl::cos(th), sn = sycl::sin(th), x0 = o[l], x1 = o[l + RD / 2];
            o[l] = x0 * c - x1 * sn;
            o[l + RD / 2] = x0 * sn + x1 * c;
        }
    });
    IT(0);
    const int nbmax = nv_last;
    const float isq = 1.0f / sycl::sqrt((float) ID);
    int32_t * sel = sel_, * seln = sel_n_;
    float * sc = isc_;
    for (int g0 = 0; g0 < T; g0 += SQ) {
        const int nq = std::min(SQ, T - g0);
        // scores [nq][nbmax]: sum over heads of relu(q_h . k_b) / sqrt(dim); -inf past the query's complete blocks.
        // Long prompts: the head products as fp32 GEMMs over block ranges (q [nq * NI][ID] . kp^T), then the relu-sum
#ifdef INK_MKL
        static const bool igemm = !getenv("Q4_NO_IDX_GEMM");
        if (igemm && nq * nbmax >= 65536) {
            constexpr int BC = 16384;  // blocks a GEMM (scratch [SQ * NI][BC])
            if (!ic_) {
                ic_ = sycl::malloc_device<float>((size_t) SQ * NI * BC, q_);
                if (!ic_) throw std::runtime_error("qwen4: indexer scratch: out of device memory");
                allocs_.push_back(ic_);
            }
            float * C = ic_;
            for (int b0 = 0; b0 < nbmax; b0 += BC) {
                const int nb = std::min(BC, nbmax - b0);
                using namespace oneapi::mkl;
                blas::row_major::gemm(q_, transpose::nontrans, transpose::trans, (int64_t) nq * NI, nb, ID, 1.0f,
                                      qi + (size_t) g0 * NI * ID, ID, kp + (size_t) b0 * ID, ID, 0.0f, C, nb);
                q_.parallel_for(sycl::range<2>((size_t) nq, (size_t) nb), [=](sycl::item<2> it) {
                    const int tq = (int) it[0], bl = (int) it[1], b = b0 + bl, t = g0 + tq;
                    const int nv = (pos0 + t + 1) / P;
                    float sv = -INFINITY;
                    if (b < nv) {
                        sv = 0.0f;
                        for (int hh = 0; hh < NI; ++hh) sv += sycl::fmax(C[((size_t) tq * NI + hh) * nb + bl], 0.0f);
                        sv *= isq;
                    }
                    sc[(size_t) tq * nbmax + b] = sv;
                });
            }
        } else
#endif
        if (ID == 128 && NI == 4 && !getenv("Q4_OLD_IDXSC")) {
            // a sub-group per block: lane l holds dims 8 l .. 8 l + 7 (coalesced block reads), the 4 heads' products
            // summed across the sub-group (a work-item per block read its 512 bytes alone: ~4x slower)
            const size_t nsg = (size_t) std::min(nbmax, 4096);
            q_.parallel_for(sycl::nd_range<1>((nsg + 15) / 16 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = it.get_sub_group();
                const int lane = (int) sg.get_local_id()[0];
                const int sgi = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]), nsgt = (int) (it.get_group_range(0) * 16);
                for (int tq = 0; tq < nq; ++tq) {
                    const int t = g0 + tq, nv = (pos0 + t + 1) / P;
                    sycl::float4 qa[4], qb[4];
                    for (int hh = 0; hh < 4; ++hh) {
                        const sycl::float4 * qv = (const sycl::float4 *) (qi + ((size_t) t * NI + hh) * ID + 8 * lane);
                        qa[hh] = qv[0];
                        qb[hh] = qv[1];
                    }
                    for (int b = sgi; b < nbmax; b += nsgt) {
                        float sv = -INFINITY;
                        if (b < nv) {
                            const sycl::float4 * kv = (const sycl::float4 *) (kp + (size_t) b * ID + 8 * lane);
                            const sycl::float4 ka = kv[0], kb = kv[1];
                            sv = 0.0f;
                            for (int hh = 0; hh < 4; ++hh) {
                                const sycl::float4 pa = qa[hh] * ka, pb = qb[hh] * kb;
                                const float d = sycl::reduce_over_group(sg, pa[0] + pa[1] + pa[2] + pa[3] + pb[0] + pb[1] + pb[2] + pb[3], sycl::plus<float>());
                                sv += sycl::fmax(d, 0.0f);
                            }
                            sv *= isq;
                        }
                        if (lane == 0) sc[(size_t) tq * nbmax + b] = sv;
                    }
                }
            });
        } else
        q_.parallel_for(sycl::range<2>((size_t) nq, (size_t) nbmax), [=](sycl::item<2> it) {
            const int tq = (int) it[0], b = (int) it[1], t = g0 + tq;
            const int nv = (pos0 + t + 1) / P;
            float s = -INFINITY;
            if (b < nv) {
                const float * kb = kp + (size_t) b * ID;
                s = 0.0f;
                for (int hh = 0; hh < NI; ++hh) {
                    const float * qv = qi + ((size_t) t * NI + hh) * ID;
                    float d = 0.0f;
                    for (int i = 0; i < ID; ++i) d += qv[i] * kb[i];
                    s += sycl::fmax(d, 0.0f);
                }
                s *= isq;
            }
            sc[(size_t) tq * nbmax + b] = s;
        });
        IT(1);
        // per query: the top `topb` blocks (threshold by bisection on the float bits; scores >= 0), then the tail
        static const int SWs = getenv("Q4_IDX_SW") ? atoi(getenv("Q4_IDX_SW")) : 1024;  // work-group size of the selection
        const int SW = SWs;
        static const bool regs_s = !getenv("Q4_IDX_NOREG");
        const bool regs = regs_s;
        q_.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<int, 1> ctr(2, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) nq * SW, SW), [=](sycl::nd_item<1> it) {
                const auto grp = it.get_group();
                const int tq = (int) it.get_group(0), l = (int) it.get_local_id(0), t = g0 + tq, p = pos0 + t;
                const int nv = (p + 1) / P;
                const float * s = sc + (size_t) tq * nbmax;
                int32_t * out = sel + (size_t) t * SEL_MAX;
                const int take = sycl::min(nv, topb);
                uint32_t thr = 0;
                if (nv > topb && nv <= 32 * SW && regs) {
                    // the same search with this thread's scores in registers (up to 32 a thread: ~131k context at 1024)
                    uint32_t u[32];
#pragma unroll
                    for (int k = 0; k < 32; ++k) {
                        const int b = l + k * SW;
                        u[k] = b < nv && s[b] >= 0.0f ? sycl::bit_cast<uint32_t>(s[b]) : 0u;
                    }
                    uint32_t lo = 0, hi = 0x7F800000u;
                    while (lo < hi) {
                        const uint32_t mid = lo + (hi - lo + 1) / 2;
                        int c = 0;
#pragma unroll
                        for (int k = 0; k < 32; ++k) c += u[k] >= mid;
                        c = sycl::reduce_over_group(grp, c, sycl::plus<int>());
                        if (c >= topb) lo = mid;
                        else hi = mid - 1;
                    }
                    thr = lo;
                } else if (nv > topb) {
                    uint32_t lo = 0, hi = 0x7F800000u;  // count(s >= lo) >= topb holds for lo = 0
                    while (lo < hi) {
                        const uint32_t mid = lo + (hi - lo + 1) / 2;
                        int c = 0;
                        for (int b = l; b < nv; b += SW) c += sycl::bit_cast<uint32_t>(s[b]) >= mid && s[b] >= 0.0f;
                        c = sycl::reduce_over_group(grp, c, sycl::plus<int>());
                        if (c >= topb) lo = mid;
                        else hi = mid - 1;
                    }
                    thr = lo;
                }
                if (l == 0) {
                    ctr[0] = 0;
                    ctr[1] = 0;
                }
                sycl::group_barrier(grp);
                int gt = 0;
                if (nv > topb)
                    for (int b = l; b < nv; b += SW) gt += sycl::bit_cast<uint32_t>(s[b]) > thr;
                gt = sycl::reduce_over_group(grp, gt, sycl::plus<int>());
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a0(ctr[0]), a1(ctr[1]);
                for (int b = l; b < nv; b += SW) {
                    bool keep = nv <= topb;
                    if (!keep) {
                        const uint32_t u = sycl::bit_cast<uint32_t>(s[b]);
                        if (u > thr) keep = true;
                        else if (u == thr) keep = a1.fetch_add(1) < take - gt;
                    }
                    if (keep) {
                        const int slot = a0.fetch_add(1);
                        for (int j = 0; j < P; ++j) out[slot * P + j] = b * P + j;
                    }
                }
                sycl::group_barrier(grp);
                const int nb = ctr[0];
                const int tail0 = nv * P;
                for (int j = l; j < p + 1 - tail0; j += SW) out[nb * P + j] = tail0 + j;
                if (l == 0) seln[t] = nb * P + (p + 1 - tail0);
            });
        });
    }
    IT(3);
}

void Engine::qsa_b(int il, int T, int pos0, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int NH = h.n_head, NKV = h.n_head_kv, HDm = h.head_dim, RD = h.rope_dims;
    Q8 q8{b_q_, b_qd_, b_qs_};
    static const char * lab[] = {"qkv", "rope", "kvput", "index", "attn", "out"};
    static double acc[6] = {};
    static int calls = 0;
    StepTimer tm(q_, "qsa_b", lab, 6, 10, acc, &calls);
    float * qf = b_a_, * kf = b_b_, * vf = b_c_;
    mm(q_, L.wq, x, T, qf, (size_t) NH * 2 * HDm, q8);
    mm(q_, L.wk, x, T, kf, (size_t) NKV * HDm, q8);
    mm(q_, L.wv, x, T, vf, (size_t) NKV * HDm, q8);
    tm.tick(0);
    const float eps = h.eps, base = h.rope_base;
    auto norm_rope = [&](float * v, int heads, int hstride, int tstride, const float * w) {
        q_.parallel_for(sycl::nd_range<1>((size_t) T * heads * HDm, HDm), [=](sycl::nd_item<1> it) {
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0), t = gi / heads, hh = gi % heads;
            float * p = v + (size_t) t * tstride + (size_t) hh * hstride;
            const float a = p[l];
            const float s = sycl::reduce_over_group(it.get_group(), a * a, sycl::plus<float>());
            const float y = a / sycl::sqrt(s / (float) HDm + eps) * w[l];
            sycl::group_barrier(it.get_group());
            p[l] = y;
            sycl::group_barrier(it.get_group());
            if (l < RD / 2) {
                const float theta = (float) (pos0 + t) * sycl::pow(base, -2.0f * (float) l / (float) RD);
                const float c = sycl::cos(theta), sn = sycl::sin(theta);
                const float x0 = p[l], x1 = p[l + RD / 2];
                p[l] = x0 * c - x1 * sn;
                p[l + RD / 2] = x0 * sn + x1 * c;
            }
        });
    };
    norm_rope(qf, NH, 2 * HDm, NH * 2 * HDm, L.q_norm.f32());
    norm_rope(kf, NKV, HDm, NKV * HDm, L.k_norm.f32());
    tm.tick(1);
    kv_write(il, T, pos0, kf, vf);
    tm.tick(2);
    index_step(il, T, pos0, x);
    tm.tick(3);
    float * att = b_d_;
    if (T > 16 && getenv("Q4_XATT") && kv_bits_ == 16) {
        attend_xmx(il, T, pos0, qf, att);
    } else if (T > 16 && !getenv("Q4_OLD_ATT2") && !getenv("Q4_OLD_ATT")) {
        attend_sx(il, T, pos0, qf, att);  // Q4_OLD_ATT2: the scalar kernel in 16-query pieces (below)
    } else if (T <= 16 || !getenv("Q4_OLD_ATT")) {
        const int NH = h.n_head, HDm = h.head_dim;
        for (int t0 = 0; t0 < T; t0 += 16)
            attend_dec(il, std::min(16, T - t0), pos0 + t0, qf + (size_t) t0 * NH * 2 * HDm, att + (size_t) t0 * NH * HDm, t0);
    } else {
        attend(il, T, pos0, qf, att);
    }
    tm.tick(4);
    mm(q_, L.wo, att, T, out, (size_t) h.n_embd, q8);
    tm.tick(5);
}

// small copies between device and pinned host memory as a kernel: q_.memcpy goes to the copy engine, where it waits
// behind the next layer's expert prefetch (cq_) for milliseconds
static void kcopy(sycl::queue & q, void * dst, const void * src, size_t bytes) {
    if (bytes % 4) {
        q.memcpy(dst, src, bytes);
        return;
    }
    const uint32_t * s4 = (const uint32_t *) src;
    uint32_t * d4 = (uint32_t *) dst;
    q.parallel_for(sycl::range<1>(bytes / 4), [=](sycl::id<1> i) { d4[i] = s4[i]; });
}

void Engine::moe_b(int il, int T, const float * x, float * out) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int D = h.n_embd, NE = h.n_expert, NU = h.n_used, FF = h.n_ff_exp;
    Q8 q8{b_q_, b_qd_, b_qs_};
    if (T <= 16 && !getenv("Q4_HOST_ROUTE")) {
        route_small(il, T, x, out);  // routed experts + the shared expert
        return;
    }
    static const bool p2 = getenv("Q4_PROF2") != nullptr;
    static double pt[8] = {};
    static int calls = 0;
    if (p2) q_.wait();
    auto t = std::chrono::steady_clock::now();
    auto tk = [&](int k) {
        if (!p2) return;
        q_.wait();
        const auto n = std::chrono::steady_clock::now();
        pt[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    };
    float * lg = b_a_;
    mm(q_, L.gate_inp, x, T, lg, (size_t) NE, q8);
    int32_t * ids = b_ids_;
    float * wts = b_wts_;
    q_.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> p(NE, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NE, NE), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0), e = (int) it.get_local_id(0);
            const float v = lg[(size_t) t * NE + e];
            const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
            const float ex = sycl::exp(v - mx);
            const float sum = sycl::reduce_over_group(grp, ex, sycl::plus<float>());
            p[e] = ex / sum;
            sycl::group_barrier(grp);
            float tot = 0.0f, mine_w = 0.0f;
            for (int k = 0; k < NU; ++k) {
                const float mine = p[e];
                const float best = sycl::reduce_over_group(grp, mine, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(grp, mine == best ? e : 1 << 30, sycl::minimum<int>());
                if (e == k) mine_w = best;
                if (e == 0) ids[t * NU + k] = idx;
                tot += best;
                sycl::group_barrier(grp);
                if (e == idx) p[e] = -1.0f;
                sycl::group_barrier(grp);
            }
            if (e < NU) wts[t * NU + e] = mine_w / tot;
        });
    });
    tk(0);
    // group the (token, expert) pairs by expert (host), tiles of up to NT pairs
    int32_t * mh = b_meta_host_;
    static const bool kc = !getenv("Q4_MEMCPY_META");
    if (kc) kcopy(q_, mh, ids, (size_t) T * NU * sizeof(int32_t));
    else q_.memcpy(mh, ids, (size_t) T * NU * sizeof(int32_t));
    q_.wait();
    std::vector<int> cnt(NE, 0), off(NE + 1, 0);
    for (int i = 0; i < T * NU; ++i) ++cnt[mh[i]];
    for (int e = 0; e < NE; ++e) {
        off[e + 1] = off[e] + cnt[e];
        cnt_[il][e] += cnt[e];
    }
    const int NP = T * NU, maxt = NP / NT + NE;
    int32_t * ptok = mh + NP, * pinv = ptok + NP, * tp = pinv + NP;
    std::vector<int> fill(off.begin(), off.end() - 1);
    for (int i = 0; i < NP; ++i) {
        const int p = fill[mh[i]]++;
        ptok[p] = i / NU;
        pinv[i] = p;
    }
    const ExpertSizes & es = esz_[il];
    const int tile = getenv("Q4_NO_XMX_EXP") ? NT : ETILE;
    int nt = 0, nstage = 0;
    const uint8_t ** pg = b_ptr_host_, ** pu = pg + maxt, ** pd = pu + maxt;
    for (int e = 0; e < NE; ++e) {
        if (!cnt[e]) continue;
        const int sl = cmap_[il][e];
        const uint8_t * g, * u, * d;
        if (sl >= 0) {
            g = slot_ptr(il, sl);
            u = g + es.g;
            d = u + es.u;
        } else if (pf_on_ && pf_idx_[il % 2][e] >= 0) {
            g = bstage_ + ((size_t) (il % 2) * bstage_n_ + pf_idx_[il % 2][e]) * max_expert_;
            u = g + es.g;
            d = u + es.u;
        } else if (!pf_on_ && nstage < bstage_n_ && !getenv("Q4_ZEROCOPY")) {
            // copied (DMA) into the prompt staging area: the matrix kernels read scattered blocks, which PCIe serves badly
            uint8_t * st = bstage_ + (size_t) nstage++ * max_expert_;
            q_.memcpy(st, L.gate_exps.p + (size_t) e * es.g, es.g);
            q_.memcpy(st + es.g, L.up_exps.p + (size_t) e * es.u, es.u);
            q_.memcpy(st + es.g + es.u, L.down_exps.p + (size_t) e * es.d, es.d);
            g = st;
            u = g + es.g;
            d = u + es.u;
        } else {
            g = L.gate_exps.p + (size_t) e * es.g;
            u = L.up_exps.p + (size_t) e * es.u;
            d = L.down_exps.p + (size_t) e * es.d;
        }
        for (int s = 0; s < cnt[e]; s += tile) {
            tp[2 * nt] = off[e] + s;
            tp[2 * nt + 1] = std::min(tile, cnt[e] - s);
            pg[nt] = g;
            pu[nt] = u;
            pd[nt] = d;
            ++nt;
        }
    }
    tk(1);
    if (pf_on_) q_.ext_oneapi_submit_barrier({pf_ev_[il % 2]});  // this layer's streamed experts are in
    tk(2);
    int32_t * md = b_meta_;
    if (kc) {
        kcopy(q_, md + NP, ptok, (size_t) (2 * NP + 2 * nt) * sizeof(int32_t));
        kcopy(q_, b_ptr_, b_ptr_host_, (size_t) 3 * maxt * sizeof(void *));
    } else {
        q_.memcpy(md + NP, ptok, (size_t) (2 * NP + 2 * nt) * sizeof(int32_t));
        q_.memcpy(b_ptr_, b_ptr_host_, (size_t) 3 * maxt * sizeof(void *));
    }
    const int32_t * dpinv = md + 2 * NP, * dtp = md + 3 * NP;
    float * act = b_b_, * dn = b_c_;
    if (getenv("Q4_NO_XMX_EXP")) {
        quant_x(q_, x, T * D, q8);
        mm_experts<true>(q_, L.gate_exps.ktype, nt, dtp, b_ptr_, b_ptr_ + maxt, L.gate_exps.row_bytes, D, FF, md + NP, q8, act);
        quant_x(q_, act, NP * FF, q8);
        mm_experts<false>(q_, L.down_exps.ktype, nt, dtp, b_ptr_ + 2 * maxt, nullptr, L.down_exps.row_bytes, FF, D, nullptr, q8, dn);
    } else {
        if (L.gate_exps.type != L.up_exps.type) throw std::runtime_error("qwen4: gate / up expert formats differ");
        float * gu = b_d_;  // [NP][2 FF]: gate rows, then up rows
        sycl::half * xh = (sycl::half *) b_q_;  // f16 copies of the activations (b_q_ holds TB * 16384 bytes)
        auto x8fmt = [](uint32_t kt) { return kt == IQ3_XXSR || kt == IQ3_SR || kt == IQ4_XSR || kt == q::IQ3_XXS || kt == q::IQ3_S || kt == q::IQ4_XS; };
        if (getenv("Q4_XMX16") || !x8fmt(L.gate_exps.ktype) || !x8fmt(L.down_exps.ktype)) {
            const size_t n4 = (size_t) T * D / 4;
            q_.parallel_for(sycl::range<1>(n4), [=](sycl::id<1> i) {
                const sycl::float4 v = ((const sycl::float4 *) x)[i];
                sycl::vec<sycl::half, 4> hv;
                for (int e = 0; e < 4; ++e) hv[e] = (sycl::half) v[e];
                ((sycl::vec<sycl::half, 4> *) xh)[i] = hv;
            });
        }
        XArgs a;
        a.xh = xh;
        a.base = b_ptr_;
        a.base2 = b_ptr_ + maxt;
        a.split = FF;
        a.rb = L.gate_exps.row_bytes;
        a.cols = D;
        a.rows = 2 * FF;
        a.tp = dtp;
        a.x = x;
        a.ldx = (size_t) D;
        a.xrow = md + NP;
        a.y = gu;
        a.ldy = 2 * (size_t) FF;
        static const bool x8env = getenv("Q4_XMX16") == nullptr;
        const bool x8 = x8env && x8fmt(L.gate_exps.ktype) && x8fmt(L.down_exps.ktype);
        if (x8) {
            quant_x(q_, x, T * D, q8);
            xmm8(q_, L.gate_exps.ktype, a, nt, q8);
        } else {
            xmm(q_, L.gate_exps.ktype, a, nt);
        }
        tk(3);
        sycl::half * acth = (sycl::half *) b_q_;  // NP * FF halves = T * 8192 bytes
        if (x8) {
            q_.parallel_for(sycl::range<1>((size_t) NP * FF), [=](sycl::id<1> i) {
                const size_t p = i[0] / FF, j = i[0] % FF;
                act[i] = silu(gu[p * 2 * FF + j]) * gu[p * 2 * FF + FF + j];
            });
            quant_x(q_, act, NP * FF, q8);
        } else {
            q_.parallel_for(sycl::range<1>((size_t) NP * FF), [=](sycl::id<1> i) {
                const size_t p = i[0] / FF, j = i[0] % FF;
                acth[i] = (sycl::half) (silu(gu[p * 2 * FF + j]) * gu[p * 2 * FF + FF + j]);
            });
        }
        XArgs b;
        b.base = b_ptr_ + 2 * maxt;
        b.rb = L.down_exps.row_bytes;
        b.cols = FF;
        b.rows = D;
        b.tp = dtp;
        b.xh = acth;
        b.ldx = (size_t) FF;
        b.y = dn;
        b.ldy = (size_t) D;
        tk(4);
        if (x8) {
            b.xh = nullptr;
            xmm8(q_, L.down_exps.ktype, b, nt, q8);
        } else {
            xmm(q_, L.down_exps.ktype, b, nt);
        }
        tk(5);
    }
    q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) {
        const int t = (int) i[0] / D, d = (int) i[0] % D;
        float s = 0.0f;
        for (int k = 0; k < NU; ++k) s += wts[t * NU + k] * dn[(size_t) dpinv[t * NU + k] * D + d];
        out[i] = s;
    });
    tk(6);
    moe_shared_b(il, T, x, out);
    tk(7);
    if (p2 && ++calls % 40 == 0) {
        std::fprintf(stderr, "moe_b x40 (T=%d): route %.1f group %.1f wait-copies %.1f gate-up %.1f act %.1f down %.1f combine %.1f shared %.1f ms\n", T,
                     pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7]);
        std::fill(pt, pt + 8, 0.0);
    }
}

}  // namespace ink::qwen4

// ===============================================================================================================
// Fused decode path (T <= FT tokens: a decode step, or a verify batch): ~15 kernels a layer, positions read from the
// device so a step can be replayed as a command graph.

namespace ink::qwen4 {
namespace {


// ---- quantized matrix x T vectors, several matrices of one format (segments) in one launch
struct FSeg {
    const uint8_t * p = nullptr, * a = nullptr, * a2 = nullptr;
    size_t rb = 0, arb = 0, arb2 = 0;
    int rows = 0;
    float * y = nullptr;
    int ldy = 0;
    float alpha = 1.0f;
};
struct FSegs {
    FSeg s[4];
    int n = 0, total = 0;
    void add(const Wt & w, float * y, int ldy, float alpha = 1.0f) {
        FSeg & g = s[n++];
        g.p = w.p;
        g.a = w.aux;
        g.a2 = w.aux2;
        g.rb = w.row_bytes;
        g.arb = w.arb;
        g.arb2 = w.arb2;
        g.rows = (int) w.ne[1];
        g.y = y;
        g.ldy = ldy;
        g.alpha = alpha;
        total += g.rows;
    }
};

template <uint32_t F>
void k_fmv(sycl::queue & q, const FSegs S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    const size_t groups = ((size_t) S.total + 15) / 16;
    const int nb = cols / 32;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        int r = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]);
        if (r >= S.total) return;
        int si = 0;
        while (r >= S.s[si].rows) {
            r -= S.s[si].rows;
            ++si;
        }
        const FSeg & g = S.s[si];
        const int lane = (int) sg.get_local_id()[0];
        const RowRef rr{g.p + (size_t) r * g.rb, g.a ? g.a + (size_t) r * g.arb : nullptr, g.a2 ? g.a2 + (size_t) r * g.arb2 : nullptr};
        const Cb cb{nullptr, nullptr};
        float acc[FT] = {};
        for (int ib = lane; ib < nb; ib += SG) {
            const BlkW b = load_blk<F>(rr, ib, cb);
#pragma unroll
            for (int t = 0; t < FT; ++t)
                if (t < T) acc[t] += blk_dot(b, xq + (size_t) t * cols + 32 * ib, xd[t * nb + ib], xs[t * nb + ib]);
        }
#pragma unroll
        for (int t = 0; t < FT; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (lane == 0 && t < T) g.y[(size_t) t * g.ldy + r] = g.alpha * v;
        }
    });
}

// NR rows a sub-group, U blocks a lane per iteration with every load issued before the dot products
template <uint32_t F, int NR, int U>
void k_fmv2(sycl::queue & q, const FSegs S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    const size_t groups = ((size_t) S.total / NR + 15) / 16;
    const int nb = cols / 32;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        int r = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]) * NR;
        if (r >= S.total) return;
        int si = 0;
        while (r >= S.s[si].rows) {
            r -= S.s[si].rows;
            ++si;
        }
        const FSeg & g = S.s[si];
        const int lane = (int) sg.get_local_id()[0];
        RowRef rr[NR];
#pragma unroll
        for (int j = 0; j < NR; ++j)
            rr[j] = RowRef{g.p + (size_t) (r + j) * g.rb, g.a ? g.a + (size_t) (r + j) * g.arb : nullptr, g.a2 ? g.a2 + (size_t) (r + j) * g.arb2 : nullptr};
        const Cb cb{nullptr, nullptr};
        float acc[NR][FT] = {};
        for (int ib0 = lane; ib0 < nb; ib0 += SG * U) {
            BlkW b[U][NR];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < NR; ++j)
                    if (ib0 + u * SG < nb) b[u][j] = load_blk<F>(rr[j], ib0 + u * SG, cb);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int ib = ib0 + u * SG;
                if (ib < nb)
#pragma unroll
                    for (int t = 0; t < FT; ++t)
                        if (t < T) {
                            const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) t * cols + 32 * ib);
                            const sycl::int4 x0 = xv[0], x1 = xv[1];
                            const float xdb = xd[t * nb + ib], xsb = xs[t * nb + ib];
#pragma unroll
                            for (int j = 0; j < NR; ++j) {
                                int32_t i0 = 0, i1 = 0;
                                for (int k = 0; k < 4; ++k) i0 = dp4a(b[u][j].w[k], x0[k], i0);
                                for (int k = 0; k < 4; ++k) i1 = dp4a(b[u][j].w[4 + k], x1[k], i1);
                                acc[j][t] += xdb * (b[u][j].s0 * (float) i0 + b[u][j].s1 * (float) i1) - b[u][j].mn * xsb;
                            }
                        }
            }
        }
#pragma unroll
        for (int j = 0; j < NR; ++j)
#pragma unroll
            for (int t = 0; t < FT; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[j][t], sycl::plus<float>());
                if (lane == 0 && t < T) g.y[(size_t) t * g.ldy + r + j] = g.alpha * v;
            }
    });
}

// K split: KS sub-groups a row (16 / KS rows a work-group), partial sums through local memory
template <uint32_t F, int KS>
void k_fmv3(sycl::queue & q, const FSegs S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    constexpr int RPG = 16 / KS;
    const size_t groups = ((size_t) S.total + RPG - 1) / RPG;
    const int nb = cols / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part(16 * FT, cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], rl = sgid / KS, ks = sgid % KS;
            int r = (int) it.get_group(0) * RPG + rl;
            const bool live = r < S.total;
            int si = 0;
            if (live)
                while (r >= S.s[si].rows) {
                    r -= S.s[si].rows;
                    ++si;
                }
            const FSeg & g = S.s[si];
            const int lane = (int) sg.get_local_id()[0];
            float acc[FT] = {};
            if (live) {
                const RowRef rr{g.p + (size_t) r * g.rb, g.a ? g.a + (size_t) r * g.arb : nullptr, g.a2 ? g.a2 + (size_t) r * g.arb2 : nullptr};
                const Cb cb{nullptr, nullptr};
                for (int ib = ks * SG + lane; ib < nb; ib += SG * KS) {
                    const BlkW b = load_blk<F>(rr, ib, cb);
#pragma unroll
                    for (int t = 0; t < FT; ++t)
                        if (t < T) acc[t] += blk_dot(b, xq + (size_t) t * cols + 32 * ib, xd[t * nb + ib], xs[t * nb + ib]);
                }
            }
#pragma unroll
            for (int t = 0; t < FT; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                if (lane == 0) part[sgid * FT + t] = v;
            }
            sycl::group_barrier(it.get_group());
            if (live && ks == 0 && lane < T) {
                float v = 0.0f;
                for (int k = 0; k < KS; ++k) v += part[(sgid + k) * FT + lane];
                g.y[(size_t) lane * g.ldy + r] = g.alpha * v;
            }
        });
    });
}

// general form: NT tokens (compile time, T <= NT), NR rows a sub-group (x reused from registers), KS sub-groups a row
// F2: the format of segments 1.. (segment 0: F), e.g. qkvz (Q5_KR) with beta / alpha (Q8_0R) in one launch
template <uint32_t F, int NT, int NR, int KS, uint32_t F2 = F>
void k_fmv4(sycl::queue & q, const FSegs S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    constexpr int RPG = 16 / KS * NR;
    const size_t groups = ((size_t) S.total + RPG - 1) / RPG;
    const int nb = cols / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part(KS > 1 ? 16 * NR * NT : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], rl = sgid / KS, ks = sgid % KS;
            int r = (int) it.get_group(0) * RPG + rl * NR;  // NR consecutive rows, all in one segment (rows % NR == 0)
            const bool live = r < S.total;
            int si = 0;
            if (live)
                while (r >= S.s[si].rows) {
                    r -= S.s[si].rows;
                    ++si;
                }
            const FSeg & g = S.s[si];
            const int lane = (int) sg.get_local_id()[0];
            float acc[NR][NT] = {};
            if (live) {
                RowRef rr[NR];
#pragma unroll
                for (int j = 0; j < NR; ++j)
                    rr[j] = RowRef{g.p + (size_t) (r + j) * g.rb, g.a ? g.a + (size_t) (r + j) * g.arb : nullptr,
                                   g.a2 ? g.a2 + (size_t) (r + j) * g.arb2 : nullptr};
                const Cb cb{nullptr, nullptr};
                auto loop = [&](auto ftag) {
                    constexpr uint32_t FX = decltype(ftag)::value;
                    for (int ib = ks * SG + lane; ib < nb; ib += SG * KS) {
                        BlkW b[NR];
#pragma unroll
                        for (int j = 0; j < NR; ++j) b[j] = load_blk<FX>(rr[j], ib, cb);
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (NT == 1 || t < T) {
                                const sycl::int4 * xv = (const sycl::int4 *) (xq + (size_t) t * cols + 32 * ib);
                                const sycl::int4 x0 = xv[0], x1 = xv[1];
                                const float xdb = xd[t * nb + ib], xsb = xs[t * nb + ib];
#pragma unroll
                                for (int j = 0; j < NR; ++j) {
                                    int32_t i0 = 0, i1 = 0;
                                    for (int k = 0; k < 4; ++k) i0 = dp4a(b[j].w[k], x0[k], i0);
                                    for (int k = 0; k < 4; ++k) i1 = dp4a(b[j].w[4 + k], x1[k], i1);
                                    acc[j][t] += xdb * (b[j].s0 * (float) i0 + b[j].s1 * (float) i1) - b[j].mn * xsb;
                                }
                            }
                    }
                };
                if constexpr (F2 != F) {
                    if (si > 0) loop(std::integral_constant<uint32_t, F2>{});
                    else loop(std::integral_constant<uint32_t, F>{});
                } else {
                    loop(std::integral_constant<uint32_t, F>{});
                }
            }
            if constexpr (KS == 1) {
#pragma unroll
                for (int j = 0; j < NR; ++j)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float v = sycl::reduce_over_group(sg, acc[j][t], sycl::plus<float>());
                        if (live && lane == 0 && (NT == 1 || t < T)) g.y[(size_t) t * g.ldy + r + j] = g.alpha * v;
                    }
            } else {
#pragma unroll
                for (int j = 0; j < NR; ++j)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float v = sycl::reduce_over_group(sg, acc[j][t], sycl::plus<float>());
                        if (lane == 0) part[(sgid * NR + j) * NT + t] = v;
                    }
                sycl::group_barrier(it.get_group());
                if (live && ks == 0 && lane < NR * NT) {
                    const int j = lane / NT, t = lane % NT;
                    if (NT == 1 || t < T) {
                        float v = 0.0f;
                        for (int k = 0; k < KS; ++k) v += part[((sgid + k) * NR + j) * NT + t];
                        g.y[(size_t) t * g.ldy + r + j] = g.alpha * v;
                    }
                }
            }
        });
    });
}

template <uint32_t F, int NR, int KS> void fmv_t(sycl::queue & q, const FSegs & S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    if (T == 1) k_fmv4<F, 1, NR, KS>(q, S, cols, T, xq, xd, xs);
    else if (T == 2) k_fmv4<F, 2, NR, KS>(q, S, cols, T, xq, xd, xs);
    else if (T <= 4) k_fmv4<F, 4, NR, KS>(q, S, cols, T, xq, xd, xs);
    else k_fmv4<F, FT, NR, KS>(q, S, cols, T, xq, xd, xs);
}

template <uint32_t F> void fmv_v(sycl::queue & q, const FSegs & S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    static const int v = getenv("Q4_FMV") ? atoi(getenv("Q4_FMV")) : -1;
    if (v < 0) {  // measured on the B580 (Q4_FTEST)
        bool ev2 = true, ev4 = true;
        for (int i = 0; i < S.n; ++i) {
            ev2 = ev2 && S.s[i].rows % 2 == 0;
            ev4 = ev4 && S.s[i].rows % 4 == 0;
        }
        if (S.total > 65536 && ev4) return fmv_t<F, 4, 1>(q, S, cols, T, xq, xd, xs);
        if (!ev2) return fmv_t<F, 1, 2>(q, S, cols, T, xq, xd, xs);
        if (cols >= 4096) return fmv_t<F, 2, 4>(q, S, cols, T, xq, xd, xs);
        return fmv_t<F, 2, 2>(q, S, cols, T, xq, xd, xs);
    }
    bool even = true;
    for (int i = 0; i < S.n; ++i) even = even && S.s[i].rows % 4 == 0;
    if (!even && v && (v < 100 || v > 1000)) return k_fmv2<F, 1, 1>(q, S, cols, T, xq, xd, xs);
    switch (v) {
        case 11: return k_fmv2<F, 1, 1>(q, S, cols, T, xq, xd, xs);
        case 12: return k_fmv2<F, 1, 2>(q, S, cols, T, xq, xd, xs);
        case 14: return k_fmv2<F, 1, 4>(q, S, cols, T, xq, xd, xs);
        case 21: return k_fmv2<F, 2, 1>(q, S, cols, T, xq, xd, xs);
        case 22: return k_fmv2<F, 2, 2>(q, S, cols, T, xq, xd, xs);
        case 41: return k_fmv2<F, 4, 1>(q, S, cols, T, xq, xd, xs);
        case 42: return k_fmv2<F, 4, 2>(q, S, cols, T, xq, xd, xs);
        case 1111: return T == 1 ? k_fmv4<F, 1, 1, 1>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 1, 1>(q, S, cols, T, xq, xd, xs);
        case 1112: return T == 1 ? k_fmv4<F, 1, 1, 2>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 1, 2>(q, S, cols, T, xq, xd, xs);
        case 1114: return T == 1 ? k_fmv4<F, 1, 1, 4>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 1, 4>(q, S, cols, T, xq, xd, xs);
        case 1121: return T == 1 ? k_fmv4<F, 1, 2, 1>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 2, 1>(q, S, cols, T, xq, xd, xs);
        case 1122: return T == 1 ? k_fmv4<F, 1, 2, 2>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 2, 2>(q, S, cols, T, xq, xd, xs);
        case 1124: return T == 1 ? k_fmv4<F, 1, 2, 4>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 2, 4>(q, S, cols, T, xq, xd, xs);
        case 1141: return T == 1 ? k_fmv4<F, 1, 4, 1>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 4, 1>(q, S, cols, T, xq, xd, xs);
        case 1142: return T == 1 ? k_fmv4<F, 1, 4, 2>(q, S, cols, T, xq, xd, xs) : k_fmv4<F, FT, 4, 2>(q, S, cols, T, xq, xd, xs);
        case 102: return k_fmv3<F, 2>(q, S, cols, T, xq, xd, xs);
        case 104: return k_fmv3<F, 4>(q, S, cols, T, xq, xd, xs);
        case 108: return k_fmv3<F, 8>(q, S, cols, T, xq, xd, xs);
        case 116: return k_fmv3<F, 16>(q, S, cols, T, xq, xd, xs);
        default: return k_fmv<F>(q, S, cols, T, xq, xd, xs);
    }
}

void fmv(sycl::queue & q, uint32_t kt, const FSegs & S, int cols, int T, const int8_t * xq, const float * xd, const float * xs) {
    switch (kt) {
        case q::Q8_0R: fmv_v<q::Q8_0R>(q, S, cols, T, xq, xd, xs); break;
        case q::Q4_KR: fmv_v<q::Q4_KR>(q, S, cols, T, xq, xd, xs); break;
        case q::Q5_KR: fmv_v<q::Q5_KR>(q, S, cols, T, xq, xd, xs); break;
        case q::Q6_KR: fmv_v<q::Q6_KR>(q, S, cols, T, xq, xd, xs); break;
        case Q6_KP: fmv_v<Q6_KP>(q, S, cols, T, xq, xd, xs); break;
        default: throw std::runtime_error("qwen4 fused: dense format " + std::to_string(kt));
    }
}

// ---- float-weight matrix (F32 / F16 / BF16) x T float vectors, segments
template <uint32_t F>
void k_fmvf(sycl::queue & q, const FSegs S, int cols, int T, const float * x, int ldx) {
    const size_t groups = ((size_t) S.total + 15) / 16;
    q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        int r = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]);
        if (r >= S.total) return;
        int si = 0;
        while (r >= S.s[si].rows) {
            r -= S.s[si].rows;
            ++si;
        }
        const FSeg & g = S.s[si];
        const int lane = (int) sg.get_local_id()[0];
        const uint8_t * row = g.p + (size_t) r * g.rb;
        float acc[FT] = {};
        for (int c = lane * 4; c < cols; c += SG * 4) {
            float w[4];
            if constexpr (F == q::F32) {
                const sycl::float4 v = *(const sycl::float4 *) (row + (size_t) c * 4);
                for (int k = 0; k < 4; ++k) w[k] = v[k];
            } else {
                const sycl::uint2 v = *(const sycl::uint2 *) (row + (size_t) c * 2);
                for (int k = 0; k < 2; ++k) {
                    const uint32_t u = v[k];
                    if constexpr (F == q::F16) {
                        w[2 * k] = (float) sycl::bit_cast<sycl::half>((uint16_t) (u & 0xFFFF));
                        w[2 * k + 1] = (float) sycl::bit_cast<sycl::half>((uint16_t) (u >> 16));
                    } else {
                        w[2 * k] = sycl::bit_cast<float>(u << 16);
                        w[2 * k + 1] = sycl::bit_cast<float>(u & 0xFFFF0000u);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < FT; ++t)
                if (t < T) {
                    const sycl::float4 xv = *(const sycl::float4 *) (x + (size_t) t * ldx + c);
                    acc[t] += w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2] + w[3] * xv[3];
                }
        }
#pragma unroll
        for (int t = 0; t < FT; ++t) {
            const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (lane == 0 && t < T) g.y[(size_t) t * g.ldy + r] = g.alpha * v;
        }
    });
}

// NT tokens at compile time, KS sub-groups a row
template <uint32_t F, int NT, int KS>
void k_fmvf2(sycl::queue & q, const FSegs S, int cols, int T, const float * x, int ldx) {
    constexpr int RPG = 16 / KS;
    const size_t groups = ((size_t) S.total + RPG - 1) / RPG;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part(KS > 1 ? 16 * NT : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], rl = sgid / KS, ks = sgid % KS;
            int r = (int) it.get_group(0) * RPG + rl;
            const bool live = r < S.total;
            int si = 0;
            if (live)
                while (r >= S.s[si].rows) {
                    r -= S.s[si].rows;
                    ++si;
                }
            const FSeg & g = S.s[si];
            const int lane = (int) sg.get_local_id()[0];
            float acc[NT] = {};
            if (live) {
                const uint8_t * row = g.p + (size_t) r * g.rb;
                for (int c = (ks * SG + lane) * 4; c < cols; c += SG * KS * 4) {
                    float w[4];
                    if constexpr (F == q::F32) {
                        const sycl::float4 v = *(const sycl::float4 *) (row + (size_t) c * 4);
                        for (int k = 0; k < 4; ++k) w[k] = v[k];
                    } else {
                        const sycl::uint2 v = *(const sycl::uint2 *) (row + (size_t) c * 2);
                        for (int k = 0; k < 2; ++k) {
                            const uint32_t u = v[k];
                            if constexpr (F == q::F16) {
                                w[2 * k] = (float) sycl::bit_cast<sycl::half>((uint16_t) (u & 0xFFFF));
                                w[2 * k + 1] = (float) sycl::bit_cast<sycl::half>((uint16_t) (u >> 16));
                            } else {
                                w[2 * k] = sycl::bit_cast<float>(u << 16);
                                w[2 * k + 1] = sycl::bit_cast<float>(u & 0xFFFF0000u);
                            }
                        }
                    }
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (NT == 1 || t < T) {
                            const sycl::float4 xv = *(const sycl::float4 *) (x + (size_t) t * ldx + c);
                            acc[t] += w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2] + w[3] * xv[3];
                        }
                }
            }
            if constexpr (KS == 1) {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (live && lane == 0 && (NT == 1 || t < T)) g.y[(size_t) t * g.ldy + r] = g.alpha * v;
                }
            } else {
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                    if (lane == 0) part[sgid * NT + t] = v;
                }
                sycl::group_barrier(it.get_group());
                if (live && ks == 0 && lane < NT && (NT == 1 || lane < T)) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += part[(sgid + k) * NT + lane];
                    g.y[(size_t) lane * g.ldy + r] = g.alpha * v;
                }
            }
        });
    });
}

template <uint32_t F, int KS> void fmvf_t(sycl::queue & q, const FSegs & S, int cols, int T, const float * x, int ldx) {
    if (T == 1) k_fmvf2<F, 1, KS>(q, S, cols, T, x, ldx);
    else if (T == 2) k_fmvf2<F, 2, KS>(q, S, cols, T, x, ldx);
    else if (T <= 4) k_fmvf2<F, 4, KS>(q, S, cols, T, x, ldx);
    else k_fmvf2<F, FT, KS>(q, S, cols, T, x, ldx);
}

template <uint32_t F> void fmvf_v(sycl::queue & q, const FSegs & S, int cols, int T, const float * x, int ldx) {
    static const int v = getenv("Q4_FMVF") ? atoi(getenv("Q4_FMVF")) : -1;
    switch (v) {
        case 0: return k_fmvf<F>(q, S, cols, T, x, ldx);
        case 1: return fmvf_t<F, 1>(q, S, cols, T, x, ldx);
        case 2: return fmvf_t<F, 2>(q, S, cols, T, x, ldx);
        case 4: return fmvf_t<F, 4>(q, S, cols, T, x, ldx);
        case 8: return fmvf_t<F, 8>(q, S, cols, T, x, ldx);
        case 16: return fmvf_t<F, 16>(q, S, cols, T, x, ldx);
        default: return S.total < 4096 ? fmvf_t<F, 4>(q, S, cols, T, x, ldx) : fmvf_t<F, 1>(q, S, cols, T, x, ldx);
    }
}

void fmvf(sycl::queue & q, uint32_t kt, const FSegs & S, int cols, int T, const float * x, int ldx) {
    switch (kt) {
        case q::F32: fmvf_v<q::F32>(q, S, cols, T, x, ldx); break;
        case q::F16: fmvf_v<q::F16>(q, S, cols, T, x, ldx); break;
        case q::BF16: fmvf_v<q::BF16>(q, S, cols, T, x, ldx); break;
        default: throw std::runtime_error("qwen4 fused: float format " + std::to_string(kt));
    }
}

// quantize 32 consecutive values held 8 per work-item by 4 neighbouring lanes (lane & ~3 .. +3) of a sub-group
inline void quant32x8(const sycl::sub_group & sg, const float (&v)[8], int8_t * q, float * d, float * s, bool writer) {
    float am = 0.0f, su = 0.0f;
    for (int k = 0; k < 8; ++k) {
        am = sycl::fmax(am, sycl::fabs(v[k]));
        su += v[k];
    }
    am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, 1));
    am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, 2));
    su += sycl::permute_group_by_xor(sg, su, 1);
    su += sycl::permute_group_by_xor(sg, su, 2);
    const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
    for (int k = 0; k < 8; ++k) q[k] = (int8_t) sycl::round(v[k] * id);
    if (writer) {
        *d = dd;
        *s = su;
    }
}

}  // namespace

void fmvf_one(sycl::queue & q, const Wt & w, float * y, int ldy, int cols, int T, const float * x, int ldx) {
    FSegs s;
    s.add(w, y, ldy);
    fmvf(q, w.ktype, s, cols, T, x, ldx);
}

}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

// res[t] (+)= out[t] * 2 * sigmoid(inj[t][stream]) (when out), then xn = per-stream rmsnorm(res) * w, and its int8 copy.
// A work-group of 1024 per token, 8 values a work-item (stream = work-item / 256).
void k_hcpre(sycl::queue & q, int T, float * res, const float * out, const float * inj, int inj_stride, const float * w,
             float * xn, int8_t * xq, float * xd, float * xs, float eps) {
    constexpr int D = 2048, HD = 8192;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> red(64, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * 1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int t = (int) it.get_group(0), l = (int) it.get_local_id(0), e0 = l * 8, s = l / 256;
            float * r = res + (size_t) t * HD + e0;
            float v[8];
            const sycl::float4 a0 = *(const sycl::float4 *) r, a1 = *(const sycl::float4 *) (r + 4);
            for (int k = 0; k < 4; ++k) {
                v[k] = a0[k];
                v[4 + k] = a1[k];
            }
            if (out) {
                const float gsc = 2.0f / (1.0f + sycl::exp(-inj[(size_t) t * inj_stride + s]));
                const float * o = out + (size_t) t * D + (e0 % D);
                for (int k = 0; k < 8; ++k) v[k] += o[k] * gsc;
                *(sycl::float4 *) r = sycl::float4(v[0], v[1], v[2], v[3]);
                *(sycl::float4 *) (r + 4) = sycl::float4(v[4], v[5], v[6], v[7]);
            }
            float ss = 0.0f;
            for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const int sgid = (int) sg.get_group_id()[0];
            if (sg.get_local_id()[0] == 0) red[sgid] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.0f;
            for (int j = 0; j < 16; ++j) tot += red[s * 16 + j];
            const float sc = 1.0f / sycl::sqrt(tot / (float) D + eps);
            const float * wr = w + e0;
            float * xo = xn + (size_t) t * HD + e0;
            for (int k = 0; k < 8; ++k) v[k] = v[k] * sc * wr[k];
            *(sycl::float4 *) xo = sycl::float4(v[0], v[1], v[2], v[3]);
            *(sycl::float4 *) (xo + 4) = sycl::float4(v[4], v[5], v[6], v[7]);
            int8_t qv[8];
            const int blk = l / 4;
            quant32x8(sg, v, qv, xd + (size_t) t * (HD / 32) + blk, xs + (size_t) t * (HD / 32) + blk, (l & 3) == 0);
            int8_t * qo = xq + (size_t) t * HD + e0;
            for (int k = 0; k < 8; ++k) qo[k] = qv[k];
        });
    });
}

// hc pre + hc down in one launch: every work-group combines (rin + out * 2 sigmoid(inj)), normalises per stream and
// quantizes the whole [T][8192] input into local memory (a work-item per 32-value block), writes its share of rout /
// xn (work-item l in work-group l % groups), then 2 down rows a sub-group, 4 sub-groups a row pair (rout: a different
// buffer than rin, other work-groups still read rin; null: no combine, the residual stays in rin)
#ifndef HCPD_NR
#define HCPD_NR 2  // rows a sub-group (264 rows: 33 work-groups; 1 and 4 measured slower or the same)
#endif
template <int NT>
void k_hcpd(sycl::queue & q, int T, const float * rin, float * rout, const float * out, const float * inj, int inj_stride, const float * w,
            float * xn, const Wt & down, float * lo, int ldlo, float alpha, float eps) {
    constexpr int D = 2048, HD = 8192, NBK = HD / 32, KS = 4, NR = HCPD_NR, RPG = 16 / KS * NR;
    const int rows = (int) down.ne[1];
    const int groups = (rows + RPG - 1) / RPG;
    if (down.ktype != q::Q8_0R || down.ne[0] != HD || rows % NR) throw std::runtime_error("qwen4 fused: hc down format");
    const uint8_t * wp = down.p, * wa = down.aux;
    const size_t rb = down.row_bytes, arb = down.arb;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int8_t, 1> xq8(NT * HD, cgh);
        sycl::local_accessor<float, 1> xdl(NT * NBK, cgh), red(16, cgh), part(16 * NR * NT, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) groups * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), l = (int) it.get_local_id(0), sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int e0 = l * 32, s = l / 64;
            const bool writer = l % groups == g;
            for (int t = 0; t < T; ++t) {
                float v[32];
                const float * r = rin + (size_t) t * HD + e0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const sycl::float4 a = *(const sycl::float4 *) (r + 4 * k);
                    v[4 * k] = a[0], v[4 * k + 1] = a[1], v[4 * k + 2] = a[2], v[4 * k + 3] = a[3];
                }
                if (out) {
                    const float gsc = 2.0f / (1.0f + sycl::exp(-inj[(size_t) t * inj_stride + s]));
                    const float * o = out + (size_t) t * D + (e0 % D);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const sycl::float4 a = *(const sycl::float4 *) (o + 4 * k);
                        v[4 * k] += a[0] * gsc, v[4 * k + 1] += a[1] * gsc, v[4 * k + 2] += a[2] * gsc, v[4 * k + 3] += a[3] * gsc;
                    }
                    if (rout && writer) {
                        float * ro = rout + (size_t) t * HD + e0;
#pragma unroll
                        for (int k = 0; k < 8; ++k) *(sycl::float4 *) (ro + 4 * k) = sycl::float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
                    }
                }
                float ss = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) ss += v[k] * v[k];
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                if (lane == 0) red[sgid] = ss;
                sycl::group_barrier(it.get_group());
                const float tot = red[4 * s] + red[4 * s + 1] + red[4 * s + 2] + red[4 * s + 3];
                const float sc = 1.0f / sycl::sqrt(tot / (float) D + eps);
                const float * wr = w + e0;
                float am = 0.0f;
#pragma unroll
                for (int k = 0; k < 32; ++k) {
                    v[k] = v[k] * sc * wr[k];
                    am = sycl::fmax(am, sycl::fabs(v[k]));
                }
                if (writer) {
                    float * xo = xn + (size_t) t * HD + e0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) *(sycl::float4 *) (xo + 4 * k) = sycl::float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
                }
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                int8_t * qd = &xq8[(size_t) t * HD + e0];
#pragma unroll
                for (int k = 0; k < 32; ++k) qd[k] = (int8_t) sycl::round(v[k] * id);
                xdl[t * NBK + l] = dd;
                sycl::group_barrier(it.get_group());  // red is reused by the next token
            }
            const int rl = sgid / KS, ks = sgid % KS, r0 = g * RPG + rl * NR;
            float acc[NR][NT] = {};
            if (r0 < rows) {
                const Cb cb{nullptr, nullptr};
                for (int ib = ks * 16 + lane; ib < NBK; ib += 16 * KS) {
                    BlkW b[NR];
#pragma unroll
                    for (int j = 0; j < NR; ++j) b[j] = load_blk<q::Q8_0R>(RowRef{wp + (size_t) (r0 + j) * rb, wa + (size_t) (r0 + j) * arb, nullptr}, ib, cb);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (NT == 1 || t < T) {
                            const int8_t * xp = &xq8[(size_t) t * HD + 32 * ib];
                            const sycl::int4 x0 = *(const sycl::int4 *) xp, x1 = *(const sycl::int4 *) (xp + 16);
                            const float xdb = xdl[t * NBK + ib];
#pragma unroll
                            for (int j = 0; j < NR; ++j) {
                                int32_t i0 = 0, i1 = 0;
                                for (int k = 0; k < 4; ++k) i0 = dp4a(b[j].w[k], x0[k], i0);
                                for (int k = 0; k < 4; ++k) i1 = dp4a(b[j].w[4 + k], x1[k], i1);
                                acc[j][t] += xdb * (b[j].s0 * (float) i0 + b[j].s1 * (float) i1);
                            }
                        }
                }
            }
#pragma unroll
            for (int j = 0; j < NR; ++j)
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float v = sycl::reduce_over_group(sg, acc[j][t], sycl::plus<float>());
                    if (lane == 0) part[(sgid * NR + j) * NT + t] = v;
                }
            sycl::group_barrier(it.get_group());
            if (r0 < rows && ks == 0 && lane < NR * NT) {
                const int j = lane / NT, t = lane % NT;
                if (NT == 1 || t < T) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += part[((sgid + k) * NR + j) * NT + t];
                    lo[(size_t) t * ldlo + r0 + j] = alpha * v;
                }
            }
        });
    });
}

void hcpd(sycl::queue & q, int T, const float * rin, float * rout, const float * out, const float * inj, int inj_stride, const float * w, float * xn,
          const Wt & down, float * lo, int ldlo, float alpha, float eps) {
    if (T == 1) k_hcpd<1>(q, T, rin, rout, out, inj, inj_stride, w, xn, down, lo, ldlo, alpha, eps);
    else if (T == 2) k_hcpd<2>(q, T, rin, rout, out, inj, inj_stride, w, xn, down, lo, ldlo, alpha, eps);
    else if (T <= 4) k_hcpd<4>(q, T, rin, rout, out, inj, inj_stride, w, xn, down, lo, ldlo, alpha, eps);
    else k_hcpd<FT>(q, T, rin, rout, out, inj, inj_stride, w, xn, down, lo, ldlo, alpha, eps);
}

// gate = up . silu(lo[0..rank)) (rows c * D + i, the up matrix Q8_0R with rank columns), mixed[i] = mean_c xn[c][i] *
// sigmoid(gate_c), and the int8 copy of mixed. A work-group per 32 elements i, a sub-group per 2 of them (8 rows).
void k_hcupmix(sycl::queue & q, int T, const float * lo, int lo_stride, const Wt & up, const float * xn, float * mixed, int8_t * mq,
               float * md, float * ms) {
    constexpr int D = 2048, HD = 8192, RK = 256;
    const int8_t * wp = (const int8_t *) up.p;
    const uint8_t * wa = up.aux;
    const size_t arb = up.arb;
    if (up.ktype != q::Q8_0R || up.ne[0] != RK) throw std::runtime_error("qwen4 fused: hc up format");
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sx(FT * RK, cgh), smix(FT * 32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (D / 32) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), l = (int) it.get_local_id(0), lane = (int) sg.get_local_id()[0];
            const int sgid = (int) sg.get_group_id()[0];
            for (int i = l; i < T * RK; i += 256) {
                const float v = lo[(size_t) (i / RK) * lo_stride + i % RK];
                sx[i] = v / (1.0f + sycl::exp(-v));
            }
            sycl::group_barrier(it.get_group());
            for (int e = 0; e < 2; ++e) {
                const int il = sgid * 2 + e, i = g * 32 + il;
                float mix[FT] = {};
                for (int c = 0; c < 4; ++c) {
                    const int row = c * D + i;
                    const sycl::vec<int8_t, 16> wv = *(const sycl::vec<int8_t, 16> *) (wp + (size_t) row * RK + lane * 16);
                    const float sc = h2f_bits(*(const uint16_t *) (wa + (size_t) row * arb + 2 * (lane / 2)));
                    float dt[FT] = {};
                    for (int k = 0; k < 16; ++k) {
                        const float wk = (float) wv[k];
#pragma unroll
                        for (int t = 0; t < FT; ++t)
                            if (t < T) dt[t] += wk * sx[t * RK + lane * 16 + k];
                    }
#pragma unroll
                    for (int t = 0; t < FT; ++t) {
                        const float gt = sycl::reduce_over_group(sg, dt[t] * sc, sycl::plus<float>());
                        if (t < T) mix[t] += xn[(size_t) t * HD + c * D + i] / (1.0f + sycl::exp(-gt));
                    }
                }
                if (lane == 0)
                    for (int t = 0; t < T; ++t) smix[t * 32 + il] = mix[t] * 0.25f;
            }
            sycl::group_barrier(it.get_group());
            if (sgid < T) {  // sub-group t quantizes token t's 32 values (2 a lane)
                const int t = sgid;
                const float v0 = smix[t * 32 + 2 * lane], v1 = smix[t * 32 + 2 * lane + 1];
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                const size_t o = (size_t) t * D + g * 32 + 2 * lane;
                mixed[o] = v0;
                mixed[o + 1] = v1;
                mq[o] = (int8_t) sycl::round(v0 * id);
                mq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    md[t * (D / 32) + g] = dd;
                    ms[t * (D / 32) + g] = su;
                }
            }
        });
    });
}

// the same with a work-group of 1024 per 32 elements: a sub-group per 2 of the 128 rows (stream c = 2 (sg % 2) + 0/1
// of element sg / 2), silu(lo) held in registers, compile-time token count
template <int NT>
void k_hcupmix2(sycl::queue & q, int T, const float * lo, int lo_stride, const Wt & up, const float * xn, float * mixed, int8_t * mq,
                float * md, float * ms) {
    constexpr int D = 2048, HD = 8192, RK = 256;
    const int8_t * wp = (const int8_t *) up.p;
    const uint8_t * wa = up.aux;
    const size_t arb = up.arb;
    if (up.ktype != q::Q8_0R || up.ne[0] != RK) throw std::runtime_error("qwen4 fused: hc up format");
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sx(NT * RK, cgh), part(NT * 128, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (D / 32) * 1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), l = (int) it.get_local_id(0), lane = (int) sg.get_local_id()[0];
            const int sgid = (int) sg.get_group_id()[0];
            for (int i = l; i < T * RK; i += 1024) {
                const float v = lo[(size_t) (i / RK) * lo_stride + i % RK];
                sx[i] = v / (1.0f + sycl::exp(-v));
            }
            const int il = sgid / 2, i = g * 32 + il;
            // issue the weight loads before the barrier
            sycl::vec<int8_t, 16> wv[2];
            float sc[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int row = (2 * (sgid % 2) + e) * D + i;
                wv[e] = *(const sycl::vec<int8_t, 16> *) (wp + (size_t) row * RK + lane * 16);
                sc[e] = h2f_bits(*(const uint16_t *) (wa + (size_t) row * arb + 2 * (lane / 2)));
            }
            sycl::group_barrier(it.get_group());
            float xv[NT][16];
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int k = 0; k < 16; ++k) xv[t][k] = sx[t * RK + lane * 16 + k];
            float pm[NT] = {};
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = 2 * (sgid % 2) + e;
                float dt[NT] = {};
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float wk = (float) wv[e][k];
#pragma unroll
                    for (int t = 0; t < NT; ++t) dt[t] += wk * xv[t][k];
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float gt = sycl::reduce_over_group(sg, dt[t] * sc[e], sycl::plus<float>());
                    if (NT == 1 || t < T) pm[t] += xn[(size_t) t * HD + c * D + i] / (1.0f + sycl::exp(-gt));
                }
            }
            if (lane == 0)
#pragma unroll
                for (int t = 0; t < NT; ++t) part[t * 128 + sgid] = pm[t];
            sycl::group_barrier(it.get_group());
            if (sgid < T) {  // sub-group t quantizes token t's 32 values (2 a lane)
                const int t = sgid;
                const float v0 = (part[t * 128 + 4 * lane] + part[t * 128 + 4 * lane + 1]) * 0.25f;
                const float v1 = (part[t * 128 + 4 * lane + 2] + part[t * 128 + 4 * lane + 3]) * 0.25f;
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                const size_t o = (size_t) t * D + g * 32 + 2 * lane;
                mixed[o] = v0;
                mixed[o + 1] = v1;
                mq[o] = (int8_t) sycl::round(v0 * id);
                mq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    md[t * (D / 32) + g] = dd;
                    ms[t * (D / 32) + g] = su;
                }
            }
        });
    });
}

void hcupmix(sycl::queue & q, int T, const float * lo, int lo_stride, const Wt & up, const float * xn, float * mixed, int8_t * mq, float * md,
             float * ms) {
    static const bool old = getenv("Q4_OLD_UPMIX") != nullptr;
    if (old) return k_hcupmix(q, T, lo, lo_stride, up, xn, mixed, mq, md, ms);
    if (T == 1) k_hcupmix2<1>(q, T, lo, lo_stride, up, xn, mixed, mq, md, ms);
    else if (T == 2) k_hcupmix2<2>(q, T, lo, lo_stride, up, xn, mixed, mq, md, ms);
    else if (T <= 4) k_hcupmix2<4>(q, T, lo, lo_stride, up, xn, mixed, mq, md, ms);
    else k_hcupmix2<FT>(q, T, lo, lo_stride, up, xn, mixed, mq, md, ms);
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

// DeltaNet front: the 4-tap causal conv + silu of the q|k|v channels (history updated, per-token copies when csave),
// L2 norm of the q and k heads; work-group 64 computes decay = exp(softplus(alpha + dt) * A) and beta = sigmoid(beta).
void k_dconv(sycl::queue & q, int T, const float * qkvz, int QW, float * hist, float * csave, const float * cw, float * cv,
             const float * ba, const float * dt, const float * A, float * gb, float eps, int NK, int NV) {
    // NK key heads, NV value heads of 128 (16 / 32; a tensor-parallel shard holds half of each)
    constexpr int H = 3;
    const int KD = NK * 128, CH = 2 * KD + NV * 128, NG = CH / 128;
    q.parallel_for(sycl::nd_range<1>((size_t) (NG + 1) * 128, 128), [=](sycl::nd_item<1> it) {
        const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0);
        if (gi == NG) {
            if (l < NV)
                for (int t = 0; t < T; ++t) {
                    const float a = ba[t * 2 * NV + NV + l] + dt[l];
                    const float sp = a > 20.0f ? a : sycl::log1p(sycl::exp(a));
                    gb[t * 2 * NV + l] = sycl::exp(sp * A[l]);
                    gb[t * 2 * NV + NV + l] = 1.0f / (1.0f + sycl::exp(-ba[t * 2 * NV + l]));
                }
            return;
        }
        const int c = gi * 128 + l;
        float w[4];
        for (int k = 0; k < 4; ++k) w[k] = cw[k + 4 * c];
        float hx[H + FT];
        for (int j = 0; j < H; ++j) hx[j] = hist[(size_t) j * CH + c];
        for (int t = 0; t < FT; ++t) hx[H + t] = t < T ? qkvz[(size_t) t * QW + c] : 0.0f;
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) s += w[k] * hx[t + k];
            s = s / (1.0f + sycl::exp(-s));
            if (gi < 2 * KD / 128) {
                const float ss = sycl::reduce_over_group(it.get_group(), s * s, sycl::plus<float>());
                s *= 1.0f / sycl::sqrt(ss + eps);
            }
            cv[(size_t) t * CH + c] = s;
            if (csave && t + 1 < T)
                for (int j = 0; j < H; ++j) csave[((size_t) t * H + j) * CH + c] = hx[t + 1 + j];
        }
        for (int j = 0; j < H; ++j) hist[(size_t) j * CH + c] = hx[T + j];
    });
}

// DeltaNet recurrence for T tokens (a work-group per value head, 4 work-items per state column), then per token the
// head's RMSNorm * w * sigmoid(z) and its int8 copy (4 blocks a head) for ssm_out; state copies when ssave.
void k_drec(sycl::queue & q, int T, const float * cv, const float * gb, float * st, float * ssave, const float * nw, const float * qkvz,
            int QW, int8_t * fq, float * fd, float * fs, float eps, int NK, int NV) {
    constexpr int S = 128;
    const int KD = NK * S, VD = NV * S, CH = 2 * KD + VD;
    const float scale = 1.0f / sycl::sqrt((float) S);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> ys(S, cgh), red(2 * 32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NV * 4 * S, 4 * S), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int hh = (int) it.get_group(0), l = (int) it.get_local_id(0), j = l / 4, part = l % 4, kh = hh % NK;
            float * col = st + ((size_t) hh * S + j) * S + part * 32;
            float s[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) s[i] = col[i];
            for (int t = 0; t < T; ++t) {
                const float * kv_ = cv + (size_t) t * CH + KD + (size_t) kh * S + part * 32;
                const float * qv = cv + (size_t) t * CH + (size_t) kh * S + part * 32;
                const float decay = gb[t * 2 * NV + hh], beta = gb[t * 2 * NV + NV + hh];
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s[i] *= decay;
                    kv += s[i] * kv_[i];
                }
                kv += sycl::permute_group_by_xor(sg, kv, 1);
                kv += sycl::permute_group_by_xor(sg, kv, 2);
                const float delta = (cv[(size_t) t * CH + 2 * KD + (size_t) hh * S + j] - kv) * beta;
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s[i] += kv_[i] * delta;
                    y += s[i] * qv[i];
                }
                y += sycl::permute_group_by_xor(sg, y, 1);
                y += sycl::permute_group_by_xor(sg, y, 2);
                if (part == 0) ys[j] = y * scale;
                if (ssave && t + 1 < T) {
                    float * dst = ssave + (size_t) t * NV * S * S + ((size_t) hh * S + j) * S + part * 32;
#pragma unroll
                    for (int i = 0; i < 32; ++i) dst[i] = s[i];
                }
                sycl::group_barrier(it.get_group());
                // output: RMSNorm over the head's 128 values * w * sigmoid(z), quantized in 4 blocks of 32
                const float v = l < S ? ys[l] : 0.0f;
                const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
                float fo = 0.0f;
                if (l < S) {
                    const float z = qkvz[(size_t) t * QW + CH + (size_t) hh * S + l];
                    fo = v / sycl::sqrt(ss / (float) S + eps) * nw[l] / (1.0f + sycl::exp(-z));
                }
                // block of 32 = 2 sub-groups (l < 128: sub-groups 0..7)
                const float am = sycl::reduce_over_group(sg, sycl::fabs(fo), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, fo, sycl::plus<float>());
                const int sgid = (int) sg.get_group_id()[0];
                if (sg.get_local_id()[0] == 0 && sgid < 8) {
                    red[2 * sgid] = am;
                    red[2 * sgid + 1] = su;
                }
                sycl::group_barrier(it.get_group());
                if (l < S) {
                    const int b = l / 32, p0 = 2 * b, p1 = 2 * b + 1;
                    const float bm = sycl::fmax(red[2 * p0], red[2 * p1]);
                    const float dd = bm / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                    fq[(size_t) t * VD + (size_t) hh * S + l] = (int8_t) sycl::round(fo * id);
                    if ((l & 31) == 0) {
                        fd[t * (VD / 32) + hh * 4 + b] = dd;
                        fs[t * (VD / 32) + hh * 4 + b] = red[2 * p0 + 1] + red[2 * p1 + 1];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) col[i] = s[i];
        });
    });
}

// DeltaNet conv + recurrence in one launch: a work-group of 1024 per key head kh (value heads kh and kh + 16). Work-
// items 0..511 run the 4-tap conv + silu of the head's q, k (L2-normalised) and both v channel sets (history and
// per-token copies), 512 / 513 the decay and beta of the two value heads; then the recurrence as k_drec, 512 work-
// items a value head, and per token RMSNorm * w * sigmoid(z) quantized for ssm_out
void k_drec2(sycl::queue & q, int T, const float * qkvz, int QW, float * hist, float * csave, const float * cw, const float * ba, const float * dt,
             const float * A, float * st, float * ssave, const float * nw, int8_t * fq, float * fd, float * fs, float eps, int NK, int NV) {
    constexpr int S = 128, H = 3;
    const int KD = NK * S, VD = NV * S, CH = 2 * KD + VD;  // NV = 2 NK (value heads kh and kh + NK share key head kh)
    const float scale = 1.0f / sycl::sqrt((float) S);
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> cvs(FT * 4 * S, cgh), gbs(FT * 4, cgh), ys(2 * S, cgh), red(2 * 64, cgh), nred(64, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NK * 1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int kh = (int) it.get_group(0), l = (int) it.get_local_id(0), sgid = (int) sg.get_group_id()[0];
            const int lane = (int) sg.get_local_id()[0];
            // ---- conv: channel set cs (0 q, 1 k, 2 v of head kh, 3 v of head kh + 16), channel i of the 128
            if (l < 4 * S) {
                const int cs = l / S, i = l % S;
                const int c = cs == 0 ? kh * S + i : cs == 1 ? KD + kh * S + i : 2 * KD + (kh + NK * (cs - 2)) * S + i;
                float w[4];
                for (int k = 0; k < 4; ++k) w[k] = cw[k + 4 * c];
                float hx[H + FT];
                for (int j = 0; j < H; ++j) hx[j] = hist[(size_t) j * CH + c];
                for (int t = 0; t < FT; ++t) hx[H + t] = t < T ? qkvz[(size_t) t * QW + c] : 0.0f;
                for (int t = 0; t < T; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < 4; ++k) v += w[k] * hx[t + k];
                    v = v / (1.0f + sycl::exp(-v));
                    cvs[(t * 4 + cs) * S + i] = v;
                    if (csave && t + 1 < T)
                        for (int j = 0; j < H; ++j) csave[((size_t) t * H + j) * CH + c] = hx[t + 1 + j];
                }
                for (int j = 0; j < H; ++j) hist[(size_t) j * CH + c] = hx[T + j];
            } else if (l < 4 * S + 2) {
                const int hh = kh + NK * (l - 4 * S);
                for (int t = 0; t < T; ++t) {
                    const float a = ba[t * 2 * NV + NV + hh] + dt[hh];
                    const float sp = a > 20.0f ? a : sycl::log1p(sycl::exp(a));
                    gbs[t * 4 + (l - 4 * S)] = sycl::exp(sp * A[hh]);
                    gbs[t * 4 + 2 + (l - 4 * S)] = 1.0f / (1.0f + sycl::exp(-ba[t * 2 * NV + hh]));
                }
            }
            sycl::group_barrier(it.get_group());
            // L2 norm of q and k per token: sub-groups 0..7 hold q, 8..15 k (work-items 0..255)
            for (int t = 0; t < T; ++t) {
                float v = l < 2 * S ? cvs[(t * 4 + l / S) * S + l % S] : 0.0f;
                const float ss = sycl::reduce_over_group(sg, v * v, sycl::plus<float>());
                if (lane == 0 && sgid < 16) nred[sgid] = ss;
                sycl::group_barrier(it.get_group());
                if (l < 2 * S) {
                    float tot = 0.0f;
                    const int b0 = (l / S) * 8;
                    for (int k = 0; k < 8; ++k) tot += nred[b0 + k];
                    cvs[(t * 4 + l / S) * S + l % S] = v / sycl::sqrt(tot + eps);
                }
                sycl::group_barrier(it.get_group());
            }
            // ---- recurrence: half hf (value head kh + 16 hf), state column j, quarter part
            const int hf = l / 512, m = l % 512, j = m / 4, part = m % 4, hh = kh + NK * hf;
            float * col = st + ((size_t) hh * S + j) * S + part * 32;
            float sv[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) sv[i] = col[i];
            for (int t = 0; t < T; ++t) {
                const float * kv_ = &cvs[(t * 4 + 1) * S + part * 32];
                const float * qv = &cvs[(t * 4 + 0) * S + part * 32];
                const float decay = gbs[t * 4 + hf], beta = gbs[t * 4 + 2 + hf];
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    sv[i] *= decay;
                    kv += sv[i] * kv_[i];
                }
                kv += sycl::permute_group_by_xor(sg, kv, 1);
                kv += sycl::permute_group_by_xor(sg, kv, 2);
                const float delta = (cvs[(t * 4 + 2 + hf) * S + j] - kv) * beta;
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    sv[i] += kv_[i] * delta;
                    y += sv[i] * qv[i];
                }
                y += sycl::permute_group_by_xor(sg, y, 1);
                y += sycl::permute_group_by_xor(sg, y, 2);
                if (part == 0) ys[hf * S + j] = y * scale;
                if (ssave && t + 1 < T) {
                    float * dst = ssave + (size_t) t * NV * S * S + ((size_t) hh * S + j) * S + part * 32;
#pragma unroll
                    for (int i = 0; i < 32; ++i) dst[i] = sv[i];
                }
                sycl::group_barrier(it.get_group());
                // output of each value head: RMSNorm over its 128 values * w * sigmoid(z), quantized in 4 blocks of 32
                const float v = m < S ? ys[hf * S + m] : 0.0f;
                const float ss = sycl::reduce_over_group(sg, v * v, sycl::plus<float>());
                const int sgl = sgid % 32;  // sub-group within the half
                if (lane == 0 && sgl < 8) red[hf * 64 + sgl] = ss;
                sycl::group_barrier(it.get_group());
                float fo = 0.0f;
                if (m < S) {
                    float tot = 0.0f;
                    for (int k = 0; k < 8; ++k) tot += red[hf * 64 + k];
                    const float z = qkvz[(size_t) t * QW + CH + (size_t) hh * S + m];
                    fo = v / sycl::sqrt(tot / (float) S + eps) * nw[m] / (1.0f + sycl::exp(-z));
                }
                const float am = sycl::reduce_over_group(sg, sycl::fabs(fo), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, fo, sycl::plus<float>());
                sycl::group_barrier(it.get_group());  // red is rewritten
                if (lane == 0 && sgl < 8) {
                    red[hf * 64 + 2 * sgl] = am;
                    red[hf * 64 + 2 * sgl + 1] = su;
                }
                sycl::group_barrier(it.get_group());
                if (m < S) {
                    const int b = m / 32, p0 = 2 * b, p1 = 2 * b + 1;
                    const float bm = sycl::fmax(red[hf * 64 + 2 * p0], red[hf * 64 + 2 * p1]);
                    const float dd = bm / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                    fq[(size_t) t * VD + (size_t) hh * S + m] = (int8_t) sycl::round(fo * id);
                    if ((m & 31) == 0) {
                        fd[t * (VD / 32) + hh * 4 + b] = dd;
                        fs[t * (VD / 32) + hh * 4 + b] = red[hf * 64 + 2 * p0 + 1] + red[hf * 64 + 2 * p1 + 1];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) col[i] = sv[i];
        });
    });
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

// per (token, head): q heads (16, in place in qf, stride 512) and k heads (2) RMSNorm * w + NeoX RoPE on the first rd
// dims at pos + t; k, v into the f16 cache; one more work-group a token copies the raw indexer key into its ring.
// Every work-item reads its value and its rope partner's before the group reduction, writes after it.
void k_qrope(sycl::queue & q, int T, const int * posd, float * qf, const float * kf, const float * vf, const float * qn, const float * kn,
             uint8_t * kc, uint8_t * vc, int bits, const float * kraw_new, float * kring, int kring_n, float base, int rd, float eps, int NKV) {
    constexpr int HD = 256, ID = 128;
    const int NH = NKV * 8;
    const size_t rb = kv_rb(bits);
    q.submit([&](sycl::handler & cgh) {
    sycl::local_accessor<float, 1> tmp(HD, cgh);
    cgh.parallel_for(sycl::nd_range<1>((size_t) T * (NH + NKV + 1) * HD, HD), [=](sycl::nd_item<1> it) {
        const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0), t = gi / (NH + NKV + 1), hh = gi % (NH + NKV + 1);
        const int pos = posd[0] + t;
        if (hh == NH + NKV) {  // uniform over the work-group
            if (l < ID) kring[(size_t) (pos % kring_n) * ID + l] = kraw_new[(size_t) t * ID + l];
            return;
        }
        const bool isq = hh < NH;
        const float * src = isq ? qf + (size_t) t * NH * 512 + (size_t) hh * 512 : kf + (size_t) t * NKV * HD + (size_t) (hh - NH) * HD;
        const float * w = isq ? qn : kn;
        const int pl = l < rd ? (l < rd / 2 ? l + rd / 2 : l - rd / 2) : l;
        const float a = src[l], ap = src[pl];
        const float ss = sycl::reduce_over_group(it.get_group(), a * a, sycl::plus<float>());
        const float inv = 1.0f / sycl::sqrt(ss / (float) HD + eps);
        float y = a * inv * w[l];
        if (l < rd) {
            const float yp = ap * inv * w[pl];
            const int i = l < rd / 2 ? l : l - rd / 2;
            const float th = (float) pos * sycl::pow(base, -2.0f * (float) i / (float) rd);
            const float c = sycl::cos(th), sn = sycl::sin(th);
            y = l < rd / 2 ? y * c - yp * sn : yp * sn + y * c;
        }
        if (isq) {
            qf[(size_t) t * NH * 512 + (size_t) hh * 512 + l] = y;
        } else {
            const int kv = hh - NH;  // uniform over the work-group (kv_put's barriers)
            kv_put(it, &tmp[0], y, l, kc + ((size_t) pos * NKV + kv) * rb, bits);
            kv_put(it, &tmp[0], vf[(size_t) t * NKV * HD + (size_t) kv * HD + l], l, vc + ((size_t) pos * NKV + kv) * rb, bits);
        }
    });
    });
}

// pooled indexer key of each block a token completes (pos + t = 4b + 3)
void k_pool(sycl::queue & q, int T, const int * posd, const float * kring, int kring_n, const float * kn, float * kpl, float base, int rd,
            float eps) {
    constexpr int ID = 128, P = 4;
    q.parallel_for(sycl::nd_range<1>((size_t) T * ID, ID), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_group(0), l = (int) it.get_local_id(0), p = posd[0] + t;
        if (p % P != P - 1) return;  // uniform over the work-group
        const int b = p / P;
        float v = 0.0f;
        for (int j = 0; j < P; ++j) v += kring[(size_t) ((b * P + j) % kring_n) * ID + l];
        v /= (float) P;
        const float ss = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
        float * o = kpl + (size_t) b * ID;
        o[l] = v / sycl::sqrt(ss / (float) ID + eps) * kn[l];
        sycl::group_barrier(it.get_group());
        float yp = 0.0f, y = o[l];
        if (l < rd) yp = o[l < rd / 2 ? l + rd / 2 : l - rd / 2];
        sycl::group_barrier(it.get_group());
        if (l < rd) {
            const int i = l < rd / 2 ? l : l - rd / 2;
            const float th = (float) (b * P) * sycl::pow(base, -2.0f * (float) i / (float) rd);
            const float c = sycl::cos(th), sn = sycl::sin(th);
            o[l] = l < rd / 2 ? y * c - yp * sn : yp * sn + y * c;
        }
    });
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

constexpr int FMAXC = 128;  // key chunks a (token, KV head)

// keys a chunk: 32, doubled until FMAXC chunks cover nmax
inline int fck(int nmax) {
    int ck = 32;
    while ((nmax + ck - 1) / ck > FMAXC) ck *= 2;
    return ck;
}

// attention of T queries at pos + t (positions from the device): a work-group per (token, KV head, key chunk of
// fck(nmax) keys) and all 8 query heads of the KV head; keys: 0..pos+t, or the query's list (sel / seln, list mode).
// Scores a sub-group per key, the softmax a sub-group per head, values a work-item per dimension. Partial (max, sum, acc).
void k_fattn2(sycl::queue & q, int T, const int * posd, const float * qf, const uint8_t * Kc, const uint8_t * Vc, int bits, const int32_t * sel,
              const int32_t * seln, int LM, float * part, int NKV) {
    constexpr int G = 8;  // query heads a KV head (NKV: 2, a tensor-parallel shard's 1)
    const int NH = NKV * G;
    const size_t rb = kv_rb(bits);
    const float scale = 1.0f / 16.0f;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> qs(G * 256, cgh), ps(G * 256, cgh), hm(G, cgh), hl(G, cgh), hc(G, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * FMAXC * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0);
            const int c = gi % FMAXC, kvh = (gi / FMAXC) % NKV, t = gi / (FMAXC * NKV);
            const int pos0 = posd[0];
            const int nmax = sel ? LM : pos0 + T;
            const int ck = fck(nmax);
            const int n = sel ? seln[t] : pos0 + t + 1;
            const int kb = c * ck, ke = sycl::min(n, kb + ck);
            if (kb >= ke) return;  // uniform: this chunk is past the query's keys
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            float * pp = part + ((((size_t) t * NKV + kvh) * FMAXC + c) * G) * 258;
            for (int i = l; i < G * 256; i += 256) qs[i] = qf[(size_t) t * NH * 512 + (size_t) (kvh * G + i / 256) * 512 + i % 256] * scale;
            if (l < G) {
                hm[l] = -INFINITY;
                hl[l] = 0.0f;
            }
            sycl::group_barrier(it.get_group());
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            float acc[G];
#pragma unroll
            for (int hq = 0; hq < G; ++hq) acc[hq] = 0.0f;
            for (int k0 = kb; k0 < ke; k0 += 256) {
                const int kn = sycl::min(256, ke - k0);
                for (int kk = sgid; kk < kn; kk += 16) {
                    const int key = sl ? sl[k0 + kk] : k0 + kk;
                    float kv[16];
                    kv_get16(Kc + ((size_t) key * NKV + kvh) * rb, bits, lane * 16, kv);
#pragma unroll
                    for (int hq = 0; hq < G; ++hq) {
                        float d = 0.0f;
#pragma unroll
                        for (int e = 0; e < 16; ++e) d += qs[hq * 256 + lane * 16 + e] * kv[e];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        if (lane == 0) ps[hq * 256 + kk] = d;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (sgid < G) {  // sub-group hq: the head's softmax over this piece
                    const int hq = sgid;
                    float cm = -INFINITY;
                    for (int kk = lane; kk < kn; kk += 16) cm = sycl::fmax(cm, ps[hq * 256 + kk]);
                    cm = sycl::reduce_over_group(sg, cm, sycl::maximum<float>());
                    const float mo = hm[hq], mn = sycl::fmax(mo, cm);
                    float su = 0.0f;
                    for (int kk = lane; kk < kn; kk += 16) {
                        const float pv = sycl::exp(ps[hq * 256 + kk] - mn);
                        ps[hq * 256 + kk] = pv;
                        su += pv;
                    }
                    su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
                    if (lane == 0) {
                        const float cr = sycl::exp(mo - mn);
                        hc[hq] = cr;
                        hl[hq] = hl[hq] * cr + su;
                        hm[hq] = mn;
                    }
                }
                sycl::group_barrier(it.get_group());
                float a[G] = {};
                for (int kk = 0; kk < kn; ++kk) {
                    const int key = sl ? sl[k0 + kk] : k0 + kk;
                    const float v = kv_get(Vc + ((size_t) key * NKV + kvh) * rb, bits, l);
#pragma unroll
                    for (int hq = 0; hq < G; ++hq) a[hq] += ps[hq * 256 + kk] * v;
                }
#pragma unroll
                for (int hq = 0; hq < G; ++hq) acc[hq] = acc[hq] * hc[hq] + a[hq];
                sycl::group_barrier(it.get_group());
            }
#pragma unroll
            for (int hq = 0; hq < G; ++hq) {
                pp[hq * 258 + l] = acc[hq];
                if (l == 0) {
                    pp[hq * 258 + 256] = hm[hq];
                    pp[hq * 258 + 257] = hl[hq];
                }
            }
        });
    });
}

// attention of T queries at pos + t (positions from the device): a work-group per (token, KV head, key chunk) and all
// 8 query heads of the KV head; keys: 0..pos+t, or the query's list (sel / seln, list mode). Partial (max, sum, acc).
void k_fattn(sycl::queue & q, int T, const int * posd, const float * qf, const sycl::half * Kc, const sycl::half * Vc, const int32_t * sel,
             const int32_t * seln, int LM, float * part, int NKV) {
    constexpr int G = 8;
    const int NH = NKV * G;
    const float scale = 1.0f / 16.0f;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> qs(G * 256, cgh), ps(G * 256, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NKV * FMAXC * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0);
            const int c = gi % FMAXC, kvh = (gi / FMAXC) % NKV, t = gi / (FMAXC * NKV);
            const int pos0 = posd[0];
            const int nmax = sel ? LM : pos0 + T;
            const int ck = fck(nmax);
            const int n = sel ? seln[t] : pos0 + t + 1;
            const int kb = c * ck, ke = sycl::min(n, kb + ck);
            if (kb >= ke) return;  // uniform: this chunk is past the query's keys
            const int32_t * sl = sel ? sel + (size_t) t * LM : nullptr;
            float * pp = part + ((((size_t) t * NKV + kvh) * FMAXC + c) * G) * 258;
            for (int i = l; i < G * 256; i += 256) qs[i] = qf[(size_t) t * NH * 512 + (size_t) (kvh * G + i / 256) * 512 + i % 256] * scale;
            sycl::group_barrier(it.get_group());
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            float m[G], lsum[G], acc[G];
            for (int hq = 0; hq < G; ++hq) {
                m[hq] = -INFINITY;
                lsum[hq] = 0.0f;
                acc[hq] = 0.0f;
            }
            for (int k0 = kb; k0 < ke; k0 += 256) {
                const int kn = sycl::min(256, ke - k0);
                for (int kk = sgid; kk < kn; kk += 16) {
                    const int key = sl ? sl[k0 + kk] : k0 + kk;
                    const sycl::half * kr = Kc + ((size_t) key * NKV + kvh) * 256 + lane * 16;
                    const sycl::vec<sycl::half, 8> a0 = *(const sycl::vec<sycl::half, 8> *) kr, a1 = *(const sycl::vec<sycl::half, 8> *) (kr + 8);
                    float kv[16];
                    for (int e = 0; e < 8; ++e) {
                        kv[e] = (float) a0[e];
                        kv[8 + e] = (float) a1[e];
                    }
                    for (int hq = 0; hq < G; ++hq) {
                        float d = 0.0f;
                        for (int e = 0; e < 16; ++e) d += qs[hq * 256 + lane * 16 + e] * kv[e];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        if (lane == 0) ps[hq * 256 + kk] = d;
                    }
                }
                sycl::group_barrier(it.get_group());
                float corr[G];
                for (int hq = 0; hq < G; ++hq) {
                    const float sc = l < kn ? ps[hq * 256 + l] : -INFINITY;
                    const float cm = sycl::reduce_over_group(it.get_group(), sc, sycl::maximum<float>());
                    const float mn = sycl::fmax(m[hq], cm);
                    const float p = l < kn ? sycl::exp(sc - mn) : 0.0f;
                    const float su = sycl::reduce_over_group(it.get_group(), p, sycl::plus<float>());
                    corr[hq] = sycl::exp(m[hq] - mn);
                    lsum[hq] = lsum[hq] * corr[hq] + su;
                    m[hq] = mn;
                    sycl::group_barrier(it.get_group());
                    ps[hq * 256 + l] = p;
                }
                sycl::group_barrier(it.get_group());
                float a[G] = {};
                for (int kk = 0; kk < kn; ++kk) {
                    const int key = sl ? sl[k0 + kk] : k0 + kk;
                    const float v = (float) Vc[((size_t) key * NKV + kvh) * 256 + l];
                    for (int hq = 0; hq < G; ++hq) a[hq] += ps[hq * 256 + kk] * v;
                }
                for (int hq = 0; hq < G; ++hq) acc[hq] = acc[hq] * corr[hq] + a[hq];
                sycl::group_barrier(it.get_group());
            }
            for (int hq = 0; hq < G; ++hq) {
                pp[hq * 258 + l] = acc[hq];
                if (l == 0) {
                    pp[hq * 258 + 256] = m[hq];
                    pp[hq * 258 + 257] = lsum[hq];
                }
            }
        });
    });
}

// combine the chunks, * sigmoid(gate), and the int8 copy of the [16 x 256] result for wo (8 blocks a head)
void k_fattcomb(sycl::queue & q, int T, const int * posd, const float * qf, const int32_t * sel, const int32_t * seln, int LM,
                const float * part, int8_t * aq, float * ad, float * as, int NKV) {
    constexpr int G = 8;
    const int NH = NKV * G, VD = NH * 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> red(32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NH * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), l = (int) it.get_local_id(0), t = gi / NH, hh = gi % NH, kvh = hh / G, hq = hh % G;
            const int pos0 = posd[0];
            const int nmax = sel ? LM : pos0 + T;
            const int ck = fck(nmax);
            const int n = sel ? seln[t] : pos0 + t + 1, nc = (n + ck - 1) / ck;
            const float * pb = part + (((size_t) t * NKV + kvh) * FMAXC) * G * 258;
            float M = -INFINITY;
            for (int c = 0; c < nc; ++c) M = sycl::fmax(M, pb[((size_t) c * G + hq) * 258 + 256]);
            float num = 0.0f, den = 0.0f;
            for (int c = 0; c < nc; ++c) {
                const float * pc = pb + ((size_t) c * G + hq) * 258;
                const float w = sycl::exp(pc[256] - M);
                num += w * pc[l];
                den += w * pc[257];
            }
            const float gt = qf[(size_t) t * NH * 512 + (size_t) hh * 512 + 256 + l];
            const float v = num / den / (1.0f + sycl::exp(-gt));
            const float am = sycl::reduce_over_group(sg, sycl::fabs(v), sycl::maximum<float>());
            const float su = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            const int sgid = (int) sg.get_group_id()[0];
            if (sg.get_local_id()[0] == 0) {
                red[2 * sgid] = am;
                red[2 * sgid + 1] = su;
            }
            sycl::group_barrier(it.get_group());
            const int b = l / 32, p0 = 2 * b, p1 = 2 * b + 1;
            const float bm = sycl::fmax(red[2 * p0], red[2 * p1]);
            const float dd = bm / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
            aq[(size_t) t * VD + (size_t) hh * 256 + l] = (int8_t) sycl::round(v * id);
            if ((l & 31) == 0) {
                ad[t * (VD / 32) + hh * 8 + b] = dd;
                as[t * (VD / 32) + hh * 8 + b] = red[2 * p0 + 1] + red[2 * p1 + 1];
            }
        });
    });
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

constexpr int NUF = 8;   // experts a token
constexpr int LGS = 260; // router row: 256 expert logits, the shared expert's gate logit

struct ExpPtrs {
    const int32_t * cmap;           // slot per expert, -1: not cached
    const uint8_t * const * hp;     // per expert: gate, up, down in pinned host memory
    uint32_t * cnt;                 // usage counts
    const uint8_t * cache;          // the layer's cache (slots [0, S1))
    size_t g, u, total;             // matrix sizes in a slot
    int force_slots;                // > 0 (timing experiments only): every expert read from slot e % force_slots
    uint32_t * miss = nullptr;      // optional: [0] lookups, [1] misses
    const uint8_t * cache2 = nullptr;  // slots [S1, ...): the lendable region
    int S1 = 1 << 30;
};

// per token: softmax, top 8 (renormalised), each pair's weight pointers (cache or host), the shared expert's gate
void k_ftopk(sycl::queue & q, int T, const float * lg, int32_t * ids, float * wts, const uint8_t ** pg, const uint8_t ** pu,
             const uint8_t ** pd, float * sgate, const ExpPtrs E) {
    constexpr int NE = 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> p(NE, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NE, NE), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0), e = (int) it.get_local_id(0);
            const float v = lg[(size_t) t * LGS + e];
            const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
            const float ex = sycl::exp(v - mx);
            const float sum = sycl::reduce_over_group(grp, ex, sycl::plus<float>());
            p[e] = ex / sum;
            sycl::group_barrier(grp);
            float tot = 0.0f, mine_w = 0.0f;
            int mine_id = 0;
            for (int k = 0; k < NUF; ++k) {
                const float mine = p[e];
                const float best = sycl::reduce_over_group(grp, mine, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(grp, mine == best ? e : 1 << 30, sycl::minimum<int>());
                if (e == k) {
                    mine_w = best;
                    mine_id = idx;
                }
                tot += best;
                sycl::group_barrier(grp);
                if (e == idx) p[e] = -1.0f;
                sycl::group_barrier(grp);
            }
            if (e < NUF) {
                const int i = t * NUF + e, ex_id = mine_id;
                ids[i] = ex_id;
                wts[i] = mine_w / tot;
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> a(E.cnt[ex_id]);
                a.fetch_add(1u);
                const int sl = E.force_slots > 0 ? ex_id % E.force_slots : E.cmap[ex_id];
                if (E.miss) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> m0(E.miss[0]), m1(E.miss[1]);
                    m0.fetch_add(1u);
                    if (sl < 0) m1.fetch_add(1u);
                }
                if (sl >= 0) {
                    const uint8_t * g = sl < E.S1 ? E.cache + (size_t) sl * E.total : E.cache2 + (size_t) (sl - E.S1) * E.total;
                    pg[i] = g;
                    pu[i] = g + E.g;
                    pd[i] = g + E.g + E.u;
                } else {
                    pg[i] = E.hp[3 * ex_id];
                    pu[i] = E.hp[3 * ex_id + 1];
                    pd[i] = E.hp[3 * ex_id + 2];
                }
            }
            if (e == 0) sgate[t] = 1.0f / (1.0f + sycl::exp(-lg[(size_t) t * LGS + NE]));
        });
    });
}

// developer aid: the top 12 of each token's router logits
void k_top12(sycl::queue & q, int T, const float * lg, int32_t * ids) {
    constexpr int NE = 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> p(NE, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * NE, NE), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int t = (int) it.get_group(0), e = (int) it.get_local_id(0);
            p[e] = lg[(size_t) t * LGS + e];
            sycl::group_barrier(grp);
            for (int k = 0; k < 12; ++k) {
                const float mine = p[e];
                const float best = sycl::reduce_over_group(grp, mine, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(grp, mine == best ? e : 1 << 30, sycl::minimum<int>());
                if (e == 0) ids[t * 12 + k] = idx;
                sycl::group_barrier(grp);
                if (e == idx) p[e] = -INFINITY;
                sycl::group_barrier(grp);
            }
        });
    });
}

struct DCache {
    int32_t * cmap;                 // slot per expert, -1: not cached
    int32_t * slote;                // expert per slot, -1: empty
    float * score;                  // decayed use counts
    const uint8_t * const * hp;     // per expert: gate, up, down in pinned host memory
    uint8_t * cache;                // the layer's cache
    size_t g, u, d, total;          // matrix sizes in a slot
    int S;                          // slots
    float decay;                    // a token
    int32_t * jobs;                 // (expert, slot) copies for k_fill, [0]: count, then pairs
    const uint8_t ** csrc = nullptr;  // fused copies instead (k_fgu4): per pair, the host gate, up, down of an expert
                                      // admitted this step (its slot is pg / pu / pd), else null
    uint8_t * cache2 = nullptr;       // slots [S1, S): the lendable region
    int S1 = 1 << 30;
    uint32_t * stat = nullptr;        // Q4_KPROF: [0] distinct experts used, [1] misses (device counters)
    // CPU mode (CpuMoe): the batch's missing experts are computed by the CPU, not read over PCIe. cpuj (pinned host):
    // [0] count n, [1 + j] expert j, floats at [1 + CPUJ_MAX + j * FT + t] its weight for token t; the activations
    // xq / xd / xs (T tokens, D values) copied to cxq / cxd / cxs. The cache admits the misses as usual, filled later
    // (k_fill on the second queue) from the per-layer job list in jobs.
    int32_t * cpuj = nullptr;
    const float * xf = nullptr;  // the experts' input [T][D]
    float * cxf = nullptr;       // its host copy
    int D = 0;
    int defer = 0;       // CPU mode: the CPU computes every miss; the admitted ones are copied in afterwards (copy engine)
    int nadm = 1 << 20;  // CPU mode: the most misses a pass admits (read over PCIe by the GPU, cached); the rest the CPU computes
    int seq = 0;  // written to cpuj[CPUJ_INTS] (system scope) once the list and activations are in host memory
    int forcehit = 0;                 // timing experiments only (Q4_DC_FORCEHIT, wrong output): expert m read from slot m % S
    uint8_t * slot(int sl) const { return sl < S1 ? cache + (size_t) sl * total : cache2 + (size_t) (sl - S1) * total; }
};

constexpr int CPUJ_MAX = 32;  // FT * NUF: the most distinct experts a pass can miss
constexpr int CPUJ_INTS = 1 + CPUJ_MAX + CPUJ_MAX * FT;

// per token: softmax, top 8 (renormalised), the shared expert's gate; then the cache: decayed scores, every selected
// expert not cached admitted into the slot of the lowest-scored expert this batch does not use (copy jobs for
// k_fill), and each pair's weight pointers (all in the cache unless every slot is in use). One work-group of 256.
void k_ftopk2(sycl::queue & q, int T, const float * lg, int32_t * ids, float * wts, const uint8_t ** pg, const uint8_t ** pu,
              const uint8_t ** pd, float * sgate, const DCache C) {
    constexpr int NE = 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> p(NE, cgh), scs(NE, cgh);
        sycl::local_accessor<int, 1> cm(NE, cgh), se(NE, cgh), used(NE, cgh), prot(NE, cgh), sid(FT * NUF, cgh), nj(1, cgh);
        cgh.parallel_for(sycl::nd_range<1>(NE, NE), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int e = (int) it.get_local_id(0);
            cm[e] = C.cmap[e];
            se[e] = e < C.S ? C.slote[e] : -1;
            used[e] = 0;
            prot[e] = 0;
            if (e == 0) nj[0] = 0;
            for (int t = 0; t < T; ++t) {
                const float v = lg[(size_t) t * LGS + e];
                const float mx = sycl::reduce_over_group(grp, v, sycl::maximum<float>());
                const float ex = sycl::exp(v - mx);
                const float sum = sycl::reduce_over_group(grp, ex, sycl::plus<float>());
                p[e] = ex / sum;
                sycl::group_barrier(grp);
                float tot = 0.0f, mine_w = 0.0f;
                int mine_id = 0;
                for (int k = 0; k < NUF; ++k) {
                    const float mine = p[e];
                    const float best = sycl::reduce_over_group(grp, mine, sycl::maximum<float>());
                    const int idx = sycl::reduce_over_group(grp, mine == best ? e : 1 << 30, sycl::minimum<int>());
                    if (e == k) {
                        mine_w = best;
                        mine_id = idx;
                    }
                    tot += best;
                    sycl::group_barrier(grp);
                    if (e == idx) p[e] = -1.0f;
                    sycl::group_barrier(grp);
                }
                if (e < NUF) {
                    ids[t * NUF + e] = mine_id;
                    wts[t * NUF + e] = mine_w / tot;
                    sid[t * NUF + e] = mine_id;
                    used[mine_id] += 1;  // distinct within a token; tokens in turn
                }
                if (e == 0) sgate[t] = 1.0f / (1.0f + sycl::exp(-lg[(size_t) t * LGS + NE]));
                sycl::group_barrier(grp);
            }
            float dec = 1.0f;
            for (int t = 0; t < T; ++t) dec *= C.decay;
            const float sc = C.score[e] * dec + (float) used[e];
            C.score[e] = sc;
            scs[e] = sc;
            sycl::group_barrier(grp);
            for (int i = 0; i < T * NUF; ++i) {
                const int m = sid[i];
                if (cm[m] >= 0) continue;  // uniform: local memory after a barrier
                float key = INFINITY;
                if (e < C.S && !prot[e]) {
                    const int old = se[e];
                    key = old < 0 ? -1.0f : used[old] ? INFINITY : scs[old];
                }
                const float best = sycl::reduce_over_group(grp, key, sycl::minimum<float>());
                const int v = sycl::reduce_over_group(grp, key == best && best < INFINITY ? e : 1 << 30, sycl::minimum<int>());
                if (v < C.S && e == 0) {
                    const int old = se[v];
                    if (old >= 0) cm[old] = -1;
                    se[v] = m;
                    cm[m] = v;
                    prot[v] = 1;
                    const int j = nj[0]++;
                    C.jobs[1 + 2 * j] = m;
                    C.jobs[2 + 2 * j] = v;
                }
                sycl::group_barrier(grp);
            }
            C.cmap[e] = cm[e];
            if (e < C.S) C.slote[e] = se[e];
            if (e == 0) C.jobs[0] = nj[0];
            if (e < T * NUF) {
                const int m = sid[e], sl = cm[m];
                if (sl >= 0) {
                    const uint8_t * g = C.slot(sl);
                    pg[e] = g;
                    pu[e] = g + C.g;
                    pd[e] = g + C.g + C.u;
                } else {
                    pg[e] = C.hp[3 * m];
                    pu[e] = C.hp[3 * m + 1];
                    pd[e] = C.hp[3 * m + 2];
                }
            }
        });
    });
}

// the copy jobs of k_ftopk2: experts from pinned host memory (zero-copy reads) into their cache slots, 16 bytes a
// work-item
// bytes [o0, o1) of each expert (gate | up | down)
sycl::event k_fill(sycl::queue & q, const DCache C, int T, uint32_t * stats, size_t o0, size_t o1) {
    static const int Gs = getenv("Q4_FILLG") ? atoi(getenv("Q4_FILLG")) : 64;
    const int G = Gs;
    return q.parallel_for(sycl::nd_range<1>((size_t) G * 256, 256), [=](sycl::nd_item<1> it) {
        const int n = C.jobs[0];
        if (stats && it.get_global_id(0) == 0) {
            stats[0] += (uint32_t) (T * NUF);
            stats[1] += (uint32_t) n;
        }
        if (n == 0) return;
        const size_t U = (o1 - o0) / 16;
        for (size_t idx = it.get_global_id(0); idx < (size_t) n * U; idx += (size_t) G * 256) {
            const int j = (int) (idx / U);
            const size_t o = o0 + (idx % U) * 16;
            const int m = C.jobs[1 + 2 * j], v = C.jobs[2 + 2 * j];
            const uint8_t * src = o < C.g ? C.hp[3 * m] + o : o < C.g + C.u ? C.hp[3 * m + 1] + (o - C.g) : C.hp[3 * m + 2] + (o - C.g - C.u);
            *(sycl::uint4 *) (C.slot(v) + o) = *(const sycl::uint4 *) src;
        }
    });
}

struct TopkSlm {
    float * p, * scs;
    int * cm, * se, * used, * prot, * sid, * nj;
    float * wsel = nullptr;  // [FT * NUF] each selection's weight (unique mode)
    int * ml = nullptr;      // [FT * NUF] the missing experts
    int * upos = nullptr, * ul = nullptr;  // [256] unique index of a selected expert, [FT * NUF] expert of a unique index
};

// unique mode of topk_body: the batch's distinct experts u < nu (one decode serves every token), uw[u * FT + t] the
// weight of expert u for token t (0: not selected), pointers / copy sources per u
struct UOut {
    float * uw = nullptr;
    int32_t * nu = nullptr;
};

struct TopkPre {  // thread e's cache map, slot and score entries, loaded at the kernel's start (latency hidden)
    int cm = 0, se = -1;
    float sc = 0.0f;
    bool on = false;
};

// the selection and cache part of k_ftopk2 for one work-group of 256 (router logits lg read with device atomics when
// coherent: written by other work-groups of the same launch)
inline void topk_body(const sycl::nd_item<1> & it, int T, const float * lg, bool coherent, int32_t * ids, float * wts, const uint8_t ** pg,
                      const uint8_t ** pu, const uint8_t ** pd, float * sgate, const DCache & C, const TopkSlm & S, const UOut U = UOut{},
                      const TopkPre pre = TopkPre{}) {
    constexpr int NE = 256;
    const auto grp = it.get_group();
    const int e = (int) it.get_local_id(0);
    // plain loads also when other work-groups wrote lg (coherent): after the caller's acquire fence, and this
    // work-group never read those lines before (atomic loads one by one were ~15 us a token)
    auto ld = [&](size_t i) {
        if (!coherent) return lg[i];
        sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> a(*const_cast<float *>(lg + i));
        return a.load();
    };
    S.cm[e] = pre.on ? pre.cm : C.cmap[e];
    S.se[e] = pre.on ? pre.se : e < C.S ? C.slote[e] : -1;
    S.used[e] = 0;
    S.prot[e] = 0;
    if (e == 0) S.nj[0] = 0;
    sycl::group_barrier(grp);
    const auto sg = it.get_sub_group();
    if ((int) sg.get_group_id()[0] < T) {
        // a sub-group per token: lane l holds experts 16 l .. 16 l + 15; softmax, then the top 8 by 8 rounds of a
        // sub-group argmax (ties: the lower index, as the iterated argmax), weights renormalised over the 8 in that order
        const int lane = (int) sg.get_local_id()[0];
        for (int t = (int) sg.get_group_id()[0]; t == (int) sg.get_group_id()[0]; ++t) {
            float pv[16];
            float mx = -INFINITY;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                pv[k] = ld((size_t) t * LGS + lane * 16 + k);
                mx = sycl::fmax(mx, pv[k]);
            }
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
            float su = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                pv[k] = sycl::exp(pv[k] - mx);
                su += pv[k];
            }
            su = sycl::reduce_over_group(sg, su, sycl::plus<float>());
#pragma unroll
            for (int k = 0; k < 16; ++k) pv[k] /= su;
            float wsel[NUF];
            int isel[NUF];
            float tot = 0.0f;
            for (int k = 0; k < NUF; ++k) {
                float lv = -1.0f;
                int li = 0;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    if (pv[j] > lv) {
                        lv = pv[j];
                        li = j;
                    }
                const float best = sycl::reduce_over_group(sg, lv, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(sg, lv == best ? lane * 16 + li : 1 << 30, sycl::minimum<int>());
                if (idx / 16 == lane)
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        if (j == idx % 16) pv[j] = -2.0f;  // taken
                wsel[k] = best;
                isel[k] = idx;
                tot += best;
            }
            if (lane < NUF) {
                float w = 0.0f;
                int id = 0;
#pragma unroll
                for (int k = 0; k < NUF; ++k)
                    if (k == lane) {
                        w = wsel[k];
                        id = isel[k];
                    }
                ids[t * NUF + lane] = id;
                wts[t * NUF + lane] = w / tot;
                if (U.uw) S.wsel[t * NUF + lane] = w / tot;
                S.sid[t * NUF + lane] = id;
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> au(S.used[id]);
                au.fetch_add(1);  // distinct within a token; tokens side by side
            }
            if (lane == 0) sgate[t] = 1.0f / (1.0f + sycl::exp(-ld((size_t) t * LGS + NE)));
        }
    }
    sycl::group_barrier(grp);
    float dec = 1.0f;
    for (int t = 0; t < T; ++t) dec *= C.decay;
    const float sc = (pre.on ? pre.sc : C.score[e]) * dec + (float) S.used[e];
    C.score[e] = sc;
    S.scs[e] = sc;
    sycl::group_barrier(grp);
    bool missd = false;
    {
        // admissions in one pass: the k-th missing expert (index order) into the slot of the k-th lowest key (empty
        // slots first, then the lowest scores; slots holding an expert this batch uses are not candidates)
        const bool miss = S.used[e] > 0 && S.cm[e] < 0 && !C.forcehit;
        missd = miss;
        const int nmiss = sycl::reduce_over_group(grp, miss ? 1 : 0, sycl::plus<int>());
        if (C.cpuj) {  // CPU mode: the misses by score, highest first (the cache admits the first nadm); listed in
                       // index order first, then each ranked among the misses only (was a loop over all 256)
            const int mi = sycl::exclusive_scan_over_group(grp, miss ? 1 : 0, sycl::plus<int>());
            if (miss) S.ul[mi] = e;
            sycl::group_barrier(grp);
            if (miss) {
                int mr = 0;
                const float sc = S.scs[e];
                for (int j = 0; j < nmiss; ++j) {
                    const int o = S.ul[j];
                    const float so = S.scs[o];
                    mr += so > sc || (so == sc && o < e);
                }
                S.ml[mr] = e;
            }
        } else {
            const int mi = sycl::exclusive_scan_over_group(grp, miss ? 1 : 0, sycl::plus<int>());
            if (miss) S.ml[mi] = e;
        }
        const int nadm = C.cpuj ? sycl::min(nmiss, C.nadm) : nmiss;
        float key = INFINITY;
        if (e < C.S) {
            const int old = S.se[e];
            key = old < 0 ? -1.0f : S.used[old] ? INFINITY : S.scs[old];
        }
        S.p[e] = key;
        const int ncand = sycl::reduce_over_group(grp, key < INFINITY ? 1 : 0, sycl::plus<int>());
        sycl::group_barrier(grp);
        if (nadm > 0 && key < INFINITY) {  // nadm uniform
            int rk = 0;
            for (int j = 0; j < C.S; ++j) {
                const float kj = S.p[j];
                rk += kj < key || (kj == key && j < e);
            }
            if (rk < nadm) {
                const int m = S.ml[rk], old = S.se[e];
                if (old >= 0) S.cm[old] = -1;  // distinct slots hold distinct experts, none of them missing
                S.se[e] = m;
                S.cm[m] = e;
                S.prot[e] = 1;
                C.jobs[1 + 2 * rk] = m;
                C.jobs[2 + 2 * rk] = e;
            }
        }
        if (e == 0) S.nj[0] = sycl::min(nadm, ncand);
        if (C.stat) {
            const int nused = sycl::reduce_over_group(grp, S.used[e] > 0 ? 1 : 0, sycl::plus<int>());
            if (e == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> a0(C.stat[0]), a1(C.stat[1]);
                a0.fetch_add((uint32_t) nused);
                a1.fetch_add((uint32_t) nmiss);
            }
        }
        sycl::group_barrier(grp);
    }
    C.cmap[e] = S.cm[e];
    if (e < C.S) C.slote[e] = S.se[e];
    if (e == 0) C.jobs[0] = S.nj[0];
    int nu = T * NUF;
    if (U.uw) {  // the distinct experts in index order (CPU mode: the cached ones; the missing ones to the CPU's list)
        const bool cpu = C.cpuj != nullptr;
        const int fc = cpu && S.used[e] > 0 && missd && (C.defer || S.cm[e] < 0) ? 1 : 0;  // missing (and not read in by the GPU)
        const int f = S.used[e] > 0 && !fc ? 1 : 0;
        const int pos = sycl::exclusive_scan_over_group(grp, f, sycl::plus<int>());
        nu = sycl::reduce_over_group(grp, f, sycl::plus<int>());
        if (f) {
            S.upos[e] = pos;
            S.ul[pos] = e;
        }
        float * cw = cpu ? (float *) (C.cpuj + 1 + CPUJ_MAX) : nullptr;
        if (cpu) {
            const int posc = sycl::exclusive_scan_over_group(grp, fc, sycl::plus<int>());
            const int nc = sycl::reduce_over_group(grp, fc, sycl::plus<int>());
            if (fc) {
                S.upos[e] = -1 - posc;
                C.cpuj[1 + posc] = e;
            }
            if (e < CPUJ_MAX * FT) cw[e] = 0.0f;
            if (e == 0) C.cpuj[0] = nc;
        }
        if (e < FT * NUF * FT / 2) {
            U.uw[2 * e] = 0.0f;
            U.uw[2 * e + 1] = 0.0f;
        }
        if (e == 0) U.nu[0] = nu;
        sycl::group_barrier(grp);
        if (e < T * NUF) {
            const int up = S.upos[S.sid[e]];
            if (up >= 0) U.uw[up * FT + e / NUF] = S.wsel[e];
            else cw[(-1 - up) * FT + e / NUF] = S.wsel[e];
        }
        if (cpu) {  // the sequence number the host spins on (the activations went to host memory at the kernel's start)
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            sycl::group_barrier(grp);
            if (e == 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system> a(C.cpuj[CPUJ_INTS]);
                a.store(C.seq);
            }
        }
    }
    if (e < nu) {
        const int m = U.uw ? S.ul[e] : S.sid[e], sl = C.forcehit ? m % C.S : S.cm[m];
        bool fresh = false;
        if (sl >= 0) {
            const uint8_t * g = C.slot(sl);
            pg[e] = g;
            pu[e] = g + C.g;
            pd[e] = g + C.g + C.u;
            fresh = S.prot[sl] != 0;
        } else {
            pg[e] = C.hp[3 * m];
            pu[e] = C.hp[3 * m + 1];
            pd[e] = C.hp[3 * m + 2];
        }
        if (C.csrc)
            for (int k = 0; k < 3; ++k) C.csrc[3 * e + k] = fresh ? C.hp[3 * m + k] : nullptr;
    }
}

// router (256 expert rows F32 + the shared expert's gate row, 4 sub-groups a row) and, in the last work-group to
// finish, the top-k / cache selection of topk_body
template <int NT>
sycl::event k_router_topk(sycl::queue & q, int T, const float * x, int ldx, const Wt & gi, const Wt & gsh, float * lg, int32_t * ids, float * wts,
                   const uint8_t ** pg, const uint8_t ** pu, const uint8_t ** pd, float * sgate, const DCache C, uint32_t * counter,
                   const UOut U = UOut{}) {
    constexpr int NE = 256, KS = 4, RPG = 16 / KS;
    constexpr int ROWS = NE + 1, GROUPS = (ROWS + RPG - 1) / RPG;
    const uint8_t * wp = gi.p, * sp = gsh.p;
    const size_t rb = gi.row_bytes;
    const int cols = (int) gi.ne[0];
    if (gi.ktype != q::F32 || gsh.ktype != q::F32 || gi.ne[1] != NE) throw std::runtime_error("qwen4 fused: router format");
    // the tail reads the other work-groups' logits with plain loads after its acquire fence (Q4_ATOMIC_LG: one atomic
    // load each, 0.11 ms a 2-token check slower)
    static const bool cohs = getenv("Q4_ATOMIC_LG") != nullptr;
    const bool coh = cohs;
    static const bool preoff_s = getenv("Q4_NO_TPRE") != nullptr;
    const bool preoff = preoff_s;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> part(16 * NT, cgh), p(NE, cgh), scs(NE, cgh);
        sycl::local_accessor<int, 1> cm(NE, cgh), se(NE, cgh), used(NE, cgh), prot(NE, cgh), sid(FT * NUF, cgh), nj(1, cgh), last(1, cgh);
        sycl::local_accessor<float, 1> wsel(FT * NUF, cgh);
        sycl::local_accessor<int, 1> upos(NE, cgh), ul(FT * NUF, cgh), ml(FT * NUF, cgh);
        sycl::local_accessor<sycl::float4, 1> xs4(NT * 2048 / 4, cgh);  // the tokens' input, read once a work-group
        cgh.parallel_for(sycl::nd_range<1>((size_t) GROUPS * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], rl = sgid / KS, ks = sgid % KS, lane = (int) sg.get_local_id()[0];
            const int r = (int) it.get_group(0) * RPG + rl;
            const bool slx = cols == 2048;
            TopkPre pre;  // every work-group (the last one runs the tail): the loads overlap the matrix-vector work
            if (!preoff) {
                const int e = (int) it.get_local_id(0);
                pre.cm = C.cmap[e];
                pre.se = e < C.S ? C.slote[e] : -1;
                pre.sc = C.score[e];
                pre.on = true;
            }
            if (slx) {
                for (int i = (int) it.get_local_id(0); i < T * 512; i += 256)
                    xs4[i] = *(const sycl::float4 *) (x + (size_t) (i / 512) * ldx + (i % 512) * 4);
                sycl::group_barrier(it.get_group());
            }
            if (C.cpuj && it.get_group(0) == 0) {  // CPU mode: the activations into pinned host memory, early (the writes
                                                   // cross PCIe while the router runs; the tail's fence then finds them done)
                const int nx = T * C.D / 4;
                for (int i = (int) it.get_local_id(0); i < nx; i += 256) ((sycl::float4 *) C.cxf)[i] = ((const sycl::float4 *) C.xf)[i];
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            }
            float acc[NT] = {};
            if (r < ROWS) {
                const uint8_t * row = r < NE ? wp + (size_t) r * rb : sp;
                for (int c = (ks * SG + lane) * 4; c < cols; c += SG * KS * 4) {
                    const sycl::float4 w = *(const sycl::float4 *) (row + (size_t) c * 4);
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (NT == 1 || t < T) {
                            const sycl::float4 xv = slx ? xs4[t * 512 + c / 4] : *(const sycl::float4 *) (x + (size_t) t * ldx + c);
                            acc[t] += w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2] + w[3] * xv[3];
                        }
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                if (lane == 0) part[sgid * NT + t] = v;
            }
            sycl::group_barrier(it.get_group());
            if (r < ROWS && ks == 0 && lane < NT && (NT == 1 || lane < T)) {
                float v = 0.0f;
                for (int k = 0; k < KS; ++k) v += part[(sgid + k) * NT + lane];
                sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> a(lg[(size_t) lane * LGS + r]);
                a.store(v);
            }
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device> cnt(*counter);
                last[0] = cnt.fetch_add(1u) == (uint32_t) GROUPS - 1;
            }
            sycl::group_barrier(it.get_group());
            if (!last[0]) return;  // uniform
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
            if (it.get_local_id(0) == 0) *counter = 0u;
            const TopkSlm S{&p[0], &scs[0], &cm[0], &se[0], &used[0], &prot[0], &sid[0], &nj[0], &wsel[0], &ml[0], &upos[0], &ul[0]};
            topk_body(it, T, lg, coh, ids, wts, pg, pu, pd, sgate, C, S, U, pre);
        });
    });
}

// the byte ranges of rows [r0, r0 + nr) of a repacked expert matrix (exp_row's planes): copied 4 bytes a work-item
template <uint32_t F>
inline void exp_copy_rows(const uint8_t * src, uint8_t * dst, int r0, int nr, int rows_e, int cols, int l, int nwi, size_t rb = 0) {
    const size_t nb = cols / 32, nsb = cols / 256;
    size_t off[3] = {}, str[3] = {};
    int np = 0;
    if constexpr (F == q::Q4_K || F == q::Q5_K || F == q::Q6_K) {  // raw rows, rb bytes each (a multiple of 4)
        off[0] = 0, str[0] = rb, np = 1;
    } else if constexpr (F == IQ3_XXSR) {
        off[0] = 0, str[0] = nb * 8, off[1] = (size_t) rows_e * nb * 8, str[1] = nb * 4, off[2] = (size_t) rows_e * nb * 12, str[2] = nsb * 2, np = 3;
    } else if constexpr (F == IQ3_SR) {
        off[0] = 0, str[0] = nb * 8, off[1] = (size_t) rows_e * nb * 8, str[1] = nb * 4, off[2] = (size_t) rows_e * nb * 12, str[2] = nsb * 14, np = 3;
    } else if constexpr (F == IQ4_XSR) {
        off[0] = 0, str[0] = nb * 16, off[1] = (size_t) rows_e * nb * 16, str[1] = nsb * 8, np = 2;
    } else if constexpr (F == Q4_KE) {
        off[0] = 0, str[0] = nb * 16, off[1] = (size_t) rows_e * nb * 16, str[1] = nsb * 16, np = 2;
    } else if constexpr (F == Q5_KE) {
        off[0] = 0, str[0] = nb * 16, off[1] = (size_t) rows_e * nb * 16, str[1] = nb * 4, off[2] = (size_t) rows_e * nb * 20, str[2] = nsb * 16, np = 3;
    } else if constexpr (F == Q6_KE) {
        off[0] = 0, str[0] = nsb * 128, off[1] = (size_t) rows_e * nsb * 128, str[1] = nsb * 64, off[2] = (size_t) rows_e * nsb * 192, str[2] = nsb * 18, np = 3;
    }
    for (int k = 0; k < np; ++k) {
        const size_t o = off[k] + (size_t) r0 * str[k], nbytes = (size_t) nr * str[k];
        if ((o | nbytes) % 16 == 0) {  // 16-byte reads (host memory over PCIe: 4-byte reads ran at ~8 GB/s)
            const sycl::uint4 * s16 = (const sycl::uint4 *) (src + o);
            sycl::uint4 * d16 = (sycl::uint4 *) (dst + o);
            for (size_t i = l; i < nbytes / 16; i += nwi) d16[i] = s16[i];
        } else {
            const uint32_t * s4 = (const uint32_t *) (src + o);
            uint32_t * d4 = (uint32_t *) (dst + o);
            for (size_t i = l; i < nbytes / 4; i += nwi) d4[i] = s4[i];
        }
    }
}

// gate-up of the routed pairs (work-group per (pair, 32 rows), sub-group per 2 rows), the shared expert's, and the
// down matrices of the experts admitted this step (NDC work-groups a pair, copied while the gate-up runs); a pair
// admitted this step copies its gate / up rows from host memory into its slot first
template <uint32_t F, uint32_t FS, bool HOSTREAD = false, bool CBX = false>
void k_fgu4(sycl::queue & q, int T, int FF, int D, const uint8_t * const * pg, const uint8_t * const * pu, const uint8_t * const * pd,
            const uint8_t * const * csrc, size_t dbytes, size_t rb, const Wt wg, const Wt wu, const int8_t * xq, const float * xd,
            const float * xs, int8_t * aq, float * ad, float * as, int8_t * sq, float * sd, float * ss) {
    constexpr bool cbk = F == q::IQ3_XXS || F == q::IQ3_S || F == IQ3_XXSR || F == IQ3_SR;
    constexpr int NDC = 8;
    const int nrb = FF / 32, nb = D / 32, nrout = T * NUF * nrb, nsh = T * nrb, ndc = T * NUF * NDC;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(CBX ? cbx_words<F>() : cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> sa(32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (nrout + nsh + ndc) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gi0 = (int) it.get_group(0), l = (int) it.get_local_id(0);
            if (gi0 >= nrout + nsh) {  // down matrix copies
                const int c = gi0 - nrout - nsh, p = c / NDC, part = c % NDC;
                const uint8_t * src = csrc ? csrc[3 * p + 2] : nullptr;
                if (!src) return;
                const size_t n16 = dbytes / 16, b0 = n16 * part / NDC, b1 = n16 * (part + 1) / NDC;
                const sycl::uint4 * s4 = (const sycl::uint4 *) src;
                sycl::uint4 * d4 = (sycl::uint4 *) pd[p];
                for (size_t i = b0 + l; i < b1; i += 256) d4[i] = s4[i];
                return;
            }
            const bool shared = gi0 >= nrout;
            const int gi = shared ? gi0 - nrout : gi0;
            const int p = gi / nrb, rbk = gi % nrb, t = shared ? p : p / NUF;
            Cb cb{nullptr, nullptr};
            if (!shared) {
                if (csrc && csrc[3 * p]) {  // admitted this step: this work-group's gate / up rows into the slot
                    exp_copy_rows<F>(csrc[3 * p], (uint8_t *) pg[p], rbk * 32, 32, FF, D, l, 256, rb);
                    exp_copy_rows<F>(csrc[3 * p + 1], (uint8_t *) pu[p], rbk * 32, 32, FF, D, l, 256, rb);
                }
                if constexpr (CBX && (F == IQ3_XXSR || F == IQ3_SR)) cb = stage_cbs<F>(it, &gcb[0]);  // signed codebook
                else cb = stage_cb<F>(it, &gcb[0]);  // a work-group barrier also when no codebook
                if constexpr (!cbk) sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            const int8_t * xqt = xq + (size_t) t * D;
            const float * xdt = xd + (size_t) t * nb, * xst = xs + (size_t) t * nb;
            for (int e = 0; e < 2; ++e) {
                const int rl = sgid * 2 + e, r = rbk * 32 + rl;
                float ag = 0.0f, au = 0.0f;
                if (shared) {
                    const RowRef rg_{wg.p + (size_t) r * wg.row_bytes, wg.aux ? wg.aux + (size_t) r * wg.arb : nullptr,
                                     wg.aux2 ? wg.aux2 + (size_t) r * wg.arb2 : nullptr};
                    const RowRef ru{wu.p + (size_t) r * wu.row_bytes, wu.aux ? wu.aux + (size_t) r * wu.arb : nullptr,
                                    wu.aux2 ? wu.aux2 + (size_t) r * wu.arb2 : nullptr};
                    const Cb nocb{nullptr, nullptr};
                    for (int ib = lane; ib < nb; ib += SG) {
                        const BlkW bg = load_blk<FS>(rg_, ib, nocb);
                        const BlkW bu = load_blk<FS>(ru, ib, nocb);
                        ag += blk_dot(bg, xqt + 32 * ib, xdt[ib], xst[ib]);
                        au += blk_dot(bu, xqt + 32 * ib, xdt[ib], xst[ib]);
                    }
                } else {
                    const bool fromhost = HOSTREAD && csrc && csrc[3 * p];
                    const RowRef rg_ = exp_row<F>(fromhost ? csrc[3 * p] : pg[p], r, FF, D, rb), ru = exp_row<F>(fromhost ? csrc[3 * p + 1] : pu[p], r, FF, D, rb);
                    for (int ib = lane; ib < nb; ib += SG) {
                        const BlkW bg = load_blk<F, CBX && (F == IQ3_XXSR || F == IQ3_SR)>(rg_, ib, cb);
                        const BlkW bu = load_blk<F, CBX && (F == IQ3_XXSR || F == IQ3_SR)>(ru, ib, cb);
                        ag += blk_dot(bg, xqt + 32 * ib, xdt[ib], xst[ib]);
                        au += blk_dot(bu, xqt + 32 * ib, xdt[ib], xst[ib]);
                    }
                }
                ag = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
                au = sycl::reduce_over_group(sg, au, sycl::plus<float>());
                if (lane == 0) sa[rl] = ag / (1.0f + sycl::exp(-ag)) * au;
            }
            sycl::group_barrier(it.get_group());
            if (sgid == 0) {
                const float v0 = sa[2 * lane], v1 = sa[2 * lane + 1];
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                int8_t * oq = shared ? sq : aq;
                float * od = shared ? sd : ad, * os = shared ? ss : as;
                const size_t o = (size_t) p * FF + rbk * 32 + 2 * lane;
                oq[o] = (int8_t) sycl::round(v0 * id);
                oq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    od[p * nrb + rbk] = dd;
                    os[p * nrb + rbk] = su;
                }
            }
        });
    });
}

// unique mode: gate-up of each distinct expert u < nu for all NT tokens (one decode), act of (u, t) at row u * FT + t;
// the shared expert's (sq, a row a token); the down matrices of the experts admitted this step copied alongside
template <uint32_t F, uint32_t FS, int NT>
void k_fgu5(sycl::queue & q, int T, int FF, int D, const uint8_t * const * pg, const uint8_t * const * pu, const uint8_t * const * pd,
            const uint8_t * const * csrc, const int32_t * nup, size_t dbytes, size_t rb, const Wt wg, const Wt wu, const int8_t * xq,
            const float * xd, const float * xs, int8_t * aq, float * ad, float * as, int8_t * sq, float * sd, float * ss) {
    constexpr bool cbk = F == q::IQ3_XXS || F == q::IQ3_S || F == IQ3_XXSR || F == IQ3_SR;
    constexpr int NDC = 8;
    const int nrb = FF / 32, nb = D / 32, nrout = T * NUF * nrb, nsh = nrb, ndc = T * NUF * NDC;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> sa(NT * 32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (nrout + nsh + ndc) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gi0 = (int) it.get_group(0), l = (int) it.get_local_id(0);
            const int nu = nup[0];
            if (gi0 >= nrout + nsh) {  // down matrix copies
                const int c = gi0 - nrout - nsh, u = c / NDC, part = c % NDC;
                if (u >= nu) return;
                const uint8_t * src = csrc[3 * u + 2];
                if (!src) return;
                const size_t n16 = dbytes / 16, b0 = n16 * part / NDC, b1 = n16 * (part + 1) / NDC;
                const sycl::uint4 * s4 = (const sycl::uint4 *) src;
                sycl::uint4 * d4 = (sycl::uint4 *) pd[u];
                for (size_t i = b0 + l; i < b1; i += 256) d4[i] = s4[i];
                return;
            }
            const bool shared = gi0 >= nrout;
            const int gi = shared ? gi0 - nrout : gi0;
            const int u = gi / nrb, rbk = gi % nrb;
            if (!shared && u >= nu) return;  // uniform
            Cb cb{nullptr, nullptr};
            if (!shared) {
                const bool cp = csrc[3 * u] != nullptr;  // uniform: u is the work-group's
                if (cp) {  // admitted this step: this work-group's gate / up rows into the slot
                    exp_copy_rows<F>(csrc[3 * u], (uint8_t *) pg[u], rbk * 32, 32, FF, D, l, 256, rb);
                    exp_copy_rows<F>(csrc[3 * u + 1], (uint8_t *) pu[u], rbk * 32, 32, FF, D, l, 256, rb);
                }
                cb = stage_cb<F>(it, &gcb[0]);
                if constexpr (!cbk) {
                    if (cp) sycl::group_barrier(it.get_group());  // the copies before the reads (none in CPU mode)
                }
            }
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            {
                // the sub-group's 2 rows side by side (their loads in flight together)
                const int r0 = rbk * 32 + sgid * 2;
                float ag[2][NT] = {}, au[2][NT] = {};
                auto run = [&](auto ftag, const RowRef (&rg_)[2], const RowRef (&ru)[2], const Cb & c) {
                    constexpr uint32_t FX = decltype(ftag)::value;
                    for (int ib = lane; ib < nb; ib += SG) {
                        BlkW bg[2], bu[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            bg[e] = load_blk<FX>(rg_[e], ib, c);
                            bu[e] = load_blk<FX>(ru[e], ib, c);
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (NT == 1 || t < T) {
                                const int8_t * xqt = xq + (size_t) t * D + 32 * ib;
                                const float xdb = xd[t * nb + ib], xsb = xs[t * nb + ib];
#pragma unroll
                                for (int e = 0; e < 2; ++e) {
                                    ag[e][t] += blk_dot(bg[e], xqt, xdb, xsb);
                                    au[e][t] += blk_dot(bu[e], xqt, xdb, xsb);
                                }
                            }
                    }
                };
                if (shared) {
                    RowRef rg_[2], ru[2];
                    for (int e = 0; e < 2; ++e) {
                        const int r = r0 + e;
                        rg_[e] = {wg.p + (size_t) r * wg.row_bytes, wg.aux ? wg.aux + (size_t) r * wg.arb : nullptr,
                                  wg.aux2 ? wg.aux2 + (size_t) r * wg.arb2 : nullptr};
                        ru[e] = {wu.p + (size_t) r * wu.row_bytes, wu.aux ? wu.aux + (size_t) r * wu.arb : nullptr,
                                 wu.aux2 ? wu.aux2 + (size_t) r * wu.arb2 : nullptr};
                    }
                    run(std::integral_constant<uint32_t, FS>{}, rg_, ru, Cb{nullptr, nullptr});
                } else {
                    const RowRef rg_[2] = {exp_row<F>(pg[u], r0, FF, D, rb), exp_row<F>(pg[u], r0 + 1, FF, D, rb)};
                    const RowRef ru[2] = {exp_row<F>(pu[u], r0, FF, D, rb), exp_row<F>(pu[u], r0 + 1, FF, D, rb)};
                    run(std::integral_constant<uint32_t, F>{}, rg_, ru, cb);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float g = sycl::reduce_over_group(sg, ag[e][t], sycl::plus<float>());
                        const float v = sycl::reduce_over_group(sg, au[e][t], sycl::plus<float>());
                        if (lane == 0) sa[t * 32 + sgid * 2 + e] = g / (1.0f + sycl::exp(-g)) * v;
                    }
            }
            sycl::group_barrier(it.get_group());
            if (sgid < T) {  // sub-group t quantizes token t's 32 rows
                const int t = sgid;
                const float v0 = sa[t * 32 + 2 * lane], v1 = sa[t * 32 + 2 * lane + 1];
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                const int row = shared ? t : u * FT + t;
                int8_t * oq = shared ? sq : aq;
                float * od = shared ? sd : ad, * os = shared ? ss : as;
                const size_t o = (size_t) row * FF + rbk * 32 + 2 * lane;
                oq[o] = (int8_t) sycl::round(v0 * id);
                oq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    od[row * nrb + rbk] = dd;
                    os[row * nrb + rbk] = su;
                }
            }
        });
    });
}

// unique mode down: a sub-group per row d for all NT tokens: each distinct expert's block decoded once, dotted with the
// act of every token that selected it (weight uw), plus the shared expert's
template <uint32_t FD, uint32_t FS, int NT>
void k_fdown5(sycl::queue & q, int T, int D, int FF, const uint8_t * const * pd, const int32_t * nup, const float * uw, size_t rb,
              const int8_t * aq, const float * ad, const float * as, const Wt ws, const int8_t * sq, const float * sd, const float * ssum,
              const float * sgate, float * out) {
    constexpr bool cbk = FD == q::IQ3_XXS || FD == q::IQ3_S || FD == IQ3_XXSR || FD == IQ3_SR;
    const int nb = FF / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) D / 16 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const Cb cb = stage_cb<FD>(it, &gcb[0]);
            const auto sg = it.get_sub_group();
            const int d = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]);
            const int lane = (int) sg.get_local_id()[0];
            const int nu = nup[0];
            float tot[NT] = {};
            for (int ib = lane; ib < nb; ib += SG) {
                for (int u = 0; u < nu; ++u) {
                    const BlkW b = load_blk<FD>(exp_row<FD>(pd[u], d, D, FF, rb), ib, cb);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float w = (NT == 1 || t < T) ? uw[u * FT + t] : 0.0f;
                        if (w != 0.0f) {
                            const int row = u * FT + t;
                            tot[t] += w * blk_dot(b, aq + (size_t) row * FF + 32 * ib, ad[row * nb + ib], as[row * nb + ib]);
                        }
                    }
                }
                const RowRef rs{ws.p + (size_t) d * ws.row_bytes, ws.aux ? ws.aux + (size_t) d * ws.arb : nullptr,
                                ws.aux2 ? ws.aux2 + (size_t) d * ws.arb2 : nullptr};
                const BlkW b = load_blk<FS>(rs, ib, Cb{nullptr, nullptr});
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (NT == 1 || t < T) tot[t] += sgate[t] * blk_dot(b, sq + (size_t) t * FF + 32 * ib, sd[t * nb + ib], ssum[t * nb + ib]);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = sycl::reduce_over_group(sg, tot[t], sycl::plus<float>());
                if (lane == 0 && (NT == 1 || t < T)) out[(size_t) t * D + d] = v;
            }
        });
    });
}

// act = silu(gate . x) * (up . x) for P pairs x FF rows (pair p reads token p / per_tok), and its int8 copy: a work-group
// per (pair, 32 rows), a sub-group per 2 rows. Routed: weights at pg / pu[p] (expert layout); shared (SH): the dense
// planes of wg / wu.
template <uint32_t F, bool SH, bool GL = false>
void k_fgu(sycl::queue & q, int P, int per_tok, int FF, int D, const uint8_t * const * pg, const uint8_t * const * pu, size_t rb,
           const Wt wg, const Wt wu, const int8_t * xq, const float * xd, const float * xs, int8_t * aq, float * ad, float * as) {
    constexpr bool cbk = F == q::IQ3_XXS || F == q::IQ3_S || F == IQ3_XXSR || F == IQ3_SR;
    const int nrb = FF / 32, nb = D / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> sa(32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) P * nrb * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            Cb cb{tables::iq3xxs_grid, tables::iq3s_grid};
            if constexpr (!GL) cb = stage_cb<F>(it, &gcb[0]);
            const auto sg = it.get_sub_group();
            const int gi = (int) it.get_group(0), p = gi / nrb, rbk = gi % nrb, t = p / per_tok;
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            const int8_t * xqt = xq + (size_t) t * D;
            const float * xdt = xd + (size_t) t * nb, * xst = xs + (size_t) t * nb;
            for (int e = 0; e < 2; ++e) {
                const int rl = sgid * 2 + e, r = rbk * 32 + rl;
                RowRef rg_, ru;
                if constexpr (SH) {
                    rg_ = {wg.p + (size_t) r * wg.row_bytes, wg.aux ? wg.aux + (size_t) r * wg.arb : nullptr,
                           wg.aux2 ? wg.aux2 + (size_t) r * wg.arb2 : nullptr};
                    ru = {wu.p + (size_t) r * wu.row_bytes, wu.aux ? wu.aux + (size_t) r * wu.arb : nullptr,
                          wu.aux2 ? wu.aux2 + (size_t) r * wu.arb2 : nullptr};
                } else {
                    rg_ = exp_row<F>(pg[p], r, FF, D, rb);
                    ru = exp_row<F>(pu[p], r, FF, D, rb);
                }
                float ag = 0.0f, au = 0.0f;
                for (int ib = lane; ib < nb; ib += SG) {
                    const BlkW bg = load_blk<F>(rg_, ib, cb);
                    const BlkW bu = load_blk<F>(ru, ib, cb);
                    ag += blk_dot(bg, xqt + 32 * ib, xdt[ib], xst[ib]);
                    au += blk_dot(bu, xqt + 32 * ib, xdt[ib], xst[ib]);
                }
                ag = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
                au = sycl::reduce_over_group(sg, au, sycl::plus<float>());
                if (lane == 0) sa[rl] = ag / (1.0f + sycl::exp(-ag)) * au;
            }
            sycl::group_barrier(it.get_group());
            if (sgid == 0) {
                const float v0 = sa[2 * lane], v1 = sa[2 * lane + 1];
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                const size_t o = (size_t) p * FF + rbk * 32 + 2 * lane;
                aq[o] = (int8_t) sycl::round(v0 * id);
                aq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    ad[p * nrb + rbk] = dd;
                    as[p * nrb + rbk] = su;
                }
            }
        });
    });
}

// out[t][d] = sum_k wts[t][k] * down_k[d] . act[t,k] + sgate[t] * down_shared[d] . sact[t]: a sub-group per (t, d), each
// lane one 32-value block of every row (FF = 512 = 16 blocks)
template <uint32_t FD, uint32_t FS, bool CBX = false>
void k_fdown(sycl::queue & q, int T, int D, int FF, const uint8_t * const * pd, size_t rb, const float * wts, const int8_t * aq,
             const float * ad, const float * as, const Wt ws, const int8_t * sq, const float * sd, const float * ssum, const float * sgate,
             float * out) {
    constexpr bool cbk = FD == q::IQ3_XXS || FD == q::IQ3_S || FD == IQ3_XXSR || FD == IQ3_SR;
    const int nb = FF / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(CBX ? cbx_words<FD>() : cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * D / 16 * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            Cb cb{nullptr, nullptr};
            if constexpr (CBX && (FD == IQ3_XXSR || FD == IQ3_SR)) cb = stage_cbs<FD>(it, &gcb[0]);
            else cb = stage_cb<FD>(it, &gcb[0]);
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]), t = row / D, d = row % D;
            const int lane = (int) sg.get_local_id()[0];
            float tot = 0.0f;
            for (int ib = lane; ib < nb; ib += SG) {
                for (int k = 0; k < NUF; ++k) {
                    const int pr = t * NUF + k;
                    const RowRef rr = exp_row<FD>(pd[pr], d, D, FF, rb);
                    const BlkW b = load_blk<FD, CBX && (FD == IQ3_XXSR || FD == IQ3_SR)>(rr, ib, cb);
                    tot += wts[pr] * blk_dot(b, aq + (size_t) pr * FF + 32 * ib, ad[pr * nb + ib], as[pr * nb + ib]);
                }
                const RowRef rs{ws.p + (size_t) d * ws.row_bytes, ws.aux ? ws.aux + (size_t) d * ws.arb : nullptr,
                                ws.aux2 ? ws.aux2 + (size_t) d * ws.arb2 : nullptr};
                const Cb nocb{nullptr, nullptr};
                const BlkW b = load_blk<FS>(rs, ib, nocb);
                tot += sgate[t] * blk_dot(b, sq + (size_t) t * FF + 32 * ib, sd[t * nb + ib], ssum[t * nb + ib]);
            }
            tot = sycl::reduce_over_group(sg, tot, sycl::plus<float>());
            if (lane == 0) out[(size_t) t * D + d] = tot;
        });
    });
}

// routed gate-up (pairs p < T * NUF, a work-group per (pair, 32 rows)) and the shared expert's (T * FF / 32 more
// work-groups) in one launch; a sub-group per 2 rows with every block load of its 2 rows x (gate, up) issued first
template <uint32_t F, uint32_t FS>
void k_fgu2(sycl::queue & q, int T, int FF, int D, const uint8_t * const * pg, const uint8_t * const * pu, size_t rb, const Wt wg,
            const Wt wu, const int8_t * xq, const float * xd, const float * xs, int8_t * aq, float * ad, float * as, int8_t * sq,
            float * sd, float * ss) {
    constexpr bool cbk = F == q::IQ3_XXS || F == q::IQ3_S || F == IQ3_XXSR || F == IQ3_SR;
    const int nrb = FF / 32, nb = D / 32, nrout = T * NUF * nrb;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> sa(32, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (nrout + T * nrb) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gi0 = (int) it.get_group(0);
            const bool shared = gi0 >= nrout;
            const int gi = shared ? gi0 - nrout : gi0;
            const int p = gi / nrb, rbk = gi % nrb, t = shared ? p : p / NUF;
            Cb cb{nullptr, nullptr};
            if (!shared) cb = stage_cb<F>(it, &gcb[0]);
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            const int8_t * xqt = xq + (size_t) t * D;
            const float * xdt = xd + (size_t) t * nb, * xst = xs + (size_t) t * nb;
            float acc[4] = {};  // row 0 gate, row 0 up, row 1 gate, row 1 up
            auto run = [&](auto ftag, const RowRef (&rr)[4], const Cb & c) {
                constexpr uint32_t FX = decltype(ftag)::value;
                for (int ib = lane; ib < nb; ib += SG) {
                    BlkW b[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) b[j] = load_blk<FX>(rr[j], ib, c);
                    const sycl::int4 * xv = (const sycl::int4 *) (xqt + 32 * ib);
                    const sycl::int4 x0 = xv[0], x1 = xv[1];
                    const float xdb = xdt[ib], xsb = xst[ib];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int32_t i0 = 0, i1 = 0;
                        for (int k = 0; k < 4; ++k) i0 = dp4a(b[j].w[k], x0[k], i0);
                        for (int k = 0; k < 4; ++k) i1 = dp4a(b[j].w[4 + k], x1[k], i1);
                        acc[j] += xdb * (b[j].s0 * (float) i0 + b[j].s1 * (float) i1) - b[j].mn * xsb;
                    }
                }
            };
            const int r0 = rbk * 32 + sgid * 2;
            if (shared) {
                RowRef rr[4];
                for (int e = 0; e < 2; ++e) {
                    const int r = r0 + e;
                    rr[2 * e] = {wg.p + (size_t) r * wg.row_bytes, wg.aux ? wg.aux + (size_t) r * wg.arb : nullptr,
                                 wg.aux2 ? wg.aux2 + (size_t) r * wg.arb2 : nullptr};
                    rr[2 * e + 1] = {wu.p + (size_t) r * wu.row_bytes, wu.aux ? wu.aux + (size_t) r * wu.arb : nullptr,
                                     wu.aux2 ? wu.aux2 + (size_t) r * wu.arb2 : nullptr};
                }
                run(std::integral_constant<uint32_t, FS>{}, rr, Cb{nullptr, nullptr});
            } else {
                const uint8_t * bg = pg[p], * bu = pu[p];
                RowRef rr[4];
                for (int e = 0; e < 2; ++e) {
                    rr[2 * e] = exp_row<F>(bg, r0 + e, FF, D, rb);
                    rr[2 * e + 1] = exp_row<F>(bu, r0 + e, FF, D, rb);
                }
                run(std::integral_constant<uint32_t, F>{}, rr, cb);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = sycl::reduce_over_group(sg, acc[j], sycl::plus<float>());
            if (lane == 0) {
                sa[sgid * 2] = acc[0] / (1.0f + sycl::exp(-acc[0])) * acc[1];
                sa[sgid * 2 + 1] = acc[2] / (1.0f + sycl::exp(-acc[2])) * acc[3];
            }
            sycl::group_barrier(it.get_group());
            if (sgid == 0) {
                const float v0 = sa[2 * lane], v1 = sa[2 * lane + 1];
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                int8_t * oq = shared ? sq : aq;
                float * od = shared ? sd : ad, * os = shared ? ss : as;
                const size_t o = (size_t) p * FF + rbk * 32 + 2 * lane;
                oq[o] = (int8_t) sycl::round(v0 * id);
                oq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    od[p * nrb + rbk] = dd;
                    os[p * nrb + rbk] = su;
                }
            }
        });
    });
}

// down: NR rows d a sub-group, each lane one 32-value block of every row (FF = 512 = 16 blocks), the 8 experts'
// blocks loaded before the dot products
template <uint32_t FD, uint32_t FS, int NR>
void k_fdown2(sycl::queue & q, int T, int D, int FF, const uint8_t * const * pd, size_t rb, const float * wts, const int8_t * aq,
              const float * ad, const float * as, const Wt ws, const int8_t * sq, const float * sd, const float * ssum, const float * sgate,
              float * out) {
    constexpr bool cbk = FD == q::IQ3_XXS || FD == q::IQ3_S || FD == IQ3_XXSR || FD == IQ3_SR;
    const int nb = FF / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * D / (16 * NR) * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const Cb cb = stage_cb<FD>(it, &gcb[0]);
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * 16 + sg.get_group_id()[0]) * NR, t = row / D, d0 = row % D;
            const int lane = (int) sg.get_local_id()[0];
            float tot[NR] = {};
            const uint8_t * base[NUF];
            float wk[NUF];
#pragma unroll
            for (int k = 0; k < NUF; ++k) {
                base[k] = pd[t * NUF + k];
                wk[k] = wts[t * NUF + k];
            }
            for (int ib = lane; ib < nb; ib += SG) {
#pragma unroll
                for (int k0 = 0; k0 < NUF; k0 += 4) {
                    BlkW b[4][NR];
#pragma unroll
                    for (int k = 0; k < 4; ++k)
#pragma unroll
                        for (int j = 0; j < NR; ++j) b[k][j] = load_blk<FD>(exp_row<FD>(base[k0 + k], d0 + j, D, FF, rb), ib, cb);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int pr = t * NUF + k0 + k;
                        const sycl::int4 * xv = (const sycl::int4 *) (aq + (size_t) pr * FF + 32 * ib);
                        const sycl::int4 x0 = xv[0], x1 = xv[1];
                        const float xdb = ad[pr * nb + ib], xsb = as[pr * nb + ib];
#pragma unroll
                        for (int j = 0; j < NR; ++j) {
                            int32_t i0 = 0, i1 = 0;
                            for (int kk = 0; kk < 4; ++kk) i0 = dp4a(b[k][j].w[kk], x0[kk], i0);
                            for (int kk = 0; kk < 4; ++kk) i1 = dp4a(b[k][j].w[4 + kk], x1[kk], i1);
                            tot[j] += wk[k0 + k] * (xdb * (b[k][j].s0 * (float) i0 + b[k][j].s1 * (float) i1) - b[k][j].mn * xsb);
                        }
                    }
                }
                const Cb nocb{nullptr, nullptr};
                const float sgt = sgate[t];
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const int d = d0 + j;
                    const RowRef rs{ws.p + (size_t) d * ws.row_bytes, ws.aux ? ws.aux + (size_t) d * ws.arb : nullptr,
                                    ws.aux2 ? ws.aux2 + (size_t) d * ws.arb2 : nullptr};
                    const BlkW b = load_blk<FS>(rs, ib, nocb);
                    tot[j] += sgt * blk_dot(b, sq + (size_t) t * FF + 32 * ib, sd[t * nb + ib], ssum[t * nb + ib]);
                }
            }
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                const float v = sycl::reduce_over_group(sg, tot[j], sycl::plus<float>());
                if (lane == 0) out[(size_t) t * D + d0 + j] = v;
            }
        });
    });
}

// gate-up with a sub-group per (row, gate | up): a work-group of 1024 per (pair, 32 rows); shared expert work-groups after
// the routed ones
template <uint32_t F, uint32_t FS>
void k_fgu3(sycl::queue & q, int T, int FF, int D, const uint8_t * const * pg, const uint8_t * const * pu, size_t rb, const Wt wg,
            const Wt wu, const int8_t * xq, const float * xd, const float * xs, int8_t * aq, float * ad, float * as, int8_t * sq,
            float * sd, float * ss) {
    constexpr bool cbk = F == q::IQ3_XXS || F == q::IQ3_S || F == IQ3_XXSR || F == IQ3_SR;
    const int nrb = FF / 32, nb = D / 32, nrout = T * NUF * nrb;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> sa(64, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) (nrout + T * nrb) * 1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int gi0 = (int) it.get_group(0);
            const bool shared = gi0 >= nrout;
            const int gi = shared ? gi0 - nrout : gi0;
            const int p = gi / nrb, rbk = gi % nrb, t = shared ? p : p / NUF;
            Cb cb{nullptr, nullptr};
            if (!shared) {
                if constexpr (cbk) {
                    const int l = (int) it.get_local_id(0);
                    uint32_t * gp = &gcb[0];
                    if constexpr (F == q::IQ3_XXS || F == IQ3_XXSR) {
                        if (l < 256) gp[l] = tables::iq3xxs_grid[l];
                        cb.g3xxs = gp;
                    } else {
                        if (l < 512) gp[l] = tables::iq3s_grid[l];
                        cb.g3s = gp;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            const auto sg = it.get_sub_group();
            const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
            const int rl = sgid / 2, mat = sgid % 2, r = rbk * 32 + rl;
            const int8_t * xqt = xq + (size_t) t * D;
            const float * xdt = xd + (size_t) t * nb, * xst = xs + (size_t) t * nb;
            float acc = 0.0f;
            auto run = [&](auto ftag, const RowRef & rr, const Cb & c) {
                constexpr uint32_t FX = decltype(ftag)::value;
                BlkW b[4];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (lane + u * SG < nb) b[u] = load_blk<FX>(rr, lane + u * SG, c);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int ib = lane + u * SG;
                    if (ib < nb) acc += blk_dot(b[u], xqt + 32 * ib, xdt[ib], xst[ib]);
                }
                for (int ib = lane + 4 * SG; ib < nb; ib += SG) acc += blk_dot(load_blk<FX>(rr, ib, c), xqt + 32 * ib, xdt[ib], xst[ib]);
            };
            if (shared) {
                const Wt & w = mat ? wu : wg;
                const RowRef rr{w.p + (size_t) r * w.row_bytes, w.aux ? w.aux + (size_t) r * w.arb : nullptr, w.aux2 ? w.aux2 + (size_t) r * w.arb2 : nullptr};
                run(std::integral_constant<uint32_t, FS>{}, rr, Cb{nullptr, nullptr});
            } else {
                run(std::integral_constant<uint32_t, F>{}, exp_row<F>(mat ? pu[p] : pg[p], r, FF, D, rb), cb);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) sa[sgid] = acc;
            sycl::group_barrier(it.get_group());
            if (sgid == 0) {
                const float g0 = sa[4 * lane], u0 = sa[4 * lane + 1], g1 = sa[4 * lane + 2], u1 = sa[4 * lane + 3];
                const float v0 = g0 / (1.0f + sycl::exp(-g0)) * u0, v1 = g1 / (1.0f + sycl::exp(-g1)) * u1;
                const float am = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float su = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                const float dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
                int8_t * oq = shared ? sq : aq;
                float * od = shared ? sd : ad, * os = shared ? ss : as;
                const size_t o = (size_t) p * FF + rbk * 32 + 2 * lane;
                oq[o] = (int8_t) sycl::round(v0 * id);
                oq[o + 1] = (int8_t) sycl::round(v1 * id);
                if (lane == 0) {
                    od[p * nrb + rbk] = dd;
                    os[p * nrb + rbk] = su;
                }
            }
        });
    });
}

// down with a sub-group per (row, expert): work-groups of 2 rows x 9 (8 routed + the shared expert)
template <uint32_t FD, uint32_t FS>
void k_fdown3(sycl::queue & q, int T, int D, int FF, const uint8_t * const * pd, size_t rb, const float * wts, const int8_t * aq,
              const float * ad, const float * as, const Wt ws, const int8_t * sq, const float * sd, const float * ssum, const float * sgate,
              float * out) {
    constexpr bool cbk = FD == q::IQ3_XXS || FD == q::IQ3_S || FD == IQ3_XXSR || FD == IQ3_SR;
    constexpr int NE = NUF + 1, WGS = 2 * NE * 16;
    const int nb = FF / 32;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> gcb(cbk ? 512 : 1, cgh);
        sycl::local_accessor<float, 1> part(2 * NE, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) T * D / 2 * WGS, WGS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            Cb cb{nullptr, nullptr};
            if constexpr (cbk) {
                const int l = (int) it.get_local_id(0);
                uint32_t * gp = &gcb[0];
                if constexpr (FD == q::IQ3_XXS || FD == IQ3_XXSR) {
                    for (int i = l; i < 256; i += WGS) gp[i] = tables::iq3xxs_grid[i];
                    cb.g3xxs = gp;
                } else {
                    for (int i = l; i < 512; i += WGS) gp[i] = tables::iq3s_grid[i];
                    cb.g3s = gp;
                }
                sycl::group_barrier(it.get_group());
            }
            const auto sg = it.get_sub_group();
            const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int row = (int) it.get_group(0) * 2 + sgid / NE, k = sgid % NE, t = row / D, d = row % D;
            float v = 0.0f;
            for (int ib = lane; ib < nb; ib += SG) {
                if (k < NUF) {
                    const int pr = t * NUF + k;
                    const BlkW b = load_blk<FD>(exp_row<FD>(pd[pr], d, D, FF, rb), ib, cb);
                    v += wts[pr] * blk_dot(b, aq + (size_t) pr * FF + 32 * ib, ad[pr * nb + ib], as[pr * nb + ib]);
                } else {
                    const RowRef rs{ws.p + (size_t) d * ws.row_bytes, ws.aux ? ws.aux + (size_t) d * ws.arb : nullptr,
                                    ws.aux2 ? ws.aux2 + (size_t) d * ws.arb2 : nullptr};
                    const BlkW b = load_blk<FS>(rs, ib, Cb{nullptr, nullptr});
                    v += sgate[t] * blk_dot(b, sq + (size_t) t * FF + 32 * ib, sd[t * nb + ib], ssum[t * nb + ib]);
                }
            }
            v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (lane == 0) part[sgid] = v;
            sycl::group_barrier(it.get_group());
            if (sgid == 0 && lane < 2) {
                float tot = 0.0f;
                for (int j = 0; j < NE; ++j) tot += part[lane * NE + j];
                out[(size_t) t * D + (row - row % 2) % D + lane] = tot;
            }
        });
    });
}

// greedy: the argmax of each token's logits
void k_argmax(sycl::queue & q, int T, const float * lg, int V, int32_t * out) {
    q.parallel_for(sycl::nd_range<1>((size_t) T * 1024, 1024), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const float * v = lg + (size_t) t * V;
        float bv = -INFINITY;
        int bi = 0;
        for (int i = l; i < V; i += 1024)
            if (v[i] > bv) {
                bv = v[i];
                bi = i;
            }
        const float m = sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<float>());
        const int idx = sycl::reduce_over_group(it.get_group(), bv == m ? bi : 1 << 30, sycl::minimum<int>());
        if (l == 0) out[t] = idx;
    });
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {
namespace {

// PLE after its key / value products: per stream rmsnorm(key) . rmsnorm(res) -> gate, gated = value * gate, the
// dilated causal conv (kernel 4, dilation 3, history 9; per-token copies when psave) of rmsnorm(gated) * w, then
// res += gated + silu(conv). One work-group of 1024 for the T tokens (in order), 8 values a work-item.
void k_fple(sycl::queue & q, int T, const float * key, const float * val, float * res, const float * nk, const float * nq, const float * nc,
            const uint8_t * cw, uint32_t cwt, float * hist, float * psave, float * nrm, float eps) {
    constexpr int D = 2048, HD = 8192, K = 4, DIL = 3, HIST = 9;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> red(3 * 64, cgh);
        cgh.parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int l = (int) it.get_local_id(0), e0 = l * 8, s = l / 256, sgid = (int) sg.get_group_id()[0];
            auto stream_sum = [&](float v, int slot) {
                v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (sg.get_local_id()[0] == 0) red[slot * 64 + sgid] = v;
                sycl::group_barrier(it.get_group());
                float tot = 0.0f;
                for (int j = 0; j < 16; ++j) tot += red[slot * 64 + s * 16 + j];
                return tot;
            };
            float w[8][K];
            for (int k = 0; k < 8; ++k)
                for (int j = 0; j < K; ++j) {
                    const int c = e0 + k;
                    w[k][j] = cwt == q::F16 ? (float) sycl::bit_cast<sycl::half>(*(const uint16_t *) (cw + 2 * (j + K * c)))
                                            : ((const float *) cw)[j + K * c];
                }
            for (int t = 0; t < T; ++t) {
                float kv[8], qv[8], g[8];
                float ssk = 0.0f, ssq = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    kv[k] = key[(size_t) t * HD + e0 + k];
                    qv[k] = res[(size_t) t * HD + e0 + k];
                    ssk += kv[k] * kv[k];
                    ssq += qv[k] * qv[k];
                }
                const float sk = 1.0f / sycl::sqrt(stream_sum(ssk, 0) / (float) D + eps);
                const float sq = 1.0f / sycl::sqrt(stream_sum(ssq, 1) / (float) D + eps);
                float dt = 0.0f;
                for (int k = 0; k < 8; ++k) dt += kv[k] * sk * nk[e0 + k] * qv[k] * sq * nq[e0 + k];
                sycl::group_barrier(it.get_group());
                const float sdot = stream_sum(dt, 2) / sycl::sqrt((float) D);
                const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(sdot), 1e-6f));
                const float gate = 1.0f / (1.0f + sycl::exp(-((sdot > 0.0f ? 1.0f : sdot < 0.0f ? -1.0f : 0.0f) * mag)));
                float ssg = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    g[k] = val[(size_t) t * D + (e0 + k) % D] * gate;
                    ssg += g[k] * g[k];
                }
                sycl::group_barrier(it.get_group());
                const float sgn = 1.0f / sycl::sqrt(stream_sum(ssg, 0) / (float) D + eps);
                for (int k = 0; k < 8; ++k) {
                    const int c = e0 + k;
                    const float nv = g[k] * sgn * nc[c];
                    nrm[(size_t) t * HD + c] = nv;
                    float cs = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        const int src = t - (K - 1 - j) * DIL;
                        cs += w[k][j] * (src >= 0 ? (src == t ? nv : nrm[(size_t) src * HD + c]) : hist[(size_t) (HIST + src) * HD + c]);
                    }
                    res[(size_t) t * HD + c] += g[k] + cs / (1.0f + sycl::exp(-cs));
                }
                sycl::group_barrier(it.get_group());
            }
            for (int k = 0; k < 8; ++k) {
                const int c = e0 + k;
                if (psave)
                    for (int t = 0; t + 1 < T; ++t)
                        for (int j = 0; j < HIST; ++j) {
                            const int src = t - HIST + 1 + j;
                            psave[((size_t) t * HIST + j) * HD + c] = src >= 0 ? nrm[(size_t) src * HD + c] : hist[(size_t) (HIST + src) * HD + c];
                        }
                for (int j = 0; j < HIST; ++j) {
                    const int src = T - HIST + j;
                    hist[(size_t) j * HD + c] = src >= 0 ? nrm[(size_t) src * HD + c] : hist[(size_t) (j + T) * HD + c];
                }
            }
        });
    });
}

}  // namespace
}  // namespace ink::qwen4

namespace ink::qwen4 {

void Engine::fused_alloc() {
    const Hp & h = m_.hp;
    auto dev = [&](size_t n) {
        float * p = sycl::malloc_device<float>(n, q_);
        if (!p) throw std::runtime_error("qwen4 fused: allocation failed");
        allocs_.push_back(p);
        return p;
    };
    auto devi = [&](size_t n) {
        int32_t * p = sycl::malloc_device<int32_t>(n, q_);
        if (!p) throw std::runtime_error("qwen4 fused: allocation failed");
        allocs_.push_back(p);
        return p;
    };
    auto hosti = [&](size_t n) {
        int32_t * p = sycl::malloc_host<int32_t>(n, q_);
        if (!p) throw std::runtime_error("qwen4 fused: allocation failed");
        allocs_.push_back(p);
        return p;
    };
    const size_t HD = (size_t) h.hc * h.n_embd, D = h.n_embd;
    f_res_ = dev(FT * HD);
    f_res2_ = dev(FT * HD);
    f_xn_ = dev(FT * HD);
    f_q_ = sycl::malloc_device<int8_t>(FT * 16384, q_);
    allocs_.push_back(f_q_);
    f_qd_ = dev(FT * 512);
    f_qs_ = dev(FT * 512);
    f_lo_a_ = dev(FT * 264);
    f_lo_f_ = dev(FT * 264);
    f_mixed_ = dev(FT * D);
    f_out_ = dev(FT * D);
    f_qkvz_ = dev(FT * 12288);
    f_ba_ = dev(FT * 64);
    f_cv_ = dev(FT * 8192);
    f_gb_ = dev(FT * 64);
    f_qf_ = dev(FT * 8192);
    f_kf_ = dev(FT * 512);
    f_vf_ = dev(FT * 512);
    f_kr_ = dev(FT * 128);
    f_lg_ = dev(FT * LGS);
    f_ids_ = devi(FT * NUF);
    f_wts_ = dev(FT * NUF);
    f_ptr_ = sycl::malloc_device<const uint8_t *>(3 * FT * NUF, q_);
    allocs_.push_back(f_ptr_);
    f_sg_ = dev(FT);
    f_aq_ = sycl::malloc_device<int8_t>(FT * NUF * FT * 512, q_);  // pairs, or (distinct expert, token) rows
    allocs_.push_back(f_aq_);
    f_ad_ = dev(FT * NUF * FT * 16);
    f_as_ = dev(FT * NUF * FT * 16);
    f_uw_ = dev(FT * NUF * FT);
    f_nu_ = devi(1);
    f_sq_ = sycl::malloc_device<int8_t>(FT * 512, q_);
    allocs_.push_back(f_sq_);
    f_sd_ = dev(FT * 16);
    f_ss_ = dev(FT * 16);
    f_emb_ = dev(FT * D);
    f_key_ = dev(FT * HD);
    f_val_ = dev(FT * D);
    f_nrm_ = dev(FT * HD);
    f_logits_ = dev((size_t) FT * h.n_vocab);
    cq2_ = std::make_unique<sycl::queue>(make_queue_in(q_.get_context(), q_.get_device()));
    dcache_ = slots_ >= 16 && !getenv("Q4_HOSTCACHE");  // a batch's misses beyond the free slots read host memory
    // the MTP block's experts device-managed too (its drafts then take the fused MoE): Q4_MTP_HOSTCACHE=1 keeps the host's
    nld_ = h.n_layer + (h.has_mtp && !getenv("Q4_MTP_HOSTCACHE") ? 1 : 0);
    if (dcache_) {
        for (int il = 0; il < nld_; ++il)
            if ((esz_[il].g | esz_[il].u | esz_[il].d) % 16) dcache_ = false;
    }
    if (dcache_) {
        slote_dev_ = devi((size_t) nld_ * slots_);
        score_dev_ = dev((size_t) nld_ * h.n_expert);
        jobs_dev_ = devi(1 + 2 * FT * NUF);
        f_csrc_ = sycl::malloc_device<const uint8_t *>(3 * FT * NUF, q_);
        allocs_.push_back(f_csrc_);
        f_ctr_ = devi(1);
        q_.fill(f_ctr_, 0, 1);
        q_.fill(jobs_dev_, 0, 1);
        push_cache();
        const Layer & L0 = m_.layers[0];
        bool cpu_ok = !getenv("Q4_NO_CPU") && CpuMoe::supports(L0.gate_exps.ktype, L0.down_exps.ktype);
        for (int il = 0; il < nld_ && cpu_ok; ++il)
            cpu_ok = m_.layers[il].gate_exps.ktype == m_.layers[il].up_exps.ktype &&
                     CpuMoe::supports(m_.layers[il].gate_exps.ktype, m_.layers[il].down_exps.ktype);
        if (cpu_ok) {
            cpu_ = std::make_shared<CpuMoe>(tp_.cpu_threads);
            cpuj_host_ = sycl::malloc_host<int32_t>(CPUJ_INTS + 16, q_);
            cpuj_host_[CPUJ_INTS] = 0;
            cxf_host_ = sycl::malloc_host<float>((size_t) FT * D, q_);
            cy_host_ = sycl::malloc_host<float>((size_t) FT * D, q_);
            allocs_.insert(allocs_.end(), {(void *) cpuj_host_, (void *) cxf_host_, (void *) cy_host_});
            jobsl_dev_ = sycl::malloc_host<int32_t>((size_t) nld_ * (1 + 2 * FT * NUF), q_);  // pinned: the host copies
            allocs_.push_back(jobsl_dev_);
            std::fill(jobsl_dev_, jobsl_dev_ + (size_t) nld_ * (1 + 2 * FT * NUF), 0);
            fq_ = std::make_unique<sycl::queue>(make_queue_in(q_.get_context(), q_.get_device()));

            fill_ev_.resize(nld_);
            fill_pend_.assign(nld_, 0);
            if (!getenv("Q4_NO_PRESUB")) {
                hev_ = std::make_unique<HostEvents>(q_, 2);
                if (!hev_->ok()) hev_.reset();
            }
            std::fprintf(stderr, "qwen4: cache misses computed on the CPU (%d threads)\n", cpu_->threads());
        }
    }
    f_miss_ = devi(2);
    q_.fill(f_miss_, 0, 2);
    f_lhost_ = sycl::malloc_host<float>((size_t) FT * h.n_vocab, q_);
    allocs_.push_back(f_lhost_);
    f_emb_host_ = sycl::malloc_host<float>(FT * D, q_);
    allocs_.push_back(f_emb_host_);
    f_tok_ = devi(FT);
    f_pos_ = devi(1);
    f_am_ = devi(FT);
    f_tok_host_ = hosti(FT);
    f_pos_host_ = hosti(1);
    f_am_host_ = hosti(FT);
    fused_ = true;
}

struct Engine::FGraph {
    using Mod = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using Exec = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    std::vector<std::unique_ptr<Exec>> segs;
    std::vector<int> split_il;  // after segment i: the indexer step of layer split_il[i]
    std::unique_ptr<Mod> cur;
    sycl::queue * q = nullptr;
    void cut(int il) {
        cur->end_recording(*q);
        segs.push_back(std::make_unique<Exec>(cur->finalize()));
        split_il.push_back(il);
        cur = std::make_unique<Mod>(q->get_context(), q->get_device());
        cur->begin_recording(*q);
    }
};

void Engine::fill_layer(int il, int T) {
    const Hp & h = m_.hp;
    const ExpertSizes & es = esz_[il];
    static const bool kprof = getenv("Q4_KPROF") != nullptr;
    DCache C{cmap_dev_ + (size_t) il * h.n_expert, slote_dev_ + (size_t) il * std::max(slots_, 1), score_dev_ + (size_t) il * h.n_expert,
             hptr_dev_ + (size_t) il * h.n_expert * 3, cache_[il], es.g, es.u, es.d, es.total, slots_, 0.0f, jobs_dev_};
    C.cache2 = lend_ ? cache2_[il] : nullptr;
    C.S1 = S1_;
    k_fill(q_, C, T, kprof ? (uint32_t *) f_miss_ : nullptr, 0, es.g + es.u + es.d);
}

// the n-gram rows of the pass (host, from the mapped table: page faults when not resident) into f_emb_host_
void Engine::fple_rows(int pos0, int T) {
    static const bool hp = getenv("Q4_HOSTPROF") != nullptr;
    const auto p0 = std::chrono::steady_clock::now();
    std::vector<float> rows;
    ple_rows(pos0, T, rows);
    std::memcpy(f_emb_host_, rows.data(), rows.size() * sizeof(float));
    if (hp) {
        static double acc = 0;
        static int n = 0;
        acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        if (++n % 32 == 0) {
            std::fprintf(stderr, "ple rows: %.3f ms\n", acc / 32);
            acc = 0;
        }
    }
}

void Engine::fforward(int T, int pos0, bool copy_logits) {
    const Hp & h = m_.hp;
    if (T > FT) throw std::runtime_error("qwen4 fused: batch too large");
    // tokens, position; the n-gram rows (host, from the mapped table)
    for (int t = 0; t < T; ++t) f_tok_host_[t] = toks_[(size_t) pos0 + t];
    f_pos_host_[0] = pos0;
    const int topb = h.idx_top_k / h.idx_pool;
    static const bool dense = getenv("Q4_DENSE") != nullptr;
    const bool sel = (pos0 + T) / h.idx_pool > topb && !dense;
    static const bool nograph = !getenv("Q4_GRAPH") || getenv("Q4_KPROF") || getenv("Q4_SKIP");  // graphs measured slower
    if (nograph || link_) {
        static const bool hp = getenv("Q4_HOSTPROF") != nullptr;
        const auto h0 = std::chrono::steady_clock::now();
        fbody(T, pos0, copy_logits, sel, nullptr);
        if (hp) {
            const auto h1 = std::chrono::steady_clock::now();
            q_.wait();
            const auto h2 = std::chrono::steady_clock::now();
            static double sub = 0, wt = 0;
            static int n = 0;
            sub += std::chrono::duration<double, std::milli>(h1 - h0).count();
            wt += std::chrono::duration<double, std::milli>(h2 - h1).count();
            if (++n % 32 == 0) {
                std::fprintf(stderr, "fused pass: submit %.2f ms, then wait %.2f ms\n", sub / 32, wt / 32);
                sub = wt = 0;
            }
        }
    } else {
        fple_rows(pos0, T);
        const int key = T | (save_on_ ? 8 : 0) | (sel ? 16 : 0) | (copy_logits ? 32 : 0);
        auto & G = fgraphs_[key];
        if (!G) {
            q_.wait();
            auto g = std::make_shared<FGraph>();
            g->q = &q_;
            g->cur = std::make_unique<FGraph::Mod>(q_.get_context(), q_.get_device());
            g->cur->begin_recording(q_);
            fbody(T, pos0, copy_logits, sel, g.get());
            g->cur->end_recording(q_);
            g->segs.push_back(std::make_unique<FGraph::Exec>(g->cur->finalize()));
            g->cur.reset();
            G = g;
        }
        int next_router = 0;  // CPU mode: the layer whose router the next segment runs
        for (size_t i = 0; i < G->segs.size(); ++i) {
            if (cpu_) {
                if (next_router < h.n_layer && fill_pend_[next_router]) {  // its slots admitted last pass are filled
                    q_.ext_oneapi_submit_barrier({fill_ev_[next_router]});
                    fill_pend_[next_router] = 0;
                }
                cpuj_host_[CPUJ_INTS] = 0;
            }
            q_.ext_oneapi_graph(*G->segs[i]);
            if (i < G->split_il.size()) {
                const int op = G->split_il[i];
                if (op >= 2000) {
                    cpu_host(op - 2000, T, op - 2000 + 1, nullptr);
                    next_router = op - 2000 + 1;
                } else if (op >= 1000) fill_layer(op - 1000, T);  // the expert copies: measured slower inside a graph
                else index_step(op, T, pos0, f_mixed_, false);
            }
        }
        sel_on_ = sel;
    }
    q_.wait();
    if (copy_logits) f_logits_host_.assign(f_lhost_, f_lhost_ + (size_t) T * h.n_vocab);
}

// CPU mode, the host's part of layer il's MoE: wait for the router's flag (seq), compute the missing experts, queue
// the kernel that adds them, and the admitted experts' copies into their slots
void Engine::cpu_flush() {
    const int il = cpu_pend_;
    cpu_pend_ = -1;
    cpu_host(il, cpu_pend_T_, cpu_pend_seq_, &cpu_pend_rev_, cpu_pend_sig_);
}

void Engine::cpu_host(int il, int T, int seq, const sycl::event * rev, int sig) {
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const ExpertSizes & es = esz_[il];
    const int D = h.n_embd, FF = h.n_ff_exp;
    static const bool cprof = getenv("Q4_CPU_PROF") != nullptr;
    static double tw = 0, tc = 0, nexp = 0;
    static int np = 0;
    const auto c0 = std::chrono::steady_clock::now();
    static std::chrono::steady_clock::time_point lastexit{};
    static double tsub = 0;
    if (cprof && il > 0) tsub += std::chrono::duration<double, std::micro>(c0 - lastexit).count();
    {  // spin on the sequence number (an event wait takes tens of us to return); a full wait if it never comes
        std::atomic_ref<int32_t> sq(cpuj_host_[CPUJ_INTS]);
        int spins = 0;
        while (sq.load(std::memory_order_acquire) != seq && ++spins < 4000000) _mm_pause();
        if (spins >= 4000000) {
            if (rev) const_cast<sycl::event *>(rev)->wait();
            else q_.wait();
            static bool once = false;
            if (!once) std::fprintf(stderr, "qwen4: the CPU flag did not arrive, waiting for the GPU\n");
            once = true;
        }
    }
    const auto c1 = std::chrono::steady_clock::now();
    static const bool cskip = getenv("Q4_CPU_SKIP") != nullptr;  // timing experiment only (wrong output): the handoff alone
    const int nc = cskip ? 0 : cpuj_host_[0];
    if (nc > 0) {
        const CpuMoe::Layer CL{L.gate_exps.ktype, L.down_exps.ktype, L.gate_exps.p, L.up_exps.p, L.down_exps.p, es.g, es.u, es.d, D, FF};
        cpu_->run(CL, nc, cpuj_host_ + 1, (const float *) (cpuj_host_ + 1 + CPUJ_MAX), FT, T, cxf_host_, cy_host_);
        if (sig < 0) {
            const float * cy = cy_host_;
            float * o = f_out_;
            q_.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) { o[i] += cy[i]; });
        }
    } else if (sig >= 0) {
        std::memset(cy_host_, 0, (size_t) T * D * sizeof(float));  // the queued add kernel reads it
    }
    if (sig >= 0) {  // the add kernel (queued behind this event) and everything after it go on
        std::atomic_thread_fence(std::memory_order_seq_cst);
        hev_->signal(sig);
    }
    if (cprof) {
        const auto c2 = std::chrono::steady_clock::now();
        tw += std::chrono::duration<double, std::micro>(c1 - c0).count();
        tc += std::chrono::duration<double, std::micro>(c2 - c1).count();
        nexp += nc;
        if (++np % (40 * 32) == 0) {
            std::fprintf(stderr, "cpu moe a layer (T=%d): wait %.1f us, compute %.1f us, %.2f experts, host submit %.1f us\n", T, tw / 1280, tc / 1280, nexp / 1280, tsub / 1248);
            tw = tc = nexp = tsub = 0;
        }
    }
    const int32_t * jb = jobsl_dev_ + (size_t) il * (1 + 2 * FT * NUF);
    static const int defer = getenv("Q4_DEFER") ? atoi(getenv("Q4_DEFER")) : 1;
    if (defer && jb[0] > 0) {  // the admitted experts into their slots on the copy engine
        sycl::event ev;
        for (int j = 0; j < jb[0]; ++j) {
            const int m = jb[1 + 2 * j], v = jb[2 + 2 * j];
            uint8_t * dst = slot_ptr(il, v);
            fq_->memcpy(dst, L.gate_exps.p + (size_t) m * es.g, es.g);
            fq_->memcpy(dst + es.g, L.up_exps.p + (size_t) m * es.u, es.u);
            ev = fq_->memcpy(dst + es.g + es.u, L.down_exps.p + (size_t) m * es.d, es.d);
        }
        fill_ev_[il] = ev;
        fill_pend_[il] = 1;
    }
    if (cprof) lastexit = std::chrono::steady_clock::now();
}

// the fused MoE of layer il for T tokens: router + top-k (+ the device-managed cache), the experts' gate-up and down
// with the shared expert's, the CPU's part in CPU mode. Input f_mixed_ (and its int8 copy f_q_ / f_qd_ / f_qs_), output
// f_out_. The trunk layers' and (CPU mode) the MTP block's.
void Engine::fused_moe(int il, int T, int pos0, FGraph * rec, const std::function<void(const char *)> & MK) {
    if (cpu_pend_ >= 0) cpu_flush();  // the previous layer's CPU part, now that this layer's first kernels are queued
    const Hp & h = m_.hp;
    const Layer & L = m_.layers[il];
    const int D = h.n_embd;
    static const bool kprof = getenv("Q4_KPROF") != nullptr;
    int8_t * xq = f_q_;
    float * xd = f_qd_, * xs = f_qs_;
    const ExpertSizes & es = esz_[il];
    static const float decay = getenv("Q4_DECAY") ? (float) atof(getenv("Q4_DECAY")) : 0.97f;
    DCache C{cmap_dev_ + (size_t) il * h.n_expert, slote_dev_ + (size_t) il * std::max(slots_, 1), score_dev_ + (size_t) il * h.n_expert,
             hptr_dev_ + (size_t) il * h.n_expert * 3, cache_[il], es.g, es.u, es.d, es.total, slots_, decay, jobs_dev_, f_csrc_};
    C.cache2 = lend_ ? cache2_[il] : nullptr;
    C.S1 = S1_;
    static const int forcehit = getenv("Q4_DC_FORCEHIT") ? 1 : 0;
    C.forcehit = forcehit;
    if (kprof && !rec) C.stat = (uint32_t *) f_miss_;
    const bool cpum = cpu_ && !forcehit;
    if (cpum) {
        C.cpuj = cpuj_host_;
        C.xf = f_mixed_;
        C.cxf = cxf_host_;
        C.D = D;
        C.seq = rec ? il + 1 : ++cpu_seq_;  // a graph replays its values: the host clears the flag before each segment
        static const int na1 = getenv("Q4_ADMIT") ? atoi(getenv("Q4_ADMIT")) : 1;  // per token (rounded up)
        static const double nat = getenv("Q4_ADMIT_T") ? atof(getenv("Q4_ADMIT_T")) : 0.0;  // per extra token
        C.nadm = (int) std::ceil(na1 + nat * (T - 1));
        static const int defer = getenv("Q4_DEFER") ? atoi(getenv("Q4_DEFER")) : 1;
        C.defer = defer;
        if (defer) {
            C.jobs = jobsl_dev_ + (size_t) il * (1 + 2 * FT * NUF);
            if (fill_pend_[il] && !rec) {  // the slots this layer admitted last pass are filled (graphs: at replay)
                MK("moe pre");
                q_.ext_oneapi_submit_barrier({fill_ev_[il]});
                fill_pend_[il] = 0;
                MK("moe fillwait");
            }
        }
    }
    const uint8_t ** pg = f_ptr_, ** pu = f_ptr_ + FT * NUF, ** pd = f_ptr_ + 2 * FT * NUF;
    uint32_t * ctr = (uint32_t *) f_ctr_;
    static const bool uq = !getenv("Q4_NO_UNIQ");  // each distinct expert of the batch decoded once
    const UOut U = uq ? UOut{f_uw_, f_nu_} : UOut{};
    sycl::event rev;
    if (T == 1) rev = k_router_topk<1>(q_, T, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
    else if (T == 2) rev = k_router_topk<2>(q_, T, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
    else if (T <= 4) rev = k_router_topk<4>(q_, T, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
    else rev = k_router_topk<FT>(q_, T, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
    MK("moe router");

    {  // Q4_ROUTE_LOG: the routed experts of each token and layer (developer aid; syncs every layer)
        static FILE * rlog = getenv("Q4_ROUTE_LOG") ? std::fopen(getenv("Q4_ROUTE_LOG"), "ab") : nullptr;
        if (rlog && !rec) {
            int32_t ids[FT * NUF];
            q_.memcpy(ids, f_ids_, (size_t) T * NUF * sizeof(int32_t)).wait();
            for (int t = 0; t < T; ++t) {
                std::fprintf(rlog, "%d %d", pos0 + t, il);
                for (int k = 0; k < NUF; ++k) std::fprintf(rlog, " %d", ids[t * NUF + k]);
                std::fprintf(rlog, "\n");
            }
            if (il + 1 == h.n_layer) std::fflush(rlog);
        }
    }
    dcache_dirty_ = true;
    const int FF = h.n_ff_exp;
    if (uq) {
        auto gu5 = [&](auto ftag, auto stag) {
            constexpr uint32_t F = decltype(ftag)::value, FS = decltype(stag)::value;
            auto go = [&](auto nt) {
                k_fgu5<F, FS, decltype(nt)::value>(q_, T, FF, D, pg, pu, pd, f_csrc_, f_nu_, es.d, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp,
                                                   xq, xd, xs, f_aq_, f_ad_, f_as_, f_sq_, f_sd_, f_ss_);
            };
            if (T == 1) go(std::integral_constant<int, 1>{});
            else if (T == 2) go(std::integral_constant<int, 2>{});
            else if (T <= 4) go(std::integral_constant<int, 4>{});
            else go(std::integral_constant<int, FT>{});
        };
        auto gu5_s = [&](auto ftag) {
            if (L.gate_shexp.ktype == q::Q5_KR) gu5(ftag, std::integral_constant<uint32_t, q::Q5_KR>{});
            else if (L.gate_shexp.ktype == q::Q4_KR) gu5(ftag, std::integral_constant<uint32_t, q::Q4_KR>{});
            else if (L.gate_shexp.ktype == q::Q8_0R) gu5(ftag, std::integral_constant<uint32_t, q::Q8_0R>{});
            else throw std::runtime_error("qwen4 fused: shared expert format");
        };
        switch (L.gate_exps.ktype) {
            case IQ3_XXSR: gu5_s(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
            case IQ3_SR: gu5_s(std::integral_constant<uint32_t, IQ3_SR>{}); break;
            case IQ4_XSR: gu5_s(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
            case q::Q4_K: gu5_s(std::integral_constant<uint32_t, q::Q4_K>{}); break;
            case q::Q5_K: gu5_s(std::integral_constant<uint32_t, q::Q5_K>{}); break;
            case Q4_KE: gu5_s(std::integral_constant<uint32_t, Q4_KE>{}); break;
            case Q5_KE: gu5_s(std::integral_constant<uint32_t, Q5_KE>{}); break;
            default: throw std::runtime_error("qwen4 fused: expert gate format");
        }
        MK("moe gu");
        auto dn5 = [&](auto dtag, auto stag) {
            constexpr uint32_t FD = decltype(dtag)::value, FS = decltype(stag)::value;
            auto go = [&](auto nt) {
                k_fdown5<FD, FS, decltype(nt)::value>(q_, T, D, FF, pd, f_nu_, f_uw_, L.down_exps.row_bytes, f_aq_, f_ad_, f_as_, L.down_shexp,
                                                      f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
            };
            if (T == 1) go(std::integral_constant<int, 1>{});
            else if (T == 2) go(std::integral_constant<int, 2>{});
            else if (T <= 4) go(std::integral_constant<int, 4>{});
            else go(std::integral_constant<int, FT>{});
        };
        auto dn5_s = [&](auto dtag) {
            if (L.down_shexp.ktype == q::Q5_KR) dn5(dtag, std::integral_constant<uint32_t, q::Q5_KR>{});
            else if (L.down_shexp.ktype == q::Q4_KR) dn5(dtag, std::integral_constant<uint32_t, q::Q4_KR>{});
            else if (L.down_shexp.ktype == q::Q8_0R) dn5(dtag, std::integral_constant<uint32_t, q::Q8_0R>{});
            else throw std::runtime_error("qwen4 fused: shared down format");
        };
        switch (L.down_exps.ktype) {
            case IQ3_SR: dn5_s(std::integral_constant<uint32_t, IQ3_SR>{}); break;
            case IQ4_XSR: dn5_s(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
            case IQ3_XXSR: dn5_s(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
            case q::Q5_K: dn5_s(std::integral_constant<uint32_t, q::Q5_K>{}); break;
            case q::Q6_K: dn5_s(std::integral_constant<uint32_t, q::Q6_K>{}); break;
            case Q4_KE: dn5_s(std::integral_constant<uint32_t, Q4_KE>{}); break;
            case Q5_KE: dn5_s(std::integral_constant<uint32_t, Q5_KE>{}); break;
            case Q6_KE: dn5_s(std::integral_constant<uint32_t, Q6_KE>{}); break;
            default: throw std::runtime_error("qwen4 fused: expert down format");
        }
        if (cpum) {
            // the missing experts on the CPU while the GPU runs the cached ones, added to the output by a kernel
            // the host queues when they are done (a kernel cannot wait for the host: host memory writes are not
            // seen while it runs, and a copy into device memory on another queue did not arrive in time)
            if (rec) rec->cut(2000 + il);  // the host's part between graph segments
            else if (cpu_defer_) {
                const int k = hev_i_;
                hev_i_ ^= 1;
                const sycl::event e = hev_->arm(k);
                const float * cy = cy_host_;
                float * o = f_out_;
                q_.submit([&](sycl::handler & hh) {
                    hh.depends_on(e);
                    hh.parallel_for(sycl::range<1>((size_t) T * D), [=](sycl::id<1> i) { o[i] += cy[i]; });
                });
                cpu_pend_ = il;
                cpu_pend_T_ = T;
                cpu_pend_seq_ = C.seq;
                cpu_pend_rev_ = rev;
                cpu_pend_sig_ = k;
            } else cpu_host(il, T, C.seq, &rev);
            MK("moe cpu");
        }
    } else {
    auto gu = [&](auto ftag, auto stag) {
        constexpr uint32_t F = decltype(ftag)::value, FS = decltype(stag)::value;
        static const bool hr = getenv("Q4_HOSTREAD") != nullptr, cbx = getenv("Q4_CBX") != nullptr;
        if (cbx) k_fgu4<F, FS, false, true>(q_, T, FF, D, pg, pu, pd, f_csrc_, es.d, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp, xq, xd, xs, f_aq_, f_ad_, f_as_,
                      f_sq_, f_sd_, f_ss_);
        else if (hr) k_fgu4<F, FS, true>(q_, T, FF, D, pg, pu, pd, f_csrc_, es.d, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp, xq, xd, xs, f_aq_, f_ad_, f_as_,
                      f_sq_, f_sd_, f_ss_);
        else k_fgu4<F, FS>(q_, T, FF, D, pg, pu, pd, f_csrc_, es.d, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp, xq, xd, xs, f_aq_, f_ad_, f_as_,
                      f_sq_, f_sd_, f_ss_);
    };
    auto gu_s = [&](auto ftag) {
        if (L.gate_shexp.ktype == q::Q5_KR) gu(ftag, std::integral_constant<uint32_t, q::Q5_KR>{});
        else if (L.gate_shexp.ktype == q::Q4_KR) gu(ftag, std::integral_constant<uint32_t, q::Q4_KR>{});
        else throw std::runtime_error("qwen4 fused: shared expert format");
    };
    switch (L.gate_exps.ktype) {
        case IQ3_XXSR: gu_s(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
        case IQ3_SR: gu_s(std::integral_constant<uint32_t, IQ3_SR>{}); break;
        case IQ4_XSR: gu_s(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
        default: throw std::runtime_error("qwen4 fused: expert gate format");
    }
    MK("moe gu");
    auto dn = [&](auto dtag, auto stag) {
        constexpr uint32_t FD = decltype(dtag)::value, FS = decltype(stag)::value;
        static const bool cbx = getenv("Q4_CBX") != nullptr;  // signed codebook in local memory: measured slower
        if (cbx) k_fdown<FD, FS, true>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_,
                        f_sg_, f_out_);
        else k_fdown<FD, FS>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_,
                        f_sg_, f_out_);
    };
    auto dn_s = [&](auto dtag) {
        if (L.down_shexp.ktype == q::Q5_KR) dn(dtag, std::integral_constant<uint32_t, q::Q5_KR>{});
        else if (L.down_shexp.ktype == q::Q4_KR) dn(dtag, std::integral_constant<uint32_t, q::Q4_KR>{});
        else throw std::runtime_error("qwen4 fused: shared down format");
    };
    switch (L.down_exps.ktype) {
        case IQ3_SR: dn_s(std::integral_constant<uint32_t, IQ3_SR>{}); break;
        case IQ4_XSR: dn_s(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
        case IQ3_XXSR: dn_s(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
        default: throw std::runtime_error("qwen4 fused: expert down format");
    }
    }
}

void Engine::fbody(int T, int pos0, bool copy_logits, bool sel, FGraph * rec) {
    const Hp & h = m_.hp;
    std::future<void> ple_fut;
    static const bool ple_async = !getenv("Q4_PLE_SYNC");
    if (!rec && ple_async && cpu_) ple_fut = std::async(std::launch::async, [this, pos0, T] { fple_rows(pos0, T); });
    const int D = h.n_embd, HD = h.hc * D, V = h.n_vocab;
    const float eps = h.eps;
    // Q4_SKIP (timing experiments only, wrong output): comma list of hc, dn, qsa, moe, head
    static const std::string skip = getenv("Q4_SKIP") ? getenv("Q4_SKIP") : "";
    const bool sk_hc = skip.find("hc") != std::string::npos, sk_dn = skip.find("dn") != std::string::npos,
               sk_qsa = skip.find("qsa") != std::string::npos, sk_moe = skip.find("moe") != std::string::npos,
               sk_head = skip.find("head") != std::string::npos, sk_ple = skip.find("ple") != std::string::npos;
    // Q4_KPROF (needs a profiling queue): device time between markers, per label, printed every 32 steps
    static const bool kprof = getenv("Q4_KPROF") != nullptr;
    std::vector<std::pair<const char *, sycl::event>> marks;
    auto MK = [&](const char * lab) {
        if (kprof) marks.emplace_back(lab, q_.ext_oneapi_submit_barrier());
    };
    // Q4_FDUMP=pos: token 0's intermediate buffers of the pass at that position, to /tmp-free files q4dump_T<T>.bin
    static const int dpos = getenv("Q4_FDUMP") ? atoi(getenv("Q4_FDUMP")) : -1;
    FILE * df = nullptr;
    if (pos0 == dpos && !rec) {
        char fn[256];
        std::snprintf(fn, sizeof fn, "%s/q4dump_T%d.bin", getenv("Q4_FDUMP_DIR") ? getenv("Q4_FDUMP_DIR") : ".", T);
        df = std::fopen(fn, "wb");
    }
    auto DUMP = [&](const float * p, size_t n) {
        if (!df) return;
        std::vector<float> v(n);
        q_.memcpy(v.data(), p, n * sizeof(float)).wait();
        std::fwrite(v.data(), sizeof(float), n, df);
    };
    q_.memcpy(f_tok_, f_tok_host_, (size_t) T * sizeof(int32_t));
    q_.memcpy(f_pos_, f_pos_host_, sizeof(int32_t));
    MK("upload");
    // embedding -> the 4 streams
    {
        const int32_t * dt = f_tok_;
        const uint8_t * ep = m_.tok_embd.p;
        const size_t erb = m_.tok_embd.row_bytes;
        float * r = f_res_;
        q_.parallel_for(sycl::range<1>((size_t) T * D / 32), [=](sycl::id<1> c) {
            const int tt = (int) c[0] / (D / 32), e0 = ((int) c[0] % (D / 32)) * 32;
            float v[32];
            q::decode32(q::IQ4_NL, ep + (size_t) dt[tt] * erb + (e0 / 32) * 18, 0, v);
            for (int j = 0; j < 32; ++j)
                for (int s = 0; s < 4; ++s) r[(size_t) tt * HD + s * D + e0 + j] = v[j];
        });
    }
    int8_t * xq = f_q_;
    float * xd = f_qd_, * xs = f_qs_;
    const float * add_out = nullptr, * add_inj = nullptr;  // the previous block's output to combine into the residual
    static const bool pd1 = !getenv("Q4_OLD_HCPRE");  // hc pre + down in one launch (residual ping-pong f_res_ / f_res2_)
    float * rc = f_res_, * ro = f_res2_;
    auto mixer = [&](const Wt & norm, const Wt & down, const Wt & up, float * lo) {
        if (sk_hc) return;
        if (pd1) {
            hcpd(q_, T, rc, add_out ? ro : nullptr, add_out, add_inj, 264, norm.f32(), f_xn_, down, lo, 264, 1.0f / (float) h.hc, eps);
            if (add_out) std::swap(rc, ro);
            MK("hc down");
        } else {
        k_hcpre(q_, T, rc, add_out, add_inj, 264, norm.f32(), f_xn_, xq, xd, xs, eps);
        MK("hc pre");
        FSegs sd;
        sd.add(down, lo, 264, 1.0f / (float) h.hc);
        fmv(q_, down.ktype, sd, HD, T, xq, xd, xs);
        MK("hc down");
        }
        hcupmix(q_, T, lo, 264, up, f_xn_, f_mixed_, xq, xd, xs);
        MK("hc upmix");
    };
    static const bool nodefer = getenv("Q4_KPROF") || getenv("Q4_ROUTE_LOG") || getenv("Q4_PRED_LOG") || getenv("Q4_IDXPROF");
    // the deferred handoff (developer aids that wait inside the pass: off; tensor parallel: the exchange after the MoE
    // needs the CPU's part first)
    cpu_defer_ = hev_ && !rec && !nodefer && !link_;
    for (int il = 0; il < h.n_layer; ++il) {
        const Layer & L = m_.layers[il];
        if (il == h.ple_layer && !sk_ple) {
            if (!rec) {  // started on a helper thread with the pass (the host is busy with layer 0's CPU experts by now)
                if (ple_fut.valid()) ple_fut.get();
                else fple_rows(pos0, T);
            }
            q_.memcpy(f_emb_, f_emb_host_, (size_t) T * D * sizeof(float));
            if (add_out) {  // combine the previous block first (the n-gram gate reads the residual)
                k_hcpre(q_, T, rc, add_out, add_inj, 264, L.hc_attn_norm.f32(), f_xn_, xq, xd, xs, eps);
                add_out = add_inj = nullptr;
            }
            FSegs sp;
            sp.add(L.ple_key, f_key_, HD);
            sp.add(L.ple_value, f_val_, D);
            fmvf(q_, L.ple_key.ktype, sp, D, T, f_emb_, D);
            k_fple(q_, T, f_key_, f_val_, rc, L.ple_norm_key.f32(), L.ple_norm_query.f32(), L.ple_norm_conv.f32(), L.ple_conv1d.p,
                   L.ple_conv1d.type, ple_hist_, save_on_ ? ple_save_ : nullptr, f_nrm_, eps);
            MK("ple");
        }
        DUMP(rc, HD);
        DUMP(f_lo_f_, 264);
        DUMP(f_out_, D);
        mixer(L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, f_lo_a_);
        static FILE * plog = getenv("Q4_PRED_LOG") ? std::fopen(getenv("Q4_PRED_LOG"), "ab") : nullptr;  // developer aid
        auto predict = [&](int lt, const char * tag) {
            if (!plog || rec || lt >= h.n_layer) return;
            FSegs sr;
            sr.add(m_.layers[lt].gate_inp, f_lg_, LGS);
            fmvf(q_, m_.layers[lt].gate_inp.ktype, sr, D, T, f_mixed_, D);
            k_top12(q_, T, f_lg_, f_ids_);
            int32_t ids[FT * 12];
            q_.memcpy(ids, f_ids_, (size_t) T * 12 * sizeof(int32_t)).wait();
            for (int t = 0; t < T; ++t) {
                std::fprintf(plog, "%s %d %d", tag, pos0 + t, lt);
                for (int k = 0; k < 12; ++k) std::fprintf(plog, " %d", ids[t * 12 + k]);
                std::fprintf(plog, "\n");
            }
        };
        predict(il, "A");      // this layer's router on its attention input
        predict(il + 1, "A1");  // the next layer's
        DUMP(rc, HD);
        DUMP(f_xn_, HD);
        DUMP(f_lo_a_, 264);
        DUMP(f_mixed_, D);
        if (h.recurrent[il] && sk_dn) {
        } else if (!h.recurrent[il] && sk_qsa) {
        } else if (h.recurrent[il]) {
            const int QW = h.conv_ch() + h.value_dim();
            FSegs s1, s2;
            s1.add(L.qkv_gate, f_qkvz_, QW);
            static const bool mrg = !getenv("Q4_NO_BAMERGE");
            if (mrg && L.qkv_gate.ktype == q::Q5_KR && L.beta_alpha.ktype == q::Q8_0R && QW % 16 == 0) {
                // one launch: qkvz rows (Q5_KR) then the 64 beta / alpha rows (Q8_0R); 16 rows a work-group
                s1.add(L.beta_alpha, f_ba_, 2 * h.ssm_heads);
                if (T == 1) k_fmv4<q::Q5_KR, 1, 2, 2, q::Q8_0R>(q_, s1, D, T, xq, xd, xs);
                else if (T == 2) k_fmv4<q::Q5_KR, 2, 2, 2, q::Q8_0R>(q_, s1, D, T, xq, xd, xs);
                else k_fmv4<q::Q5_KR, FT, 2, 2, q::Q8_0R>(q_, s1, D, T, xq, xd, xs);
                MK("dn qkvz");
            } else {
                s2.add(L.beta_alpha, f_ba_, 2 * h.ssm_heads);
                fmv(q_, L.qkv_gate.ktype, s1, D, T, xq, xd, xs);
                MK("dn qkvz");
                fmv(q_, L.beta_alpha.ktype, s2, D, T, xq, xd, xs);
                MK("dn ba");
            }
            static const bool rec2 = getenv("Q4_DREC2") != nullptr;  // fused conv + recurrence: measured slower (16 work-groups)
            if (rec2) {
                k_drec2(q_, T, f_qkvz_, QW, conv_[il], save_on_ ? conv_save_[il] : nullptr, L.conv1d.f32(), f_ba_, L.dt_bias.f32(), L.ssm_a.f32(),
                        ssm_[il], save_on_ ? ssm_save_[il] : nullptr, L.ssm_norm.f32(), xq, xd, xs, eps, h.ssm_groups, h.ssm_heads);
                MK("dn recur");
            } else {
            k_dconv(q_, T, f_qkvz_, QW, conv_[il], save_on_ ? conv_save_[il] : nullptr, L.conv1d.f32(), f_cv_, f_ba_, L.dt_bias.f32(),
                    L.ssm_a.f32(), f_gb_, eps, h.ssm_groups, h.ssm_heads);
            MK("dn conv");
            k_drec(q_, T, f_cv_, f_gb_, ssm_[il], save_on_ ? ssm_save_[il] : nullptr, L.ssm_norm.f32(), f_qkvz_, QW, xq, xd, xs, eps,
                   h.ssm_groups, h.ssm_heads);
            MK("dn recur");
            }
            FSegs so;
            so.add(L.ssm_out, f_out_, D);
            fmv(q_, L.ssm_out.ktype, so, h.value_dim(), T, xq, xd, xs);
            MK("dn out");
        } else {
            FSegs s1, sk;
            s1.add(L.wq, f_qf_, h.n_head * 2 * h.head_dim);
            s1.add(L.wk, f_kf_, h.n_head_kv * h.head_dim);
            s1.add(L.wv, f_vf_, h.n_head_kv * h.head_dim);
            fmv(q_, L.wq.ktype, s1, D, T, xq, xd, xs);
            MK("qsa qkv");
            sk.add(L.idx_k, f_kr_, h.idx_dim);
            fmvf(q_, L.idx_k.ktype, sk, D, T, f_mixed_, D);
            MK("qsa idxk");
            k_qrope(q_, T, f_pos_, f_qf_, f_kf_, f_vf_, L.q_norm.f32(), L.k_norm.f32(), kc_[il], vc_[il], kv_bits_, f_kr_, kraw_[il], kring_,
                    h.rope_base, h.rope_dims, eps, h.n_head_kv);
            MK("qsa rope");
            k_pool(q_, T, f_pos_, kraw_[il], kring_, L.idx_k_norm.f32(), kpl_[il], h.rope_base, h.rope_dims, eps);
            MK("qsa pool");
            // the selection (list mode) once past top_k / pool blocks: host-driven, outside a recorded graph
            if (!rec) index_step(il, T, pos0, f_mixed_, false);
            else if (sel) rec->cut(il);
            MK("qsa index");
            const int32_t * sl = sel ? sel_ : nullptr;
            static const bool oldatt = getenv("Q4_OLD_FATTN") != nullptr;
            if (oldatt && kv_bits_ == 16)
                k_fattn(q_, T, f_pos_, f_qf_, (const sycl::half *) kc_[il], (const sycl::half *) vc_[il], sl, sel_n_, SEL_MAX, att_part_, h.n_head_kv);
            else k_fattn2(q_, T, f_pos_, f_qf_, kc_[il], vc_[il], kv_bits_, sl, sel_n_, SEL_MAX, att_part_, h.n_head_kv);
            MK("qsa attn");
            k_fattcomb(q_, T, f_pos_, f_qf_, sl, sel_n_, SEL_MAX, att_part_, xq, xd, xs, h.n_head_kv);
            MK("qsa comb");
            FSegs so;
            so.add(L.wo, f_out_, D);
            fmv(q_, L.wo.ktype, so, h.n_head * h.head_dim, T, xq, xd, xs);
            MK("qsa wo");
        }
        xchg(f_out_, (size_t) T * D);
        DUMP(f_out_, D);
        if (h.recurrent[il]) {
            DUMP(f_qkvz_, 12288);
            DUMP(f_cv_, 8192);
        }
        add_out = f_out_;
        add_inj = f_lo_a_ + 256;
        mixer(L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, f_lo_f_);
        DUMP(f_mixed_, D);
        predict(il + 1, "N");  // the next layer's router on this layer's FFN input
        predict(il + 2, "N2");
        // MoE: router (+ the shared expert's gate), top 8 with weight pointers, gate-up-act, down summed with the shared
        static const bool moe3 = !getenv("Q4_MOE2");  // router + top-k one launch, expert copies inside the gate-up kernel
        if (!sk_moe && dcache_ && moe3) {
            fused_moe(il, T, pos0, rec, MK);
        } else if (!sk_moe) {
            std::optional<sycl::event> down_ev;
            FSegs sr;
            sr.add(L.gate_inp, f_lg_, LGS);
            sr.add(L.gate_inp_shexp, f_lg_ + 256, LGS);
            fmvf(q_, L.gate_inp.ktype, sr, D, T, f_mixed_, D);
            MK("moe router");
            const ExpertSizes & es = esz_[il];
            ExpPtrs E{cmap_dev_ + (size_t) il * h.n_expert, hptr_dev_ + (size_t) il * h.n_expert * 3, cnt_dev_ + (size_t) il * h.n_expert,
                      cache_[il], es.g, es.u, es.total, getenv("Q4_FORCEHIT") ? slots_ : 0, kprof ? (uint32_t *) f_miss_ : nullptr};
            E.cache2 = lend_ ? cache2_[il] : nullptr;
            E.S1 = S1_;
            const uint8_t ** pg = f_ptr_, ** pu = f_ptr_ + FT * NUF, ** pd = f_ptr_ + 2 * FT * NUF;
            if (dcache_) {
                static const float decay = getenv("Q4_DECAY") ? (float) atof(getenv("Q4_DECAY")) : 0.97f;
                DCache C{cmap_dev_ + (size_t) il * h.n_expert, slote_dev_ + (size_t) il * std::max(slots_, 1), score_dev_ + (size_t) il * h.n_expert,
                         hptr_dev_ + (size_t) il * h.n_expert * 3, cache_[il], es.g, es.u, es.d, es.total, slots_, decay, jobs_dev_};
                C.cache2 = lend_ ? cache2_[il] : nullptr;
                C.S1 = S1_;
                k_ftopk2(q_, T, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C);
                MK("moe topk");
                static const bool split = getenv("Q4_FILL_SPLIT") != nullptr;  // measured: no gain
                if (split) {
                    // the down matrices on the second queue while the gate-up kernels run
                    const sycl::event e1 = q_.ext_oneapi_submit_barrier();
                    cq2_->ext_oneapi_submit_barrier({e1});
                    down_ev = k_fill(*cq2_, C, T, nullptr, es.g + es.u, es.g + es.u + es.d);
                    k_fill(q_, C, T, kprof ? (uint32_t *) f_miss_ : nullptr, 0, es.g + es.u);
                } else if (rec) {
                    rec->cut(1000 + il);
                } else if (!getenv("Q4_NOFILL")) {  // Q4_NOFILL: timing experiments only (wrong output)
                    fill_layer(il, T);
                }
                MK("moe fill");
                dcache_dirty_ = true;
            } else {
                k_ftopk(q_, T, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, E);
                MK("moe topk");
            }
            static FILE * rlog = getenv("Q4_ROUTE_LOG") ? std::fopen(getenv("Q4_ROUTE_LOG"), "ab") : nullptr;  // developer aid
            if (rlog && !rec) {
                int32_t ids[FT * NUF];
                q_.memcpy(ids, f_ids_, (size_t) T * NUF * sizeof(int32_t)).wait();
                for (int t = 0; t < T; ++t) {
                    std::fprintf(rlog, "%d %d", pos0 + t, il);
                    for (int k = 0; k < NUF; ++k) std::fprintf(rlog, " %d", ids[t * NUF + k]);
                    std::fprintf(rlog, "\n");
                }
                if (il + 1 == h.n_layer) std::fflush(rlog);
            }
            const int FF = h.n_ff_exp, NP = T * NUF;
            auto gu = [&](auto ftag) {
                constexpr uint32_t F = decltype(ftag)::value;
                k_fgu<F, false>(q_, NP, NUF, FF, D, pg, pu, L.gate_exps.row_bytes, Wt{}, Wt{}, xq, xd, xs, f_aq_, f_ad_, f_as_);
            };
            switch (L.gate_exps.ktype) {
                case IQ3_XXSR: gu(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
                case IQ3_SR: gu(std::integral_constant<uint32_t, IQ3_SR>{}); break;
                case IQ4_XSR: gu(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
                case q::Q4_K: gu(std::integral_constant<uint32_t, q::Q4_K>{}); break;
                case q::Q5_K: gu(std::integral_constant<uint32_t, q::Q5_K>{}); break;
                case Q4_KE: gu(std::integral_constant<uint32_t, Q4_KE>{}); break;
                case Q5_KE: gu(std::integral_constant<uint32_t, Q5_KE>{}); break;
                default: throw std::runtime_error("qwen4 fused: expert gate format");
            }
            MK("moe gu");
            switch (L.gate_shexp.ktype) {
                case q::Q5_KR: k_fgu<q::Q5_KR, true>(q_, T, 1, h.n_ff_shexp, D, nullptr, nullptr, 0, L.gate_shexp, L.up_shexp, xq, xd, xs, f_sq_, f_sd_, f_ss_); break;
                case q::Q4_KR: k_fgu<q::Q4_KR, true>(q_, T, 1, h.n_ff_shexp, D, nullptr, nullptr, 0, L.gate_shexp, L.up_shexp, xq, xd, xs, f_sq_, f_sd_, f_ss_); break;
                case q::Q8_0R: k_fgu<q::Q8_0R, true>(q_, T, 1, h.n_ff_shexp, D, nullptr, nullptr, 0, L.gate_shexp, L.up_shexp, xq, xd, xs, f_sq_, f_sd_, f_ss_); break;
                default: throw std::runtime_error("qwen4 fused: shared expert format");
            }
            MK("moe gu shared");
            if (dcache_ && down_ev) q_.ext_oneapi_submit_barrier({*down_ev});
            auto dn = [&](auto dtag, auto stag) {
                constexpr uint32_t FD = decltype(dtag)::value, FS = decltype(stag)::value;
                k_fdown<FD, FS>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_,
                                f_sg_, f_out_);
            };
            auto dn_s = [&](auto dtag) {
                if (L.down_shexp.ktype == q::Q5_KR) dn(dtag, std::integral_constant<uint32_t, q::Q5_KR>{});
                else if (L.down_shexp.ktype == q::Q4_KR) dn(dtag, std::integral_constant<uint32_t, q::Q4_KR>{});
                else if (L.down_shexp.ktype == q::Q8_0R) dn(dtag, std::integral_constant<uint32_t, q::Q8_0R>{});
                else throw std::runtime_error("qwen4 fused: shared down format");
            };
            switch (L.down_exps.ktype) {
                case IQ3_SR: dn_s(std::integral_constant<uint32_t, IQ3_SR>{}); break;
                case IQ4_XSR: dn_s(std::integral_constant<uint32_t, IQ4_XSR>{}); break;
                case IQ3_XXSR: dn_s(std::integral_constant<uint32_t, IQ3_XXSR>{}); break;
                case q::Q4_K: dn_s(std::integral_constant<uint32_t, q::Q4_K>{}); break;
                case q::Q5_K: dn_s(std::integral_constant<uint32_t, q::Q5_K>{}); break;
                case q::Q6_K: dn_s(std::integral_constant<uint32_t, q::Q6_K>{}); break;
                case Q4_KE: dn_s(std::integral_constant<uint32_t, Q4_KE>{}); break;
                case Q5_KE: dn_s(std::integral_constant<uint32_t, Q5_KE>{}); break;
                case Q6_KE: dn_s(std::integral_constant<uint32_t, Q6_KE>{}); break;
                default: throw std::runtime_error("qwen4 fused: expert down format");
            }
        }
        MK("moe down");
        xchg(f_out_, (size_t) T * D);
        DUMP(f_lg_, LGS);
        DUMP(f_out_, D);
        DUMP(f_lo_f_, 264);
        add_out = f_out_;
        add_inj = f_lo_f_ + 256;
    }
    if (cpu_pend_ >= 0) cpu_flush();
    cpu_defer_ = false;
    // the final residual (the MTP block's input) and the output mixer, head, argmax
    if (pd1) {
        hcpd(q_, T, rc, ro, add_out, add_inj, 264, m_.out_hc_norm.f32(), f_xn_, m_.out_hc_down, f_lo_a_, 264, 1.0f / (float) h.hc, eps);
        std::swap(rc, ro);
    } else {
        k_hcpre(q_, T, rc, add_out, add_inj, 264, m_.out_hc_norm.f32(), f_xn_, xq, xd, xs, eps);
    }
    q_.memcpy(b_res_, rc, (size_t) T * HD * sizeof(float));
    if (pending_h_) q_.memcpy(pending_h_, rc + (size_t) (T - 1) * HD, (size_t) HD * sizeof(float));
    {
        if (!pd1) {
            FSegs sd;
            sd.add(m_.out_hc_down, f_lo_a_, 264, 1.0f / (float) h.hc);
            fmv(q_, m_.out_hc_down.ktype, sd, HD, T, xq, xd, xs);
        }
        hcupmix(q_, T, f_lo_a_, 264, m_.out_hc_up, f_xn_, f_mixed_, xq, xd, xs);
        FSegs so;
        so.add(m_.output, f_logits_, V);
        MK("final mix");
        if (!sk_head) fmv(q_, m_.output.ktype, so, D, T, xq, xd, xs);
        MK("head");
        k_argmax(q_, T, f_logits_, V, f_am_);
        q_.memcpy(f_am_host_, f_am_, (size_t) T * sizeof(int32_t));
    }
    if (copy_logits) q_.memcpy(f_lhost_, f_logits_, (size_t) T * V * sizeof(float));
    if (df) std::fclose(df);
    if (rec) return;
    if (kprof) q_.wait();
    if (kprof && marks.size() > 1) {
        static std::map<int, std::map<std::string, double>> accs;  // per pass width T
        static std::map<int, int> ns;
        auto & acc = accs[T];
        int & n = ns[T];
        uint64_t prev = marks[0].second.get_profiling_info<sycl::info::event_profiling::command_end>();
        for (size_t i = 1; i < marks.size(); ++i) {
            const uint64_t e = marks[i].second.get_profiling_info<sycl::info::event_profiling::command_end>();
            acc[marks[i].first] += (double) (e - prev) / 1e6;
            prev = e;
        }
        if (++n % 32 == 0) {
            double tot = 0;
            for (auto & [k, v] : acc) tot += v;
            std::fprintf(stderr, "kprof T=%d per pass (ms):", T);
            for (auto & [k, v] : acc) std::fprintf(stderr, " %s %.3f,", k.c_str(), v / 32);
            uint32_t mc[2];
            q_.memcpy(mc, f_miss_, sizeof mc).wait();
            q_.fill((uint32_t *) f_miss_, 0u, 2).wait();
            std::fprintf(stderr, " total %.2f; expert misses %u of %u (%.1f%%)\n", tot / 32, mc[1], mc[0], 100.0 * mc[1] / std::max(1u, mc[0]));
            acc.clear();
        }
    }
}

}  // namespace ink::qwen4

namespace ink::qwen4 {

void Engine::ftest() {
    const Hp & h = m_.hp;
    const int D = h.n_embd, HD = h.hc * D;
    const int T = getenv("Q4_FTEST_T") ? atoi(getenv("Q4_FTEST_T")) : 1;
    std::vector<int> dn, qs;
    for (int il = 0; il < h.n_layer; ++il) (h.recurrent[il] ? dn : qs).push_back(il);
    auto wbytes = [](const Wt & w) { return (double) (w.row_bytes + w.arb + w.arb2) * w.ne[1]; };
    // fill the activations with something finite
    q_.fill(f_q_, (int8_t) 1, FT * 16384);
    q_.fill(f_qd_, 0.01f, FT * 512);
    q_.fill(f_qs_, 0.0f, FT * 512);
    q_.fill(f_mixed_, 0.01f, FT * D);
    q_.fill(f_xn_, 0.01f, FT * HD);
    q_.fill(f_lo_a_, 0.01f, FT * 264);
    q_.fill(f_res_, 0.01f, FT * HD);
    q_.fill(f_out_, 0.01f, FT * D);
    q_.wait();
    auto run = [&](const char * name, double bytes, auto && fn) {
        for (int i = 0; i < 8; ++i) fn(i);
        q_.wait();
        const int R = 240;
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < R; ++i) fn(i);
        q_.wait();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / R;
        std::fprintf(stderr, "ftest T=%d %-22s %8.2f us  %7.1f GB/s\n", T, name, us, bytes / us / 1e3);
    };
    run("empty", 0, [&](int) { q_.single_task([=]() {}); });
    {
        namespace sx = sycl::ext::oneapi::experimental;
        float * buf = f_out_;
        auto chain = [&](int n) {
            for (int i = 0; i < n; ++i)
                q_.parallel_for(sycl::nd_range<1>(256 * 8, 256), [=](sycl::nd_item<1> it) {
                    const size_t g = it.get_global_id(0);
                    buf[g] = buf[g] * 0.5f + 1.0f;
                });
        };
        run("chain100 direct", 0, [&](int) { chain(100); });
        sx::command_graph<sx::graph_state::modifiable> g(q_.get_context(), q_.get_device());
        g.begin_recording(q_);
        chain(100);
        g.end_recording(q_);
        auto ex = g.finalize();
        run("chain100 graph", 0, [&](int) { q_.ext_oneapi_graph(ex); });
    }
    auto rd = [&](const uint8_t * p, size_t n, int per) {  // read n bytes, 16 per load, `per` loads a work-item
        const size_t items = n / 16 / per;
        uint32_t * o = (uint32_t *) f_am_;
        q_.parallel_for(sycl::nd_range<1>((items + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i >= items) return;
            uint32_t a = 0;
            const sycl::uint4 * v = (const sycl::uint4 *) p;
            for (int k = 0; k < per; ++k) {
                const sycl::uint4 w = v[i + (size_t) k * items];
                a ^= w[0] ^ w[1] ^ w[2] ^ w[3];
            }
            if (a == 0x12345678u) o[0] = a;
        });
    };
    for (int per : {1, 4, 16}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "read head x%d", per);
        run(nm, (double) m_.output.row_bytes * m_.output.ne[1], [&](int) { rd(m_.output.p, m_.output.row_bytes * m_.output.ne[1], per); });
        std::snprintf(nm, sizeof nm, "read ssm_out x%d", per);
        run(nm, (double) m_.layers[0].ssm_out.row_bytes * 2048, [&](int i) {
            const Wt & w = m_.layers[dn[i % dn.size()]].ssm_out;
            rd(w.p, w.row_bytes * 2048, per);
        });
        std::snprintf(nm, sizeof nm, "read hc_down x%d", per);
        run(nm, (double) m_.layers[0].hc_attn_down.row_bytes * 260, [&](int i) {
            const Wt & w = m_.layers[i % h.n_layer].hc_attn_down;
            rd(w.p, w.row_bytes * 256, per);
        });
    }
    run("hc pre", 0, [&](int) { k_hcpre(q_, T, f_res_, f_out_, f_lo_a_ + 256, 264, m_.layers[0].hc_attn_norm.f32(), f_xn_, f_q_, f_qd_, f_qs_, h.eps); });
    run("hc down", wbytes(m_.layers[0].hc_attn_down), [&](int i) {
        const Layer & L = m_.layers[i % h.n_layer];
        FSegs s;
        s.add(L.hc_attn_down, f_lo_a_, 264, 0.25f);
        fmv(q_, L.hc_attn_down.ktype, s, HD, T, f_q_, f_qd_, f_qs_);
    });
    run("hc upmix", wbytes(m_.layers[0].hc_attn_up), [&](int i) {
        const Layer & L = m_.layers[i % h.n_layer];
        hcupmix(q_, T, f_lo_a_, 264, L.hc_attn_up, f_xn_, f_mixed_, f_q_ + 8 * 16384 / 4, f_qd_ + 1024, f_qs_ + 1024);
    });
    run("dn qkvz", wbytes(m_.layers[0].qkv_gate), [&](int i) {
        const Layer & L = m_.layers[dn[i % dn.size()]];
        FSegs s;
        s.add(L.qkv_gate, f_qkvz_, 12288);
        fmv(q_, L.qkv_gate.ktype, s, D, T, f_q_, f_qd_, f_qs_);
    });
    run("dn ba", wbytes(m_.layers[0].beta_alpha), [&](int i) {
        const Layer & L = m_.layers[dn[i % dn.size()]];
        FSegs s;
        s.add(L.beta_alpha, f_ba_, 64);
        fmv(q_, L.beta_alpha.ktype, s, D, T, f_q_, f_qd_, f_qs_);
    });
    run("dn out", wbytes(m_.layers[0].ssm_out), [&](int i) {
        const Layer & L = m_.layers[dn[i % dn.size()]];
        FSegs s;
        s.add(L.ssm_out, f_out_, D);
        fmv(q_, L.ssm_out.ktype, s, 4096, T, f_q_, f_qd_, f_qs_);
    });
    {
        const Layer & L3 = m_.layers[qs[0]];
        run("qsa qkv", wbytes(L3.wq) + wbytes(L3.wk) + wbytes(L3.wv), [&](int i) {
            const Layer & L = m_.layers[qs[i % qs.size()]];
            FSegs s;
            s.add(L.wq, f_qf_, 8192);
            s.add(L.wk, f_kf_, 512);
            s.add(L.wv, f_vf_, 512);
            fmv(q_, L.wq.ktype, s, D, T, f_q_, f_qd_, f_qs_);
        });
        run("qsa wo", wbytes(L3.wo), [&](int i) {
            const Layer & L = m_.layers[qs[i % qs.size()]];
            FSegs s;
            s.add(L.wo, f_out_, D);
            fmv(q_, L.wo.ktype, s, 4096, T, f_q_, f_qd_, f_qs_);
        });
        run("qsa idxk", wbytes(L3.idx_k), [&](int i) {
            const Layer & L = m_.layers[qs[i % qs.size()]];
            FSegs s;
            s.add(L.idx_k, f_kr_, h.idx_dim);
            fmvf(q_, L.idx_k.ktype, s, D, T, f_mixed_, D);
        });
    }
    run("router", wbytes(m_.layers[0].gate_inp), [&](int i) {
        const Layer & L = m_.layers[i % h.n_layer];
        FSegs s;
        s.add(L.gate_inp, f_lg_, LGS);
        s.add(L.gate_inp_shexp, f_lg_ + 256, LGS);
        fmvf(q_, L.gate_inp.ktype, s, D, T, f_mixed_, D);
    });
    run("head", wbytes(m_.output), [&](int) {
        FSegs s;
        s.add(m_.output, f_logits_, h.n_vocab);
        fmv(q_, m_.output.ktype, s, D, T, f_q_, f_qd_, f_qs_);
    });
    run("argmax", 0, [&](int) { k_argmax(q_, T, f_logits_, h.n_vocab, f_am_); });
    if (dcache_) {  // router + top-k (+ cache) for T = 1, 2, 4
        for (int TT : {1, 2, 4}) {
            const uint8_t ** pg = f_ptr_, ** pu = f_ptr_ + FT * NUF, ** pd = f_ptr_ + 2 * FT * NUF;
            char nm[64];
            std::snprintf(nm, sizeof nm, "router_topk T=%d", TT);
            run(nm, 0, [&](int i) {
                const int il = i % h.n_layer;
                const Layer & L = m_.layers[il];
                const ExpertSizes & es = esz_[il];
                DCache C{cmap_dev_ + (size_t) il * h.n_expert, slote_dev_ + (size_t) il * std::max(slots_, 1), score_dev_ + (size_t) il * h.n_expert,
                         hptr_dev_ + (size_t) il * h.n_expert * 3, cache_[il], es.g, es.u, es.d, es.total, slots_, 0.97f, jobs_dev_, f_csrc_};
                C.cache2 = lend_ ? cache2_[il] : nullptr;
                C.S1 = S1_;
                const UOut U = getenv("Q4_FTEST_NOU") ? UOut{} : UOut{f_uw_, f_nu_};
                uint32_t * ctr = (uint32_t *) f_ctr_;
                if (TT == 1) k_router_topk<1>(q_, TT, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
                else if (TT == 2) k_router_topk<2>(q_, TT, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
                else k_router_topk<FT>(q_, TT, f_mixed_, D, L.gate_inp, L.gate_inp_shexp, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, C, ctr, U);
            });
        }
        q_.wait();
        dcache_dirty_ = true;
    }
    {  // MoE: random router logits, every expert from the cache (slot e % slots)
        std::vector<float> lg((size_t) FT * LGS);
        uint32_t rs = 12345;
        for (float & v : lg) {
            rs = rs * 1664525u + 1013904223u;
            v = (float) (rs >> 8) / 16777216.0f * 4.0f;
        }
        q_.memcpy(f_lg_, lg.data(), lg.size() * sizeof(float)).wait();
        const int FF = h.n_ff_exp;
        const uint8_t ** pg = f_ptr_, ** pu = f_ptr_ + FT * NUF, ** pd = f_ptr_ + 2 * FT * NUF;
        auto topk = [&](int il) {
            const ExpertSizes & es = esz_[il];
            ExpPtrs E{cmap_dev_ + (size_t) il * h.n_expert, hptr_dev_ + (size_t) il * h.n_expert * 3, cnt_dev_ + (size_t) il * h.n_expert,
                      cache_[il], es.g, es.u, es.total, getenv("Q4_FTEST_SLOTS") ? atoi(getenv("Q4_FTEST_SLOTS")) : slots_};
            E.cache2 = lend_ ? cache2_[il] : nullptr;
            E.S1 = S1_;
            k_ftopk(q_, T, f_lg_, f_ids_, f_wts_, pg, pu, pd, f_sg_, E);
        };
        const Layer & L0 = m_.layers[0];
        const double gub = (double) T * NUF * 2 * esz_[0].g, dnb = (double) T * NUF * (esz_[0].total - esz_[0].g - esz_[0].u);
        run("moe topk", 0, [&](int i) { topk(i % h.n_layer); });
        run("moe topk+gu", gub, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.gate_exps.ktype != IQ3_XXSR) return;
            k_fgu<IQ3_XXSR, false>(q_, T * NUF, NUF, FF, D, pg, pu, L.gate_exps.row_bytes, Wt{}, Wt{}, f_q_, f_qd_, f_qs_, f_aq_, f_ad_, f_as_);
        });
        run("moe topk+gu global cb", gub, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.gate_exps.ktype != IQ3_XXSR) return;
            k_fgu<IQ3_XXSR, false, true>(q_, T * NUF, NUF, FF, D, pg, pu, L.gate_exps.row_bytes, Wt{}, Wt{}, f_q_, f_qd_, f_qs_, f_aq_, f_ad_, f_as_);
        });
        run("moe gu shared", 3.0 * (L0.gate_shexp.row_bytes + L0.gate_shexp.arb + L0.gate_shexp.arb2) * 512 * 2 / 3, [&](int i) {
            const Layer & L = m_.layers[i % h.n_layer];
            k_fgu<q::Q5_KR, true>(q_, T, 1, h.n_ff_shexp, D, nullptr, nullptr, 0, L.gate_shexp, L.up_shexp, f_q_, f_qd_, f_qs_, f_sq_, f_sd_, f_ss_);
        });
        run("moe topk+down", dnb, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.down_exps.ktype == IQ3_SR)
                k_fdown<IQ3_SR, q::Q5_KR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
            else if (L.down_exps.ktype == IQ4_XSR)
                k_fdown<IQ4_XSR, q::Q5_KR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
        });
        run("moe topk+gu2 (+shared)", gub, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.gate_exps.ktype != IQ3_XXSR) return;
            k_fgu2<IQ3_XXSR, q::Q5_KR>(q_, T, FF, D, pg, pu, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp, f_q_, f_qd_, f_qs_, f_aq_, f_ad_, f_as_,
                                      f_sq_, f_sd_, f_ss_);
        });
        run("moe topk+gu3 (+shared)", gub, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.gate_exps.ktype != IQ3_XXSR) return;
            k_fgu3<IQ3_XXSR, q::Q5_KR>(q_, T, FF, D, pg, pu, L.gate_exps.row_bytes, L.gate_shexp, L.up_shexp, f_q_, f_qd_, f_qs_, f_aq_, f_ad_, f_as_,
                                      f_sq_, f_sd_, f_ss_);
        });
        run("moe topk+down3", dnb, [&](int i) {
            const int il = i % h.n_layer;
            const Layer & L = m_.layers[il];
            topk(il);
            if (L.down_exps.ktype == IQ3_SR)
                k_fdown3<IQ3_SR, q::Q5_KR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
            else if (L.down_exps.ktype == IQ4_XSR)
                k_fdown3<IQ4_XSR, q::Q5_KR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
        });
        auto dn2 = [&](int il, auto nrt) {
            constexpr int NR = decltype(nrt)::value;
            const Layer & L = m_.layers[il];
            if (L.down_exps.ktype == IQ3_SR)
                k_fdown2<IQ3_SR, q::Q5_KR, NR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
            else if (L.down_exps.ktype == IQ4_XSR)
                k_fdown2<IQ4_XSR, q::Q5_KR, NR>(q_, T, D, FF, pd, L.down_exps.row_bytes, f_wts_, f_aq_, f_ad_, f_as_, L.down_shexp, f_sq_, f_sd_, f_ss_, f_sg_, f_out_);
        };
        run("moe topk+down2 nr1", dnb, [&](int i) {
            topk(i % h.n_layer);
            dn2(i % h.n_layer, std::integral_constant<int, 1>{});
        });
        run("moe topk+down2 nr2", dnb, [&](int i) {
            topk(i % h.n_layer);
            dn2(i % h.n_layer, std::integral_constant<int, 2>{});
        });
    }
    {  // concurrency: a zero-copy reader on a second queue while matvecs run on q_
        sycl::queue q2 = make_queue_in(q_.get_context(), q_.get_device());
        const Layer & L0 = m_.layers[0];
        const uint8_t * hsrc = L0.gate_exps.p;  // pinned host
        uint8_t * dst = cache_[0];
        auto reader = [&](sycl::queue & qq, int G, size_t bytes) {
            qq.parallel_for(sycl::nd_range<1>((size_t) G * 256, 256), [=](sycl::nd_item<1> it) {
                for (size_t o = it.get_global_id(0) * 16; o < bytes; o += (size_t) G * 256 * 16)
                    *(sycl::uint4 *) (dst + o) = *(const sycl::uint4 *) (hsrc + o);
            });
        };
        auto mv = [&](int i) {
            const Layer & L = m_.layers[dn[i % dn.size()]];
            FSegs s;
            s.add(L.qkv_gate, f_qkvz_, 12288);
            fmv(q_, L.qkv_gate.ktype, s, D, T, f_q_, f_qd_, f_qs_);
        };
        for (int G : {32, 64, 160, 320}) {
            const size_t bytes = 24u << 20;
            for (int rep = 0; rep < 2; ++rep) {
                q_.wait();
                q2.wait();
                auto a = std::chrono::steady_clock::now();
                reader(q2, G, bytes);
                q2.wait();
                const double tr = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                a = std::chrono::steady_clock::now();
                for (int i = 0; i < 40; ++i) mv(i);
                q_.wait();
                const double tm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                a = std::chrono::steady_clock::now();
                reader(q2, G, bytes);
                for (int i = 0; i < 40; ++i) mv(i);
                q_.wait();
                const double tmq = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                q2.wait();
                const double tb = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                std::fprintf(stderr, "concur G=%d: reader alone %.2f ms (%.1f GB/s), matvecs alone %.2f ms, together: matvecs done %.2f, all %.2f ms\n", G, tr,
                             bytes / tr / 1e6, tm, tmq, tb);
            }
        }
    }
    if (getenv("Q4_FTEST_EXIT")) std::exit(0);
}

}  // namespace ink::qwen4
