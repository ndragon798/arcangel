#include "fast.h"
#include "device.h"

#include "kernels.h"
#include "quant.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <stdexcept>
#include <type_traits>

namespace sycl_exp = sycl::ext::oneapi::experimental;

namespace ink {

// One 32-value block (ib) of a codebook row . int8 x. Rows split into these units balance over the 16 lanes far
// better than whole 64/128-value steps (an IQ1_S row of 2304 has 18 steps: 2 lanes would do double work).
// Split into the loads (unit_load) and the arithmetic (unit_dot), so kernels can keep the next units' loads in
// flight while computing the current one.
struct UnitRaw {
    uint32_t w0 = 0, w1 = 0, aux = 0;  // value bytes; per-unit scale bytes
    uint16_t d = 0;                    // f16 bits of the block scale
};
template <uint32_t T> inline UnitRaw unit_load(const RowRef rr, int ib) {
    UnitRaw u;
    if constexpr (T == q::IQ1_SR) {
        u.w0 = *(const uint32_t *) (rr.p + 4 * ib);
        u.aux = *(const uint16_t *) (rr.a + 2 * ib);
        u.d = *(const uint16_t *) (rr.a2 + (ib / 8) * 2);
    } else {
        // scalar 32-/16-bit loads: a uint2 (or byte-wise 16-bit) load comes back interleaved across the SIMD16
        // lanes and costs strided moves to unpack (profiled: moves were 31% of the kernel's instructions)
        u.w0 = *(const uint32_t *) (rr.p + 8 * ib);
        u.w1 = *(const uint32_t *) (rr.p + 8 * ib + 4);
        if constexpr (T == q::IQ2_SR) {
            u.aux = *(const uint16_t *) (rr.a + 2 * ib);  // qh, scale
            u.d = *(const uint16_t *) (rr.a2 + (ib / 8) * 2);
        } else if constexpr (T == q::IQ2_XXSR) {
            u.d = *(const uint16_t *) (rr.a + (ib / 8) * 2);
        } else {  // IQ2_XSR
            u.aux = rr.a[ib];
            u.d = *(const uint16_t *) (rr.a2 + (ib / 8) * 2);
        }
    }
    return u;
}

template <uint32_t T>
inline float unit_dot(const UnitRaw & u, const sycl::int4 x0, const sycl::int4 x1, float xdb, float xsb, const q::Tabs & tb) {
    if constexpr (T == q::IQ1_SR) {
        const uint32_t w = u.w0, qh = u.aux;
        const float dl = h2f_bits(u.d) * (float) (2 * ((qh >> 12) & 7) + 1);
        const float delta = qh & 0x8000 ? -0.125f : 0.125f;
        int32_t isum = 0;
        for (int l = 0; l < 4; ++l) {
            // the 64-bit codebook entry read as two 32-bit words: SIMD16 64-bit values cost strided moves to split
            const uint32_t * g32 = (const uint32_t *) tb.iq1s + 2 * (((w >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8));
            const uint32_t glo = g32[0], ghi = g32[1];
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            isum = dp4a((int32_t) glo, xa, isum);
            isum = dp4a((int32_t) ghi, xb, isum);
        }
        return dl * (xdb * (float) isum + delta * xsb);
    } else {
        const uint32_t wv[2] = {u.w0, u.w1};
        int32_t part[2] = {0, 0};  // the two 16-value halves (IQ2_S / IQ2_XS scale them separately)
        for (int l = 0; l < 4; ++l) {
            const uint32_t * g32;  // the 64-bit codebook entry as two 32-bit words (see IQ1_S above)
            uint32_t signs;
            if constexpr (T == q::IQ2_SR) {
                const uint32_t qh = u.aux & 0xFF;
                g32 = (const uint32_t *) tb.iq2s + 2 * (((wv[0] >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300));
                signs = (wv[1] >> (8 * l)) & 0xFF;
            } else if constexpr (T == q::IQ2_XXSR) {
                g32 = (const uint32_t *) tb.iq2xxs + 2 * ((wv[0] >> (8 * l)) & 0xFF);
                signs = q::ksign8((wv[1] >> (7 * l)) & 127);
            } else {  // IQ2_XSR
                const uint32_t v = (wv[l / 2] >> (16 * (l % 2))) & 0xFFFF;
                g32 = (const uint32_t *) tb.iq2xs + 2 * (v & 511);
                signs = q::ksign8(v >> 9);
            }
            const uint32_t glo = g32[0], ghi = g32[1];
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            int32_t t = dp4a(signed4(glo, byte_mask4(signs & 0xF)), xa, 0);
            t = dp4a(signed4(ghi, byte_mask4(signs >> 4)), xb, t);
            part[l / 2] += t;
        }
        float db0, db1;
        if constexpr (T == q::IQ2_XXSR) {
            db0 = db1 = h2f_bits(u.d) * (0.5f + (float) (wv[1] >> 28)) * 0.25f;
        } else {
            const uint32_t sc = T == q::IQ2_SR ? (u.aux >> 8) & 0xFF : u.aux;
            const float d = h2f_bits(u.d);
            db0 = d * (0.5f + (float) (sc & 0xf)) * 0.25f;
            db1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
        }
        return xdb * (db0 * (float) part[0] + db1 * (float) part[1]);
    }
}

template <uint32_t T>
inline float unit_q8x(const RowRef rr, int ib, const sycl::int4 x0, const sycl::int4 x1, float xdb, float xsb, const q::Tabs & tb) {
    if constexpr (T == q::NVFP4R) {
        return xdb * nvfp4_q8_dot(rr, ib, x0, x1);
    } else if constexpr (T == q::Q4_KR) {
        const int b = ib / 8, j = ib % 8, g = j / 2, sh = (j & 1) ? 4 : 0;
        const uint32_t * wp = (const uint32_t *) (rr.p + b * 128 + g * 32);
        const uint16_t sm = *(const uint16_t *) (rr.a + ib * 2);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + b * 4);
        const float d = h2f_bits((uint16_t) (dd & 0xFFFFu));
        const float dmin = h2f_bits((uint16_t) (dd >> 16));
        int32_t isum = 0;
        for (int k = 0; k < 4; ++k) isum = dp4a((int32_t) ((wp[k] >> sh) & 0x0F0F0F0Fu), x0[k], isum);
        for (int k = 0; k < 4; ++k) isum = dp4a((int32_t) ((wp[4 + k] >> sh) & 0x0F0F0F0Fu), x1[k], isum);
        return d * (float) (sm & 0xFFu) * xdb * (float) isum - dmin * (float) (sm >> 8) * xsb;
    } else if constexpr (T == q::Q5_KR) {
        const uint32_t * wp = (const uint32_t *) (rr.p + 16 * ib);
        const uint32_t qh = *(const uint32_t *) (rr.a + 8 * ib);
        const uint16_t sm = *(const uint16_t *) (rr.a + 8 * ib + 4);
        const uint32_t dd = *(const uint32_t *) (rr.a2 + (ib / 8) * 4);
        const float d = h2f_bits((uint16_t) (dd & 0xFFFFu));
        const float dmin = h2f_bits((uint16_t) (dd >> 16));
        const int32_t isum = q5_q8_isum(wp, qh, x0, x1);
        return d * (float) (sm & 0xFFu) * xdb * (float) isum - dmin * (float) (sm >> 8) * xsb;
    } else if constexpr (T == q::IQ3_XXS) {
        // raw 98-byte blocks: d, 64 grid indices, 8 x (signs, scale) words; a grid entry is 4 values of a 32-bit word
        const uint8_t * b = rr.p + (size_t) (ib / 8) * 98;
        const int c = ib % 8;
        const uint8_t * qs = b + 2 + 8 * c;
        const uint32_t a = q::rd32(b + 2 + 64 + 4 * c);
        int32_t isum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = q::ksign8((a >> (7 * l)) & 127);
            const int32_t xa = l < 2 ? x0[2 * l] : x1[2 * l - 4], xb = l < 2 ? x0[2 * l + 1] : x1[2 * l - 3];
            isum = dp4a(signed4(tb.iq3xxs[qs[2 * l]], byte_mask4(signs & 0xF)), xa, isum);
            isum = dp4a(signed4(tb.iq3xxs[qs[2 * l + 1]], byte_mask4(signs >> 4)), xb, isum);
        }
        return xdb * q::f16(b) * (0.5f + (float) (a >> 28)) * 0.5f * (float) isum;
    } else if constexpr (T == q::Q6_KR) {
        // int8 values, one int8 scale per 16 values, d per 256: two dp4a groups a 32-value block
        const sycl::int4 * wv = (const sycl::int4 *) (rr.p + 32 * ib);
        int32_t s0 = 0, s1 = 0;
        for (int k = 0; k < 4; ++k) s0 = dp4a(wv[0][k], x0[k], s0);
        for (int k = 0; k < 4; ++k) s1 = dp4a(wv[1][k], x1[k], s1);
        const float df = h2f_bits(*(const uint16_t *) (rr.a2 + (ib / 8) * 2)) * xdb;
        return df * ((float) (int8_t) rr.a[2 * ib] * (float) s0 + (float) (int8_t) rr.a[2 * ib + 1] * (float) s1);
    } else {
        return unit_dot<T>(unit_load<T>(rr, ib), x0, x1, xdb, xsb, tb);
    }
}

template <uint32_t T>
inline float unit_q8(const RowRef rr, int ib, const int8_t * xq, const float * xd, const float * xsum, const q::Tabs & tb) {
    const sycl::int4 * xv = (const sycl::int4 *) (xq + 32 * ib);
    return unit_q8x<T>(rr, ib, xv[0], xv[1], xd[ib], xsum[ib], tb);
}

template <uint32_t T>
inline float lane_dot_q8(const RowRef rr, int cols, const int8_t * xq, const float * xd, const float * xsum, int lane, const q::Tabs & tb) {
    if constexpr (T == q::Q4_KR) {
        // dense rows (projections): a 32-byte group holds the low nibbles of the first 32-value chunk and
        // the high nibbles of the second, so one 16-byte load feeds 16 values of each. Lanes take
        // consecutive 16-byte blocks, so each load instruction reads one contiguous run across the
        // sub-group (the 64-value form has every lane streaming 32 bytes and strides the loads instead)
        float acc = 0.0f;
        for (int s = lane; s < cols / 32; s += SG) {
            const int g = s / 2, h = s & 1;  // 64-value group, half (chunk 2g low nibbles, 2g + 1 high)
            const sycl::uint4 wv = *(const sycl::uint4 *) (rr.p + 16 * s);
            const int lo = 64 * g + 16 * h, hi = lo + 32;
            const sycl::int4 xl = *(const sycl::int4 *) (xq + lo);
            const sycl::int4 xh = *(const sycl::int4 *) (xq + hi);
            // each lane covers half of chunk 2g and half of chunk 2g + 1, so the sums the min correction
            // needs are the lane's own halves, not the whole-block sums in xsum
            int32_t il = 0, ih = 0, sl = 0, sh = 0;
            for (int k = 0; k < 4; ++k) {
                il = dp4a((int32_t) (wv[k] & 0x0F0F0F0Fu), xl[k], il);
                ih = dp4a((int32_t) ((wv[k] >> 4) & 0x0F0F0F0Fu), xh[k], ih);
                sl = dp4a(0x01010101, xl[k], sl);
                sh = dp4a(0x01010101, xh[k], sh);
            }
            const uint8_t * sm = rr.a + (g / 4) * 16 + 4 * (g % 4);  // (scale, min) of chunks 2g and 2g + 1
            const float d = h2f_bits(*(const uint16_t *) (rr.a2 + (g / 4) * 4));
            const float dmin = h2f_bits(*(const uint16_t *) (rr.a2 + (g / 4) * 4 + 2));
            const float dx0 = xd[2 * g], dx1 = xd[2 * g + 1];
            acc += dx0 * (d * (float) sm[0] * (float) il - dmin * (float) sm[1] * (float) sl) +
                   dx1 * (d * (float) sm[2] * (float) ih - dmin * (float) sm[3] * (float) sh);
        }
        return acc;
    } else if constexpr (T == q::Q8_0R) {
        // int8 x int8: lanes take consecutive 16-byte halves of the 32-value blocks, so every load instruction is
        // one contiguous 256-byte run of the row (as for Q4_KR above)
        float acc = 0.0f;
        for (int s = lane; s < cols / 16; s += SG) {
            const sycl::int4 wv = *(const sycl::int4 *) (rr.p + 16 * s);
            const sycl::int4 xv = *(const sycl::int4 *) (xq + 16 * s);
            int32_t is = 0;
            for (int k = 0; k < 4; ++k) is = dp4a(wv[k], xv[k], is);
            acc += h2f_bits(*(const uint16_t *) (rr.a + (s / 2) * 2)) * xd[s / 2] * (float) is;
        }
        return acc;
    } else {
        float acc = 0.0f;
        for (int ib = lane; ib < cols / 32; ib += SG) acc += unit_q8<T>(rr, ib, xq, xd, xsum, tb);
        return acc;
    }
}


// ---------------------------------------------------------------------------------------------------
// kernels

namespace {

// Depth mix of normalised states (+ the current input, RMS-normalised here) with nq learned queries.
// Per output row: raw, weighted-RMS-normed (normw) and/or unweighted-normed (outn) results.
struct MixArgs {
    const float * st[12] = {};
    int ns = 0;
    const float * cur = nullptr;
    const float * qw = nullptr;  // F32 [D, nq]; unused when there is a single state
    int nq = 1;
    const float * normw[4] = {};
    float * out[4] = {};
    float * outn[4] = {};
    float * push = nullptr;  // store the normalised cur here
    float eps = 1e-6f;
    int8_t * q8 = nullptr;  // also an int8 copy of out[0] (quant_strided), for the expert gate-up
    float * q8d = nullptr, * q8s = nullptr;
};

// int8 copy (q8_1 style: per-32 scale and float sum, as k_quant_x) of a D-vector a work-group holds with element
// l + k * WG in thread l: the 32 values of a block sit in two neighbouring sub-groups, so the block's max and sum go
// through local memory once (red: RPG * PER * 2 floats). Every work-item of the group must call it.
inline void quant_strided(const sycl::nd_item<1> & it, const float (&v)[PER], int8_t * xq, float * xd, float * xs, float * red) {
    const auto sg = it.get_sub_group();
    const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0], l = (int) it.get_local_id(0);
    for (int k = 0; k < PER; ++k) {
        const float am = sycl::reduce_over_group(sg, sycl::fabs(v[k]), sycl::maximum<float>());
        const float su = sycl::reduce_over_group(sg, v[k], sycl::plus<float>());
        if (lane == 0) {
            red[(sgid * PER + k) * 2] = am;
            red[(sgid * PER + k) * 2 + 1] = su;
        }
    }
    sycl::group_barrier(it.get_group());
    const int p0 = sgid & ~1, p1 = p0 + 1;
    for (int k = 0; k < PER; ++k) {
        const float am = sycl::fmax(red[(p0 * PER + k) * 2], red[(p1 * PER + k) * 2]);
        const float d = am / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        const int i = l + k * WG;
        xq[i] = (int8_t) sycl::round(v[k] * id);
        if (lane == 0 && !(sgid & 1)) {
            xd[i / 32] = d;
            xs[i / 32] = red[(p0 * PER + k) * 2 + 1] + red[(p1 * PER + k) * 2 + 1];
        }
    }
}

// NS: the number of stored states, a compile-time constant so the score / weight arrays stay in registers and the
// loops unroll (a runtime count put them in scratch memory: 8-12 us a call against 4-6, ~100 calls a token)
template <int NS> sycl::event k_mix_n(sycl::queue & q, const MixArgs a) {
    return q.submit([&](sycl::handler & cgh) {
    sycl::local_accessor<float, 1> red(RPG * 13, cgh);
    sycl::local_accessor<float, 1> qred(a.q8 ? RPG * PER * 2 : 1, cgh);
    cgh.parallel_for(sycl::nd_range<1>((size_t) a.nq * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
        const int j = (int) it.get_group(0), l = (int) it.get_local_id(0);
        float c[PER];
        if (a.cur) {
            float ss = 0.0f;
            for (int k = 0; k < PER; ++k) {
                c[k] = a.cur[l + k * WG];
                ss += c[k] * c[k];
            }
            ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
            const float cs = 1.0f / sycl::sqrt(ss / D + 1e-6f);
            for (int k = 0; k < PER; ++k) c[k] *= cs;
            if (a.push && j == 0)
                for (int k = 0; k < PER; ++k) a.push[l + k * WG] = c[k];
        } else {
            for (int k = 0; k < PER; ++k) c[k] = 0.0f;
        }
        const int n = NS + (a.cur ? 1 : 0);
        float sc[NS + 1];
        float mx = 0.0f;
        if (n == 1) {
            sc[0] = 0.0f;
        } else {
            mx = -INFINITY;
            const float * qr = a.qw + (size_t) j * D;
            const float inv = 1.0f / sycl::sqrt((float) D);
            // all n scores in one pass: sub-group sums, one exchange through local memory, one barrier (was n
            // work-group reductions in a row; the kernel runs on 1-3 work-groups, so it is all latency)
            float qv[PER];
            for (int k = 0; k < PER; ++k) qv[k] = qr[l + k * WG];
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                float acc = 0.0f;
                for (int k = 0; k < PER; ++k) acc += (s < NS ? a.st[s][l + k * WG] : c[k]) * qv[k];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) red[sgid * 13 + s] = acc;
            }
            sycl::group_barrier(grp);
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                float v = 0.0f;
                for (int g2 = 0; g2 < RPG; ++g2) v += red[g2 * 13 + s];
                sc[s] = v * inv;
                mx = sycl::fmax(mx, sc[s]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NS + 1; ++s) {
            if (s >= n) break;
            sc[s] = sycl::exp(sc[s] - mx);
            sum += sc[s];
        }
        if (!a.out[j] && !a.outn[j]) return;
        float o[PER];
        float ss = 0.0f;
        for (int k = 0; k < PER; ++k) {
            const int i = l + k * WG;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                acc += sc[s] * (s < NS ? a.st[s][i] : c[k]);
            }
            o[k] = acc / sum;
            ss += o[k] * o[k];
        }
        ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
        if (a.outn[j]) {
            const float r = 1.0f / sycl::sqrt(ss / D + 1e-6f);
            for (int k = 0; k < PER; ++k) a.outn[j][l + k * WG] = o[k] * r;
        }
        if (a.out[j]) {
            const float r = a.normw[j] ? 1.0f / sycl::sqrt(ss / D + a.eps) : 1.0f;
            for (int k = 0; k < PER; ++k) {
                const int i = l + k * WG;
                o[k] = o[k] * r * (a.normw[j] ? a.normw[j][i] : 1.0f);
                a.out[j][i] = o[k];
            }
            if (a.q8 && j == 0) quant_strided(it, o, a.q8, a.q8d, a.q8s, &qred[0]);
        }
    });
    });
}

sycl::event k_mix(sycl::queue & q, const MixArgs a) {
    switch (a.ns) {
        case 0: return k_mix_n<0>(q, a);
        case 1: return k_mix_n<1>(q, a);
        case 2: return k_mix_n<2>(q, a);
        case 3: return k_mix_n<3>(q, a);
        case 4: return k_mix_n<4>(q, a);
        case 5: return k_mix_n<5>(q, a);
        case 6: return k_mix_n<6>(q, a);
        case 7: return k_mix_n<7>(q, a);
        case 8: return k_mix_n<8>(q, a);
        case 9: return k_mix_n<9>(q, a);
        case 10: return k_mix_n<10>(q, a);
        case 11: return k_mix_n<11>(q, a);
        default: return k_mix_n<12>(q, a);
    }
}

// Matrix-vector jobs of one format in one launch; one sub-group per output row.
template <uint32_t T, bool STAGE>
sycl::event k_mv(sycl::queue & q, const MvJob * jobs, int njobs, int total_rows) {
    const size_t groups = (size_t) (total_rows + RPG - 1) / RPG;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
        sycl::local_accessor<uint8_t, 1> ksl(128, cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            q::Tabs tb;
            if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
            if (row >= total_rows) return;
            int j = 0;
            while (j + 1 < njobs && row >= jobs[j + 1].row0) ++j;
            const MvJob & b = jobs[j];
            const int r = row - b.row0;
            float v = lane_dot<T>(row_of(b.w, (size_t) r), b.cols, b.x, b.x2, b.split, (int) sg.get_local_id()[0], tb);
            v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (sg.get_local_id()[0] == 0) b.y[r] = b.cap > 0.0f ? b.cap * sycl::tanh(v / b.cap) : v;
        });
    });
}

// Same job layout, the activations already int8 (DP4A); the dense projections and the head read the same bytes
// a token as the float kernels but do 4 values a multiply-add.
template <uint32_t T>
sycl::event k_mv_q8(sycl::queue & q, const MvJob * jobs, int njobs, int total_rows) {
    const size_t groups = (size_t) (total_rows + RPG - 1) / RPG;
    return q.submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const q::Tabs tb;
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
            if (row >= total_rows) return;
            int j = 0;
            while (j + 1 < njobs && row >= jobs[j + 1].row0) ++j;
            const MvJob & b = jobs[j];
            const int r = row - b.row0;
            float v = lane_dot_q8<T>(row_of(b.w, (size_t) r), b.cols, b.xq, b.xd, b.xs, (int) sg.get_local_id()[0], tb);
            v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (sg.get_local_id()[0] == 0) b.y[r] = b.cap > 0.0f ? b.cap * sycl::tanh(v / b.cap) : v;
        });
    });
}

// Few-row matrices in an elementwise format (router, loop-control down projections): one work-group per
// row, so a 64-row matrix still spreads over 64 work-groups.
template <uint32_t T> sycl::event k_mv_wide(sycl::queue & q, const MvJob * jobs, int njobs, int total_rows) {
    return q.parallel_for(sycl::nd_range<1>((size_t) total_rows * WG, WG), [=](sycl::nd_item<1> it) {
        const int row = (int) it.get_group(0), l = (int) it.get_local_id(0);
        int j = 0;
        while (j + 1 < njobs && row >= jobs[j + 1].row0) ++j;
        const MvJob & b = jobs[j];
        const int r = row - b.row0;
        const uint8_t * w = b.w.p + (size_t) r * b.w.rb;
        float acc = 0.0f;
        for (int c = l; c < b.cols; c += WG) {
            const uint8_t * p = w + (size_t) c * q::shape(T).bytes;
            float v;
            if constexpr (T == q::F32) v = sycl::bit_cast<float>(q::rd32(p));
            else if constexpr (T == q::F16) v = q::f16(p);
            else v = q::bf16(p);
            acc += v * (c < b.split ? b.x[c] : b.x2[c - b.split]);
        }
        acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
        if (l == 0) b.y[r] = b.cap > 0.0f ? b.cap * sycl::tanh(acc / b.cap) : acc;
    });
}

// Loop control, second half: out = cur - tanh(forget . g) * cur + tanh(gain . g) * msg (up to 4 controls).
struct CtlArgs {
    const float * gain[4] = {}, * forget[4] = {}, * g[4] = {}, * cur[4] = {}, * msg[4] = {};
    float * out[4] = {};
    int n = 0, rank = 64;
};

sycl::event k_ctl_up(sycl::queue & q, const CtlArgs a) {
    return q.parallel_for(sycl::nd_range<1>((size_t) a.n * D / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        const int c = row / D, i = row % D, lane = (int) sg.get_local_id()[0];
        const float * gw = a.gain[c] + (size_t) i * a.rank;
        const float * fw = a.forget[c] + (size_t) i * a.rank;
        const float * gc = a.g[c];
        float ga = 0.0f, fo = 0.0f;
        for (int k = lane; k < a.rank; k += SG) {
            ga += gw[k] * gc[k];
            fo += fw[k] * gc[k];
        }
        ga = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
        fo = sycl::reduce_over_group(sg, fo, sycl::plus<float>());
        if (lane == 0) {
            const float x = a.cur[c][i];
            a.out[c][i] = x - sycl::tanh(fo) * x + sycl::tanh(ga) * a.msg[c][i];
        }
    });
}

// Weighted RMS norm of up to 3 vectors.
struct NormArgs {
    const float * x[3] = {}, * w[3] = {};
    float * y[3] = {};
    int n = 0;
    float eps = 1e-6f;
    int8_t * q8 = nullptr;  // also an int8 copy of y[0] (quant_strided)
    float * q8d = nullptr, * q8s = nullptr;
};

sycl::event k_norm(sycl::queue & q, const NormArgs a) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> qred(a.q8 ? RPG * PER * 2 : 1, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) a.n * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int j = (int) it.get_group(0), l = (int) it.get_local_id(0);
            float v[PER];
            float ss = 0.0f;
            for (int k = 0; k < PER; ++k) {
                v[k] = a.x[j][l + k * WG];
                ss += v[k] * v[k];
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(ss / D + a.eps);
            for (int k = 0; k < PER; ++k) {
                v[k] = v[k] * r * a.w[j][l + k * WG];
                a.y[j][l + k * WG] = v[k];
            }
            if (a.q8 && j == 0) quant_strided(it, v, a.q8, a.q8d, a.q8s, &qred[0]);
        });
    });
}

// Router second half: sigmoid, top-k by probability + selection bias, normalised and scaled weights.
// top-k of the router by probability + selection bias, the weights normalised and scaled, in one sub-group of 16
// lanes holding experts lane, lane + 16, ... (ne <= 256): nu rounds of sub-group max / lowest index, no barriers
inline void topk_sg(const sycl::sub_group & sg, const float * logits, const float * pb, int ne, int nu, float ws, int32_t * ids, float * wts) {
    const int lane = (int) sg.get_local_id()[0];
    float sel[16], pv[16];
#pragma unroll
    for (int v = 0; v < 16; ++v) {
        const int e = lane + SG * v;
        pv[v] = e < ne ? sigmoidf(logits[e]) : 0.0f;
        sel[v] = e < ne ? pv[v] + (pb ? pb[e] : 0.0f) : -INFINITY;
    }
    float sum = 0.0f, mine = 0.0f;
    int mine_id = 0;
    for (int k = 0; k < nu; ++k) {
        float m = sel[0];
#pragma unroll
        for (int v = 1; v < 16; ++v) m = sycl::fmax(m, sel[v]);
        m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
        int idx = 1 << 30;
#pragma unroll
        for (int v = 15; v >= 0; --v)
            if (sel[v] == m) idx = lane + SG * v;
        idx = sycl::reduce_over_group(sg, idx, sycl::minimum<int>());
        float pk = 0.0f;
#pragma unroll
        for (int v = 0; v < 16; ++v)
            if (lane + SG * v == idx) {
                pk = pv[v];
                sel[v] = -INFINITY;
            }
        pk = sycl::select_from_group(sg, pk, idx % SG);
        sum += pk;
        if (lane == k) {
            mine = pk;
            mine_id = idx;
        }
    }
    if (lane < nu) {
        ids[lane] = mine_id;
        wts[lane] = mine / (sum + 1e-20f) * ws;
    }
}

sycl::event k_topk(sycl::queue & q, const float * logits, const float * pb, int ne, int nu, float ws, int32_t * ids, float * wts) {
    return q.parallel_for(sycl::nd_range<1>(SG, SG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        topk_sg(it.get_sub_group(), logits, pb, ne, nu, ws, ids, wts);
    });
}

// Quantise a vector to int8 in blocks of 32 (llama.cpp q8_1 style): scale, values, block sum.
sycl::event k_quant_x(sycl::queue & q, const float * x, int n, int8_t * xq, float * xd, float * xs) {
    const int nblk = n / 32;
    return q.parallel_for(sycl::nd_range<1>((size_t) (nblk + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int b = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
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

// Expert gate-up for the chosen experts: rows i and n_ff + i of expert ids[k], SITU activation.
struct GateUpArgs {
    WRef w;
    const int8_t * xq;
    const float * xd, * xs;
    int cols, rows_e, nff, nu;
    const float * f, * scale;
    const int32_t * ids;
    float * act;
    float beta, lb;
    // k_gate_up_r only: also the int8 activations for the down kernel (k_quant_act's layout; perm for Q2_0R).
    // Needs whole work-groups of one expert: nff / GR a multiple of RPG (checked by the caller).
    int8_t * aq = nullptr;
    float * aqd = nullptr, * aqs = nullptr;
    bool perm = false;
};

template <uint32_t T, bool STAGE> sycl::event k_gate_up(sycl::queue & q, const GateUpArgs a) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
        sycl::local_accessor<uint8_t, 1> ksl(128, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) a.nu * a.nff / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            q::Tabs tb;
            if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);
            const auto sg = it.get_sub_group();
            const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
            const int k = row / a.nff, i = row % a.nff, lane = (int) sg.get_local_id()[0];
            const int e = a.ids[k];
            const size_t r0 = (size_t) e * a.rows_e;
            float gg, uu;
            if constexpr (has_q8<T>()) {
                // gate and up rows as one run of 2 x cols/32 units (2 x 72 = 9 per lane at cols 2304)
                const RowRef rg = row_of(a.w, r0 + i), ru = row_of(a.w, r0 + a.nff + i);
                const int nb = a.cols / 32;
                gg = uu = 0.0f;
                for (int u = lane; u < 2 * nb; u += SG) {
                    const bool up = u >= nb;
                    const float v = unit_q8<T>(up ? ru : rg, up ? u - nb : u, a.xq, a.xd, a.xs, tb);
                    if (up) uu += v;
                    else gg += v;
                }
            } else {
                gg = lane_dot<T>(row_of(a.w, r0 + i), a.cols, a.f, a.f, a.cols, lane, tb);
                uu = lane_dot<T>(row_of(a.w, r0 + a.nff + i), a.cols, a.f, a.f, a.cols, lane, tb);
            }
            gg = sycl::reduce_over_group(sg, gg, sycl::plus<float>());
            uu = sycl::reduce_over_group(sg, uu, sycl::plus<float>());
            if (lane == 0) {
                const float s = a.scale ? a.scale[e] : 1.0f;
                gg *= s;
                uu *= s;
                const float g = a.beta * sycl::tanh(gg / a.beta) * sigmoidf(gg);
                a.act[row] = g * (a.lb > 0.0f ? a.lb * sycl::tanh(uu / a.lb) : uu);
            }
        });
    });
}

// Expert gate-up for the codebook formats, GR rows per sub-group: lanes 0-7 take the gate rows i..i+GR-1,
// lanes 8-15 the matching up rows, each lane a balanced run of 32-value blocks (cols/32/8 = 9 at 2304). Each
// activation block is loaded once and used for all GR rows (and by the gate and up lane of the same block):
// the activations, not the weights, were most of the memory traffic with a row per sub-group.
#ifndef INK_GUR
#define INK_GUR 4
#endif
template <uint32_t T, bool STAGE = false> sycl::event k_gate_up_r(sycl::queue & q, const GateUpArgs a) {
    constexpr int GR = INK_GUR;
    const size_t nsg = (size_t) a.nu * a.nff / GR;
    return q.submit([&](sycl::handler & cgh) {
    sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
    sycl::local_accessor<uint8_t, 1> ksl(STAGE ? 128 : 1, cgh);
    sycl::local_accessor<float, 1> sact(a.aq ? RPG * GR : 1, cgh);
    cgh.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        q::Tabs tb;
        if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);  // codebook in local memory: not evicted by the weights
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int lane = (int) sg.get_local_id()[0], half = lane / 8, l8 = lane % 8;
        const int k = (int) (gid * GR / a.nff), i0 = (int) (gid * GR % a.nff);
        const int e = a.ids[k];
        const size_t r0 = (size_t) e * a.rows_e + (half ? a.nff : 0) + i0;
        RowRef rows[GR];
        for (int r = 0; r < GR; ++r) rows[r] = row_of(a.w, r0 + r);
        float acc[GR];
        for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
        for (int ib = l8; ib < a.cols / 32; ib += 8) {
            const sycl::int4 * xv = (const sycl::int4 *) (a.xq + 32 * ib);
            const sycl::int4 x0 = xv[0], x1 = xv[1];
            const float xdb = a.xd[ib], xsb = a.xs[ib];
            for (int r = 0; r < GR; ++r) acc[r] += unit_q8x<T>(rows[r], ib, x0, x1, xdb, xsb, tb);
        }

        // sum over the 8 lanes of each half
        for (int r = 0; r < GR; ++r)
            for (int off = 4; off > 0; off /= 2) acc[r] += sycl::permute_group_by_xor(sg, acc[r], off);
        const float s = a.scale ? a.scale[e] : 1.0f;
        const int sgid = (int) sg.get_group_id()[0];
        for (int r = 0; r < GR; ++r) {
            const float gg = sycl::select_from_group(sg, acc[r], 0) * s, uu = sycl::select_from_group(sg, acc[r], 8) * s;
            if (lane == r) {
                const float g = a.beta * sycl::tanh(gg / a.beta) * sigmoidf(gg);
                const float v = g * (a.lb > 0.0f ? a.lb * sycl::tanh(uu / a.lb) : uu);
                a.act[(size_t) k * a.nff + i0 + r] = v;
                if (a.aq) sact[sgid * GR + r] = v;
            }
        }
        if (a.aq) {  // the group's RPG * GR outputs (one expert, consecutive rows) -> int8 blocks of 32, as k_quant_act
            sycl::group_barrier(it.get_group());
            if (sgid < RPG * GR / 32) {
                const int b = (int) (((size_t) k * a.nff + (i0 - sgid * GR)) / 32) + sgid;  // i0 - sgid * GR: the group's first row
                const float v0 = sact[32 * sgid + 2 * lane], v1 = sact[32 * sgid + 2 * lane + 1];
                const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                const int q0 = (int) sycl::round(v0 * id), q1 = (int) sycl::round(v1 * id);
                const int qs = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int>());
                const bool perm = a.perm;
                auto pos = [&](int v) { return perm ? (v / 16) * 16 + (v % 4) * 4 + (v % 16) / 4 : v; };
                a.aq[32 * b + pos(2 * lane)] = (int8_t) q0;
                a.aq[32 * b + pos(2 * lane + 1)] = (int8_t) q1;
                if (lane == 0) {
                    a.aqd[b] = d;
                    a.aqs[b] = (float) qs;
                }
            }
        }
    });
    });
}

// A [D x cols] projection whose output goes through a 4-tap convolution and a residual:
// out[i] = (drop ? 0 : res[i]) + (y + conv(hist, y)) / sqrt(5). With experts (nu > 0) y is the weighted
// sum over the chosen experts of down[e] . act_k.
struct ProjConvArgs {
    WRef w;
    int cols;
    const float * x;       // input (cols), or the experts' activations (nu x cols)
    int nu = 0;            // > 0: expert down projection
    const int32_t * ids = nullptr;
    const float * wts = nullptr, * scale = nullptr;
    const float * conv;    // [4, D]
    float * hist;          // this slot's history at the channel offset
    const float * res;
    float * out;
    bool drop = false;
    float * part = nullptr;  // tensor parallel: write the projection (D) here and stop (no convolution, no residual)
    float * part2 = nullptr;  // tensor parallel: and here (where the other shard reads it)
    const int8_t * xq = nullptr;  // int8 copy of x (DP4A dense rows)
    const float * xd = nullptr, * xs = nullptr;
};

template <uint32_t T, bool STAGE> sycl::event k_proj_conv(sycl::queue & q, const ProjConvArgs a) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
        sycl::local_accessor<uint8_t, 1> ksl(128, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) D / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            q::Tabs tb;
            if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);
            const auto sg = it.get_sub_group();
            const int i = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
            const int lane = (int) sg.get_local_id()[0];
            float y = 0.0f;
            if (a.nu == 0) {
                if constexpr (dense_q8_unit(T) > 0) {
                    y = a.xq ? lane_dot_q8<T>(row_of(a.w, (size_t) i), a.cols, a.xq, a.xd, a.xs, lane, tb)
                             : lane_dot<T>(row_of(a.w, (size_t) i), a.cols, a.x, a.x, a.cols, lane, tb);
                } else {
                    y = lane_dot<T>(row_of(a.w, (size_t) i), a.cols, a.x, a.x, a.cols, lane, tb);
                }
            } else {
                for (int k = 0; k < a.nu; ++k) {
                    const int e = a.ids[k];
                    const float * xk = a.x + (size_t) k * a.cols;
                    y += lane_dot<T>(row_of(a.w, (size_t) e * D + i), a.cols, xk, xk, a.cols, lane, tb) * a.wts[k] *
                         (a.scale ? a.scale[e] : 1.0f);
                }
            }
            y = sycl::reduce_over_group(sg, y, sycl::plus<float>());
            if (lane == 0 && a.part) {
                a.part[i] = y;
                if (a.part2) a.part2[i] = y;
            } else if (lane == 0) {
                float * h = a.hist + (size_t) i * 3;
                const float xx[4] = {h[0], h[1], h[2], y};
                float cv = 0.0f;
                for (int j = 0; j < 4; ++j) cv += a.conv[j + 4 * i] * xx[j];
                h[0] = xx[1];
                h[1] = xx[2];
                h[2] = xx[3];
                a.out[i] = (a.drop ? 0.0f : a.res[i]) + (y + cv) * 0.44721359549995793f;  // 1/sqrt(5)
            }
        });
    });
}

// Expert down, one sub-group per (row, chosen expert): 2 rows x 8 experts per work-group, the 8 partials
// summed in local memory, then the convolution and the residual as in k_proj_conv.
template <uint32_t T, bool STAGE> sycl::event k_down8(sycl::queue & q, const ProjConvArgs a) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint64_t, 1> gl(STAGE ? grid64<T>() : 1, cgh);
        sycl::local_accessor<uint8_t, 1> ksl(128, cgh);
        sycl::local_accessor<float, 1> part(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) D / 2 * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            q::Tabs tb;
            if constexpr (STAGE) tb = stage<T>(it, &gl[0], &ksl[0]);
            const auto sg = it.get_sub_group();
            const int s = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
            const int k = s % 8, i = (int) it.get_group(0) * 2 + s / 8;
            const int e = a.ids[k];
            const float * xk = a.x + (size_t) k * a.cols;
            float y = lane_dot<T>(row_of(a.w, (size_t) e * D + i), a.cols, xk, xk, a.cols, lane, tb);
            y = sycl::reduce_over_group(sg, y, sycl::plus<float>());
            if (lane == 0) part[s] = y * a.wts[k] * (a.scale ? a.scale[e] : 1.0f);
            sycl::group_barrier(it.get_group());
            if (k == 0 && lane == 0) {
                float yy = 0.0f;
                for (int j = 0; j < 8; ++j) yy += part[s + j];
                if (a.part) {
                    a.part[i] = yy;
                    if (a.part2) a.part2[i] = yy;
                    return;
                }
                float * h = a.hist + (size_t) i * 3;
                const float xx[4] = {h[0], h[1], h[2], yy};
                float cv = 0.0f;
                for (int j = 0; j < 4; ++j) cv += a.conv[j + 4 * i] * xx[j];
                h[0] = xx[1];
                h[1] = xx[2];
                h[2] = xx[3];
                a.out[i] = a.res[i] + (yy + cv) * 0.44721359549995793f;
            }
        });
    });
}

// ---- expert down with int8 activations (DP4A), for NVFP4R, Q2_0R, and Q5_0R

// ---- hot-expert cache (offload): the chosen experts that are cached in VRAM, computed on the GPU while the CPU
// computes the others. Routing split: slot (or -1) per chosen expert for the GPU, expert (or -1) for the CPU.
struct RouteSplitArgs {
    const int32_t * ids;
    const float * wts;
    const int32_t * cmap;  // expert -> slot for this layer
    const float * gscale, * dscale;
    int nu;
    int32_t * gslot;
    float * gcoef, * gsc;
    int32_t * hcpu, * hall;  // pinned: the CPU's experts (-1 = cached) and all chosen experts (statistics)
    float * hwts;
};
sycl::event k_route_split(sycl::queue & q, const RouteSplitArgs a) {
    return q.parallel_for(sycl::range<1>(a.nu), [=](sycl::id<1> id) {
        const int k = (int) id[0], e = a.ids[k];
        const int s = a.cmap ? a.cmap[e] : -1;
        a.gslot[k] = s;
        a.gcoef[k] = a.wts[k] * (a.dscale ? a.dscale[e] : 1.0f);
        a.gsc[k] = a.gscale ? a.gscale[e] : 1.0f;
        a.hcpu[k] = s >= 0 ? -1 : e;
        a.hall[k] = e;
        a.hwts[k] = a.wts[k];
    });
}

// gate-up + SITU of the cached chosen experts (rows of slot s), act = 0 for the others
template <uint32_t T> sycl::event k_cache_gate_up(sycl::queue & q, WRef w, int cols, int rows_e, int nff, int nu, const float * f,
                                                  const int32_t * gslot, const float * gsc, float * act, float beta, float lb) {
    return q.parallel_for(sycl::nd_range<1>((size_t) nu * nff / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const q::Tabs tb;
        const auto sg = it.get_sub_group();
        const int row = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        const int k = row / nff, i = row % nff, lane = (int) sg.get_local_id()[0];
        const int s = gslot[k];
        if (s < 0) {
            if (lane == 0) act[row] = 0.0f;
            return;
        }
        const size_t r0 = (size_t) s * rows_e;
        float gg = lane_dot<T>(row_of(w, r0 + i), cols, f, f, cols, lane, tb);
        float uu = lane_dot<T>(row_of(w, r0 + nff + i), cols, f, f, cols, lane, tb);
        gg = sycl::reduce_over_group(sg, gg, sycl::plus<float>()) * gsc[k];
        uu = sycl::reduce_over_group(sg, uu, sycl::plus<float>()) * gsc[k];
        if (lane == 0) {
            const float g = beta * sycl::tanh(gg / beta) * sigmoidf(gg);
            act[row] = g * (lb > 0.0f ? lb * sycl::tanh(uu / lb) : uu);
        }
    });
}

// down of the cached chosen experts, weighted: y[i] = sum_k coef_k * row(slot_k, i) . act_k
template <uint32_t T> sycl::event k_cache_down(sycl::queue & q, WRef w, int cols, int nu, const int32_t * gslot, const float * gcoef,
                                               const float * act, float * y) {
    return q.parallel_for(sycl::nd_range<1>((size_t) D / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const q::Tabs tb;
        const auto sg = it.get_sub_group();
        const int i = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        const int lane = (int) sg.get_local_id()[0];
        float acc = 0.0f;
        for (int k = 0; k < nu; ++k) {
            const int s = gslot[k];
            if (s < 0) continue;
            const float * xk = act + (size_t) k * cols;
            acc += lane_dot<T>(row_of(w, (size_t) s * D + i), cols, xk, xk, cols, lane, tb) * gcoef[k];
        }
        acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[i] = acc;
    });
}

// The chosen experts' activations (nu x cols) to int8, one scale per 32 values, plus each block's integer sum.
// perm (Q2_0R): within each 16-value group store value 4j + r at byte 4r + j, so that the 2-bit field r of
// each weight byte lines up with word r of the group (see down_unit).
sycl::event k_quant_act(sycl::queue & q, const float * x, int n, bool perm, int8_t * xq, float * xd, float * xs) {
    const int nblk = n / 32;
    return q.parallel_for(sycl::nd_range<1>((size_t) (nblk + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const int b = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]);
        if (b >= nblk) return;
        const int lane = (int) sg.get_local_id()[0];
        const float v0 = x[32 * b + 2 * lane], v1 = x[32 * b + 2 * lane + 1];
        const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        const int q0 = (int) sycl::round(v0 * id), q1 = (int) sycl::round(v1 * id);
        const int qs = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int>());
        auto pos = [&](int v) { return perm ? (v / 16) * 16 + (v % 4) * 4 + (v % 16) / 4 : v; };
        xq[32 * b + pos(2 * lane)] = (int8_t) q0;
        xq[32 * b + pos(2 * lane + 1)] = (int8_t) q1;
        if (lane == 0) {
            xd[b] = d;
            xs[b] = (float) qs;
        }
    });
}

// one 32-value block ub of an expert row . int8 x, as a float (before the activation and expert scales)
template <uint32_t T> inline float down_unit(const RowRef rr, int ub, const sycl::int4 x0, const sycl::int4 x1, float xqs) {
    if constexpr (T == q::NVFP4R) {
        return nvfp4_q8_dot(rr, ub, x0, x1);
    } else if constexpr (T == q::Q5_0R) {
        const uint32_t * wp = (const uint32_t *) (rr.p + 16 * ub);
        const uint32_t qh = *(const uint32_t *) (rr.a + 4 * ub);
        const int32_t is = q5_q8_isum(wp, qh, x0, x1);
        return q::f16(rr.a2 + 2 * ub) * (float) (is - 16 * (int32_t) xqs);
    } else {  // Q2_0R: 16-value words, field k at bits 2k = value k; x permuted by k_quant_act
        const int32_t X[8] = {x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]};
        const sycl::uint2 wv = *(const sycl::uint2 *) (rr.p + 8 * ub);
        int32_t is = 0;
        for (int w = 0; w < 2; ++w)
            for (int r = 0; r < 4; ++r) is = dp4a((int32_t) ((wv[w] >> (2 * r)) & 0x03030303u), X[4 * w + r], is);
        return q::f16(rr.a + 2 * (ub / 2)) * (float) (is - (int32_t) xqs);  // stored 0..3 = value + 1
    }
}

struct DownQ8Args {
    ProjConvArgs p;
    const int8_t * xq;
    const float * xd, * xs;
};

// RD output rows per sub-group: one balanced run over all nu x cols/32 blocks of the chosen experts, each
// activation block loaded once and used for the RD rows (as in k_gate_up_r). Measured 2026-11-24: splitting a
// row over 2 or 4 sub-groups, or two units in flight per lane, were slower than one row per sub-group.
#ifndef INK_DR
#define INK_DR 2
#endif
template <uint32_t T> sycl::event k_down_q8(sycl::queue & q, const DownQ8Args a8) {
    constexpr int RD = INK_DR;
    return q.parallel_for(sycl::nd_range<1>((size_t) D / RD / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const ProjConvArgs & a = a8.p;
        const auto sg = it.get_sub_group();
        const int i0 = (int) (it.get_group(0) * RPG + sg.get_group_id()[0]) * RD;
        const int lane = (int) sg.get_local_id()[0];
        const int nb = a.cols / 32;
        float y[RD];
        for (int r = 0; r < RD; ++r) y[r] = 0.0f;
        for (int u = lane; u < a.nu * nb; u += SG) {
            const int k = u / nb, ub = u % nb, e = a.ids[k];
            const int blk = k * nb + ub;
            const float f = a8.xd[blk] * a.wts[k] * (a.scale ? a.scale[e] : 1.0f), xqs = a8.xs[blk];
            const int8_t * xk = a8.xq + (size_t) k * a.cols;
            const sycl::int4 * xv = (const sycl::int4 *) (xk + 32 * ub);
            const sycl::int4 x0 = xv[0], x1 = xv[1];
            for (int r = 0; r < RD; ++r) y[r] += down_unit<T>(row_of(a.w, (size_t) e * D + i0 + r), ub, x0, x1, xqs) * f;
        }
        for (int r = 0; r < RD; ++r) {
            const float yy = sycl::reduce_over_group(sg, y[r], sycl::plus<float>());
            if (lane == r && a.part) {
                a.part[i0 + r] = yy;
                if (a.part2) a.part2[i0 + r] = yy;
            }
            else if (lane == r) {
                const int i = i0 + r;
                float * h = a.hist + (size_t) i * 3;
                const float xx[4] = {h[0], h[1], h[2], yy};
                float cv = 0.0f;
                for (int j = 0; j < 4; ++j) cv += a.conv[j + 4 * i] * xx[j];
                h[0] = xx[1];
                h[1] = xx[2];
                h[2] = xx[3];
                a.out[i] = a.res[i] + (yy + cv) * 0.44721359549995793f;
            }
        }
    });
}

void k_argmax(sycl::queue & q, const float * x, int n, float * tmp_v, int32_t * tmp_i) {
    constexpr int NG = WG;  // 256 groups -> 256 partial maxima -> 1 final group of 256
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            for (int i = (int) it.get_global_id(0); i < n; i += NG * WG) {
                const float v = x[i];
                if (v > bv || (v == bv && i < bi)) {
                    bv = v;
                    bi = i;
                }
            }
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (it.get_local_id(0) == 0) {
                tmp_v[it.get_group(0)] = bv;
                tmp_i[it.get_group(0)] = bi;
            }
        });
    });
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int l = (int) it.get_local_id(0);
            float bv = tmp_v[l];
            int32_t bi = tmp_i[l];
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (l == 0) tmp_i[0] = bi;
        });
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// setup

template <typename T> T * FastEngine::dev(size_t n) {
    T * p = sycl::malloc_device<T>(n, q_);
    if (!p) throw std::runtime_error("device allocation failed");
    allocs_.push_back(p);
    dev_bytes_ += n * sizeof(T);
    return p;
}

// Job tables are built once (prepare_jobs) on a separate queue, so recording the graph never waits;
// every later record() asks for them in the same order and gets the cached ones.
MvJob * FastEngine::jobs(const std::vector<MvJob> & js) {
    if (job_next_ < job_cache_.size()) return job_cache_[job_next_++];
    sycl::queue setup(q_.get_context(), q_.get_device());
    MvJob * d = sycl::malloc_device<MvJob>(js.size(), setup);
    setup.memcpy(d, js.data(), js.size() * sizeof(MvJob)).wait();
    allocs_.push_back(d);
    job_cache_.push_back(d);
    ++job_next_;
    return d;
}

int FastEngine::dense_q8_on(uint32_t t) const { return (t == q::Q6_KR || t == q::Q8_0R) && !(mv8_ & 8) ? 0 : dense_q8_unit(t); }

std::vector<MvGroup> FastEngine::plan_mv(const std::vector<MvJob> & js) {
    std::vector<MvGroup> plan;
    std::vector<uint32_t> order;
    for (const MvJob & j : js)
        if (std::find(order.begin(), order.end(), j.type) == order.end()) order.push_back(j.type);
    for (uint32_t t : order) {
        std::vector<MvJob> g;
        int rows = 0;
        for (MvJob j : js) {
            if (j.type != t) continue;
            j.row0 = rows;
            rows += j.rows;
            g.push_back(j);
        }
        const int unit = dense_q8_unit(t);  // the unit the DP4A dense kernel reads
        bool q8 = unit > 0;
        for (const MvJob & j : g) q8 = q8 && j.xq && j.split >= j.cols && j.cols % unit == 0;
        plan.push_back({t, jobs(g), (int) g.size(), rows, q8});
    }
    return plan;
}

namespace {
const char * type_name(uint32_t t) {
    switch (t) {
        case q::F32: return "F32"; case q::F16: return "F16"; case q::BF16: return "BF16"; case q::Q5_0: return "Q5_0"; case q::Q8_0: return "Q8_0";
        case q::Q4_K: return "Q4_K"; case q::Q5_K: return "Q5_K"; case q::Q6_K: return "Q6_K"; case q::IQ2_XXS: return "IQ2_XXS";
        case q::IQ2_XS: return "IQ2_XS"; case q::IQ3_XXS: return "IQ3_XXS"; case q::IQ1_S: return "IQ1_S"; case q::IQ2_S: return "IQ2_S";
        case q::IQ4_XS: return "IQ4_XS"; case q::MXFP4: return "MXFP4"; case q::NVFP4: return "NVFP4"; case q::Q2_0: return "Q2_0";
        case q::Q5_0R: return "Q5_0R";
        case q::Q8_0R: return "Q8_0R";
        case q::Q6_KR: return "Q6_KR";
        case q::Q4_KR: return "Q4_KR"; case q::Q5_KR: return "Q5_KR"; case q::IQ2_XXSR: return "IQ2_XXSR"; case q::IQ2_XSR: return "IQ2_XSR";
        case q::IQ1_SR: return "IQ1_SR"; case q::IQ2_SR: return "IQ2_SR"; case q::NVFP4R: return "NVFP4R";
        case q::Q2_0R: return "Q2_0R";
        default: return "?";
    }
}
}  // namespace

// "label:FORMAT", interned so the profiler can keep the pointer
const char * tlabel(const char * label, uint32_t t) {
    static std::vector<std::unique_ptr<std::string>> pool;
    const std::string s = std::string(label) + ":" + type_name(t);
    for (const auto & p : pool) if (*p == s) return p->c_str();
    pool.push_back(std::make_unique<std::string>(s));
    return pool.back()->c_str();
}

void FastEngine::run_mv(const char * label0, const std::vector<MvGroup> & plan) {
    for (const MvGroup & g : plan) {
        const char * label = profile ? tlabel(label0, g.type) : label0;
        dispatch_type(g.type, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            if constexpr (dense_q8_unit(T) > 0) {
                if (g.q8) {
                    P(label, k_mv_q8<T>(q_, g.jobs, g.n, g.rows));
                    return;
                }
            }
            if constexpr (q::shape(T).elems == 1) {
                if (g.rows <= 512) {
                    P(label, k_mv_wide<T>(q_, g.jobs, g.n, g.rows));
                    return;
                }
            }
            P(label, stage_tabs ? k_mv<T, true>(q_, g.jobs, g.n, g.rows) : k_mv<T, false>(q_, g.jobs, g.n, g.rows));
        });
    }
}

// The group-dependent prompt scratch for visit-major groups of G chunks: the router input (fp16), the expert pass
// and the group's chunk states / combined buffers. base == nullptr: device allocations; else carved from [base,
// base + cap) (the hot-expert cache's VRAM, shared while a prompt is read). measure: only return the bytes.
size_t FastEngine::place_group(int G, uint8_t * base, size_t cap, bool measure) {
    const Hparams & h = hp_;
    const size_t TD = (size_t) TB_ * D, T = (size_t) G * TB_, nu = h.n_used, np = T * nu, nff = h.n_ff;
    const size_t nvec = (size_t) std::max(1, m_.schedule.n_vectors);
    const size_t rows = dqe_ ? std::max<size_t>(T, (np + EXB_ - 1) / EXB_) : 0;
    size_t used = 0;
    auto take = [&](size_t bytes) -> void * {
        if (!bytes) return nullptr;
        if (measure) {
            used += (bytes + 255) / 256 * 256;
            return nullptr;
        }
        if (!base) return dev<uint8_t>(bytes);
        void * p = base + used;
        used += (bytes + 255) / 256 * 256;
        if (used > cap) throw std::runtime_error("prompt scratch: cache pool layout");
        return p;
    };
    const size_t dqx = (dq_min_ > 0 || dqe_) ? std::max<size_t>((size_t) TB_ * ps_.maxc, T * D) : 0;
    void * p = take(dqx * 2);
    if (!measure && dqx) dq_x_ = (sycl::half *) p, dq_xn_ = dqx;
    if (dqe_) {
        void * xh = take(T * D * 2), * xg = take(rows * D * 2), * gu = take(rows * 2 * nff * 2), * act = take(rows * nff * 2);
        void * dg = take(np * D * 2), * inv = take(np * 4);
        if (!measure) {
            ex_xh_ = xh, ex_xh_n_ = T * D * 2;
            ex_xg_ = xg, ex_xg_n_ = rows * D * 2;
            ex_gu_ = gu, ex_gu_n_ = rows * 2 * nff * 2;
            ex_act_ = act, ex_act_n_ = rows * nff * 2;
            ex_dg_ = dg, ex_dg_n_ = np * D * 2;
            ex_inv_ = inv, ex_inv_n_ = np * 4;
        }
    }
    if (G > 1) {
        std::vector<ChunkState> st{{bxa_, bxb_, bprelude_, bstore_}};
        for (int g = 1; g < G; ++g)
            st.push_back({(float *) take(TD * 4), (float *) take(TD * 4), (float *) take(TD * 4), (sycl::half *) take(TD * nvec * 2)});
        float * f = (float *) take(T * D * 4), * y = (float *) take(T * D * 4), * lg = (float *) take(T * 256 * 4), * w = (float *) take(np * 4);
        int32_t * ids = (int32_t *) take(np * 4), * pairs = (int32_t *) take(np * 4), * tiles = (int32_t *) take((1 + 3 * (np / 8 + h.n_expert + 1)) * 4);
        if (!measure) {
            gmstate_ = st;
            gmf_ = f, gmy_ = y, gmlogits_ = lg, gmwts_ = w, gmids_ = ids, gmpairs_ = pairs, gmtiles_ = tiles;
            gmcap_ = (int) T;
        }
    }
    if (!measure) {
        vgroup_ = G;
        ps_.G = G;
        ps_.T = dqe_ ? T : 0;
        ps_.np = dqe_ ? np : 0;
        ps_.rows = rows;
        ps_.dqx = dqx;
    }
    return used;
}

// The engine's VRAM plan for a prompt chunk, without allocating: KV cache, prompt buffers and the prompt scratch
// (attention bias table, packed K/V window; with oneMKL its unpacked weights / activations, the expert pass and the
// visit-major groups). Fastest prompt setting that fits `free_bytes` (0: no limit): the largest group, smaller
// groups, then (oneMKL) the built-in kernels (lib_dropped). The constructor allocates exactly this; the automatic
// chunk search compares chunks with it (prompt_score).
FastEngine::MemPlan FastEngine::plan_memory(const Model & m, int n_ctx, int TB, int kv_bits, uint64_t free_bytes, int n_seq) {
    if (const char * e = getenv("INK_KV")) kv_bits = atoi(e);
    const bool kv4 = kv_bits == 4;
    const Hparams & h = m.hp;
    MemPlan mp;
    const int kvw = h.n_head_kv * HD;
    const uint64_t kvb = (kv4 ? kvw / 2 : kvw) + kvw / 32 * sizeof(sycl::half);
    uint64_t need = 0;
    for (int s = 0; s < h.n_slot(); ++s) {
        const int ip = s < h.n_layer ? s : h.loop_start + (s - h.n_layer) % h.n_core();
        // sliding-window rings hold the window plus one prompt chunk, so a chunk never overwrites keys that
        // its own earlier tokens still need
        const int len = h.is_swa[ip] ? std::min(h.n_swa + TB, n_ctx) : n_ctx;
        mp.kv_len.push_back(len);
        mp.kv_bytes += 2ull * len * kvb * std::max(1, n_seq);  // every parallel sequence has its own caches
        need += (2ull * len * kvb + (uint64_t) h.conv_channels() * 3 * sizeof(float)) * std::max(1, n_seq);
    }
    need += 16ull << 20;  // decode activations, logits, job tables (B580, UD-Q2_K_XL: ~7 MB allocated; was allowed 64)
    const size_t TD = (size_t) TB * D;
    const size_t nvec = (size_t) std::max(1, m.schedule.n_vectors);
    const size_t bfloats = TD * (3 + nvec / 2 + 10) + (size_t) TB * (4 * 64 + 256) + (size_t) TB * h.n_used;  // see the pool
    mp.buffer_bytes = bfloats * sizeof(float) + (size_t) TB * (2 + 2 * h.n_used) * sizeof(int32_t) + 64 * 1024;
    // the checks' buffers (init_verify, allocated at the first check): counted here so the plan holds for the whole
    // run. Their attention partials share the prompt pool when they fit in it.
    {
        const uint64_t VD = (uint64_t) VFAST * D;
        uint64_t cb = (uint64_t) h.n_slot() * VMAX * h.conv_channels() * 4 + (uint64_t) VMAX * h.n_vocab * 4;
        cb += (uint64_t) (40 + std::max(1, m.schedule.n_vectors)) * VD * 4 + (uint64_t) VFAST * h.n_used * h.n_ff * 6;
        cb += (uint64_t) VFAST * (8704 + 3 * h.n_head * HD + 256 + 4 * 3072) * 4 + 1024 * 1024;
        const uint64_t chunks = std::max<uint64_t>((n_ctx + 255) / 256, (std::min(h.n_swa + VFAST - 1, n_ctx) + 63) / 64);
        const uint64_t vpart = std::max<uint64_t>(8 * chunks, (uint64_t) VFAST * ((chunks + 3) / 4 + 5)) * h.n_head * (HD + 2);
        if (vpart > (uint64_t) 10 * TB * D) cb += vpart * 4;
        mp.check_bytes = cb;
        mp.buffer_bytes += cb;
    }
    need += mp.buffer_bytes;
    int extent = 0;
    uint64_t maxw = 0, maxc = 0;
    auto dense = [&](const W & w) {
        if (!w.ok() || w.ne[2] > 1) return;
        maxw = std::max<uint64_t>(maxw, (uint64_t) w.ne[0] * w.ne[1]);
        maxc = std::max<uint64_t>(maxc, (uint64_t) w.ne[0]);
    };
    for (const LayerW & L : m.layers) {
        if (L.rel_bias.ok()) extent = std::max(extent, (int) L.rel_bias.ne[1]);
        for (const W * w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.rel, &L.sink_proj, &L.gate_inp, &L.k_conv_proj, &L.v_conv_proj}) dense(*w);
    }
    for (const LoopW & lw : m.loops)
        for (int c = 0; c < 4; ++c) {
            dense(lw.down[c]);
            dense(lw.gain[c]);
            dense(lw.forget[c]);
        }
    const uint64_t nu = h.n_used, nff = h.n_ff;
    const uint64_t kvmax = std::min<uint64_t>(16384 + 64, ((uint64_t) n_ctx + 31) / 32 * 32);
    PromptScratch & ps = mp.ps;
    ps.maxc = maxc;
    ps.bt = (uint64_t) TB * h.n_head * extent;   // halves
    ps.kvp = fa2_setting() == 2 ? 0 : 2ull * h.n_head_kv * HD * kvmax;  // halves; the old attention kernel's packed window
#ifdef INK_MKL
    mp.dq_min = getenv("INK_DQ") ? atoi(getenv("INK_DQ")) : (TB >= 64 ? 64 : 0);
    mp.dqe = getenv("INK_DQE") ? atoi(getenv("INK_DQE")) != 0 : TB >= 64;
#endif
    auto size = [&](int G) {  // fills ps for groups of G chunks, returns its bytes
        const bool lib = mp.dq_min > 0 || mp.dqe;
        const uint64_t T = (uint64_t) G * TB, np = T * nu;
        ps.G = G;
        ps.bth = lib ? (uint64_t) TB * h.n_head * 16 + (uint64_t) extent * 16 : 0;
        ps.dqw = lib ? maxw : 0;
        ps.dqx = lib ? std::max<uint64_t>((uint64_t) TB * maxc, T * D) : 0;  // the router's input runs over a whole group
        // expert pass: a batch is whole experts, at most max(tokens, pairs / EXB) pairs (an expert has at most one
        // pair a token), so this many rows always hold it
        ps.rows = mp.dqe ? std::max<uint64_t>(T, (np + EXB_ - 1) / EXB_) : 0;
        ps.np = mp.dqe ? np : 0;
        ps.T = mp.dqe ? T : 0;
        uint64_t b = (ps.bt + ps.kvp + ps.bth + ps.dqw + ps.dqx) * 2;
        if (mp.dqe) b += ps.rows * (D + 3 * nff) * 2 + np * D * 2 + np * 4 + T * D * 2 + 2 * nff * D * 2 + 257 * 4;
        if (G > 1) b += (uint64_t) (G - 1) * (3 * TD * 4 + nvec * TD * 2) + 2 * T * D * 4 + T * (256 + 3 * nu) * 4 + (1 + 3 * (np / 8 + h.n_expert + 1)) * 4;
        return b;
    };
    // visit-major groups need the library expert path and one card (tensor parallel exchanges inside a visit)
    const char * vg = getenv("INK_VGROUP") && *getenv("INK_VGROUP") ? getenv("INK_VGROUP") : nullptr;
    int G = (!mp.dqe || m.shard.on()) ? 1 : vg ? std::max(1, atoi(vg)) : std::max(1, std::min(8, 8192 / TB));
    // offloaded experts: the hot-expert cache takes the VRAM left after this plan and decode leans on it (B580,
    // UD-Q4_K_XL, 96k: groups of 1 / 2 / 4 -> prompt 1,434 / 1,859 / 2,180 tok/s, cache 11 / 8 / 5 experts a
    // layer, ~0.5 tok/s of decode each), so groups stay at 2 there
    // offloaded experts: the group-dependent scratch lives in the hot-expert cache's VRAM while a prompt is read (the
    // cache is refilled after it), so the plan counts groups of 1 and the constructor picks the group the cache holds
    const bool offload = std::find(m.offloaded.begin(), m.offloaded.end(), true) != m.offloaded.end();
    if (offload && !vg && mp.dqe) {
        G = 1;
        mp.ts = true;
    }
    const char * rv = getenv("INK_RESERVE_MB");
    const uint64_t margin = vram_margin_bytes() + ((rv ? (uint64_t) std::max(0, atoi(rv)) : 0) << 20);
    auto fits = [&](uint64_t b) { return !free_bytes || need + b + margin <= free_bytes; };
    if (!vg)
        while (G > 1 && !fits(size(G))) --G;
    uint64_t pb = size(G);
    if ((mp.dq_min > 0 || mp.dqe) && !fits(pb) && !getenv("INK_DQ") && !getenv("INK_DQE")) {
        mp.lib_dropped = true;  // last resort: the built-in kernels
        mp.dq_min = 0;
        mp.dqe = false;
        pb = size(1);
    }
    mp.prompt_bytes = pb;
    mp.need = need + pb;
    mp.fits = fits(pb);
    return mp;
}

// How fast a plan reads prompts, for choosing among chunk sizes (B580, UD-Q2_K_XL, 8k prompt, tok/s): the tokens an
// expert pass takes (chunk x group) dominate, and at the same tokens the larger chunk wins: 1024 x 8 2,543, 2048 x 4
// 2,668, 4096 x 2 2,672, 2048 x 3 2,471, 1024 x 3 2,206, 2048 x 1 2,144; without oneMKL ~1,040 whatever the chunk.
// Expected prompt tokens/s of a plan. With oneMKL, ms a token ~ 0.343 + 24.6 / chunk (dense GEMMs, attention set-up per
// chunk) + 248.5 / (group x chunk) (expert unpacking per visit-major group), + 0.25 below 512-token chunks: fitted to
// B580 bench-prefill runs, 8k prompts (1024 x 8: 2,543 tok/s, 2048 x 4: 2,668, 4096 x 2: 2,672, 2048 x 3: 2,471, 2048 x 1:
// 2,144, 512 x 2: 1,653, 256 x 7: 1,214). Without oneMKL ~1,080 tok/s. (Tokens per expert pass alone, the previous
// score, preferred 256 x 7 to 512 x 2.)
double FastEngine::prompt_score(const MemPlan & mp, int TB) {
    if (!mp.fits) return -1.0;
    if (mp.dq_min <= 0 && !mp.dqe) return 1000.0 / 0.926 * std::min(1.0, TB / 1024.0);
    const double ms = 0.343 + 24.6 / TB + 248.5 / ((double) std::max(1, mp.ps.G) * TB) + (TB < 512 ? 0.25 : 0.0);
    return 1000.0 / ms;
}

FastEngine::FastEngine(sycl::queue & q, const Model & m, int n_ctx, bool use_graph, int prompt_chunk, int kv_bits, int n_seq)
    : q_(q), m_(m), hp_(m.hp), n_ctx_(n_ctx), TB_(prompt_chunk), vuse_graph_(use_graph) {
    n_seq_ = std::max(1, n_seq);
    use_graph_ = use_graph;
    if (const char * e = getenv("INK_KV")) kv_bits = atoi(e);
    if (kv_bits != 8 && kv_bits != 4) throw std::runtime_error("fast engine: KV cache bits must be 8 or 4");
    kv4_ = kv_bits == 4;
    const Hparams & h = hp_;
    if (h.n_embd != D || h.head_dim != HD || h.n_head % h.n_head_kv || h.n_head / h.n_head_kv > 4 || h.n_rel > 16 ||
        h.n_expert > 256 || h.n_used > 16)
        throw std::runtime_error("fast engine: unexpected model shape");
    const int kvw = h.n_head_kv * HD;
    max_chunks_ = std::max((n_ctx + FCH - 1) / FCH, (std::min(h.n_swa, n_ctx) + 63) / 64);

    const MemPlan mp = plan_memory(m, n_ctx, TB_, kv_bits, describe(q_.get_device()).free_bytes, n_seq_);
    if (mp.lib_dropped && lib_required)  // the automatic chunk search tries a smaller chunk with oneMKL first
        throw std::runtime_error("the oneMKL prompt path does not fit at prompt chunk " + std::to_string(TB_));
    kv_len_ = mp.kv_len;
    dq_min_ = mp.dq_min;
    dqe_ = mp.dqe;
    ps_ = mp.ps;
    vgroup_ = mp.ps.G;
    prompt_scratch_bytes_ = mp.prompt_bytes;
    const uint64_t need = mp.need;
    const size_t TD = (size_t) TB_ * D;
    const size_t nvec = (size_t) std::max(1, m.schedule.n_vectors);
    if (getenv("INK_MEM"))
        std::fprintf(stderr, "memory: KV %.0f MiB (%d slots), prompt buffers %.0f MiB, prompt scratch %.0f MiB (oneMKL %s, visit-major "
                             "groups of %d chunks), total %.0f MiB, free %.0f MiB\n",
                     mp.kv_bytes / 1048576.0, h.n_slot(), mp.buffer_bytes / 1048576.0, mp.prompt_bytes / 1048576.0,
                     dq_min_ > 0 || dqe_ ? "on" : "off", vgroup_, need / 1048576.0, describe(q_.get_device()).free_bytes / 1048576.0);
    Model::check_fits(q_, need, "the fast engine's caches and prompt buffers");

    for (int s = 0; s < h.n_slot(); ++s) {
        kc_.push_back(dev<int8_t>((size_t) kv_len_[s] * kv_val_bytes(kvw)));
        vc_.push_back(dev<int8_t>((size_t) kv_len_[s] * kv_val_bytes(kvw)));
        ks_.push_back(dev<sycl::half>((size_t) kv_len_[s] * kvw / 32));
        vs_.push_back(dev<sycl::half>((size_t) kv_len_[s] * kvw / 32));
        hist_.push_back(dev<float>((size_t) h.conv_channels() * 3));
        q_.fill(hist_.back(), 0.0f, (size_t) h.conv_channels() * 3);
    }
    seqs_.resize(n_seq_);  // seqs_[active] is an empty parking place
    for (int sq = 1; sq < n_seq_; ++sq) {
        SeqState & st = seqs_[sq];
        for (int s = 0; s < h.n_slot(); ++s) {
            st.kc.push_back(dev<int8_t>((size_t) kv_len_[s] * kv_val_bytes(kvw)));
            st.vc.push_back(dev<int8_t>((size_t) kv_len_[s] * kv_val_bytes(kvw)));
            st.ks.push_back(dev<sycl::half>((size_t) kv_len_[s] * kvw / 32));
            st.vs.push_back(dev<sycl::half>((size_t) kv_len_[s] * kvw / 32));
            st.hist.push_back(dev<float>((size_t) h.conv_channels() * 3));
            q_.fill(st.hist.back(), 0.0f, (size_t) h.conv_channels() * 3);
        }
    }
    token_ = dev<int32_t>(1);
    pos_ = dev<int32_t>(1);
    xa_ = dev<float>(D);
    xb_ = dev<float>(D);
    prelude_ = dev<float>(D);
    store_ = dev<float>((size_t) std::max(1, m.schedule.n_vectors) * D);
    in_ = dev<float>(3 * D);
    inn_ = dev<float>(3 * D);
    msg_ = dev<float>(4 * D);
    msgn_ = dev<float>(4 * D);
    ctl_ = dev<float>(3 * D);
    nin_ = dev<float>(3 * D);
    g_ = dev<float>(4 * 64);
    proj_ = dev<float>(8704);
    qf_ = dev<float>((size_t) h.n_head * HD);
    rf_ = dev<float>((size_t) h.n_head * h.n_rel);
    part_ = dev<float>((size_t) h.n_head * max_chunks_ * (HD + 2));
    att_ = dev<float>((size_t) h.n_head * HD);
    f_ = dev<float>(D);
    fraw_ = dev<float>(D);
    fn_ = dev<float>(D);
    act_ = dev<float>((size_t) h.n_used * h.n_ff);
    fq_ = dev<int8_t>(D);
    aq_ = dev<int8_t>((size_t) 8 * h.n_ff);
    aqd_ = dev<float>((size_t) 8 * h.n_ff / 32);
    aqs_ = dev<float>((size_t) 8 * h.n_ff / 32);
    fqd_ = dev<float>(D / 32);
    fqs_ = dev<float>(D / 32);
    mq_stride_ = std::max(D, h.n_head * h.head_dim);  // wo reads the whole attention output
    mq_ = dev<int8_t>((size_t) 5 * mq_stride_);
    mqd_ = dev<float>((size_t) 5 * (mq_stride_ / 32));
    mqs_ = dev<float>((size_t) 5 * (mq_stride_ / 32));
    if (const char * e = getenv("INK_MVQ8")) mv8_ = atoi(e);
    router_logits_ = dev<float>(256);
    btok_ = dev<int32_t>(TB_);
    bids_ = dev<int32_t>((size_t) TB_ * h.n_used);
    bpairs_ = dev<int32_t>((size_t) TB_ * h.n_used);
    btiles_ = dev<int32_t>(1 + 3 * ((size_t) TB_ * h.n_used / 8 + h.n_expert + 1));
    btiles2_ = dev<int32_t>(1 + 3 * ((size_t) TB_ * h.n_used / 8 + h.n_expert + 1));  // one expert range's tiles
    bxa_ = dev<float>(TD);
    bxb_ = dev<float>(TD);
    bprelude_ = dev<float>(TD);
    bstore_ = dev<sycl::half>(TD * nvec);  // f16: RMS-normalised states
    bg_ = dev<float>((size_t) 4 * TB_ * 64);
    // One pool of 10 [TB][D] arrays for buffers whose lifetimes within a layer visit do not overlap (prefill.cpp order):
    //   attention inputs (loop visits: one controller at a time): mix out / normed [0, 2), message out / normed
    //     [2, 4), gain / forget [4, 6), controller out [6, 7); the three projection inputs (bnin_) [7, 10)
    //   attention phase (projections .. wo): bproj_, bq_, br_, batt_ from 0 (< 6.7, clear of bnin_), bo_ [7, 8)
    //   FFN phase (after wo): bfraw_, bfn_, bf_ [0, 3), the experts' f16 activations [3, 5), the FFN controller's
    //     message out / normed [5, 7), gain / forget / out [7, 10); bo_ [7, 8) (the experts' output, after them)
    if (TB_ % 16) throw std::runtime_error("fast engine: the prompt chunk must be a multiple of 16");
    float * pool = dev<float>(10 * TD);
    bin_ = pool;
    binn_ = pool + TD;
    bmsg_ = pool + 2 * TD;
    bmsgn_ = pool + 3 * TD;
    bgain_ = pool + 4 * TD;
    bforget_ = pool + 5 * TD;
    bctl_ = pool + 6 * TD;
    bnin_ = pool + 7 * TD;
    bproj_ = pool;
    bq_ = bproj_ + (size_t) TB_ * 8704;
    br_ = bq_ + (size_t) TB_ * h.n_head * HD;
    batt_ = br_ + (size_t) TB_ * h.n_head * h.n_rel;  // whole 16-token blocks (the XMX attention stores them)
    if (batt_ + (size_t) TB_ * h.n_head * HD > bnin_) throw std::runtime_error("fast engine: prompt pool layout");
    bfraw_ = pool;
    bfn_ = pool + TD;
    bf_ = pool + 2 * TD;
    bact_ = reinterpret_cast<sycl::half *>(pool + 3 * TD);
    if ((size_t) TB_ * h.n_used * h.n_ff > 2 * 2 * TD) throw std::runtime_error("fast engine: prompt pool layout (experts)");
    bfmsg_ = pool + 5 * TD;
    bfmsgn_ = pool + 6 * TD;
    bfgain_ = pool + 7 * TD;
    bfforget_ = pool + 8 * TD;
    bfctl_ = pool + 9 * TD;
    bo_ = pool + 7 * TD;
    const size_t dev_pre_scratch = dev_bytes_;
    // the planned prompt scratch, now (see the plan above): the prompt path only ever uses these. The group-dependent
    // part (place_group) waits for the hot-expert cache when it is to share the cache's VRAM (mp.ts).
    {
        auto halves = [&](sycl::half *& p, size_t & n, uint64_t count) {
            if (!count) return;
            p = dev<sycl::half>(count);
            n = count;
        };
        halves(bt_, bt_n_, ps_.bt);
        halves(kvp_, kvp_n_, ps_.kvp);
        halves(bth_, bth_n_, ps_.bth);
        halves(dq_w_, dq_wn_, ps_.dqw);
        if (dqe_) {
            ex_w_ = dev<uint8_t>((size_t) 2 * h.n_ff * D * 2);
            ex_w_n_ = (size_t) 2 * h.n_ff * D * 2;
            ex_offd_ = dev<int32_t>(257);
        }
        if (!mp.ts) place_group(ps_.G, nullptr, 0);
        q_.wait();
    }
    blogits_ = dev<float>((size_t) TB_ * 256);
    bwts_ = dev<float>((size_t) TB_ * h.n_used);
    logits_dev_ = dev<float>((size_t) m.output.ne[1]);
    argmax_val_ = dev<float>(WG);
    argmax_idx_ = dev<int32_t>(WG);
    wts_ = dev<float>(64);
    ids_ = dev<int32_t>(64);
    q_.wait();

    if (const char * e = getenv("INK_DOWNQ8")) down_q8 = std::string(e) != "0";
    if (const char * e = getenv("INK_GUR")) gate_up_r = std::string(e) != "0";
    if (const char * e = getenv("INK_STAGE_GU")) stage_gu = std::string(e) != "0";
    if (const char * e = getenv("INK_VATTN_X")) vattn_x_ = std::string(e) != "0";
    if (const char * e = getenv("INK_FUSE")) fuse_ = std::string(e) != "0";
    // expert offloading: offloaded layers in a format the CPU kernels read get their experts computed on the CPU
    // during decode (ARCANGEL_CPU_EXPERTS=0: the GPU reads them over PCIe instead, as the prompt path does)
    cpu_layer_.assign(h.n_layer, false);
    const bool cpu_on = !getenv("ARCANGEL_CPU_EXPERTS") || std::string(getenv("ARCANGEL_CPU_EXPERTS")) != "0";
    for (int ip = 0; ip < h.n_layer; ++ip)
        cpu_layer_[ip] = cpu_on && ip < (int) m.offloaded.size() && m.offloaded[ip] && CpuExperts::supports(m.layers[ip].gate_up.ktype) &&
                         CpuExperts::supports(m.layers[ip].down.ktype);
    if (std::find(cpu_layer_.begin(), cpu_layer_.end(), true) != cpu_layer_.end()) {
        cpu_ = std::make_unique<CpuExperts>();
        hx_ = sycl::malloc_host<float>((size_t) D + 2 * 64, q_);
        hy_ = sycl::malloc_host<float>(D, q_);
        allocs_.push_back(hx_);
        allocs_.push_back(hy_);
        cpu_gs_.resize(h.n_layer);
        cpu_ds_.resize(h.n_layer);
        for (int ip = 0; ip < h.n_layer; ++ip) {
            if (!cpu_layer_[ip]) continue;
            const LayerW & L = m.layers[ip];
            if (L.gate_up_s.ok()) {
                cpu_gs_[ip].resize(h.n_expert);
                q_.memcpy(cpu_gs_[ip].data(), L.gate_up_s.p, h.n_expert * sizeof(float));
            }
            if (L.down_s.ok()) {
                cpu_ds_[ip].resize(h.n_expert);
                q_.memcpy(cpu_ds_[ip].data(), L.down_s.p, h.n_expert * sizeof(float));
            }
        }
        q_.wait();
        cmap_ = dev<int32_t>((size_t) h.n_layer * h.n_expert);
        q_.fill(cmap_, (int32_t) -1, (size_t) h.n_layer * h.n_expert);
        gslot_ = dev<int32_t>(8);
        gcoef_ = dev<float>(8);
        gsc_ = dev<float>(8);
        ygpu_ = dev<float>(D);
        // hot-expert cache: ARCANGEL_EXPERT_CACHE_MB, else the free VRAM above a 768 MiB reserve (the desktop's
        // use moves around), as the same number of slots in every CPU-expert layer
        auto expert_bytes = [&](const W & w, int rows) {
            return (size_t) rows * (w.row_bytes + w.aux_row_bytes + w.aux2_row_bytes);
        };
        size_t per_slot = 0;
        for (int ip = 0; ip < h.n_layer; ++ip)
            if (cpu_layer_[ip]) per_slot += expert_bytes(m.layers[ip].gate_up, (int) m.layers[ip].gate_up.ne[1]) + expert_bytes(m.layers[ip].down, D);
        size_t budget = 0;
        if (const char * e = getenv("ARCANGEL_EXPERT_CACHE_MB")) {
            budget = (size_t) atoll(e) << 20;
        } else {
            // INK_RESERVE_MB: what the server keeps free for the drafter it loads next (speculative decoding)
            const char * rv = getenv("INK_RESERVE_MB");
            const uint64_t reserve = (768ull + (rv ? (uint64_t) std::max(0, atoi(rv)) : 0)) << 20;
            const DeviceInfo di = describe(q_.get_device());
            budget = di.free_bytes > reserve ? di.free_bytes - reserve : 0;
        }
        cache_slots_ = per_slot ? (int) std::min<size_t>(h.n_expert, budget / per_slot) : 0;
        ecache_.resize(h.n_layer);
        if (cache_slots_ > 0) {
            // one allocation, also the prompt path's staging area for offloaded expert tensors
            stage_bytes_ = (size_t) cache_slots_ * per_slot + 6 * 256 * (size_t) h.n_layer;  // + 256-byte alignment of each plane
            stage_pool_ = dev<uint8_t>(stage_bytes_);
            size_t used = 0;
            auto carve = [&](size_t n) {
                uint8_t * q = stage_pool_ + used;
                used += (n + 255) / 256 * 256;
                if (used > stage_bytes_) throw std::runtime_error("expert cache: pool layout");
                return q;
            };
            auto alloc_like = [&](const W & src, int rows_e) {
                W w = src;
                const size_t rows = (size_t) cache_slots_ * rows_e;
                w.p = carve(rows * src.row_bytes);
                w.aux = src.aux ? carve(rows * src.aux_row_bytes) : nullptr;
                w.aux2 = src.aux2 ? carve(rows * src.aux2_row_bytes) : nullptr;
                w.ne[2] = cache_slots_;
                return w;
            };
            for (int ip = 0; ip < h.n_layer; ++ip) {
                if (!cpu_layer_[ip]) continue;
                ExpertCache & c = ecache_[ip];
                c.gu = alloc_like(m.layers[ip].gate_up, (int) m.layers[ip].gate_up.ne[1]);
                c.dn = alloc_like(m.layers[ip].down, D);
                c.slot_e.assign(cache_slots_, -1);
                c.count.assign(h.n_expert, 0.0);
                for (int sl = 0; sl < cache_slots_; ++sl) c.count[sl] = 1e-3 * (cache_slots_ - sl);  // start: experts 0..S-1
            }
            refresh_cache();
        }
        std::fprintf(stderr, "offload: %d layers' experts on the CPU (%d threads), hot-expert cache %d of %d experts per layer (%zu MiB VRAM)\n",
                     cpu_expert_layers(), cpu_->threads(), cache_slots_, h.n_expert, (size_t) cache_slots_ * per_slot >> 20);
    }
    if (mp.ts) {
        // the largest visit-major group whose scratch fits in the cache's VRAM, used there while a prompt is read
        // (prefill marks the cache for its refill); without room there, groups of 1 in VRAM of their own (planned)
        const int gmax = m.shard.on() ? 1 : std::max(1, std::min(8, 8192 / TB_));
        int G = 0;
        if (stage_pool_)
            for (int g = gmax; g >= 1 && !G; --g)
                if (place_group(g, nullptr, 0, true) <= stage_bytes_) G = g;
        if (G) {
            place_group(G, stage_pool_, stage_bytes_);
            ts_on_ = true;
        } else {
            place_group(1, nullptr, 0);
        }
        q_.wait();
        if (getenv("INK_MEM"))
            std::fprintf(stderr, "memory: offload prompt scratch in the hot-expert cache's VRAM: %s, visit-major groups of %d chunks\n",
                         ts_on_ ? "yes" : "no", vgroup_);
    }
    if (getenv("INK_MEM"))
        std::fprintf(stderr, "memory: allocated %.0f MiB (before the prompt scratch %.0f), planned %.0f without the checks' %.0f; "
                             "free now %.0f MiB\n", dev_bytes_ / 1048576.0, dev_pre_scratch / 1048576.0,
                     (mp.need - mp.check_bytes) / 1048576.0, mp.check_bytes / 1048576.0, describe(q_.get_device()).free_bytes / 1048576.0);
    prepare_jobs();
    if (use_graph) build_graph();
}

void FastEngine::swap_seq(SeqState & st) {
    std::swap(kc_, st.kc);
    std::swap(vc_, st.vc);
    std::swap(ks_, st.ks);
    std::swap(vs_, st.vs);
    std::swap(hist_, st.hist);
    std::swap(graphs_, st.graphs);
    std::swap(cpu_seq_, st.cpu_seq);
    std::swap(seg_cache_, st.seg_cache);
    for (int i = 0; i < 4; ++i) {
        std::swap(vgraphs_[i], st.vgraphs[i]);
        std::swap(vsegs_[i], st.vsegs[i]);
        std::swap(vsegk_[i], st.vsegk[i]);
    }
    std::swap(vhist_, st.vhist);
}

void FastEngine::make_vhist() {
    if (vhist_) return;
    vhist_ = sycl::malloc_device<float *>((size_t) hp_.n_slot(), q_);
    if (!vhist_) throw std::runtime_error("fast engine: allocation failed");
    allocs_.push_back(vhist_);
    std::vector<float *> hp(hist_.begin(), hist_.end());
    q_.memcpy(vhist_, hp.data(), hp.size() * sizeof(float *)).wait();
}

void FastEngine::select_seq(int s) {
    if (s < 0 || s >= n_seq_) throw std::runtime_error("fast engine: no sequence " + std::to_string(s));
    if (s == cur_seq_) return;
    if (link_ || tgt_feats_) throw std::runtime_error("fast engine: parallel sequences without tensor parallel and draft models");
    q_.wait();
    const bool graphed = !graphs_.empty();  // recording worked for the sequence so far
    swap_seq(seqs_[cur_seq_]);  // park the active sequence
    swap_seq(seqs_[s]);         // bring s in
    cur_seq_ = s;
    vn_ = 0;  // a check that was not committed belongs to the other sequence
    if (vraw_) make_vhist();
    // a sequence's decode graph is recorded when it first becomes active (its check graphs at its first check of
    // each size, run_fast_verify)
    if (use_graph_ && graphed && graphs_.empty()) build_graph();
}

int FastEngine::cpu_expert_layers() const { return (int) std::count(cpu_layer_.begin(), cpu_layer_.end(), true); }

void FastEngine::split(int ip) {
    if (jobs_only_) return;
    if (rec_) {
        rec_->end_recording(q_);
        graphs_.push_back(std::make_unique<ExecGraph>(rec_->finalize()));
        cpu_seq_.push_back(ip);
        seg_cache_.push_back(0);
        rec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
        rec_->begin_recording(q_);
    } else {
        q_.wait();
        cpu_experts(ip);
    }
}

// ends the cached-experts segment: step() submits it right after the CPU-expert split, before the CPU starts
void FastEngine::reload_cache() {
    if (!staged_) return;
    staged_ = false;
    for (ExpertCache & c : ecache_) std::fill(c.slot_e.begin(), c.slot_e.end(), -1);
    // refresh_cache decays the counts: undo that for a reload
    for (ExpertCache & c : ecache_) for (double & v : c.count) v /= 0.7;
    refresh_cache();
}

void FastEngine::split_cache() {
    if (jobs_only_ || !rec_) return;
    rec_->end_recording(q_);
    graphs_.push_back(std::make_unique<ExecGraph>(rec_->finalize()));
    cpu_seq_.push_back(-1);
    seg_cache_.push_back(1);
    rec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
    rec_->begin_recording(q_);
}

// The cache holds each CPU-expert layer's most-routed experts (decayed counts); changed slots are copied from
// pinned RAM between tokens. The graph keeps its pointers: only the slot contents and cmap_ change.
void FastEngine::refresh_cache() {
    const Hparams & h = hp_;
    if (cache_slots_ <= 0) return;
    std::vector<int32_t> cmap((size_t) h.n_layer * h.n_expert, -1);
    for (int ip = 0; ip < h.n_layer; ++ip) {
        if (!cpu_layer_[ip]) continue;
        ExpertCache & c = ecache_[ip];
        const LayerW & L = m_.layers[ip];
        std::vector<int> order(h.n_expert);
        for (int e = 0; e < h.n_expert; ++e) order[e] = e;
        std::partial_sort(order.begin(), order.begin() + cache_slots_, order.end(), [&](int a, int b) { return c.count[a] > c.count[b]; });
        std::vector<bool> want(h.n_expert, false);
        for (int j = 0; j < cache_slots_; ++j) want[order[j]] = true;
        std::vector<bool> have(h.n_expert, false);
        for (int sl = 0; sl < cache_slots_; ++sl)
            if (c.slot_e[sl] >= 0 && want[c.slot_e[sl]]) have[c.slot_e[sl]] = true;
            else c.slot_e[sl] = -1;
        int next = 0;
        for (int j = 0; j < cache_slots_; ++j) {
            const int e = order[j];
            if (have[e]) continue;
            while (c.slot_e[next] >= 0) ++next;
            c.slot_e[next] = e;
            auto copy = [&](const W & src, const W & dst, int rows_e) {
                const size_t r = (size_t) rows_e;
                q_.memcpy((void *) (dst.p + next * r * src.row_bytes), src.p + e * r * src.row_bytes, r * src.row_bytes);
                if (src.aux) q_.memcpy((void *) (dst.aux + next * r * src.aux_row_bytes), src.aux + e * r * src.aux_row_bytes, r * src.aux_row_bytes);
                if (src.aux2) q_.memcpy((void *) (dst.aux2 + next * r * src.aux2_row_bytes), src.aux2 + e * r * src.aux2_row_bytes, r * src.aux2_row_bytes);
            };
            copy(L.gate_up, c.gu, (int) L.gate_up.ne[1]);
            copy(L.down, c.dn, D);
        }
        for (int sl = 0; sl < cache_slots_; ++sl)
            if (c.slot_e[sl] >= 0) cmap[(size_t) ip * h.n_expert + c.slot_e[sl]] = sl;
        for (double & v : c.count) v *= 0.7;  // decay: follow the workload
    }
    q_.memcpy(cmap_, cmap.data(), cmap.size() * sizeof(int32_t)).wait();
    fill_cslot_scales();
}

// the gate-up / down scale of the expert in each cache slot (the verify kernels index scales by slot)
void FastEngine::fill_cslot_scales() {
    if (!cslot_gs_ || cache_slots_ <= 0) return;
    const Hparams & h = hp_;
    std::vector<float> gs((size_t) h.n_layer * cache_slots_, 1.0f), ds = gs;
    for (int ip = 0; ip < h.n_layer; ++ip) {
        if (!cpu_layer_[ip]) continue;
        for (int sl = 0; sl < cache_slots_; ++sl) {
            const int e = ecache_[ip].slot_e[sl];
            if (e < 0) continue;
            if (!cpu_gs_[ip].empty()) gs[(size_t) ip * cache_slots_ + sl] = cpu_gs_[ip][e];
            if (!cpu_ds_[ip].empty()) ds[(size_t) ip * cache_slots_ + sl] = cpu_ds_[ip][e];
        }
    }
    q_.memcpy(cslot_gs_, gs.data(), gs.size() * sizeof(float));
    q_.memcpy(cslot_ds_, ds.data(), ds.size() * sizeof(float)).wait();
}

void FastEngine::cpu_experts(int ip) {
    const Hparams & h = hp_;
    const LayerW & L = m_.layers[ip];
    if (cache_slots_ > 0) {
        const int32_t * all = (const int32_t *) (hx_ + D + 32);
        for (int k = 0; k < h.n_used; ++k) ecache_[ip].count[all[k]] += 1.0;
    }
    static FILE * route_log = getenv("INK_ROUTE_LOG") ? fopen(getenv("INK_ROUTE_LOG"), "a") : nullptr;  // developer aid
    if (route_log) {
        const int32_t * ids = (const int32_t *) (hx_ + D + 32);
        fprintf(route_log, "%d", ip);
        for (int k = 0; k < h.n_used; ++k) fprintf(route_log, " %d", ids[k]);
        fprintf(route_log, "\n");
    }
    cpu_->run(L.gate_up, cpu_gs_[ip].empty() ? nullptr : cpu_gs_[ip].data(), L.down, cpu_ds_[ip].empty() ? nullptr : cpu_ds_[ip].data(),
              hx_, (const int32_t *) (hx_ + D), hx_ + D + 64, h.n_used, h.n_ff, D, h.situ_beta, h.situ_lb, hy_);
}

void FastEngine::build_graph() {
    try {
        graphs_.clear();
        cpu_seq_.clear();
        seg_cache_.clear();
        rec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
        rec_->begin_recording(q_);
        record();  // split() ends a segment at every CPU-expert layer
        rec_->end_recording(q_);
        graphs_.push_back(std::make_unique<ExecGraph>(rec_->finalize()));
        cpu_seq_.push_back(-1);
        seg_cache_.push_back(0);
        rec_.reset();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fast engine: command graph unavailable (%s), submitting directly\n", e.what());
        graphs_.clear();
        cpu_seq_.clear();
        seg_cache_.clear();
        rec_.reset();
    }
}

FastEngine::~FastEngine() {
    q_.wait();
    for (void * p : allocs_) sycl::free(p, q_);
}

// Build every job table without submitting work.
void FastEngine::prepare_jobs() {
    jobs_only_ = true;
    record();
    jobs_only_ = false;
}

void FastEngine::enable_taps(TapCallback prefill_cb, int horizon) {
    tap_cb_ = std::move(prefill_cb);
    tap_horizon_ = horizon;
    if (!tgt_feats_) {
        // room for the prompt's tail (the tokens past the horizon's chunk boundary: < horizon + a chunk) as one group,
        // read visit-major with its taps (prefill_vmajor)
        const int tail = horizon < (1 << 20) ? (horizon + 2 * TB_ - 1) / TB_ : 1;
        tap_cap_ = std::max({TB_, VFAST, TB_ * std::min(std::max(1, vgroup_), tail)});
        tgt_feats_ = dev<float>((size_t) 4 * tap_cap_ * D);
        q_.wait();
    }
    if (!graphs_.empty()) build_graph();
    for (auto & g : vgraphs_) g.reset();
    for (auto & g : vsegs_) g.clear();
    for (auto & k : vsegk_) k.clear();
}

// ---------------------------------------------------------------------------------------------------
// one layer visit

void FastEngine::visit(const Visit & v) {
    const Hparams & h = hp_;
    const LayerW & L = m_.layers[v.ip];
    const bool swa = h.is_swa[v.ip];
    const bool loop = !v.bank.empty();
    const int nh = h.n_head, nkv = h.n_head_kv, kvw = nkv * HD;
    const LoopW * lw = loop ? &m_.loops[v.ip - h.loop_start] : nullptr;
    auto store = [&](int id) { return store_ + (size_t) id * D; };
    const W * norms[3] = {swa ? &L.attn_norm : &L.q_inp_norm, swa ? &L.attn_norm : &L.k_inp_norm, swa ? &L.attn_norm : &L.v_inp_norm};

    // the inputs the projections read: the norms' outputs (SWA layers without loop control share one)
    const float * nin[3];
    for (int j = 0; j < 3; ++j) nin[j] = nin_ + (size_t) (swa && !loop ? 0 : j) * D;
    const float * inr[3], * inz[3];
    for (int j = 0; j < 3; ++j) {
        inr[j] = in_ + (size_t) (swa ? 0 : j) * D;
        inz[j] = inn_ + (size_t) (swa ? 0 : j) * D;
    }
    // proj_ layout: Q 0, K 3072, V 4096, R 5120, sink 5504, gate 5528, kdyn 8600, vdyn 8632
    float * Q = proj_, * K = proj_ + 3072, * V = proj_ + 4096, * R = proj_ + 5120, * sink = proj_ + 5504,
          * gate = proj_ + 5528, * kdyn = proj_ + 8600, * vdyn = proj_ + 8632;
    auto job = [](const W & w, const float * x, const float * x2, int split, float * y) {
        return MvJob{wref(w), w.ktype, (int) w.ne[0], (int) w.ne[1], 0, split, x, x2, y, 0.0f};
    };

    // job tables (built in prepare_jobs, reused afterwards in the same order)
    std::vector<MvGroup> ctl_plan, ffn_ctl_plan;
    if (loop) {
        std::vector<MvJob> js;
        for (int c = 0; c < 3; ++c) js.push_back(job(lw->down[c], inz[c], msgn_ + (size_t) c * D, D, g_ + c * 64));
        ctl_plan = plan_mv(js);
        ffn_ctl_plan = plan_mv({job(lw->down[3], fn_, msgn_ + 3 * (size_t) D, D, g_ + 3 * 64)});
    }
    // the attention sinks (one BF16 row per head) are dotted in qkv_post's Q-head work-groups (step 5) instead of a
    // BF16 group of their own: that launch cost ~5 us a visit for 24 rows
    const bool sink_fused = fuse_ && L.sink_proj.ktype == q::BF16 && L.sink_proj.ne[0] == D && (int) L.sink_proj.ne[1] == nh;
    std::vector<MvJob> pj = {job(L.wq, nin[0], nin[0], 1 << 30, Q), job(L.wk, nin[1], nin[1], 1 << 30, K),
                             job(L.wv, nin[2], nin[2], 1 << 30, V), job(L.rel, nin[0], nin[0], 1 << 30, R),
                             job(L.gate, nin[0], nin[0], 1 << 30, gate)};
    if (!sink_fused) pj.push_back(job(L.sink_proj, nin[0], nin[0], 1 << 30, sink));
    if (!swa) {
        pj.push_back(job(L.k_conv_proj, nin[1], nin[1], 1 << 30, kdyn));
        pj.push_back(job(L.v_conv_proj, nin[2], nin[2], 1 << 30, vdyn));
    }
    // int8 copies of the projection inputs (DP4A dense path): slot per nin vector, quantised before step 4
    if (mv8_ & 1) {
        for (MvJob & j : pj) {
            const int unit = dense_q8_on(j.type);
            const int slot = j.x == nin[0] ? 0 : j.x == nin[1] ? 1 : j.x == nin[2] ? 2 : -1;
            if (unit == 0 || slot < 0 || j.split < j.cols || j.cols != D || j.cols % unit != 0) continue;
            j.xq = mq_ + (size_t) slot * mq_stride_;
            j.xd = mqd_ + (size_t) slot * (mq_stride_ / 32);
            j.xs = mqs_ + (size_t) slot * (mq_stride_ / 32);
        }
    }
    const std::vector<MvGroup> proj_plan = plan_mv(pj);
    int qmask = 0;
    for (const MvGroup & g : proj_plan) {
        if (!g.q8) continue;
        for (const MvJob & j : pj) {
            if (j.type != g.type || !j.xq) continue;
            const int slot = j.x == nin[0] ? 0 : j.x == nin[1] ? 1 : j.x == nin[2] ? 2 : -1;
            if (slot >= 0) qmask |= 1 << slot;
        }
    }
    const std::vector<MvGroup> router_plan = plan_mv({job(L.gate_inp, f_, f_, 1 << 30, router_logits_)});
    if (jobs_only_) return;

    if (v.restart >= 0) {  // a new pass: keep the previous pass's output for the messages, restart from the prelude
        MixArgs a;
        a.cur = xa_;
        a.push = store(v.restart);
        P("restart", k_mix(q_, a));
        P("restart", q_.memcpy(xa_, prelude_, D * sizeof(float)));
    }

    // 1-3: attention inputs (depth mix, loop control, input norms)
    {
        MixArgs a;
        a.qw = L.attn_res_query.ok() ? L.attn_res_query.f32() : nullptr;
        if (a.qw) {
            for (size_t s = 0; s < v.blocks.size(); ++s) a.st[s] = store(v.blocks[s]);
            a.ns = (int) v.blocks.size();
        }
        a.nq = a.qw ? (int) L.attn_res_query.ne[1] : 1;
        a.cur = xa_;
        a.eps = h.eps;
        if (v.push >= 0) a.push = store(v.push);
        for (int j = 0; j < a.nq; ++j) {
            if (loop) {
                a.out[j] = in_ + (size_t) j * D;
                a.outn[j] = inn_ + (size_t) j * D;
            } else {
                a.out[j] = nin_ + (size_t) j * D;
                a.normw[j] = norms[j]->f32();
            }
        }
        P("attn_mix", k_mix(q_, a));
    }
    if (loop) {
        MixArgs b;  // messages from the previous pass's bank
        for (size_t s = 0; s < v.bank.size(); ++s) b.st[s] = store(v.bank[s]);
        b.ns = (int) v.bank.size();
        b.qw = lw->msg_query.f32();
        b.nq = 4;
        for (int j = 0; j < 4; ++j) {
            b.out[j] = msg_ + (size_t) j * D;
            b.outn[j] = msgn_ + (size_t) j * D;
        }
        P("msg_mix", k_mix(q_, b));
        run_mv("ctl_down", ctl_plan);
        CtlArgs c;
        c.n = 3;
        c.rank = (int) lw->gain[0].ne[0];
        for (int k = 0; k < 3; ++k) {
            c.gain[k] = lw->gain[k].f32();
            c.forget[k] = lw->forget[k].f32();
            c.g[k] = g_ + k * 64;
            c.cur[k] = inr[k];
            c.msg[k] = msg_ + (size_t) k * D;
            c.out[k] = ctl_ + (size_t) k * D;
        }
        P("ctl_up", k_ctl_up(q_, c));
        NormArgs n;
        n.n = 3;
        n.eps = h.eps;
        for (int k = 0; k < 3; ++k) {
            n.x[k] = ctl_ + (size_t) k * D;
            n.w[k] = norms[k]->f32();
            n.y[k] = nin_ + (size_t) k * D;
        }
        P("norm", k_norm(q_, n));
    }

    // 4: projections, grouped by weight format
    for (int s = 0; s < 3; ++s)
        if (qmask & (1 << s))
            P("quant_proj", k_quant_x(q_, nin[s], D, mq_ + (size_t) s * mq_stride_, mqd_ + (size_t) s * (mq_stride_ / 32), mqs_ + (size_t) s * (mq_stride_ / 32)));
    run_mv("proj", proj_plan);

    // 5: Q/K/V/R post-processing and the cache write
    {
        const float * qclip = L.q_clip.f32(), * rclip = L.rel_clip.f32(), * kconv = L.k_conv.f32(), * vconv = L.v_conv.f32();
        const uint8_t * skw = sink_fused ? L.sink_proj.p : nullptr;
        const size_t skrb = L.sink_proj.row_bytes;
        const float * skx = nin[0];
        float * sko = sink;
        float * hist = hist_[v.slot];
        int8_t * kc = kc_[v.slot], * vc = vc_[v.slot];
        sycl::half * ks = ks_[v.slot], * vs = vs_[v.slot];
        const bool kv4 = kv4_;
        float * qf = qf_, * rf = rf_;
        const int32_t * posp = pos_;
        const float qk_clip = h.qk_clip, rel_clip = h.rel_clip, alpha = h.log_alpha, floor_ = h.log_floor;
        const int n_rel = h.n_rel, ring = swa ? kv_len_[v.slot] : 0;
        const int kvlen = kv_len_[v.slot];  // head-major cache: [head][kvlen][HD]
        const bool full = !swa;
        const float * kd = full ? kdyn : nullptr, * vd = full ? vdyn : nullptr;
        const float cnorm = 1.0f / std::sqrt((float) (4 * (full ? 2 : 1) + 1));
        P("qkv_post", q_.parallel_for(sycl::nd_range<1>((size_t) (nh + 2 * nkv + nh) * HD, HD), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int pos = *posp;
            const float tau = full ? 1.0f + alpha * sycl::log(sycl::fmax(1.0f, (float) (pos + 1) / floor_)) : 1.0f;
            if (g < nh) {  // Q head: scale, clip, log-position scale
                if (skw) {  // this head's attention sink: its BF16 row . the attention input
                    const uint16_t * wr = (const uint16_t *) (skw + (size_t) g * skrb);
                    float acc = 0.0f;
                    for (int c = t; c < D; c += HD) acc += sycl::bit_cast<float>((uint32_t) wr[c] << 16) * skx[c];
                    acc = sycl::reduce_over_group(grp, acc, sycl::plus<float>());
                    if (t == 0) sko[g] = acc;
                }
                const int i = g * HD + t;
                float x = Q[i] * qclip[i];
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                x *= sycl::clamp(qk_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                qf[i] = x * tau;
            } else if (g < nh + 2 * nkv) {  // K or V head: convolution, then clip (K) or RMS norm (V), into the cache
                const bool is_v = g >= nh + nkv;
                const int kh = g - nh - (is_v ? nkv : 0);
                const int c = kh * HD + t;
                const int ch = (is_v ? kvw : 0) + c;
                const float * w = is_v ? vconv : kconv;
                const float * dyn = is_v ? vd : kd;
                const float xx[4] = {hist[ch * 3 + 0], hist[ch * 3 + 1], hist[ch * 3 + 2], is_v ? V[c] : K[c]};
                float o = 0.0f;
                for (int j = 0; j < 4; ++j) o += w[j + 4 * c] * xx[j];
                if (dyn)
                    for (int lag = 0; lag < 4; ++lag) o += dyn[lag + 4 * kh] * xx[3 - lag];
                hist[ch * 3 + 0] = xx[1];
                hist[ch * 3 + 1] = xx[2];
                hist[ch * 3 + 2] = xx[3];
                float x = (xx[3] + o) * cnorm;
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                if (is_v) x *= 1.0f / sycl::sqrt(ss / HD + 1e-6f);
                else x *= sycl::clamp(qk_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                const int idx = ring ? pos % ring : pos;
                kv_put(grp, it.get_sub_group(), t, x, kv4, is_v ? vc : kc, is_v ? vs : ks, ((size_t) kh * kvlen + idx) * HD + t);
            } else {  // R head (n_rel values)
                const int rh = g - nh - 2 * nkv;
                const int i = rh * n_rel + t;
                float x = t < n_rel ? R[i] * rclip[i] : 0.0f;
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                x *= sycl::clamp(rel_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                if (t < n_rel) rf[i] = x * tau;
            }
        }));
    }

    // 6: attention, split over chunks of keys; then combine the chunks with the sink and the output gate
    // sliding-window layers: 64-key chunks (16 over the window) so they still fill the GPU; full layers: 256
    const int chunk = swa ? swa_chunk : FCH;
    const int n_chunks = swa ? (std::min(h.n_swa, n_ctx_) + chunk - 1) / chunk : max_chunks_;
    {
        const float * qf = qf_, * rf = rf_;
        const int8_t * kc = kc_[v.slot], * vc = vc_[v.slot];
        const sycl::half * ksc = ks_[v.slot], * vsc = vs_[v.slot];
        const bool kv4 = kv4_;
        const float * rb = L.rel_bias.f32();
        const int extent = (int) L.rel_bias.ne[1], n_rel = h.n_rel, ratio = nh / nkv, n_swa = h.n_swa;
        const int ring = swa ? kv_len_[v.slot] : 0;
        const int kvlen = kv_len_[v.slot];  // head-major cache: [head][kvlen][HD]
        const int32_t * posp = pos_;
        float * part = part_;
        const int nc = n_chunks, pstride = max_chunks_;
        const float scale = 1.0f / std::sqrt((float) HD);
        // One work-group per (KV head, chunk of keys); the KV head's `ratio` query heads share each K and V read.
        // Scores: a thread per key (queries in local memory); then V summed with a thread per dim. Measured best
        // of three designs on the B580 (2026-11-23): sub-group-per-key scoring and flash-decoding were slower.
        const int8_t * kch = kc, * vch = vc;
        static const int att_dbg_env = getenv("INK_ATT_DBG") ? atoi(getenv("INK_ATT_DBG")) : 0;  // 1: skip scores, 2: skip P.V
        const int att_dbg = att_dbg_env;
        const int ch = chunk;
        const bool share_v = !swa && ratio == 3 && !(att_dbg & 2);
        // one launcher, two work-group sizes: 128 threads for the sliding-window layers (<= 1024 keys, 64-key
        // chunks), 256 for full attention (measured 2026-11-24: 128 is better for SWA and short context, 256 at depth)
        auto run_attn = [&](auto awg_c) {
        constexpr int AWG = decltype(awg_c)::value, FCH = AWG, KPT = 1;
        static_assert(AWG >= HD && AWG % SG == 0, "decode attention writes one output dim per thread (measured: 64 broke it)");
        P(swa ? "attn_swa" : "attn_full", q_.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sq(4 * HD, cgh);
            sycl::local_accessor<float, 1> sr(4 * 16, cgh);
            sycl::local_accessor<float, 1> sp(4 * FCH, cgh);
            sycl::local_accessor<float, 1> sa(4 * HD, cgh);  // ratio x HD output partials (local float atomics)
            sycl::local_accessor<sycl::float4, 1> vpart(share_v ? 8 * 3 * HD / 4 : 1, cgh);
            sycl::local_accessor<int32_t, 1> sq8(4 * HD / 4, cgh);  // the queries as int8 (4 per word), see below
            sycl::local_accessor<float, 1> sqd(4 * HD / 32, cgh), sqs(4 * HD / 32, cgh);
            sycl::local_accessor<float, 1> smx(4 * (AWG / SG), cgh), ssm(4 * (AWG / SG), cgh);  // softmax partials
            cgh.parallel_for(sycl::nd_range<1>((size_t) nkv * nc * AWG, AWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto grp = it.get_group();
                const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
                const int kvh = g / nc, c = g % nc, h0 = kvh * ratio;
                const int pos = *posp;
                const int lo = swa ? sycl::max(0, pos - n_swa + 1) : 0;
                const int k0 = lo + c * ch;
                // empty chunk (uniform over the work-group): the combine reads only the chunks up to pos, so it
                // writes nothing (the grid covers the whole cache because the graph is recorded once)
                if (k0 > pos) return;
                for (int i = t; i < ratio * HD; i += AWG) sq[i] = qf[h0 * HD + i];
                for (int i = t; i < ratio * n_rel; i += AWG) sr[i] = rf[h0 * n_rel + i];
                for (int i = t; i < ratio * HD; i += AWG) sa[i] = 0.0f;
                sycl::group_barrier(grp);
                // queries to int8, a scale and an integer sum per 32 values (one thread per block). For the 4-bit
                // cache each 8-value group is stored as [even dims][odd dims], matching the low and high nibbles
                // of a 4-byte K word.
                {
                    const auto sgq = it.get_sub_group();
                    const int sgid = (int) sgq.get_group_id()[0], lane = (int) sgq.get_local_id()[0];
                    for (int qb = sgid; qb < ratio * (HD / 32); qb += AWG / SG) {  // a sub-group per 32-value block
                        const int j = qb / (HD / 32), b = qb % (HD / 32);
                        const float v0 = sq[j * HD + b * 32 + 2 * lane], v1 = sq[j * HD + b * 32 + 2 * lane + 1];
                        const float amax = sycl::reduce_over_group(sgq, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
                        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
                        const int q0 = (int) sycl::rint(v0 * id), q1 = (int) sycl::rint(v1 * id);
                        const int qs = sycl::reduce_over_group(sgq, q0 + q1, sycl::plus<int>());
                        int8_t * dst = (int8_t *) &sq8[0] + j * HD + b * 32;
                        auto at = [&](int v) { const int w = v / 8, e = v % 8; return kv4 ? (2 * w + (e & 1)) * 4 + e / 2 : v; };
                        dst[at(2 * lane)] = (int8_t) q0;
                        dst[at(2 * lane + 1)] = (int8_t) q1;
                        if (lane == 0) {
                            sqd[qb] = d;
                            sqs[qb] = (float) qs;
                        }
                    }
                }
                sycl::group_barrier(grp);
                // scores: up to KPT keys per thread (key t + q * AWG of the chunk)
                float sc[KPT][4];
                bool valid[KPT];
                for (int q4 = 0; q4 < KPT; ++q4) {
                    const int kl = t + q4 * AWG, k = k0 + kl;
                    valid[q4] = kl < ch && k <= pos;
                    for (int j = 0; j < 4; ++j) sc[q4][j] = -INFINITY;
                    if (!valid[q4]) continue;
                    if (att_dbg & 1) {
                        for (int j = 0; j < ratio; ++j) sc[q4][j] = 0.0f;
                        continue;
                    }
                    const int idx = ring ? k % ring : k;
                    const size_t kbase = ((size_t) kvh * kvlen + idx) * HD;
                    // K . q with DP4A: per 32-value block an int32 dot, then the K and q scales
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int b = 0; b < HD / 32; ++b) {
                        const float ds = (float) ksc[kbase / 32 + b];
                        int32_t kw[8];
                        if (kv4) {
                            const sycl::uint4 w4 = *(const sycl::uint4 *) ((const uint8_t *) kch + (kbase + 32 * b) / 2);
                            for (int w = 0; w < 4; ++w) {
                                kw[2 * w] = (int32_t) (w4[w] & 0x0F0F0F0Fu);
                                kw[2 * w + 1] = (int32_t) ((w4[w] >> 4) & 0x0F0F0F0Fu);
                            }
                        } else {
                            const sycl::int4 * p4 = (const sycl::int4 *) (kch + kbase + 32 * b);
                            const sycl::int4 a0 = p4[0], a1 = p4[1];
                            for (int w = 0; w < 4; ++w) {
                                kw[w] = a0[w];
                                kw[4 + w] = a1[w];
                            }
                        }
                        for (int j = 0; j < ratio; ++j) {
                            const int32_t * qw = &sq8[(j * HD + 32 * b) / 4];
                            int32_t is = 0;
                            for (int w = 0; w < 8; ++w) is = dp4a(kw[w], qw[w], is);
                            const float val = kv4 ? (float) is - 8.0f * sqs[j * (HD / 32) + b] : (float) is;  // nibble - 8
                            dot[j] += ds * sqd[j * (HD / 32) + b] * val;
                        }
                    }
                    for (int j = 0; j < ratio; ++j) sc[q4][j] = dot[j] * scale;
                    const int dist = pos - k;
                    if (dist < extent) {
                        for (int r = 0; r < n_rel; ++r) {
                            const float bb = rb[r + n_rel * dist];
                            for (int j = 0; j < ratio; ++j) sc[q4][j] += bb * sr[j * n_rel + r];
                        }
                    }
                }
                // softmax over the chunk for each query head: sub-group max / sum, one exchange through local memory
                // for the maxima; the sums ride on the barrier before P . V (was 2 x ratio work-group reductions)
                constexpr int NSGA = AWG / SG;
                float m[4], l[4];
                {
                    const auto sgs = it.get_sub_group();
                    const int sgid = (int) sgs.get_group_id()[0], lane = (int) sgs.get_local_id()[0];
                    for (int j = 0; j < ratio; ++j) {
                        float mx = -INFINITY;
                        for (int q4 = 0; q4 < KPT; ++q4) mx = sycl::fmax(mx, sc[q4][j]);
                        mx = sycl::reduce_over_group(sgs, mx, sycl::maximum<float>());
                        if (lane == 0) smx[sgid * 4 + j] = mx;
                    }
                    sycl::group_barrier(grp);
                    for (int j = 0; j < ratio; ++j) {
                        float mx = smx[j];
                        for (int s2 = 1; s2 < NSGA; ++s2) mx = sycl::fmax(mx, smx[s2 * 4 + j]);
                        m[j] = mx;
                        float ps = 0.0f;
                        for (int q4 = 0; q4 < KPT; ++q4) {
                            const int kl = t + q4 * AWG;
                            const float pr = valid[q4] ? sycl::exp(sc[q4][j] - m[j]) : 0.0f;
                            ps += pr;
                            if (kl < ch) sp[j * FCH + kl] = pr;
                        }
                        ps = sycl::reduce_over_group(sgs, ps, sycl::plus<float>());
                        if (lane == 0) ssm[sgid * 4 + j] = ps;
                    }
                }
                sycl::group_barrier(grp);
                for (int j = 0; j < ratio; ++j) {
                    float ls = 0.0f;
                    for (int s2 = 0; s2 < NSGA; ++s2) ls += ssm[s2 * 4 + j];
                    l[j] = ls;
                }
                if constexpr (AWG == 256) {
                    if (share_v && kv4) {
                        // 4-bit cache: a sub-group per key stripe (16), a lane per 8 dims (one 4-byte word, a whole
                        // 64-byte row per sub-group and key), each V value weighted for the three query heads at once.
                        // (The per-head loop below read every V row three times: at 80k it was 2.8 of 4.6 ms.)
                        const auto sg = it.get_sub_group();
                        const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
                        const int d = lane * 8;
                        const int nk = sycl::min(ch, pos - k0 + 1);
                        float acc[3][8] = {};
                        for (int k = sgid; k < nk; k += NSGA) {
                            const int kk = k0 + k;
                            const size_t vi = ((size_t) kvh * kvlen + (ring ? kk % ring : kk)) * HD + d;
                            const uint32_t raw = *(const uint32_t *) ((const uint8_t *) vch + vi / 2);
                            const float ds = (float) vsc[vi / 32];
                            const float w0 = sp[k] * ds, w1 = sp[FCH + k] * ds, w2 = sp[2 * FCH + k] * ds;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b) {
                                const uint32_t by = (raw >> (8 * b)) & 0xFFu;
                                const float v0 = (float) ((int) (by & 15) - 8), v1 = (float) ((int) (by >> 4) - 8);
                                acc[0][2 * b] += w0 * v0;
                                acc[0][2 * b + 1] += w0 * v1;
                                acc[1][2 * b] += w1 * v0;
                                acc[1][2 * b + 1] += w1 * v1;
                                acc[2][2 * b] += w2 * v0;
                                acc[2][2 * b + 1] += w2 * v1;
                            }
                        }
                        // 16 stripes into the 8 slots of vpart: the first half writes, the second adds
                        for (int ph = 0; ph < 2; ++ph) {
                            if (sgid / 8 == ph) {
                                const int slot = sgid % 8;
                                for (int j = 0; j < 3; ++j) {
                                    const sycl::float4 a0(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                                    const sycl::float4 a1(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
                                    sycl::float4 * o = &vpart[((slot * 3 + j) * HD + d) / 4];
                                    if (ph == 0) {
                                        o[0] = a0;
                                        o[1] = a1;
                                    } else {
                                        o[0] += a0;
                                        o[1] += a1;
                                    }
                                }
                            }
                            sycl::group_barrier(grp);
                        }
                        if (t < HD) {
                            const auto * p = reinterpret_cast<const float *>(vpart.template get_multi_ptr<sycl::access::decorated::no>().get());
                            for (int j = 0; j < 3; ++j) {
                                float * out = part + ((size_t) (h0 + j) * pstride + c) * (HD + 2);
                                float sum = 0.0f;
                                for (int r = 0; r < 8; ++r) sum += p[(r * 3 + j) * HD + t];
                                out[2 + t] = sum;
                                if (t == 0) {
                                    out[0] = m[j];
                                    out[1] = l[j];
                                }
                            }
                        }
                        return;
                    }
                    if (share_v) {
                        // Each sub-group owns 64 output columns for one of eight key stripes.
                        // Sharing each V load across the three query heads also avoids contended local atomics.
                        const auto sg = it.get_sub_group();
                        const int lane = (int) sg.get_local_id()[0], sgid = (int) sg.get_group_id()[0];
                        const int stripe = sgid / 2, d = (sgid % 2) * 64 + lane * 4;
                        const int nk = sycl::min(ch, pos - k0 + 1);
                        const size_t base = ((size_t) kvh * kvlen + k0) * HD + d;
                        float acc[3][4] = {};
                        for (int k = stripe; k < nk; k += 8) {
                            const size_t vi = base + (size_t) k * HD;
                            const uint32_t raw = *(const uint32_t *) (vch + vi);
                            const float ds = (float) vsc[vi / 32];
                            const float w0 = sp[k] * ds, w1 = sp[FCH + k] * ds, w2 = sp[2 * FCH + k] * ds;
                            for (int e = 0; e < 4; ++e) {
                                const float val = (float) (int8_t) (raw >> (8 * e));
                                acc[0][e] += w0 * val;
                                acc[1][e] += w1 * val;
                                acc[2][e] += w2 * val;
                            }
                        }
                        for (int j = 0; j < 3; ++j)
                            vpart[((stripe * 3 + j) * HD + d) / 4] = sycl::float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
                        sycl::group_barrier(grp);
                        if (t < HD) {
                            const auto * p = reinterpret_cast<const float *>(vpart.template get_multi_ptr<sycl::access::decorated::no>().get());
                            for (int j = 0; j < 3; ++j) {
                                float * out = part + ((size_t) (h0 + j) * pstride + c) * (HD + 2);
                                float sum = 0.0f;
                                for (int r = 0; r < 8; ++r) sum += p[(r * 3 + j) * HD + t];
                                out[2 + t] = sum;
                                if (t == 0) {
                                    out[0] = m[j];
                                    out[1] = l[j];
                                }
                            }
                        }
                        return;
                    }
                }
                // P . V: a sub-group per (query head, key group), each step 4 consecutive keys with a lane per (key,
                // 32 dims): 16-byte loads, 256 contiguous bytes per sub-group (measured 2026-11-24: 8 dims per lane
                // with one 64-byte key per step ran at ~74 GB/s; this is +8% decode at 90k, +4% at 30k)
                {
                    const auto sgv = it.get_sub_group();
                    const int sgid = (int) sgv.get_group_id()[0], lane = (int) sgv.get_local_id()[0];
                    // variant: a sub-group per (query head, key group) reads 4 consecutive keys per step, a lane per
                    // (key of the 4, 32 dims): 16-byte loads (4-bit cache), 256 contiguous bytes per sub-group
                    const int KGH = (AWG / SG) / ratio;
                    const int j = sgid % ratio, kg = sgid / ratio, sub = lane / 4, d32 = (lane % 4) * 32;
                    if (kg < KGH && !(att_dbg & 2)) {
                        float acc[32] = {};
                        const int nk = sycl::min(ch, pos - k0 + 1);
                        for (int b4 = kg * 4; b4 < nk; b4 += KGH * 4) {
                            const int jj = b4 + sub;
                            if (jj < nk) {
                                const int kk = k0 + jj;
                                const int idx = ring ? kk % ring : kk;
                                const size_t vi = ((size_t) kvh * kvlen + idx) * HD + d32;
                                float v32[32];
                                if (kv4) {
                                    const sycl::uint4 w = *(const sycl::uint4 *) ((const uint8_t *) vch + vi / 2);
                                    for (int q = 0; q < 4; ++q)
                                        for (int b = 0; b < 4; ++b) {
                                            const uint32_t by = (w[q] >> (8 * b)) & 0xFF;
                                            v32[8 * q + 2 * b] = (float) ((int) (by & 15) - 8);
                                            v32[8 * q + 2 * b + 1] = (float) ((int) (by >> 4) - 8);
                                        }
                                } else {
                                    const sycl::int4 * p4 = (const sycl::int4 *) (vch + vi);
                                    for (int h2 = 0; h2 < 2; ++h2) {
                                        const sycl::int4 w = p4[h2];
                                        for (int q = 0; q < 4; ++q)
                                            for (int b = 0; b < 4; ++b) v32[16 * h2 + 4 * q + b] = (float) (int8_t) ((w[q] >> (8 * b)) & 0xFF);
                                    }
                                }
                                const float w = sp[j * FCH + jj] * (float) vsc[vi / 32];
                                for (int e = 0; e < 32; ++e) acc[e] += w * v32[e];
                            }
                        }
                        for (int e = 0; e < 32; ++e) {
                            float v = acc[e];
                            v += sycl::permute_group_by_xor(sgv, v, 4);
                            v += sycl::permute_group_by_xor(sgv, v, 8);
                            acc[e] = v;
                        }
                        if (sub == 0)
                            for (int e = 0; e < 32; ++e)
                                sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(
                                    sa[j * HD + d32 + e]).fetch_add(acc[e]);
                    }
                }
                sycl::group_barrier(grp);
                for (int j = 0; j < ratio; ++j) {
                    float * out = part + ((size_t) (h0 + j) * pstride + c) * (HD + 2);
                    if (t < HD) out[2 + t] = sa[j * HD + t];
                    if (t == 0) {
                        out[0] = m[j];
                        out[1] = l[j];
                    }
                }
            });
        }));
        };
        if (swa) run_attn(std::integral_constant<int, INK_SWA_AWG>{});
        else run_attn(std::integral_constant<int, 256>{});
        float * att = att_;
        const float * sk = sink, * gt = gate;
        // combine the chunks: a work-group per head, 8 groups of chunks x HD dims (the old one-thread-per-dim loop
        // over ~350 chunks at 90k left the GPU idle), the sink in the denominator, then the output gate
        constexpr int CG = 8;
        P(swa ? "combine_swa" : "combine_full", q_.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sacc(CG * HD, cgh), sls(CG, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) nh * CG * HD, CG * HD), [=](sycl::nd_item<1> it) {
                const auto grp = it.get_group();
                const int hh = (int) it.get_group(0), t = (int) it.get_local_id(0), d = t % HD, gq = t / HD;
                const float * base = part + (size_t) hh * pstride * (HD + 2);
                const int pos = *posp, lo = swa ? sycl::max(0, pos - n_swa + 1) : 0;
                const int ncl = sycl::min(nc, (pos - lo) / ch + 1);  // chunks with keys (the attention skips the rest)
                float ml = -INFINITY;
                for (int c = t; c < ncl; c += CG * HD) ml = sycl::fmax(ml, base[c * (HD + 2)]);
                const float M = sycl::fmax(sk[hh], sycl::reduce_over_group(grp, ml, sycl::maximum<float>()));
                float ls = 0.0f, acc = 0.0f;
                for (int c = gq; c < ncl; c += CG) {
                    const float mc = base[c * (HD + 2)];
                    if (mc == -INFINITY) continue;
                    const float w = sycl::exp(mc - M);
                    ls += base[c * (HD + 2) + 1] * w;
                    acc += base[c * (HD + 2) + 2 + d] * w;
                }
                sacc[gq * HD + d] = acc;
                if (d == 0) sls[gq] = ls;
                sycl::group_barrier(grp);
                if (t < HD) {
                    float o = 0.0f, L = sycl::exp(sk[hh] - M);
                    for (int g2 = 0; g2 < CG; ++g2) {
                        o += sacc[g2 * HD + t];
                        L += sls[g2];
                    }
                    att[hh * HD + t] = o / L * sigmoidf(gt[hh * HD + t]);
                }
            });
        }));
    }

    // 7-9: output projection, its convolution, and the residual (a block start drops the old residual)
    {
        ProjConvArgs a;
        a.w = wref(L.wo);
        a.cols = (int) L.wo.ne[0];
        a.x = att_;
        a.conv = L.post_conv.f32();
        a.hist = hist_[v.slot] + (size_t) 2 * kvw * 3;
        a.res = xa_;
        a.out = xb_;
        a.drop = v.push >= 0;
        a.part = link_ ? xbuf_ : nullptr;
        a.part2 = xpart2();
        if (mv8_ & 2) {
            const int unit = dense_q8_on(L.wo.ktype);
            if (unit > 0 && a.cols % unit == 0 && a.cols <= mq_stride_) {
                int8_t * xq = mq_ + (size_t) 4 * mq_stride_;
                float * xd = mqd_ + (size_t) 4 * (mq_stride_ / 32), * xs = mqs_ + (size_t) 4 * (mq_stride_ / 32);
                a.xq = xq;
                a.xd = xd;
                a.xs = xs;
                P("quant_wo", k_quant_x(q_, att_, a.cols, xq, xd, xs));
            }
        }
        dispatch_type(L.wo.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            P(profile ? tlabel("wo", T) : "wo", stage_tabs ? k_proj_conv<T, true>(q_, a) : k_proj_conv<T, false>(q_, a));
        });
        if (link_) xconv_res("x_wo", a.conv, a.hist, xa_, xb_, a.drop);
    }

    // 10: FFN input: depth mix (blocks + this visit's new block), loop control, norm. The kernel that writes f_ also
    // writes its int8 copy for the expert gate-up (no quant_x launch)
    bool gu_q8 = false;
    dispatch_type(L.gate_up.ktype, [&](auto tag) { gu_q8 = has_q8<decltype(tag)::value>(); });
    const bool fq_fused = fuse_ && gu_q8 && !(cpu_ && cpu_layer_[v.ip]);
    {
        MixArgs a;
        for (size_t s = 0; s < v.blocks.size(); ++s) a.st[s] = store(v.blocks[s]);
        a.ns = (int) v.blocks.size();
        if (v.push >= 0) a.st[a.ns++] = store(v.push);
        a.cur = xb_;
        a.qw = L.ffn_res_query.f32();
        a.nq = 1;
        a.eps = h.eps;
        if (loop) {
            a.out[0] = fraw_;
            a.outn[0] = fn_;
        } else {
            a.out[0] = f_;
            a.normw[0] = L.ffn_norm.f32();
            if (fq_fused) {
                a.q8 = fq_;
                a.q8d = fqd_;
                a.q8s = fqs_;
            }
        }
        P("ffn_mix", k_mix(q_, a));
        if (loop) {
            run_mv("ffn_ctl", ffn_ctl_plan);
            CtlArgs c;
            c.n = 1;
            c.rank = (int) lw->gain[3].ne[0];
            c.gain[0] = lw->gain[3].f32();
            c.forget[0] = lw->forget[3].f32();
            c.g[0] = g_ + 3 * 64;
            c.cur[0] = fraw_;
            c.msg[0] = msg_ + 3 * (size_t) D;
            c.out[0] = ctl_;
            P("ffn_ctl", k_ctl_up(q_, c));
            NormArgs n;
            n.n = 1;
            n.eps = h.eps;
            n.x[0] = ctl_;
            n.w[0] = L.ffn_norm.f32();
            n.y[0] = f_;
            if (fq_fused) {
                n.q8 = fq_;
                n.q8d = fqd_;
                n.q8s = fqs_;
            }
            P("ffn_ctl", k_norm(q_, n));
        }
    }

    // 11: router on the GPU
    run_mv("router", router_plan);
    P("router", k_topk(q_, router_logits_, L.probs_b.ok() ? L.probs_b.f32() : nullptr, h.n_expert, h.n_used, h.w_scale, ids_, wts_));
    static const bool ids_dbg = getenv("INK_SYNC_DEBUG") != nullptr;
    if (ids_dbg && graphs_.empty() && !rec_) {  // developer aid (INK_SYNC_DEBUG): the chosen experts must be valid
        int32_t id[16];
        float xs[4], lg[4];
        q_.memcpy(id, ids_, h.n_used * sizeof(int32_t)).wait();
        q_.memcpy(xs, xa_, sizeof xs).wait();
        q_.memcpy(lg, router_logits_, sizeof lg).wait();
        bool bad = false;
        for (int k = 0; k < h.n_used; ++k) bad |= id[k] < 0 || id[k] >= h.n_expert;
        std::fprintf(stderr, "[shard %d] slot %d ids %d %d %d.. x %g %g logits %g %g%s\n", m_.shard.index, v.slot, id[0], id[1], id[2],
                     xs[0], xs[1], lg[0], lg[1], bad ? "  <-- INVALID" : "");
    }

    // 12 (offloaded layer): the chosen experts on the CPU. The FFN input and the routing go to pinned memory, the
    // decode graph ends a segment here, the CPU writes the expert sum to hy_, then the convolution and residual.
    if (cpu_ && cpu_layer_[v.ip]) {
        P("cpu_x", q_.memcpy(hx_, f_, D * sizeof(float)));
        RouteSplitArgs ra{ids_, wts_, cache_slots_ > 0 ? cmap_ + (size_t) v.ip * h.n_expert : nullptr,
                          L.gate_up_s.ok() ? L.gate_up_s.f32() : nullptr, L.down_s.ok() ? L.down_s.f32() : nullptr, h.n_used,
                          gslot_, gcoef_, gsc_, (int32_t *) (hx_ + D), (int32_t *) (hx_ + D + 32), hx_ + D + 64};
        P("cpu_x", k_route_split(q_, ra));
        split(v.ip);
        const bool cached = cache_slots_ > 0;
        if (cached) {
            const ExpertCache & c = ecache_[v.ip];
            dispatch_type(L.gate_up.ktype, [&](auto tag) {
                constexpr uint32_t T = decltype(tag)::value;
                P("cache_gate_up", k_cache_gate_up<T>(q_, wref(c.gu), (int) L.gate_up.ne[0], (int) L.gate_up.ne[1], h.n_ff, h.n_used, f_,
                                                      gslot_, gsc_, act_, h.situ_beta, h.situ_lb));
            });
            dispatch_type(L.down.ktype, [&](auto tag) {
                constexpr uint32_t T = decltype(tag)::value;
                P("cache_down", k_cache_down<T>(q_, wref(c.dn), (int) L.down.ne[0], h.n_used, gslot_, gcoef_, act_, ygpu_));
            });
            split_cache();
        }
        const float * yv = hy_, * yg = cached ? ygpu_ : nullptr, * conv = L.ffn_post_conv.f32(), * res = xb_;
        float * hist = hist_[v.slot] + (size_t) (2 * kvw + D) * 3, * out = xa_;
        P("cpu_conv", q_.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
            const int i = (int) id[0];
            const float y = yv[i] + (yg ? yg[i] : 0.0f);
            float * hh = hist + (size_t) i * 3;
            const float xx[4] = {hh[0], hh[1], hh[2], y};
            float cv = 0.0f;
            for (int j = 0; j < 4; ++j) cv += conv[j + 4 * i] * xx[j];
            hh[0] = xx[1];
            hh[1] = xx[2];
            hh[2] = xx[3];
            out[i] = res[i] + (y + cv) * 0.44721359549995793f;  // 1/sqrt(5)
        }));
        return;
    }

    // 12a: gate-up of the chosen experts with SITU (and, fused, the int8 activations the down kernel reads)
    bool act_q8_done = false;
    {
        const bool q8 = gu_q8;
        if (q8 && !fq_fused) P("quant_x", k_quant_x(q_, f_, D, fq_, fqd_, fqs_));
        GateUpArgs a{wref(L.gate_up), fq_, fqd_, fqs_, (int) L.gate_up.ne[0], (int) L.gate_up.ne[1], h.n_ff, h.n_used, f_,
                     L.gate_up_s.ok() ? L.gate_up_s.f32() : nullptr, ids_, act_, h.situ_beta, h.situ_lb};
        bool dq8 = false, perm = false;
        dispatch_type(L.down.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            dq8 = has_down_q8<T>();
            perm = T == q::Q2_0R;
        });
        dq8 = dq8 && down_q8 && L.down.ne[0] % 32 == 0 && h.n_used * L.down.ne[0] <= 8 * h.n_ff && L.down.ne[0] == h.n_ff;
        if (fuse_ && dq8 && q8 && gate_up_r && h.n_ff % INK_GUR == 0 && (h.n_ff / INK_GUR) % RPG == 0 && (RPG * INK_GUR) % 32 == 0) {
            a.aq = aq_;
            a.aqd = aqd_;
            a.aqs = aqs_;
            a.perm = perm;
            act_q8_done = true;
        }
        dispatch_type(L.gate_up.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const char * lab = profile ? tlabel("gate_up", T) : "gate_up";
            if constexpr (has_q8<T>()) {
                if (gate_up_r && a.nff % INK_GUR == 0) {
                    P(lab, stage_tabs || stage_gu ? k_gate_up_r<T, true>(q_, a) : k_gate_up_r<T, false>(q_, a));
                    return;
                }
            }
            P(lab, stage_tabs ? k_gate_up<T, true>(q_, a) : k_gate_up<T, false>(q_, a));
        });
    }

    // 12b-13: down of the chosen experts, weighted sum, convolution, residual
    {
        ProjConvArgs a;
        a.w = wref(L.down);
        a.cols = (int) L.down.ne[0];
        a.x = act_;
        a.nu = h.n_used;
        a.ids = ids_;
        a.wts = wts_;
        a.scale = L.down_s.ok() ? L.down_s.f32() : nullptr;
        a.conv = L.ffn_post_conv.f32();
        a.hist = hist_[v.slot] + (size_t) (2 * kvw + D) * 3;
        a.res = xb_;
        a.out = xa_;
        a.part = link_ ? xbuf_ : nullptr;
        a.part2 = xpart2();
        dispatch_type(L.down.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const char * lab = profile ? tlabel("down", T) : "down";
            if constexpr (has_down_q8<T>()) {
                if (down_q8 && a.cols % 32 == 0 && a.nu * a.cols <= 8 * h.n_ff) {
                    if (!act_q8_done) P("quant_act", k_quant_act(q_, act_, a.nu * a.cols, T == q::Q2_0R, aq_, aqd_, aqs_));
                    P(lab, k_down_q8<T>(q_, DownQ8Args{a, aq_, aqd_, aqs_}));
                    return;
                }
            }
            if (a.nu == 8) P(lab, stage_tabs ? k_down8<T, true>(q_, a) : k_down8<T, false>(q_, a));
            else P(lab, stage_tabs ? k_proj_conv<T, true>(q_, a) : k_proj_conv<T, false>(q_, a));
        });
        if (link_) xconv_res("x_down", a.conv, a.hist, a.res, a.out, false);  // tensor parallel: the exchange, conv, residual
    }
}

// ---------------------------------------------------------------------------------------------------
// the whole token

void FastEngine::record() {
    job_next_ = 0;
    xn_ = 0;  // tensor parallel: every operation starts its exchanges at ping-pong half 0
    const Hparams & h = hp_;
    const bool run = !jobs_only_;
    if (run) {  // embedding row, RMS norm with token_embd_norm
        const W & e = m_.tok_embd;
        const uint8_t * ep = e.p;
        const size_t rb = e.row_bytes;
        const uint32_t type = e.type;
        const q::BlockShape bs = q::shape(type);
        const int32_t * tok = token_;
        const float * nw = m_.tok_norm.f32();
        float * x = xa_;
        const float eps = h.eps;
        P("embed", q_.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
            const int t = (int) it.get_local_id(0);
            const uint8_t * row = ep + (size_t) *tok * rb;
            float v[32];
            float ss = 0.0f;
            const bool mine = t < D / 32;
            if (mine) {
                const int c0 = t * 32;
                q::decode32(type, row + (size_t) (c0 / bs.elems) * bs.bytes, (c0 % bs.elems) / 32, v);
                for (int j = 0; j < 32; ++j) ss += v[j] * v[j];
            }
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float r = 1.0f / sycl::sqrt(ss / D + eps);
            if (mine)
                for (int j = 0; j < 32; ++j) x[t * 32 + j] = v[j] * r * nw[t * 32 + j];
        }));
    }
    const Schedule & sch = sched_ ? *sched_ : m_.schedule;
    const auto & vs = sch.visits;
    const bool cap_taps = run && tgt_feats_ && !sched_;
    for (size_t i = 0; i < vs.size(); ++i) {
        if (cap_taps && (i == 5 || i == 23 || i == 41)) {
            const int tap = i == 5 ? 0 : (i == 23 ? 1 : 2);
            P("tap", q_.memcpy(tgt_feats_ + (size_t) tap * tap_cap_ * D, xa_, (size_t) D * sizeof(float)));
        }
        visit(vs[i]);
        if (run && (int) i + 1 == sch.prelude_end) P("prelude", q_.memcpy(prelude_, xa_, D * sizeof(float)));
        if (run && graphs_.empty() && hook) {
            hook("l_out-" + std::to_string(vs[i].slot), xa_, D);
            hook("ffn_ids-" + std::to_string(i), (const float *) ids_, hp_.n_used);  // int32 expert ids (tests/route_stats)
        }
    }
    // output: depth mix with the final blocks, norm, LM head with softcap
    const W & o = m_.output;
    if (!o.ok()) return;  // tensor parallel: the LM head is on shard 0
    MvJob hjob{wref(o), o.ktype, (int) o.ne[0], (int) o.ne[1], 0, 1 << 30, f_, f_, logits_dev_, h.softcap};
    if ((mv8_ & 4) && dense_q8_on(o.ktype) > 0) {  // slot 3 of the int8 activation buffers
        hjob.xq = mq_ + (size_t) 3 * mq_stride_;
        hjob.xd = mqd_ + (size_t) 3 * (mq_stride_ / 32);
        hjob.xs = mqs_ + (size_t) 3 * (mq_stride_ / 32);
    }
    const std::vector<MvGroup> head = plan_mv({hjob});
    if (!run) return;
    MixArgs a;
    for (size_t s = 0; s < sch.out_blocks.size(); ++s) a.st[s] = store_ + (size_t) sch.out_blocks[s] * D;
    a.ns = (int) sch.out_blocks.size();
    a.cur = xa_;
    a.qw = m_.output_res_query.f32();
    a.nq = 1;
    a.eps = h.eps;
    a.out[0] = f_;
    a.normw[0] = m_.output_norm.f32();
    P("out_mix", k_mix(q_, a));
    if (cap_taps) P("tap", q_.memcpy(tgt_feats_ + (size_t) 3 * tap_cap_ * D, f_, (size_t) D * sizeof(float)));
    if (!head.empty() && head[0].q8)
        P("quant_head", k_quant_x(q_, f_, D, mq_ + (size_t) 3 * mq_stride_, mqd_ + (size_t) 3 * (mq_stride_ / 32), mqs_ + (size_t) 3 * (mq_stride_ / 32)));
    run_mv("head", head);
}

const std::vector<float> & FastEngine::draft(int token, int pos, int n_pass) {
    const Hparams & h = hp_;
    if (n_pass < 1 || n_pass > h.n_pass) throw std::runtime_error("draft: n_pass out of range");
    if (cpu_) throw std::runtime_error("draft: not with expert offloading");
    const size_t hn = (size_t) h.conv_channels() * 3;
    if (!hsave_) hsave_ = dev<float>((size_t) h.n_slot() * hn);
    auto & d = drafts_[n_pass];
    if (d.first.visits.empty()) {
        Hparams hp = h;
        hp.n_pass = n_pass;
        d.first = make_schedule(hp);
    }
    for (int s = 0; s < h.n_slot(); ++s) q_.memcpy(hsave_ + s * hn, hist_[s], hn * sizeof(float));
    // the draft schedule's own job tables (record() hands them out in visit order)
    std::swap(job_cache_, d.second);
    sched_ = &d.first;
    if (job_cache_.empty()) {
        jobs_only_ = true;
        record();
        jobs_only_ = false;
    }
    q_.memcpy(token_, &token, sizeof(int32_t));
    q_.memcpy(pos_, &pos, sizeof(int32_t));
    record();  // submitted directly
    sched_ = nullptr;
    std::swap(job_cache_, d.second);
    logits_.resize(h.n_vocab);
    q_.memcpy(logits_.data(), logits_dev_, h.n_vocab * sizeof(float)).wait();
    for (int s = 0; s < h.n_slot(); ++s) q_.memcpy(hist_[s], hsave_ + s * hn, hn * sizeof(float));
    q_.wait();
    return logits_;
}

void FastEngine::run_step(int token, int pos) {
    if (pos >= n_ctx_) throw std::runtime_error("context is full");
    q_.memcpy(token_, &token, sizeof(int32_t));
    q_.memcpy(pos_, &pos, sizeof(int32_t));
    if (!graphs_.empty() && xseg_) {  // tensor parallel: each segment after the other card's previous one
        const int me = m_.shard.index, ot = 1 - me;
        for (size_t i = 0; i < graphs_.size(); ++i) {
            if (i > 0) link_->take(ot, mb_n_++);
            const sycl::event e = q_.ext_oneapi_graph(*graphs_[i]);
            if (i + 1 < graphs_.size()) link_->put(me, mb_n_, e);  // the segment ends with this card's copy
        }
        return;
    }
    if (!graphs_.empty()) {
        static const bool tm = getenv("INK_CPU_TIME") != nullptr;  // developer aid: GPU vs CPU time per token
        using clk = std::chrono::steady_clock;
        double gpu_ms = 0, cpu_ms = 0;
        for (size_t i = 0; i < graphs_.size(); ++i) {
            const auto t0 = clk::now();
            q_.ext_oneapi_graph(*graphs_[i]);
            if (cpu_seq_[i] >= 0) {
                q_.wait();
                const auto t1 = clk::now();
                if (i + 1 < graphs_.size() && seg_cache_[i + 1]) q_.ext_oneapi_graph(*graphs_[++i]);  // GPU: cached experts
                cpu_experts(cpu_seq_[i - seg_cache_[i]]);                                            // CPU: the rest
                if (tm) {
                    gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    cpu_ms += std::chrono::duration<double, std::milli>(clk::now() - t1).count();
                }
            }
        }
        if (tm) {
            static double g = 0, c = 0;
            static int n = 0;
            g += gpu_ms, c += cpu_ms;
            if (++n % 16 == 0) std::fprintf(stderr, "per token: GPU segments %.2f ms, CPU experts %.2f ms\n", g / n, c / n);
        }
        if (cache_slots_ > 0 && ++tokens_since_refresh_ >= (cache_warm_ ? 256 : 32)) {
            refresh_cache();
            tokens_since_refresh_ = 0;
            cache_warm_ = true;
        }
    } else {
        record();
    }
}

const std::vector<float> & FastEngine::step(int token, int pos) {
    run_step(token, pos);
    if (!m_.output.ok()) throw std::runtime_error("step: no LM head on this shard (use run_only)");
    logits_.resize(hp_.n_vocab);
    q_.memcpy(logits_.data(), logits_dev_, hp_.n_vocab * sizeof(float)).wait();
    collect_profile();
    return logits_;
}

int FastEngine::step_argmax(int token, int pos) {
    run_step(token, pos);
    k_argmax(q_, logits_dev_, hp_.n_vocab, argmax_val_, argmax_idx_);
    int32_t best = 0;
    q_.memcpy(&best, argmax_idx_, sizeof(int32_t)).wait();
    return best;
}

// one slot's cache for tokens [tok0, tok0 + ntok) <-> host bytes laid out K, K scales, V, V scales
void FastEngine::kv_copy(int sl, size_t tok0, size_t ntok, uint8_t * host, bool to_host) {
    // head-major cache: each head's tokens [tok0, tok0 + ntok) are contiguous; host bytes are K values, K scales,
    // V values, V scales, each head after head
    const size_t len = kv_len_[sl], nh = hp_.n_head_kv;
    const size_t vb = kv_val_bytes(ntok * HD), sb = ntok * HD / 32 * sizeof(sycl::half);
    size_t o = 0;
    for (int kind = 0; kind < 4; ++kind)
        for (size_t hh = 0; hh < nh; ++hh) {
            const size_t first = (hh * len + tok0) * HD;  // value index
            void * dev = kind == 0 ? (void *) (kc_[sl] + kv_val_bytes(first)) : kind == 1 ? (void *) (ks_[sl] + first / 32)
                       : kind == 2 ? (void *) (vc_[sl] + kv_val_bytes(first)) : (void *) (vs_[sl] + first / 32);
            const size_t n = kind % 2 ? sb : vb;
            if (to_host) q_.memcpy(host + o, dev, n);
            else q_.memcpy(dev, host + o, n);
            o += n;
        }
}


size_t FastEngine::kv_bytes_(size_t ntok, size_t kvw) const {
    return 2 * (ntok * kv_val_bytes(kvw) + ntok * kvw / 32 * sizeof(sycl::half));
}

void FastEngine::save(Snapshot & s, int pos) {
    const Hparams & h = hp_;
    const size_t hn = (size_t) h.conv_channels() * 3, kvw = (size_t) h.n_head_kv * HD;
    s.hist.resize(hn * h.n_slot());
    size_t swa = 0;
    for (int sl = 0; sl < h.n_slot(); ++sl)
        if (is_swa_slot(sl)) swa += kv_bytes_(kv_len_[sl], kvw);
    s.swa.resize(swa);
    size_t o = 0;
    for (int sl = 0; sl < h.n_slot(); ++sl) {
        q_.memcpy(s.hist.data() + hn * sl, hist_[sl], hn * sizeof(float));
        if (is_swa_slot(sl)) {
            kv_copy(sl, 0, kv_len_[sl], s.swa.data() + o, true);
            o += kv_bytes_(kv_len_[sl], kvw);
        }
    }
    q_.wait();
    s.pos = pos;
}

void FastEngine::restore(const Snapshot & s) {
    const Hparams & h = hp_;
    const size_t hn = (size_t) h.conv_channels() * 3, kvw = (size_t) h.n_head_kv * HD;
    if (s.hist.size() != hn * h.n_slot()) throw std::runtime_error("restore: snapshot from another engine");
    size_t o = 0, f = 0;
    for (int sl = 0; sl < h.n_slot(); ++sl) {
        q_.memcpy(hist_[sl], s.hist.data() + hn * sl, hn * sizeof(float));
        if (is_swa_slot(sl)) {
            kv_copy(sl, 0, kv_len_[sl], const_cast<uint8_t *>(s.swa.data()) + o, false);
            o += kv_bytes_(kv_len_[sl], kvw);
        } else if (!s.full.empty()) {
            kv_copy(sl, 0, s.pos, const_cast<uint8_t *>(s.full.data()) + f, false);
            f += kv_bytes_(s.pos, kvw);
        }
    }
    q_.wait();
}

void FastEngine::stash(Snapshot & dst, const Snapshot & src) {
    const Hparams & h = hp_;
    const size_t kvw = (size_t) h.n_head_kv * HD;
    dst.pos = src.pos;
    dst.hist = src.hist;
    dst.swa = src.swa;
    size_t full = 0;
    for (int sl = 0; sl < h.n_slot(); ++sl)
        if (!is_swa_slot(sl)) full += kv_bytes_(src.pos, kvw);
    dst.full.resize(full);
    size_t o = 0;
    for (int sl = 0; sl < h.n_slot(); ++sl) {
        if (is_swa_slot(sl)) continue;
        kv_copy(sl, 0, src.pos, dst.full.data() + o, true);
        o += kv_bytes_(src.pos, kvw);
    }
    q_.wait();
}

bool FastEngine::is_swa_slot(int sl) const {
    const Hparams & h = hp_;
    const int ip = sl < h.n_layer ? sl : h.loop_start + (sl - h.n_layer) % h.n_core();
    return h.is_swa[ip];
}

void FastEngine::P(const char * label, sycl::event e) {
    // INK_SYNC_DEBUG=1 (developer aid, direct submission only): wait for every kernel, naming it first, so a kernel
    // that faults or hangs is the last one printed
    static const bool sync_dbg = getenv("INK_SYNC_DEBUG") != nullptr;
    if (sync_dbg && graphs_.empty() && !rec_) {
        std::fprintf(stderr, "[shard %d] %s\n", m_.shard.index, label);
        e.wait_and_throw();
    }
    last_ev_ = e;
    if (profile) prof_events_.emplace_back(label, std::move(e));
}

void FastEngine::collect_profile() {
    if (!profile || prof_events_.empty()) return;
    for (auto & [label, e] : prof_events_) {
        const double ms = (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                           e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
        auto it = std::find_if(prof_ms_.begin(), prof_ms_.end(), [&](auto & p) { return p.first == label; });
        if (it == prof_ms_.end()) prof_ms_.emplace_back(label, ms);
        else it->second += ms;
    }
    prof_events_.clear();
    ++prof_tokens_;
}

void FastEngine::reset_profile() {
    prof_events_.clear();
    prof_ms_.clear();
    prof_tokens_ = 0;
}

void FastEngine::print_profile() const {
    double total = 0;
    for (const auto & [l, ms] : prof_ms_) total += ms;
    std::printf("kernel time per token (%d tokens): %.2f ms\n", prof_tokens_, total / std::max(1, prof_tokens_));
    std::vector<std::pair<std::string, double>> v = prof_ms_;
    std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second > b.second; });
    for (const auto & [l, ms] : v) std::printf("  %-10s %7.3f ms  %5.1f%%\n", l.c_str(), ms / std::max(1, prof_tokens_), 100.0 * ms / total);
}

// ---------------------------------------------------------------------------------------------------
// tensor parallel (tp.h)

void FastEngine::set_link(TpLink * link, bool use_graph) {
    if (link && !m_.shard.on()) throw std::runtime_error("tensor parallel: the model is not sharded");
    if (link && cpu_) throw std::runtime_error("tensor parallel: not with expert offloading");
    link_ = link;
    if (!link) return;
    if (!xbuf_) {
        xbuf_ = dev<float>(D);
        q_.wait();
    }
    xn_ = mb_n_ = 0;
    graphs_.clear();
    for (auto & g : vgraphs_) g.reset();
    for (auto & g : vsegs_) g.clear();
    for (auto & k : vsegk_) k.clear();
    // verify: graph segments split at the exchanges (run_fast_verify); INK_TP_VGRAPH=0 submits checks directly
    static const bool vg = !getenv("INK_TP_VGRAPH") || std::string(getenv("INK_TP_VGRAPH")) != "0";
    vuse_graph_ = use_graph && vg;
    vseg_fail_ = false;
    xseg_ = use_graph;
    if (xseg_) {
        build_graph();
        xseg_ = !graphs_.empty();
    }
    // the checks' segments are built before the first check (prepare_checks, one shard after the other), not here: at
    // load they and the check buffers took VRAM the drafter loaded next needed (issue #15: no DFlash2 at 192k on two
    // B580s); now the drafter goes first and the graphs fall back to direct submission if they no longer fit
    vseg_pending_ = vuse_graph_ && can_fast_verify(max_check());
}

void FastEngine::prepare_checks() {
    if (!vseg_pending_) return;
    vseg_pending_ = false;
    try {
        prebuild_vsegs();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fast verify: check graphs unavailable (%s), submitting checks directly\n", e.what());
        vseg_fail_ = true;
    }
}

void FastEngine::xchg(const char * label, float * buf, size_t n) {
    TpLink & L = *link_;
    const int me = m_.shard.index, ot = 1 - me;
    if (n > L.max_floats) throw std::runtime_error("tensor parallel: exchange bigger than the link's buffers");
    const int pp = (int) (xn_++ & 1);
    const float * other = L.rd[me][pp];
    const bool first = me == 0;
    auto add = [=](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const float o = other[i];
            buf[i] = first ? buf[i] + o : o + buf[i];  // p0 + p1 on both shards
        });
    };
    sycl::event copy = q_.memcpy(L.wr[me][pp], buf, n * sizeof(float));
    P(label, copy);
    if (vrec_) {  // recording a check's graph segments: end this one with the copy, run_fast_verify meets the peer
        vrec_->end_recording(q_);
        vsegs_[vrec_bi_].push_back(std::make_unique<ExecGraph>(vrec_->finalize()));
        vsegk_[vrec_bi_].push_back({2, -1});
        vrec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
        vrec_->begin_recording(q_);
        P(label, q_.submit(add));
        return;
    }
    if (rec_) {
        // recording the decode graph: this segment ends with the copy; the next starts with the add, and run_step
        // launches it after the other card's copy
        rec_->end_recording(q_);
        graphs_.push_back(std::make_unique<ExecGraph>(rec_->finalize()));
        cpu_seq_.push_back(-1);
        seg_cache_.push_back(0);
        rec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
        rec_->begin_recording(q_);
        P(label, q_.submit(add));
        return;
    }
    L.put(me, mb_n_, copy);
    L.take(ot, mb_n_);
    ++mb_n_;
    P(label, q_.submit(add));
}

// Decode exchanges, fused: the producing kernel (wo, the expert down) wrote this shard's partial to xbuf_ and, in
// event mode, straight to where the other shard reads it (xpart2); the kernel after the exchange adds the other's
// partial inside the convolution and residual. Two kernels fewer per exchange than xchg + conv.
float * FastEngine::xpart2() const {
    if (!link_) return nullptr;
    return link_->wr[m_.shard.index][xn_ & 1];
}

void FastEngine::xconv_res(const char * label, const float * conv, float * hist, const float * res, float * out, bool drop) {
    TpLink & L = *link_;
    const int me = m_.shard.index, ot = 1 - me;
    const int pp = (int) (xn_++ & 1);
    const float * other = L.rd[me][pp], * y = xbuf_;
    const bool first = me == 0;
    auto kern = [=](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(D), [=](sycl::id<1> id) {
            const int i = (int) id[0];
            float * hh = hist + (size_t) i * 3;
            const float yy = first ? y[i] + other[i] : other[i] + y[i];  // p0 + p1 on both shards
            const float xx[4] = {hh[0], hh[1], hh[2], yy};
            float cv = 0.0f;
            for (int j = 0; j < 4; ++j) cv += conv[j + 4 * i] * xx[j];
            hh[0] = xx[1];
            hh[1] = xx[2];
            hh[2] = xx[3];
            out[i] = (drop ? 0.0f : res[i]) + (yy + cv) * 0.44721359549995793f;  // 1/sqrt(5)
        });
    };
    if (rec_) {  // recording the decode graph: the segment ends with the producing kernel
        rec_->end_recording(q_);
        graphs_.push_back(std::make_unique<ExecGraph>(rec_->finalize()));
        cpu_seq_.push_back(-1);
        seg_cache_.push_back(0);
        rec_ = std::make_unique<ModGraph>(q_.get_context(), q_.get_device());
        rec_->begin_recording(q_);
        P(label, q_.submit(kern));
        return;
    }
    L.put(me, mb_n_, last_ev_);
    L.take(ot, mb_n_);
    ++mb_n_;
    P(label, q_.submit(kern));
}

void FastEngine::verify_only(const std::vector<int> & tokens, int pos0) {
    if (can_fast_verify((int) tokens.size())) {
        run_fast_verify(tokens, pos0);
        q_.wait();
    } else {
        verify_prefill(tokens, pos0);
    }
}

}  // namespace ink
