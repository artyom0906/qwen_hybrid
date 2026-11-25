"""The decode step of one request in one QSA layer with three small CUDA kernels instead of ~30 torch calls.

Measured before this file (B200, 131072-token context): the break of one layer costs about 250 us of host time, of
which the attention launch is 18 us; the rest are small torch ops (row copies, block key, compressed entry, scores,
list arithmetic), each 5-15 us to dispatch.  A kernel launched through cuda.core costs about 2 us.  So the same
arithmetic is done by

  hfa_append   K / V rows of the new token into the tables, its raw index key into the open block, its compressor
               logits; when the token completes a block: the block's index key (mean, RMSNorm, RoPE) and its
               compressed entry (softmax-weighted K and V of [previous block | block])
  hfa_scores   indexer score of every candidate block: sum over index heads of relu(q_h . key)
  hfa_list     the list of the query, written whole: sink, window + tail, the best k_raw selected blocks as raw
               tokens, the other selected blocks as compressed entries (ranked by score inside the kernel)

plus the top-k over the scores when there are more candidates than top_blocks (vLLM's cooperative_topk on sm_90 /
sm_100, torch.topk otherwise) and the attention kernel.  The kernels are compiled at start with NVRTC (cuda.core,
part of the cuda-python that vLLM's CuTe DSL kernels already depend on); no compiler toolchain is needed.

bf16 arithmetic follows torch's: a bf16 op is the fp32 op rounded to nearest-even (block key: pooled mean -> bf16,
RMSNorm in fp32 -> bf16, RoPE products and sums each rounded to bf16), so the tables match what cache._append
writes up to the order of fp32 sums (tests/gpu_check.py compares them).

Everything is enqueued on torch's current stream; nothing is read back.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import cache as C

SRC = r"""
typedef unsigned short bf16;
#define HFA_INF __int_as_float(0x7f800000)
__device__ __forceinline__ float bf2f(bf16 x) { return __uint_as_float(((unsigned)x) << 16); }
__device__ __forceinline__ bf16 f2bf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }

// grid = 2 * HKV blocks of D threads: block = (kv, head), thread = dimension.
extern "C" __global__ void hfa_append(
    bf16* K, bf16* V, const bf16* ksrc, const bf16* vsrc, long long n, int HKV, int D,
    bf16* pend, const bf16* keysrc, int d, int m,
    float* KB, const float* w1, float eps, const float* cs, int R,
    int hybrid, float* CLG, const float* clgsrc, bf16* KC, bf16* VC, const float* obias, int overlap)
{
    __shared__ float sh[1024];
    __shared__ float red[32];
    const int kv = blockIdx.x / HKV, head = blockIdx.x % HKV, x = threadIdx.x;
    const long long row = (long long)HKV * D;
    const int r = (int)(n % m);
    const long long nb = n / m;
    const bool complete = (r == m - 1);
    if (x < D) {
        if (kv == 0) K[n * row + head * D + x] = ksrc[head * D + x];
        else         V[n * row + head * D + x] = vsrc[head * D + x];
    }
    if (blockIdx.x == 0) {
        if (x < d) pend[r * d + x] = keysrc[x];
        if (hybrid && x < 4 * HKV) CLG[n * 4 * HKV + x] = clgsrc[x];
        if (complete) {
            // index key of block nb: mean of the raw keys -> bf16, RMSNorm (fp32) -> bf16, RoPE in bf16
            float p = 0.f;
            if (x < d) {
                float s = 0.f;
                for (int i = 0; i < m - 1; ++i) s += bf2f(pend[i * d + x]);
                s += bf2f(keysrc[x]);
                p = rbf(s / (float)m);
                sh[x] = p * p;
            }
            __syncthreads();
            if (x < 32) {
                float s = 0.f;
                for (int i = x; i < d; i += 32) s += sh[i];
                red[x] = s;
            }
            __syncthreads();
            float tot = 0.f;
            for (int i = 0; i < 32; ++i) tot += red[i];
            __syncthreads();
            if (x < d) sh[x] = rbf(p * rsqrtf(tot / (float)d + eps) * w1[x]);
            __syncthreads();
            if (x < d) {
                const int h = R / 2;
                float o;
                if (x < h)      o = rbf(rbf(sh[x] * rbf(cs[x])) - rbf(sh[x + h] * rbf(cs[h + x])));
                else if (x < R) o = rbf(rbf(sh[x] * rbf(cs[x - h])) + rbf(sh[x - h] * rbf(cs[x])));
                else            o = sh[x];
                KB[nb * d + x] = o;
            }
        }
    }
    if (hybrid && complete && x < D) {
        // compressed entry of block nb for (kv, head): softmax over [previous block | block] of the weight logits
        const int W = 4 * HKV;
        float lg[16], mx = -HFA_INF;
        const int np = (overlap && nb > 0) ? m : 0;
        for (int i = 0; i < np; ++i) {
            const long long tk = (nb - 1) * m + i;
            lg[i] = CLG[tk * W + kv * 2 * HKV + HKV + head] + obias[kv * HKV + head];
            mx = fmaxf(mx, lg[i]);
        }
        for (int i = 0; i < m; ++i) {
            const long long tk = nb * m + i;
            const float* src = (tk == n) ? clgsrc : (CLG + tk * W);
            lg[np + i] = src[kv * 2 * HKV + head];
            mx = fmaxf(mx, lg[np + i]);
        }
        float den = 0.f;
        for (int i = 0; i < np + m; ++i) { lg[i] = expf(lg[i] - mx); den += lg[i]; }
        const bf16* T = (kv == 0) ? K : V;
        const bf16* S = (kv == 0) ? ksrc : vsrc;
        float acc = 0.f;
        for (int i = 0; i < np; ++i) {
            const long long tk = (nb - 1) * m + i;
            acc += (lg[i] / den) * bf2f(T[tk * row + head * D + x]);
        }
        for (int i = 0; i < m; ++i) {
            const long long tk = nb * m + i;
            const float v = (tk == n) ? bf2f(S[head * D + x]) : bf2f(T[tk * row + head * D + x]);
            acc += (lg[np + i] / den) * v;
        }
        ((kv == 0) ? KC : VC)[nb * row + head * D + x] = f2bf(acc);
    }
}

// Indexer scores sc[j] = sum_h relu(q_h . KB[j]) of the candidate blocks [lo, hi).  One thread per dimension
// (blockDim = d rounded up to a warp), BPC consecutive blocks per CTA: the dot products are reduced across the
// CTA (warp shuffles, then the warps), so a score costs a few dozen cycles of latency instead of a serial loop
// over HI * d products.  CTA 0 also resets the top-k output buffer and writes the row length (cooperative_topk).
#define BPC 16
extern "C" __global__ void hfa_scores(
    const float* KB, const float* qi, float* sc, int lo, int hi, int HI, int d, int* top, int top_n, int* len)
{
    __shared__ float ws[8][8];                           // [warp][head]
    const int x = threadIdx.x, lane = x & 31, warp = x >> 5, nw = (blockDim.x + 31) >> 5;
    float q[8];
    for (int h = 0; h < HI; ++h) q[h] = (x < d) ? qi[h * d + x] : 0.f;
    const int j0 = lo + blockIdx.x * BPC;
    for (int b = 0; b < BPC; ++b) {
        const int j = j0 + b;
        if (j >= hi) break;
        const float v = (x < d) ? KB[(long long)j * d + x] : 0.f;
        for (int h = 0; h < HI; ++h) {
            float p = q[h] * v;
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (lane == 0) ws[warp][h] = p;
        }
        __syncthreads();
        if (x == 0) {
            float s = 0.f;
            for (int h = 0; h < HI; ++h) {
                float a = 0.f;
                for (int w = 0; w < nw; ++w) a += ws[w][h];
                s += fmaxf(a, 0.f);
            }
            sc[j] = s;
        }
        __syncthreads();
    }
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < top_n; i += blockDim.x) top[i] = -1;
        if (threadIdx.x == 0 && len) len[0] = hi;
    }
}

// ---- kernels of the captured part of the layer (launched while the CUDA graph is captured, replayed with it) ----
// Index queries: RMSNorm (fp32) -> bf16, RoPE in bf16, result as fp32.  grid = T * HI blocks of d threads.
extern "C" __global__ void hfa_index_q(
    const bf16* pq, long long stride, int HI, int d, const float* w1, float eps,
    const float* cs, int R, const long long* pos, float* out)
{
    __shared__ float sh[256];
    __shared__ float ws[8];
    const int x = threadIdx.x, lane = x & 31, warp = x >> 5, nw = (blockDim.x + 31) >> 5;
    const long long t = blockIdx.x / HI;
    const int h = blockIdx.x % HI;
    const float v = (x < d) ? bf2f(pq[t * stride + h * d + x]) : 0.f;
    float p = v * v;
    for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
    if (lane == 0) ws[warp] = p;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < nw; ++w) tot += ws[w];
    if (x < d) sh[x] = rbf(v * rsqrtf(tot / (float)d + eps) * w1[x]);
    __syncthreads();
    if (x < d) {
        const float* c = cs + pos[t] * R;
        const int hh = R / 2;
        float o;
        if (x < hh)     o = rbf(rbf(sh[x] * rbf(c[x])) - rbf(sh[x + hh] * rbf(c[hh + x])));
        else if (x < R) o = rbf(rbf(sh[x] * rbf(c[x - hh])) + rbf(sh[x - hh] * rbf(c[x])));
        else            o = sh[x];
        out[(t * HI + h) * d + x] = o;
    }
}

// MLA latent of one token and KV head: [RMSNorm(k) | v] (2D values) times the layer's map P [HKV, 2D, 2D], then
// RoPE on the key half.  grid = T * HKV blocks of 2D threads (thread = output dimension).
extern "C" __global__ void hfa_latent_kv(
    const bf16* ksrc, long long kstride, const bf16* vsrc, long long vstride, int HKV, int D,
    const float* kw1, float eps, const float* P, const float* cs, int R, const long long* pos,
    bf16* kout, bf16* vout)
{
    __shared__ float in[1024];
    __shared__ float ws[32];
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = (blockDim.x + 31) >> 5;
    const long long t = blockIdx.x / HKV;
    const int h = blockIdx.x % HKV, D2 = 2 * D;
    const float kvv = (e < D) ? bf2f(ksrc[t * kstride + h * D + e]) : 0.f;
    float p = kvv * kvv;
    for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
    if (lane == 0) ws[warp] = p;
    __syncthreads();
    float tot = 0.f;
    for (int w = 0; w < nw; ++w) tot += ws[w];
    if (e < D) in[e] = rbf(kvv * rsqrtf(tot / (float)D + eps) * kw1[e]);
    else if (e < D2) in[e] = bf2f(vsrc[t * vstride + h * D + (e - D)]);
    __syncthreads();
    float z = 0.f;
    if (e < D2) {
        // P[h][d][e]: for a given d the threads of the block read one contiguous row (coalesced); four partial
        // sums break the dependency chain
        const float* col = P + (long long)h * D2 * D2 + e;
        float z0 = 0.f, z1 = 0.f, z2 = 0.f, z3 = 0.f;
        for (int dd = 0; dd < D2; dd += 4) {
            z0 += in[dd] * col[(long long)dd * D2];
            z1 += in[dd + 1] * col[(long long)(dd + 1) * D2];
            z2 += in[dd + 2] * col[(long long)(dd + 2) * D2];
            z3 += in[dd + 3] * col[(long long)(dd + 3) * D2];
        }
        z = (z0 + z1) + (z2 + z3);
    }
    __syncthreads();
    if (e < D) in[e] = rbf(z);
    __syncthreads();
    if (e < D) {
        const float* c = cs + pos[t] * R;
        const int hh = R / 2;
        float o;
        if (e < hh)     o = rbf(rbf(in[e] * rbf(c[e])) - rbf(in[e + hh] * rbf(c[hh + e])));
        else if (e < R) o = rbf(rbf(in[e] * rbf(c[e - hh])) + rbf(in[e - hh] * rbf(c[e])));
        else            o = in[e];
        kout[(t * HKV + h) * D + e] = f2bf(o);
    } else if (e < D2) {
        vout[(t * HKV + h) * D + (e - D)] = f2bf(z);
    }
}

// Output gate on the kernel's fp32 output: out16 = bf16(out32 * sigmoid(gate)).
extern "C" __global__ void hfa_gate(const float* o32, const bf16* gate, bf16* o16, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o16[i] = f2bf(o32[i] * (1.f / (1.f + expf(-bf2f(gate[i])))));
}

// Host tier, one query: the temporary raw table of a launch in list-slot order.  Slot j of the list (row id r)
// becomes table row j: from the device window (r >= base; winK / winV are addressed absolutely) or from the rows
// staged from the host (hpos[j] = position in the staging buffer).  The list is rewritten to the slot numbers; the
// compressed part is copied.  grid = L blocks (one per list entry), rowlen / 2 threads.
extern "C" __global__ void hfa_tier_table(
    const int* both, int split, int L, long long base, const bf16* winK, const bf16* winV,
    const bf16* stK, const bf16* stV, const int* hpos, int rowlen, bf16* Kt, bf16* Vt, int* both2)
{
    const int j = blockIdx.x;
    const int id = both[j];
    if (j >= split) {
        if (threadIdx.x == 0) both2[j] = id;
        return;
    }
    if (threadIdx.x == 0) both2[j] = id >= 0 ? j : -1;
    if (id < 0) return;
    const bf16* sk = (id >= base) ? winK + (long long)id * rowlen : stK + (long long)hpos[j] * rowlen;
    const bf16* sv = (id >= base) ? winV + (long long)id * rowlen : stV + (long long)hpos[j] * rowlen;
    for (int x = threadIdx.x; x < rowlen; x += blockDim.x) {
        Kt[(long long)j * rowlen + x] = sk[x];
        Vt[(long long)j * rowlen + x] = sv[x];
    }
}

// Exact top-k of one row of scores per block (grid = rows, 1024 threads each): the k largest of sc[row, lo:hi)
// as absolute column ids, in no particular order; rows with at most k candidates take all of them, -1 padded.
// Three histogram passes over the order-preserving integer image of the fp32 scores (11 + 11 + 10 bits) find the
// k-th largest key exactly; the output pass takes everything above it and as many of the equal ones as are
// missing (which of several exactly equal scores is arbitrary, as in torch.topk).
__device__ __forceinline__ unsigned f2key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
extern "C" __global__ void hfa_topk(
    const float* sc, long long stride, int lo, const int* hi_arr, int hi_one, int k, int* out, int slice)
{
    __shared__ unsigned hist[2048];
    __shared__ unsigned gsum[32];
    __shared__ unsigned st[4];
    const int tid = threadIdx.x, nt = blockDim.x;          // nt == 1024
    const long long row = blockIdx.x;
    int hi = hi_arr ? hi_arr[row] : hi_one;
    if (slice > 0) {                                     // block g: the columns [lo + g slice, lo + (g + 1) slice) of row 0
        lo += blockIdx.x * slice;
        hi = (lo + slice < hi) ? lo + slice : hi;
    }
    const float* s = sc + (slice > 0 ? 0 : row * stride) + lo;
    int* o = out + row * k;
    const int n = hi > lo ? hi - lo : 0;
    if (n <= k) {
        for (int i = tid; i < k; i += nt) o[i] = (i < n) ? lo + i : -1;
        return;
    }
    unsigned prefix = 0u, need = (unsigned)k;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int bits = pass == 2 ? 10 : 11;
        const int pshift = shift + bits;                 // keys of this pass share the bits above pshift
        for (int i = tid; i < 2048; i += nt) hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const unsigned key = f2key(s[i]);
            if (pass == 0 || (key >> pshift) == prefix) atomicAdd(&hist[(key >> shift) & ((1u << bits) - 1u)], 1u);
        }
        __syncthreads();
        if (tid < 32) {                                  // 32 groups of 64 bins
            unsigned g = 0u;
            for (int j = 0; j < 64; ++j) g += hist[tid * 64 + j];
            gsum[tid] = g;
        }
        __syncthreads();
        if (tid == 0) {                                  // the bin holding the need-th largest key, from the top
            unsigned cum = 0u;
            int g = 31;
            for (; g > 0; --g) {
                if (cum + gsum[g] >= need) break;
                cum += gsum[g];
            }
            int b = g * 64 + 63;
            for (; b > g * 64; --b) {
                if (cum + hist[b] >= need) break;
                cum += hist[b];
            }
            st[0] = (prefix << bits) | (unsigned)b;      // prefix of the next pass
            st[1] = need - cum;                          // still needed from inside this bin
        }
        __syncthreads();
        prefix = st[0];
        need = st[1];
        __syncthreads();
    }
    // prefix is now the full key of the k-th largest score: everything above it is taken, and of the scores equal
    // to it the `need` ones with the lowest column ids (the rule torch.topk follows on CUDA slices; with many
    // candidates at exactly 0 after the relu the choice among them decides which blocks are read at all)
    // Output in ascending column order (so the result does not depend on thread timing): every thread owns a
    // contiguous piece of the row; two prefix sums over the threads place its equal-to-threshold candidates among
    // all of them and its selected columns among all selected.
    const int chunk = (n + nt - 1) / nt;
    const int i0 = tid * chunk, i1 = (i0 + chunk < n) ? i0 + chunk : n;
    unsigned ce = 0u;
    for (int i = i0; i < i1; ++i) ce += (f2key(s[i]) == prefix);
    hist[tid] = ce;
    __syncthreads();
    if (tid < 32) {                                      // 32 groups of 32 threads
        unsigned g = 0u;
        for (int j = 0; j < 32; ++j) g += hist[tid * 32 + j];
        gsum[tid] = g;
    }
    __syncthreads();
    unsigned rank = 0u;
    for (int g = 0; g < tid / 32; ++g) rank += gsum[g];
    for (int j = tid / 32 * 32; j < tid; ++j) rank += hist[j];
    __syncthreads();
    unsigned cs = 0u, r2 = rank;
    for (int i = i0; i < i1; ++i) {
        const unsigned key = f2key(s[i]);
        cs += (key > prefix) || (key == prefix && r2++ < need);
    }
    hist[tid] = cs;
    __syncthreads();
    if (tid < 32) {
        unsigned g = 0u;
        for (int j = 0; j < 32; ++j) g += hist[tid * 32 + j];
        gsum[tid] = g;
    }
    __syncthreads();
    unsigned slot = 0u;
    for (int g = 0; g < tid / 32; ++g) slot += gsum[g];
    for (int j = tid / 32 * 32; j < tid; ++j) slot += hist[j];
    for (int i = i0; i < i1; ++i) {
        const unsigned key = f2key(s[i]);
        if ((key > prefix) || (key == prefix && rank++ < need)) {
            if (slot < (unsigned)k) o[slot] = lo + i;
            ++slot;
        }
    }
}

// Second level of the exact top-k of a long row: `cand` holds the top-k of every slice (hfa_topk with slice > 0,
// -1 = empty); the k largest of them by sc[id] are the top-k of the row.  Of the scores equal to the k-th
// largest the ones with the lowest ids are taken (two more histogram passes, over the ids).  One block.
extern "C" __global__ void hfa_topk_final(const int* cand, int C, const float* sc, int k, int* out)
{
    __shared__ unsigned hist[2048];
    __shared__ unsigned gsum[32];
    __shared__ unsigned st[4];
    const int tid = threadIdx.x, nt = blockDim.x;
    unsigned prefix = 0u, need = (unsigned)k;
    for (int i = tid; i < k; i += nt) out[i] = -1;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
        const int bits = pass == 2 ? 10 : 11;
        const int pshift = shift + bits;
        for (int i = tid; i < 2048; i += nt) hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < C; i += nt) {
            const int id = cand[i];
            if (id < 0) continue;
            const unsigned key = f2key(sc[id]);
            if (pass == 0 || (key >> pshift) == prefix) atomicAdd(&hist[(key >> shift) & ((1u << bits) - 1u)], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            unsigned g = 0u;
            for (int j = 0; j < 64; ++j) g += hist[tid * 64 + j];
            gsum[tid] = g;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned cum = 0u;
            int g = 31;
            for (; g > 0; --g) {
                if (cum + gsum[g] >= need) break;
                cum += gsum[g];
            }
            int b = g * 64 + 63;
            for (; b > g * 64; --b) {
                if (cum + hist[b] >= need) break;
                cum += hist[b];
            }
            st[0] = (prefix << bits) | (unsigned)b;
            st[1] = need - cum;
        }
        __syncthreads();
        prefix = st[0];
        need = st[1];
        __syncthreads();
    }
    // ids of the candidates equal to the threshold: the `need` smallest (ids are distinct, below 2^22)
    unsigned idp = 0u, idneed = need;
    for (int pass = 0; pass < 2; ++pass) {
        const int shift = pass == 0 ? 11 : 0;
        for (int i = tid; i < 2048; i += nt) hist[i] = 0u;
        __syncthreads();
        for (int i = tid; i < C; i += nt) {
            const int id = cand[i];
            if (id < 0 || f2key(sc[id]) != prefix) continue;
            if (pass == 0 || ((unsigned)id >> 11) == idp) atomicAdd(&hist[((unsigned)id >> shift) & 2047u], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            unsigned g = 0u;
            for (int j = 0; j < 64; ++j) g += hist[tid * 64 + j];
            gsum[tid] = g;
        }
        __syncthreads();
        if (tid == 0) {                                  // from the bottom: the bin holding the idneed-th smallest id
            unsigned cum = 0u;
            int g = 0;
            for (; g < 31; ++g) {
                if (cum + gsum[g] >= idneed) break;
                cum += gsum[g];
            }
            int b = g * 64;
            for (; b < g * 64 + 63; ++b) {
                if (cum + hist[b] >= idneed) break;
                cum += hist[b];
            }
            st[0] = (idp << 11) | (unsigned)b;
            st[1] = idneed - cum;
        }
        __syncthreads();
        idp = st[0];
        idneed = st[1];
        __syncthreads();
    }
    // ascending output: the candidates are in ascending id order (slice after slice, -1 at the slice ends)
    const int chunk = (C + nt - 1) / nt;
    const int i0 = tid * chunk, i1 = (i0 + chunk < C) ? i0 + chunk : C;
    unsigned cs = 0u;
    for (int i = i0; i < i1; ++i) {
        const int id = cand[i];
        if (id < 0) continue;
        const unsigned key = f2key(sc[id]);
        cs += (key > prefix) || (key == prefix && (unsigned)id <= idp);
    }
    hist[tid] = cs;
    __syncthreads();
    if (tid < 32) {
        unsigned g = 0u;
        for (int j = 0; j < 32; ++j) g += hist[tid * 32 + j];
        gsum[tid] = g;
    }
    __syncthreads();
    unsigned slot = 0u;
    for (int g = 0; g < tid / 32; ++g) slot += gsum[g];
    for (int j = tid / 32 * 32; j < tid; ++j) slot += hist[j];
    for (int i = i0; i < i1; ++i) {
        const int id = cand[i];
        if (id < 0) continue;
        const unsigned key = f2key(sc[id]);
        if ((key > prefix) || (key == prefix && (unsigned)id <= idp)) {
            if (slot < (unsigned)k) out[slot] = id;
            ++slot;
        }
    }
}

// Two-stage selection, second stage (cache._select_two_stage): the index scores of the blocks of the kept groups.
// Row r kept the groups topg[r, 0..kg) (-1 = none); column s * G + b of its score row is block topg[r, s] * G + b:
// sum_h relu(q_h . KB[block]) when the block is a candidate of the row (lo <= block < hi[r]), else -inf.
// grid = rows * parts CTAs, each S columns of one row; the row's index queries sit in shared memory, one thread
// per block.
extern "C" __global__ void hfa_group_scores(
    const float* KB, const float* qi, const int* topg, float* sc, int kg, int G, int lo, const int* hi_arr,
    int HI, int d, int parts, int S)
{
    __shared__ float sq[2048];
    const long long row = blockIdx.x / parts;
    const int part = blockIdx.x % parts, tid = threadIdx.x, nt = blockDim.x;
    const int C = kg * G;
    const float* q = qi + row * HI * d;
    for (int i = tid; i < HI * d; i += nt) sq[i] = q[i];
    __syncthreads();
    const int hi = hi_arr[row];
    const int c1 = ((part + 1) * S < C) ? (part + 1) * S : C;
    for (int c = part * S + tid; c < c1; c += nt) {
        const int g = topg[row * kg + c / G];
        const int j = g * G + c % G;
        float s = -HFA_INF;
        if (g >= 0 && j >= lo && j < hi) {
            const float* kp = KB + (long long)j * d;
            s = 0.f;
            if (HI == 4) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (int x = 0; x < d; ++x) {
                    const float v = kp[x];
                    a0 += sq[x] * v; a1 += sq[d + x] * v; a2 += sq[2 * d + x] * v; a3 += sq[3 * d + x] * v;
                }
                s = fmaxf(a0, 0.f) + fmaxf(a1, 0.f) + fmaxf(a2, 0.f) + fmaxf(a3, 0.f);
            } else {
                for (int h = 0; h < HI; ++h) {
                    float acc = 0.f;
                    for (int x = 0; x < d; ++x) acc += sq[h * d + x] * kp[x];
                    s += fmaxf(acc, 0.f);
                }
            }
        }
        sc[row * C + c] = s;
    }
}

// The same scores, group-major (groups of 16 blocks): one CTA per (group, slice of RS rows).  slot[r, g] is the
// position of group g in the kept list of row r, or -1 (stride = number of groups + 1).  The CTA collects the rows
// of its slice that kept the group, holds the 16 keys of the group in shared memory and every thread streams the
// index queries of one such row: per (row, group) pair 2 KB of queries are read (a piece of rows stays in the L2
// cache) instead of 8 KB of keys, and the 16 x HI dot products share the loads.  Columns of rows that did not
// keep a group are not written (the caller fills the row with -inf first).
#define TSG 16
extern "C" __global__ void hfa_group_scores16(
    const float* KB, const float* qi, const int* slot, long long stride, float* sc, int rows, int g0, int kg,
    int lo, const int* hi_arr, int HI, int d, int nsl, int RS)
{
    __shared__ float sk[2048];                           // [x][block]
    __shared__ int list[2048];
    __shared__ int cnt;
    const int tid = threadIdx.x, nt = blockDim.x;
    const int g = g0 + blockIdx.x / nsl, sl = blockIdx.x % nsl;
    const int r0 = sl * RS, r1 = (r0 + RS < rows) ? r0 + RS : rows;
    if (tid == 0) cnt = 0;
    __syncthreads();
    for (int r = r0 + tid; r < r1; r += nt)
        if (slot[(long long)r * stride + g] >= 0) list[atomicAdd(&cnt, 1)] = r;
    __syncthreads();
    const int n = cnt;
    if (n == 0) return;
    const float* kp = KB + (long long)g * TSG * d;
    for (int i = tid; i < TSG * d; i += nt) sk[(i % d) * TSG + i / d] = kp[i];
    __syncthreads();
    const long long C = (long long)kg * TSG;
    for (int p = tid; p < n; p += nt) {
        const int r = list[p];
        const float* q = qi + (long long)r * HI * d;
        float s[TSG];
        for (int b = 0; b < TSG; ++b) s[b] = 0.f;
        if (HI == 4) {
            float a0[TSG], a1[TSG], a2[TSG], a3[TSG];
            for (int b = 0; b < TSG; ++b) { a0[b] = 0.f; a1[b] = 0.f; a2[b] = 0.f; a3[b] = 0.f; }
            for (int x = 0; x < d; ++x) {
                const float q0 = q[x], q1 = q[d + x], q2 = q[2 * d + x], q3 = q[3 * d + x];
                const float* k = sk + x * TSG;
                for (int b = 0; b < TSG; ++b) {
                    const float v = k[b];
                    a0[b] += q0 * v; a1[b] += q1 * v; a2[b] += q2 * v; a3[b] += q3 * v;
                }
            }
            for (int b = 0; b < TSG; ++b) s[b] = fmaxf(a0[b], 0.f) + fmaxf(a1[b], 0.f) + fmaxf(a2[b], 0.f) + fmaxf(a3[b], 0.f);
        } else {
            for (int h = 0; h < HI; ++h) {
                float a[TSG];
                for (int b = 0; b < TSG; ++b) a[b] = 0.f;
                for (int x = 0; x < d; ++x) {
                    const float qv = q[h * d + x];
                    const float* k = sk + x * TSG;
                    for (int b = 0; b < TSG; ++b) a[b] += qv * k[b];
                }
                for (int b = 0; b < TSG; ++b) s[b] += fmaxf(a[b], 0.f);
            }
        }
        const int hi = hi_arr[r];
        float* o = sc + (long long)r * C + (long long)slot[(long long)r * stride + g] * TSG;
        for (int b = 0; b < TSG; ++b) {
            const int j = g * TSG + b;
            o[b] = (j >= lo && j < hi) ? s[b] : -HFA_INF;
        }
    }
}

// one block of 1024 threads writes the whole list [sink | window + tail | pad | raw blocks | compressed].
// The selected blocks are `ids` (n_sel entries, -1 = hole, + id_off) or, with ids == NULL, the range
// [id_off, id_off + n_sel).  ranked != 0: they are taken in the given order; else they are sorted here by sc[id]
// (descending, ties by block id; a bitonic network in shared memory).  The first kr are read raw, the others
// compressed.
#define MAXS 2048
extern "C" __global__ void hfa_list(
    int* both, int* end_out, int L, int split, int near, int sink, int m, int kr,
    int n_sink, long long ws, int nwin,
    const void* ids, int ids64, int id_off, int n_sel, const float* sc, int ranked, int end_val)
{
    __shared__ int srt[MAXS];
    __shared__ float ssc[MAXS];
    const int tid = threadIdx.x, nt = blockDim.x;
    int M = 1;
    while (M < n_sel) M <<= 1;                           // bitonic sort size
    for (int i = tid; i < (ranked ? n_sel : M); i += nt) {
        int id = -1;
        if (i < n_sel) {
            if (ids == 0) id = id_off + i;
            else {
                id = ids64 ? (int)((const long long*)ids)[i] : ((const int*)ids)[i];
                if (id >= 0) id += id_off;
            }
        }
        srt[i] = id >= 0 ? id : 0x7fffffff;              // holes sort last
        ssc[i] = (!ranked && id >= 0) ? sc[id] : -HFA_INF;
    }
    __syncthreads();
    if (!ranked) {
        // descending score, ties by ascending block id: a total order, so the result is deterministic
        for (int k = 2; k <= M; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int c = tid; c < (M >> 1); c += nt) {
                    const int i = ((c & ~(j - 1)) << 1) | (c & (j - 1));
                    const int l = i | j;
                    const float si = ssc[i], sl = ssc[l];
                    const int ii = srt[i], il = srt[l];
                    const bool l_first = (sl > si) || (sl == si && il < ii);
                    const bool i_first = (si > sl) || (si == sl && ii < il);
                    if (((i & k) == 0) ? l_first : i_first) {
                        ssc[i] = sl; ssc[l] = si;
                        srt[i] = il; srt[l] = ii;
                    }
                }
                __syncthreads();
            }
        }
    }
    for (int i = tid; i < n_sel; i += nt) if (srt[i] == 0x7fffffff) srt[i] = -1;
    __syncthreads();
    const int far0 = split - m * kr;
    const int n_raw = n_sel < kr ? n_sel : kr;
    for (int e = tid; e < L; e += nt) {
        int v = -1;
        if (e < sink) { if (e < n_sink) v = e; }
        else if (e < near) { const int w = e - sink; if (w < nwin) v = (int)(ws + w); }
        else if (e < far0) { }
        else if (e < split) {
            const int s = (e - far0) / m;
            if (s < n_raw && srt[s] >= 0) v = srt[s] * m + (e - far0) % m;
        } else {
            const int c = kr + (e - split);
            if (c < n_sel) v = srt[c];
        }
        both[e] = v;
    }
    if (tid == 0) end_out[0] = end_val;
}
"""


F32_TABLES: dict = {}      # id(RoPE table of the model) -> fp32 copy (the model may hold it in bf16)


class Fused:
    """Compiled kernels + the buffers of the single-query path, for one device."""

    def __init__(self, device):
        from cuda.core import Device, LaunchConfig, Program, ProgramOptions, launch

        self.device = device
        self._dev = Device(device.index or 0)
        self._dev.set_current()
        mod = Program(SRC, code_type="c++", options=ProgramOptions(std="c++17")).compile("cubin")
        (self.k_append, self.k_scores, self.k_list, self.k_topk, self.k_topk_final, self.k_index_q, self.k_latent,
         self.k_gate) = (mod.get_kernel(n) for n in ("hfa_append", "hfa_scores", "hfa_list", "hfa_topk",
                                                     "hfa_topk_final", "hfa_index_q", "hfa_latent_kv", "hfa_gate"))
        self.k_tier = mod.get_kernel("hfa_tier_table")
        self.k_gscores = mod.get_kernel("hfa_group_scores")
        self.k_gscores16 = mod.get_kernel("hfa_group_scores16")
        self.slice = 8192          # columns per block of the first level of a long row
        # candidate blocks from which the scores are one torch GEMM instead of hfa_scores (B200: the kernel takes
        # 14 / 25 / 83 us of device time at 1500 / 32768 / 131072 blocks, the GEMM path 16 / 17 / 40 us)
        self.scores_torch_from = 12288
        self._launch, self._Cfg = launch, LaunchConfig
        self._streams: dict = {}
        self._cfgs: dict = {}
        self.cfg_list = LaunchConfig(grid=1, block=1024)
        self.i32, self.f32, self.i64 = np.int32, np.float32, np.int64

    def stream(self):
        ts = torch.cuda.current_stream(self.device)
        s = self._streams.get(ts.cuda_stream)
        if s is None:
            s = self._streams[ts.cuda_stream] = self._dev.create_stream(ts)
        return s

    def cfg(self, grid: int, block: int):
        c = self._cfgs.get((grid, block))
        if c is None:
            c = self._cfgs[(grid, block)] = self._Cfg(grid=grid, block=block)
        return c


def f32_table(cos_sin_cache: torch.Tensor) -> torch.Tensor:
    t = F32_TABLES.get(id(cos_sin_cache))
    if t is None:
        t = F32_TABLES[id(cos_sin_cache)] = cos_sin_cache.float().contiguous()
    return t


def _pos_ptr(positions: torch.Tensor):
    """Pointer to the int64 positions of the tokens (row 0 of an MRoPE [3, T] tensor: text only), or None."""
    pos = positions[0] if positions.ndim == 2 else positions
    if pos.dtype != torch.int64 or pos.stride(-1) != 1:
        return None
    return pos.data_ptr()


def index_q(F: Fused, pq: torch.Tensor, positions, w1, eps: float, cs32, hi: int, d: int):
    """Captured part: pq (T, hi * d) bf16 with contiguous rows -> index queries (T, hi, d) fp32, or None when the
    inputs are not in the layout the kernel reads."""
    pp = _pos_ptr(positions)
    if pp is None or pq.dtype != torch.bfloat16 or pq.stride(-1) != 1 or d > 256:
        return None
    T = pq.shape[0]
    out = torch.empty(T, hi, d, dtype=torch.float32, device=pq.device)
    F._launch(F.stream(), F.cfg(T * hi, (d + 31) // 32 * 32), F.k_index_q, pq.data_ptr(), F.i64(pq.stride(0)),
              F.i32(hi), F.i32(d), w1.data_ptr(), F.f32(eps), cs32.data_ptr(), F.i32(cs32.shape[1]), pp, out.data_ptr())
    return out


def latent_kv(F: Fused, k: torch.Tensor, v: torch.Tensor, positions, kw1, eps: float, lat, cs32, hkv: int, D: int):
    """Captured part: k, v (T, hkv * D) bf16 with contiguous rows, lat [hkv, 2D, 2D] fp32 -> (k2, v2) (T, hkv, D)
    bf16: the MLA latent applied to [RMSNorm(k) | v], RoPE on k2.  None when the layout does not fit."""
    pp = _pos_ptr(positions)
    if pp is None or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or k.stride(-1) != 1 \
            or v.stride(-1) != 1 or 2 * D > 1024 or (2 * D) % 4 or not lat.is_contiguous():
        return None
    T = k.shape[0]
    ko = torch.empty(T, hkv, D, dtype=torch.bfloat16, device=k.device)
    vo = torch.empty(T, hkv, D, dtype=torch.bfloat16, device=k.device)
    F._launch(F.stream(), F.cfg(T * hkv, 2 * D), F.k_latent, k.data_ptr(), F.i64(k.stride(0)), v.data_ptr(),
              F.i64(v.stride(0)), F.i32(hkv), F.i32(D), kw1.data_ptr(), F.f32(eps), lat.data_ptr(), cs32.data_ptr(),
              F.i32(cs32.shape[1]), pp, ko.data_ptr(), vo.data_ptr())
    return ko, vo


def gate_out(F: Fused, out32: torch.Tensor, gate: torch.Tensor):
    """Captured part: bf16(out32 * sigmoid(gate)), same shape as out32; None when the layout does not fit."""
    if out32.dtype != torch.float32 or gate.dtype != torch.bfloat16 or not gate.is_contiguous() \
            or gate.numel() != out32.numel():
        return None
    n = out32.numel()
    o16 = torch.empty(out32.shape, dtype=torch.bfloat16, device=out32.device)
    F._launch(F.stream(), F.cfg(-(-n // 256), 256), F.k_gate, out32.data_ptr(), gate.data_ptr(), o16.data_ptr(), F.i64(n))
    return o16


def usable(P: C.LayerParams, k, key, qi, clg) -> bool:
    return (P.fused is not None and P.backend is not None and P.store_dtype == torch.bfloat16
            and k.dtype == torch.bfloat16 and key.dtype == torch.bfloat16 and qi.dtype == torch.float32
            and P.head_dim <= 1024 and key.shape[-1] <= 1024
            and qi.shape[1] <= 8 and qi.shape[2] <= 256 and P.cfg.top_blocks <= 2048 and 2 * P.cfg.block <= 16
            and (clg is None or clg.dtype == torch.float32))


def _row(x: torch.Tensor, i: int) -> int:
    return x.data_ptr() + i * x.stride(0) * x.element_size()


def _tmpl(P: C.LayerParams, dev, d: int):
    t = P._tmpl.get("fused")
    if t is None:
        nc = P.cfg.top_blocks if P.nc else 8
        t = P._tmpl["fused"] = dict(
            both=torch.full((1, P.split + nc), -1, dtype=torch.int32, device=dev),
            end=torch.zeros(1, dtype=torch.int32, device=dev),
            w1=(1.0 + P.k_ln_weight.float()).contiguous(),
            cs=f32_table(P.cos_sin_cache),
            obias=(P.overlap_bias.float().contiguous() if P.overlap_bias is not None
                   else torch.zeros(2, P.n_kv, device=dev)),
            sc=None, len=torch.zeros(1, dtype=torch.int32, device=dev),
            top=torch.empty(1, P.cfg.top_blocks, dtype=torch.int32, device=dev),
            ws=torch.empty(1 << 20, dtype=torch.uint8, device=dev),
        )
        t["sel"] = (None, (t["both"], t["end"], P.split), None)
    return t


def topk_row(F: Fused, stream, tm: dict, sc: torch.Tensor, lo: int, hi: int, k: int) -> None:
    """Exact top-k of sc[0, lo:hi) into tm["top"] ([1, k] int32 absolute ids): one launch, or two levels (the
    top-k of every slice of `F.slice` columns, then the top-k of those) for long rows."""
    i32 = F.i32
    n = hi - lo
    if n <= 2 * F.slice:
        F._launch(stream, F.cfg_list, F.k_topk, sc.data_ptr(), F.i64(0), i32(lo), 0, i32(hi), i32(k),
                  tm["top"].data_ptr(), i32(0))
        return
    g = -(-n // F.slice)
    cand = tm.get("cand")
    if cand is None or cand.shape[0] < g * k:
        cand = tm["cand"] = torch.empty((g + max(g // 2, 8)) * k, dtype=torch.int32, device=sc.device)
    F._launch(stream, F.cfg(g, 1024), F.k_topk, sc.data_ptr(), F.i64(0), i32(lo), 0, i32(hi), i32(k), cand.data_ptr(),
              i32(F.slice))
    F._launch(stream, F.cfg_list, F.k_topk_final, cand.data_ptr(), i32(g * k), sc.data_ptr(), i32(k),
              tm["top"].data_ptr())


def tier_launch_one(P: C.LayerParams, st: C.LayerCache, q, sel, out) -> None:
    """cache._launch for one query with the raw K / V host tier: the list comes to the host (the one
    synchronisation of the step), the rows older than the device window are gathered there into page-locked
    staging buffers and copied back, one kernel assembles the table in list-slot order and renumbers the list.
    The kernel then reads the same rows in the same slots as on the all-on-device cache."""
    F: Fused = P.fused
    tier = st.tier
    both, end, split = sel[1]
    L = both.shape[1]
    dev = q.device
    hkv, D = P.n_kv, P.head_dim
    tt = P._tmpl.get("tier")
    if tt is None:
        tt = P._tmpl["tier"] = dict(
            Kt=torch.empty(split, hkv, D, dtype=torch.bfloat16, device=dev),
            Vt=torch.empty(split, hkv, D, dtype=torch.bfloat16, device=dev),
            sK=torch.empty(split, hkv, D, dtype=torch.bfloat16, device=dev),
            sV=torch.empty(split, hkv, D, dtype=torch.bfloat16, device=dev),
            hp=torch.empty(split, dtype=torch.int32, device=dev),
            pK=torch.empty(split, hkv, D, dtype=torch.bfloat16, pin_memory=True),
            pV=torch.empty(split, hkv, D, dtype=torch.bfloat16, pin_memory=True),
            php=torch.empty(split, dtype=torch.int32, pin_memory=True),
            both2=torch.empty(1, L, dtype=torch.int32, device=dev))
        tt["php_np"] = tt["php"].numpy()
    ids = both[0, :split].cpu()                      # waits for the list: everything staged earlier has been copied
    idn = ids.numpy()
    host = (idn >= 0) & (idn < st.base)
    hidx = idn[host]
    nh = int(hidx.size)
    if nh:
        if int(hidx.max()) >= tier.host_n:
            tier.flush(st)
        hi = torch.from_numpy(hidx.astype(np.int64))
        torch.index_select(tier.HK, 0, hi, out=tt["pK"][:nh])
        torch.index_select(tier.HV, 0, hi, out=tt["pV"][:nh])
        hp = tt["php_np"]
        hp[host] = np.arange(nh, dtype=np.int32)
        tt["sK"][:nh].copy_(tt["pK"][:nh], non_blocking=True)
        tt["sV"][:nh].copy_(tt["pV"][:nh], non_blocking=True)
        tt["hp"].copy_(tt["php"], non_blocking=True)
    s = tier.stats
    s["launches"] += 1
    s["host_rows"] += nh
    s["dev_rows"] += int((idn >= st.base).sum())
    s["max_table"] = max(s["max_table"], split)
    rowlen = hkv * D
    off = st.base * rowlen * 2
    F._launch(F.stream(), F.cfg(L, min(256, rowlen // 2)), F.k_tier, both.data_ptr(), F.i32(split), F.i32(L),
              F.i64(st.base), st.K.data_ptr() - off, st.V.data_ptr() - off, tt["sK"].data_ptr(), tt["sV"].data_ptr(),
              tt["hp"].data_ptr(), F.i32(rowlen), tt["Kt"].data_ptr(), tt["Vt"].data_ptr(), tt["both2"].data_ptr())
    C._launch_tables(P, st, q, tt["Kt"], tt["Vt"], (None, (tt["both2"], end, split), None), out)


def attend_one(P: C.LayerParams, st: C.LayerCache, q, k, v, qi, key, clg, out, i: int) -> None:
    """Row i of the batch tensors is the next token of this request: append it and attend (cache.attend with
    T == 1).  k, v (T, Hkv, D) bf16 with contiguous rows; qi (T, hi, d) fp32; key (T, d) bf16; clg (T, 4 Hkv)
    fp32 or None; q, out (T, H, D)."""
    F: Fused = P.fused
    cfg, m = P.cfg, P.cfg.block
    kr, top_k = cfg.k_raw, cfg.top_blocks
    hkv, D, d = P.n_kv, P.head_dim, key.shape[-1]
    dev = k.device
    n, nb = st.n, st.nb
    tm = _tmpl(P, dev, d)
    prof = C.PROF is not None
    if prof:
        if C.PROF_SYNC:
            torch.cuda.synchronize()
        C._T[0] = C.time.perf_counter()
    # ---- capacities (host-side counters only) ----
    sd = P.store_dtype
    if st.tier is not None:                      # host tier: K / V hold the rows [base, n) only
        st.tier.make_room(st, 1, k, sd)
    elif st.K is None or st.K.shape[0] <= n:
        st.K = C._grow(st.K, n, n + 1, k, (hkv, D), sd, st.hint)
        st.V = C._grow(st.V, n, n + 1, k, (hkv, D), sd, st.hint)
    if P.hybrid and (st.CLG is None or st.CLG.shape[0] <= n):
        st.CLG = C._grow(st.CLG, n, n + 1, k, (4 * hkv,), torch.float32, st.hint)
    koff = st.base * hkv * D * 2                 # the kernel addresses rows absolutely: K[n], K[n - 1], ...
    if st.pend is None:
        st.pend = torch.empty(m, d, dtype=key.dtype, device=dev)
    r = n % m
    complete = r == m - 1
    if complete and (st.KB is None or st.KB.shape[0] <= nb):
        st.KB = C._grow(st.KB, nb, nb + 1, k, (d,), torch.float32, st.hint // m)
        if P.hybrid:
            st.KC = C._grow(st.KC, nb, nb + 1, k, (hkv, D), sd, st.hint // m)
            st.VC = C._grow(st.VC, nb, nb + 1, k, (hkv, D), sd, st.hint // m)
    stream = F.stream()
    i32, f32 = F.i32, F.f32
    hyb = P.hybrid
    R = P.cos_sin_cache.shape[1]
    F._launch(
        stream, F.cfg(2 * hkv, max(D, d)), F.k_append,
        st.K.data_ptr() - koff, st.V.data_ptr() - koff, _row(k, i), _row(v, i), F.i64(n), i32(hkv), i32(D),
        st.pend.data_ptr(), _row(key, i), i32(d), i32(m),
        st.KB.data_ptr() if st.KB is not None else 0, tm["w1"].data_ptr(), f32(P.k_ln_eps),
        tm["cs"].data_ptr() + (nb * m) * R * 4, i32(R),
        i32(1 if hyb else 0), st.CLG.data_ptr() if hyb else 0, _row(clg, i) if hyb else 0,
        st.KC.data_ptr() if hyb and st.KC is not None else 0, st.VC.data_ptr() if hyb and st.VC is not None else 0,
        tm["obias"].data_ptr(), i32(1 if cfg.overlap else 0))
    st.n = n + 1
    if complete:
        st.nb = nb + 1
    if prof:
        C._tick("append")
    P.stats["tokens"] += 1
    P.stats["one"] += 1
    # ---- the list of the query at position t = n ----
    t = n
    ws = max(0, (t + 1 - cfg.window) // m * m)
    lo, hi = cfg.sink // m, ws // m
    cnt = max(0, hi - lo)
    n_sink = min(cfg.sink, ws, t + 1)
    nwin = t - ws + 1
    n_raw = min(cnt, kr)
    n_cmp = min(cnt, top_k) - n_raw
    if n_cmp:
        end = P.split + n_cmp
    elif n_raw:
        end = P.split - m * (kr - n_raw)
    else:
        end = cfg.sink + nwin if nwin > 0 else n_sink
    P._tmpl["end_host"] = end
    both = tm["both"]
    L = both.shape[1]
    head = (both.data_ptr(), tm["end"].data_ptr(), i32(L), i32(P.split), i32(P.near), i32(cfg.sink), i32(m), i32(kr),
            i32(n_sink), F.i64(ws), i32(nwin))
    if cnt <= kr:                                  # every candidate is read raw, ascending: no scores
        F._launch(stream, F.cfg_list, F.k_list, *head, 0, i32(0), i32(lo), i32(cnt), 0, i32(1), i32(end))
    else:
        w = (hi + 3) // 4 * 4
        sc = tm["sc"]
        if sc is None or sc.shape[1] < w:
            cap = (w + max(w // 4, 4096) + 3) // 4 * 4
            sc = tm["sc"] = torch.full((1, cap), -math.inf, dtype=torch.float32, device=dev)
        hi_n, d_i = qi.shape[1], qi.shape[2]
        coop = cnt > top_k and P.topk == "coop"
        if cnt > F.scores_torch_from:              # long rows: one cuBLAS GEMM beats the kernel on the device
            torch.sum(torch.relu(st.KB[lo:hi] @ qi[i].T), 1, out=sc[0, lo:hi])
            if coop:
                tm["top"].fill_(-1)
                if tm.get("len_val") != hi:
                    tm["len"].fill_(hi)
                    tm["len_val"] = hi
        else:
            F._launch(stream, F.cfg(-(-cnt // 16), (d_i + 31) // 32 * 32), F.k_scores, st.KB.data_ptr(), _row(qi, i),
                      sc.data_ptr(), i32(lo), i32(hi), i32(hi_n), i32(d_i), tm["top"].data_ptr() if coop else 0,
                      i32(top_k if coop else 0), tm["len"].data_ptr() if coop else 0)
            if coop:
                tm["len_val"] = hi
        if cnt <= top_k:                           # all candidates are selected; the kernel ranks them
            F._launch(stream, F.cfg_list, F.k_list, *head, 0, i32(0), i32(lo), i32(cnt), sc.data_ptr(), i32(0), i32(end))
        elif coop:
            torch.ops._C.cooperative_topk(sc[:, :w], tm["len"], tm["top"], tm["ws"], top_k, w)
            F._launch(stream, F.cfg_list, F.k_list, *head, tm["top"].data_ptr(), i32(0), i32(0), i32(top_k),
                      sc.data_ptr(), i32(0), i32(end))
        elif P.topk != "torch":                    # "radix": exact top-k in one launch
            topk_row(F, stream, tm, sc, lo, hi, top_k)
            F._launch(stream, F.cfg_list, F.k_list, *head, tm["top"].data_ptr(), i32(0), i32(0), i32(top_k),
                      sc.data_ptr(), i32(1 if kr >= top_k else 0), i32(end))   # all raw: no ranking needed
        else:
            idx = sc[0, lo:hi].topk(top_k).indices                     # sorted by score, relative to lo
            tm["idx"] = idx
            F._launch(stream, F.cfg_list, F.k_list, *head, idx.data_ptr(), i32(1), i32(lo), i32(top_k), 0, i32(1),
                      i32(end))
    if prof:
        C._tick("list")
    C._launch(P, st, q[i:i + 1], tm["sel"], out[i:i + 1])
    if prof:
        C._tick("launch")
