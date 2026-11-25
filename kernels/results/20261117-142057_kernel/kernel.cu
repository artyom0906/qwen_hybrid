// Hybrid QSA+CSA attention, gathered forward.  Contract: hybrid_attn/sparse.py::gathered_attention.
//
//   O[b,h,t,:] = sum_j P[j] * Vsrc_j,   P = softmax_j( scale * Q[b,h,t,:] . Ksrc_j  (+ bias[h] for compressed slots) )
//   slots j:  raw_idx[b,t,0..Nr)  -> rows of K/V   [B,Hkv,T ,D]
//             cmp_idx[b,t,0..Nc)  -> rows of Kc/Vc [B,Hkv,NB,D]        index -1 = empty slot
//   query head h reads KV head h / (H/Hkv).  All tensors bf16, contiguous; bias fp32 [H]; output bf16 [B,H,Tq,D].
//
// tcgen05 port, step 4 (iteration 4): one CTA PAIR (cluster of 2 x 8 warps, tcgen05.mma.cta_group::2, M = 256)
// per (b, kv head, query); rank r = %cluster_ctarank, rank 0 issues every MMA, the commit is multicast to the
// mbarrier of both CTAs.  A pair tile is TP = 256 keys.
//   * score GEMM:  S^T[256 keys, 16 heads] = Ktile[256 x D] . Qtile[16 x D]^T.  CTA r gathers (cp.async, 16 B per
//     thread, zero-filled for empty slots) the keys [r*128, +128) of the tile into its own 128-key x D smem tile in
//     the 128B-swizzled K-major layout (per 64-column block a [128 rows x 128 B] array, 16 B chunk c of row r at
//     chunk c ^ (r & 7)); the B operand is split along N over the pair: CTA r stages the query heads [r*8, +8) as an
//     [8 x D] swizzled tile.  M = 256 = both CTAs' 128 keys, N = 16 (the 12 query heads of the KV head padded with
//     zero rows), K = D in 16-wide steps; CTA r receives S^T of ITS 128 keys x 16 heads in its tensor memory (16
//     columns per pair tile, all tiles of the query stay in tmem: N <= 7936 keys).  The softmax is exact and
//     two-pass: pass 1 reads each tile once (tcgen05.ld, thread = key) for the running per-head (max, sum) kept in
//     the registers of each key warp (online rescale per tile, shuffles only -- iteration 6: no block barrier and
//     no smem inside the per-head loop), merged over the key warps once after pass 1 and over the pair once over
//     DSMEM; pass 2 reads the tile again for P = exp(x - m).
//   * P @ V:  O^T[256 dims, 16 heads] = Vtile[256 keys x 256 dims]^T . P^T[16 x 256 keys]^T on the pair: CTA r
//     gathers the dims [r*128, +128) of ALL 256 keys of the tile (two 64-dim blocks of [256 keys x 128 B]); this is
//     the A operand read MN-major (transpose-A bit, LBO = 256 x 128 B between the 64-dim blocks, SBO = 1024 B per 8
//     keys), M = 256 = the full D over the pair, N = 16 heads, K = 256 keys in 16-key steps.  B = P^T split along N:
//     CTA r holds heads [r*8, +8) x 256 keys as a swizzled K-major [8][256] bf16 tile (double buffered); each CTA
//     computes P for its own keys and all 16 heads from its tmem and writes the other 8 heads straight into the
//     peer's tile (st.shared::cluster).  O^T accumulates in tmem (16 columns after the S tiles) over all tiles; CTA r
//     drains dims [r*128, +128) once at the end (tcgen05.ld, thread = dim), 1/l applied there in fp32.
//   * gathers (iteration 7): TMA `cp.async.bulk.tensor.2d ... tile::gather4` -- one op = 4 slot rows x 64 columns
//     (512 B) of a 2D [rows x D] tensor map (k, kc, v, vc; box {64, 1}, hardware 128B swizzle = the `swz` layout,
//     row -1 = out of bounds = zero fill), 128 ops per 64 KB tile issued one per thread by the warps KW..7, completed
//     on a per-buffer mbarrier (`full[2]`, expect_tx = ops x 512 B).  The slot index vector in smem holds the GLOBAL
//     row of each slot (-1 = empty).  The one 4-row group that straddles Nr (raw | compressed rows) is copied by
//     cp.async (same threads, waited right away).
//   * pipeline (iteration 8): ring of 3 K/V tile buffers (tile s of the K-then-V sequence -> buffer s % 3, two
//     tiles in flight), the MMAs issued by thread NT/2 of rank 0 (warp 4, not a key warp) OFF the critical path:
//     pass 1 issues the score MMA of tile i+1 right after the cluster barrier for tile i+1 and only then waits for
//     and softmaxes tile i; pass 2 computes P^T of tile i before waiting for the P.V MMA of tile i-1.  "MMA done"
//     = two mbarriers per CTA (commit c -> mbar[c & 1], parity (c >> 1) & 1, multicast commit), so a wait can never
//     observe two completed phases.
//   * persistent (iteration 9): the grid is the number of co-resident clusters (cudaOccupancyMaxActiveClusters, host
//     cached); cluster c loops over the queries c, c + nclusters, ...  The K-then-V tile sequence of all queries of
//     the cluster is ONE stream: stream tile g -> ring buffer g % NBUF / full[g % NBUF] parity (g / NBUF) & 1,
//     commit g -> mbar[g & 1] parity (g >> 1) & 1.  Prefetch of the next query: its slot index vector (second smem
//     copy) by warps 4..7 during the softmax of tile 0, its Q tile (cp.async) at the top of pass 2 (every score MMA
//     done), its first K tiles in the pass-2 issue slots that have no V tile left (the stream just continues); tmem
//     allocated and the mbarriers initialised once per CTA.
//   * synchronisation: one cluster barrier per tile before the MMA (both gathers landed, P tiles complete), cluster
//     barriers around the (m, l) merge and before the first MMA of a query; the query's slot indices are loaded
//     into smem once.
//   * sm_120 build (local correctness run only, RTX 5090): the same cluster kernel with the score GEMM replaced by a
//     plain dot product (K row from gmem, Q rows from the local / peer Q tile over DSMEM, exactly the rows the pair
//     MMA would read) and P @ V by a plain loop over the local V tile and the local / peer P^T tiles; no tcgen05.
// Entry point `hfa_fwd` (signature fixed).  Returns -1 for H/Hkv > 16, -2 for D not in {128, 256} (sm_100a build;
// 64 .. 256 step 64 for sm_120), -3 for more than 7936 slots per query.
#include <cuda.h>          // CUtensorMap (host: encoded through the driver entry point, no -lcuda)
#include <cudaTypedefs.h>  // PFN_cuTensorMapEncodeTiled
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef __nv_bfloat16 bf16;

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define HFA_TCGEN05 1  // device pass for sm_100a
#else
#define HFA_TCGEN05 0
#endif
#if defined(__CUDA_ARCH_LIST__) && (__CUDA_ARCH_LIST__ == 1000)
#define HFA_SM100 1    // host and device passes of the sm_100a build (one -gencode, see build.sh)
#else
#define HFA_SM100 0
#endif

struct Args {
    const bf16 *q, *k, *v, *kc, *vc;
    const int *raw_idx, *cmp_idx;
    const float *bias;
    bf16 *out;
    float scale;
    int B, H, Hkv, T, Tq, NB, D, Nr, Nc;
};

#define NT 256          // threads per CTA: 8 warps; warps 0..KW-1 own the TK key lanes of a tile
#if HFA_SM100
#define TK 128          // keys per CTA per pair tile (= MMA M / 2)
#else
#define TK 32           // sm_120 correctness build: 99 KB smem per block -> quarter tiles, 3 buffers (no MMA there)
#endif
#define NBUF 3          // K/V tile ring: tile s -> buffer s % NBUF, two tiles in flight
#define TP (2 * TK)     // keys per pair tile
#define KW (TK / 32)    // key warps
#define NH 16           // head columns = MMA N (rep <= 16, zero padded)
#define QR (NH / 2)     // Q / P^T rows per CTA: the B operand is split along N over the pair
#define DMAX 256
#define DH (DMAX / 2)   // output dims per CTA in P @ V (M = 256 over the pair)
#define TMEM_COLS 512   // tmem columns: (512 - NH O^T columns) / NH S tiles = 31 pair tiles = 7936 keys per query
#define TILE_BYTES (TK * DMAX * 2)  // K tile [TK x D] (D <= DMAX) and V tile [TP x DH] are both <= this

// ------------------------------------------------------------------ PTX helpers (ported from examples/b200_tcgen05)
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, int bytes) {  // bytes = 16 or 0 (zero fill)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// byte offset of 16-byte chunk `ch` (0 .. D/8) of row `r` in a swizzled tile of `rows` rows
__device__ __forceinline__ uint32_t swz(int r, int ch, int rows) {
    return (uint32_t)((ch >> 3) * rows * 128 + r * 128 + (((ch & 7) ^ (r & 7)) << 4));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- cluster (CTA pair) helpers
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void cluster_sync() {  // all threads of both CTAs; release / acquire at cluster scope
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t local, uint32_t rank) {  // shared::cta -> shared::cluster of `rank`
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
    return r;
}
__device__ __forceinline__ void st_cluster_b16(uint32_t caddr, bf16 v) {
    asm volatile("st.shared::cluster.b16 [%0], %1;" ::"r"(caddr), "h"(*(const unsigned short *)&v) : "memory");
}
__device__ __forceinline__ void st_cluster_f32(uint32_t caddr, float v) {
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(caddr), "f"(v) : "memory");
}
__device__ __forceinline__ bf16 ld_cluster_b16(uint32_t caddr) {
    unsigned short v;
    asm volatile("ld.shared::cluster.b16 %0, [%1];" : "=h"(v) : "r"(caddr) : "memory");
    return *(const bf16 *)&v;
}
__device__ __forceinline__ uint4 ld_cluster_b128(uint32_t caddr) {
    uint4 v;
    asm volatile("ld.shared::cluster.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(caddr) : "memory");
    return v;
}
// generic-proxy smem writes (cp.async data, P^T stores, local and remote) -> visible to the async proxy (MMA)
__device__ __forceinline__ void fence_async_proxy() { asm volatile("fence.proxy.async.shared::cluster;" ::: "memory"); }

__device__ __forceinline__ void mbar_init(uint32_t addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, int parity) {  // arrivals may come from the peer's commit
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}" ::"r"(addr),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t bytes) {  // the one arrival + the tx count
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(bytes) : "memory");
}
// TMA gather: rows r0..r3 (global row index of the 2D map, -1 = out of bounds -> zeros) x 64 columns from `x` ->
// 4 x 128 B at dst (swizzled by the hardware from the smem address bits, dst 512 B aligned), completes on mbar
__device__ __forceinline__ void tma_gather4(uint32_t dst, const void *map, uint32_t mbar, int x, int r0, int r1, int r2, int r3) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::"r"(dst),
        "l"(map), "r"(x), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar)
        : "memory");
}

#if HFA_TCGEN05
__device__ __forceinline__ void mma_pair(uint32_t tmem_d, uint64_t ad, uint64_t bd, uint32_t idesc, int acc) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}" ::"r"(tmem_d),
        "l"(ad), "l"(bd), "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void commit_pair(uint32_t mbar) {  // MMA done -> the mbarrier of BOTH CTAs (same offset)
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;" ::"r"(mbar),
                 "h"((unsigned short)3)
                 : "memory");
}
// one pair key tile:  tmem[128 lanes x 16 cols per CTA] = Ktile[256 x D] . Qtile[16 x D]^T, M = 256 over the pair,
// both operands smem (same offsets in both CTAs), 128B swizzle, K-major; 8-row groups 1024 B apart (SBO), K advanced
// 32 B per 16-element step inside the 128 B atom, 64-column blocks TK * 128 B (K) / QR * 128 B (Q) apart.
__device__ __forceinline__ void mma_tile(uint32_t kbuf, uint32_t qbuf, uint32_t tmem_d, int D) {
    static_assert(TK == 128 && KW == 4, "tcgen05 path: M = 256 keys per pair tile, lanes 0..127 = warps 0..3");
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(TP >> 4) << 24);
    const uint64_t dbase = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    for (int kb = 0; kb < D / 64; ++kb) {
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) {
            const uint64_t ad = dbase | ((kbuf + kb * TK * 128 + k2 * 32) >> 4);
            const uint64_t bd = dbase | ((qbuf + kb * QR * 128 + k2 * 32) >> 4);
            mma_pair(tmem_d, ad, bd, idesc, (kb | k2) != 0);
        }
    }
}
// one pair key tile of P @ V:  tmem[128 dims x 16 heads per CTA] (+)= Vtile[256 keys x 256 dims]^T . P^T[16 x 256]^T.
// A = the V tile read MN-major (transpose-A bit): per CTA two 64-dim blocks of [TP keys x 128 B], so LBO (next
// 64-dim block) = TP * 128 B and SBO (next 8 keys) = 1024 B; a 16-key K step is 16 rows = 2048 B.  B = P^T [QR][TP]
// per CTA, K-major like the Q tile: 64-key blocks QR * 128 B apart, 16-key step = 32 B.
__device__ __forceinline__ void mma_pv(uint32_t vbuf, uint32_t pbuf, uint32_t tmem_d, int accumulate) {
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (1u << 15) | ((uint32_t)(NH >> 3) << 17) | ((uint32_t)(DMAX >> 4) << 24);
    const uint64_t adesc = ((uint64_t)((TP * 128) >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
    const uint64_t bdesc = ((uint64_t)(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
#pragma unroll
    for (int ks = 0; ks < TP / 16; ++ks) {
        const uint64_t ad = adesc | ((vbuf + ks * 16 * 128) >> 4);
        const uint64_t bd = bdesc | ((pbuf + (ks >> 2) * QR * 128 + (ks & 3) * 32) >> 4);
        mma_pair(tmem_d, ad, bd, idesc, accumulate | (ks != 0));
    }
}
__device__ __forceinline__ void tmem_ld16(uint32_t taddr, float *x) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
        : "=f"(x[0]), "=f"(x[1]), "=f"(x[2]), "=f"(x[3]), "=f"(x[4]), "=f"(x[5]), "=f"(x[6]), "=f"(x[7]), "=f"(x[8]),
          "=f"(x[9]), "=f"(x[10]), "=f"(x[11]), "=f"(x[12]), "=f"(x[13]), "=f"(x[14]), "=f"(x[15])
        : "r"(taddr));
}
#endif

// ------------------------------------------------------------------ kernel
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT, 1)
    hfa_fwd_v1(Args a, const __grid_constant__ CUtensorMap tk, const __grid_constant__ CUtensorMap tkc,
               const __grid_constant__ CUtensorMap tv, const __grid_constant__ CUtensorMap tvc) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char *smem = (unsigned char *)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);  // swizzle atoms
    const int D = a.D, rep = a.H / a.Hkv, N = a.Nr + a.Nc, nt = (N + TP - 1) / TP;  // nt = pair tiles per query
    unsigned char *qs = smem + NBUF * TILE_BYTES;  // K/V tile ring [NBUF x TILE_BYTES], then the Q tile [QR x D]
    unsigned char *ps0 = qs + QR * DMAX * 2, *ps1 = ps0 + QR * TP * 2;  // P^T bf16 [QR][TP] tiles, swizzled K-major
    float *red = (float *)(ps1 + QR * TP * 2);  // [2 * KW][NH]  per-warp (max, sum), merged once after pass 1
    float *mrow = red + 2 * KW * NH;           // [NH]      max per head of this CTA (then of the pair)
    float *lrow = mrow + NH;                   // [NH]      sum per head of this CTA (then 1 / pair sum)
    float *xm = lrow + NH, *xl = xm + NH;      // [NH] x 2  the peer's (max, sum), written by the peer over DSMEM
    uint64_t *mbar = (uint64_t *)(xl + NH);    // [2]  MMA done: commit g -> mbar[g & 1], parity (g >> 1) & 1
    uint64_t *full = mbar + 2;                 // [NBUF]  stream tile g landed (TMA complete_tx) -> full[g % NBUF], parity (g / NBUF) & 1
    uint32_t *tmem_slot = (uint32_t *)(full + NBUF);
    int *sidx = (int *)(tmem_slot + 2);        // [2][N]  global K/V (Kc/Vc) row of each slot, -1 = empty; query qn -> copy qn & 1
    auto kvbuf = [&](int g) -> unsigned char * { return smem + (g % NBUF) * TILE_BYTES; };
    auto wait_full = [&](int g) { mbar_wait(smem_u32(full + g % NBUF), (g / NBUF) & 1); };
    auto wait_mma = [&](int g) { mbar_wait(smem_u32(mbar + (g & 1)), (g >> 1) & 1); };

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t rank = cluster_rank(), peer = rank ^ 1u;  // cluster = blocks (2c, 2c + 1)
    const bool issuer = rank == 0 && tid == NT / 2;         // issues every MMA + commit: warp 4, off the softmax path
    const int Q = a.B * a.Hkv * a.Tq, ncl = (int)(gridDim.x >> 1), cl = (int)(blockIdx.x >> 1);  // queries cl, cl + ncl, ...
    const int cpr = D >> 3;                                   // 16-byte chunks per row
    const int cps = cpr == 32 ? 5 : cpr == 16 ? 4 : cpr == 24 ? 0 : 3;  // log2(cpr), 0 = use division
    const int d0 = (int)rank * DH;                            // first output dim of this CTA
    const int gs = (a.Nr & 3) ? (a.Nr >> 2) : -1;             // the 4-slot group straddling Nr (raw | compressed)

    auto slot_row = [&](const int *sx, int j) -> int { return j < N ? sx[j] : -1; };
    // K tile i of a query (keys [i*TP + rank*TK, +TK), all D columns, [TK x D] swizzled K-major -> buffer g % NBUF of
    // stream tile g) as (TK/4) x (D/64) TMA gather4 ops on full[g % NBUF]; threads tid >= NT/2 only (one op each at
    // TK = 128, D = 256); the straddling group (raw and compressed rows in one op) goes by cp.async, waited here.
    auto issue_k = [&](const int *sx, int i, int g) {
        const int u = tid - NT / 2;
        const uint32_t base = smem_u32(kvbuf(g)), fb = smem_u32(full + g % NBUF);
        const int j0 = i * TP + (int)rank * TK, nblk = D >> 6, ng = TK / 4, nops = ng * nblk;
        const bool strad = gs >= (j0 >> 2) && gs < ((j0 + TK) >> 2);
        if (u == 0) mbar_expect_tx(fb, (uint32_t)(nops - (strad ? nblk : 0)) * 512u);
        for (int op = u; op < nops; op += NT / 2) {
            const int gq = op % ng, kb = op / ng, jg = j0 + 4 * gq;
            if ((jg >> 2) == gs) continue;
            tma_gather4(base + kb * TK * 128 + gq * 512, jg < a.Nr ? (const void *)&tk : (const void *)&tkc, fb, kb * 64,
                        slot_row(sx, jg), slot_row(sx, jg + 1), slot_row(sx, jg + 2), slot_row(sx, jg + 3));
        }
        if (strad) {
            const int rl = 4 * (gs - (j0 >> 2));  // local row of the group's first slot
            for (int c = u; c < 4 * cpr; c += NT / 2) {
                const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr, j = 4 * gs + r, row = slot_row(sx, j);
                const bf16 *src = a.k;
                if (row >= 0) src = (j < a.Nr ? a.k : a.kc) + (size_t)row * D + ch * 8;
                cp_async16(base + swz(rl + r, ch, TK), src, row >= 0 ? 16 : 0);
            }
            cp_async_commit();
            cp_async_wait<0>();
        }
    };
    // V tile i of a query (keys [i*TP, +TP), dims [d0, +DH), two 64-dim blocks of [TP x 128 B] swizzled -> buffer
    // g % NBUF of stream tile g): (TP/4) x 2 gather4 ops (a column block at or beyond D is out of bounds = zeros)
    auto issue_v = [&](const int *sx, int i, int g) {
        const int u = tid - NT / 2;
        const uint32_t base = smem_u32(kvbuf(g)), fb = smem_u32(full + g % NBUF);
        const int j0 = i * TP, ng = TP / 4, nops = ng * 2;
        const bool strad = gs >= (j0 >> 2) && gs < ((j0 + TP) >> 2);
        if (u == 0) mbar_expect_tx(fb, (uint32_t)(nops - (strad ? 2 : 0)) * 512u);
        for (int op = u; op < nops; op += NT / 2) {
            const int gq = op % ng, kb = op / ng, jg = j0 + 4 * gq;
            if ((jg >> 2) == gs) continue;
            tma_gather4(base + kb * TP * 128 + gq * 512, jg < a.Nr ? (const void *)&tv : (const void *)&tvc, fb, d0 + kb * 64,
                        slot_row(sx, jg), slot_row(sx, jg + 1), slot_row(sx, jg + 2), slot_row(sx, jg + 3));
        }
        if (strad) {
            const int rl = 4 * (gs - (j0 >> 2));
            for (int c = u; c < 4 * (DH / 8); c += NT / 2) {
                const int r = c >> 4, ch = c & 15, j = 4 * gs + r, dd = d0 + ch * 8;
                const int row = dd < D ? slot_row(sx, j) : -1;
                const bf16 *src = a.v;
                if (row >= 0) src = (j < a.Nr ? a.v : a.vc) + (size_t)row * D + dd;
                cp_async16(base + swz(rl + r, ch, TP), src, row >= 0 ? 16 : 0);
            }
            cp_async_commit();
            cp_async_wait<0>();
        }
    };
    // query qi -> (t, g, b) and the first row of Q / out of query head 0 of KV head g (head r: + r*Tq*D)
    auto qcoord = [&](int qi, int &t, int &g, int &b) {
        t = qi % a.Tq;
        g = (qi / a.Tq) % a.Hkv;
        b = qi / (a.Tq * a.Hkv);
    };
    // slot index vector of query qi -> sx (threads t0, t0 + step, ...): global row of the 2D K/V (Kc/Vc) maps
    auto load_sidx = [&](int qi, int *sx, int t0, int step) {
        int t, g, b;
        qcoord(qi, t, g, b);
        const int *ri = a.raw_idx + ((size_t)b * a.Tq + t) * a.Nr, *ci = a.cmp_idx + ((size_t)b * a.Tq + t) * a.Nc;
        const int rowk = (b * a.Hkv + g) * a.T, rowc = (b * a.Hkv + g) * a.NB;
        for (int j = t0; j < N; j += step) {
            const int idx = j < a.Nr ? ri[j] : ci[j - a.Nr];
            sx[j] = idx < 0 ? -1 : (j < a.Nr ? rowk : rowc) + idx;
        }
    };
    // Q tile of query qi (heads rank*QR .. +QR, rows >= rep zero) by cp.async of all threads, committed as one group
    auto load_q = [&](int qi) {
        int t, g, b;
        qcoord(qi, t, g, b);
        const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D;
        const uint32_t base = smem_u32(qs);
        for (int c = tid; c < QR * cpr; c += NT) {
            const int r = cps ? c >> cps : c / cpr, ch = c - r * cpr, h = (int)rank * QR + r;
            const bf16 *src = a.q;
            int bytes = 0;
            if (h < rep) { src = a.q + qrow0 + (size_t)h * a.Tq * D + ch * 8; bytes = 16; }
            cp_async16(base + swz(r, ch, QR), src, bytes);
        }
        cp_async_commit();
    };

    // ---- once per CTA: first query's Q tile and slot indices, barriers, tmem
    if (cl >= Q) return;  // (grid <= 2 Q by construction)
    load_q(cl);
    load_sidx(cl, sidx, tid, NT);
    if (tid == 0) {
        mbar_init(smem_u32(mbar), 1);
        mbar_init(smem_u32(mbar + 1), 1);
#pragma unroll
        for (int b = 0; b < NBUF; ++b) mbar_init(smem_u32(full + b), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    uint32_t tmem_base = 0;
#if HFA_TCGEN05
    const uint32_t tmem_o = NH * nt;  // O^T columns follow the S tiles
    if (warp == 0) {  // both CTAs of the pair allocate (cta_group::2), the whole tmem: base 0 in both
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_u32(tmem_slot)), "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    }
#endif
    __syncthreads();  // sidx, the barriers and the tmem address visible to every thread before the first gather
#if HFA_TCGEN05
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_base = *(volatile uint32_t *)tmem_slot;
#endif
#if !HFA_TCGEN05
    const uint32_t qs_peer = mapa(smem_u32(qs), peer);
#endif
    const uint32_t ps0_peer = mapa(smem_u32(ps0), peer), ps1_peer = mapa(smem_u32(ps1), peer);
    const int dd = tid;  // local output dim (tid < DH), global dim d0 + dd

    int g0 = 0;   // stream number of K tile 0 of the current query (+= 2 nt per query)
    int nxt = 0;  // next stream tile to issue (threads tid >= NT/2)
    for (int qn = 0, qi = cl; qi < Q; ++qn, qi += ncl) {
        const int *sx = sidx + (qn & 1) * N;  // this query's slot rows
        int *sxn = sidx + ((qn + 1) & 1) * N;  // the next query's (prefetched in pass 1)
        const bool has_next = qi + ncl < Q;
        const int gend = g0 + 2 * nt;  // stream tiles of this query: [g0, gend); next query's K tiles follow
        // issue stream tiles nxt .. min(upto, limit - 1); a tile may be issued once the MMA of tile g - NBUF was
        // waited by every thread (its buffer is free): at the top of pass-1 iteration i (MMA i-1 waited) up to i+2,
        // in pass 2 after the wait for P.V MMA s-1 up to s+2, at setup up to g0+2 (the previous query is done)
        auto pump = [&](int upto, int limit) {
            for (; nxt <= upto && nxt < limit; ++nxt) {
                const int l = nxt - g0;
                if (l < nt) issue_k(sx, l, nxt);
                else if (l < 2 * nt) issue_v(sx, l - nt, nxt);
                else issue_k(sxn, l - 2 * nt, nxt);
            }
        };
        int t, g, b;
        qcoord(qi, t, g, b);
        const size_t qrow0 = (((size_t)b * a.H + (size_t)g * rep) * a.Tq + t) * (size_t)D;  // head r: + r*Tq*D

        // ---- setup: K tiles up to g0+2 in flight, Q tile landed, first score MMA
        if (tid >= NT / 2) pump(g0 + 2, gend);
        cp_async_wait<0>();   // Q tile of this query landed (issued in the previous pass 2 / before the loop)
        wait_full(g0);        // K tile 0 of this CTA landed
        fence_async_proxy();  // (the straddling group's cp.async data, the Q tile)
        cluster_sync();  // K tile 0 and the Q tile landed in both CTAs before the first MMA; previous query done in both
#if HFA_TCGEN05
        if (issuer) {  // score MMA of tile 0 (commit g0)
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mma_tile(smem_u32(kvbuf(g0)), smem_u32(qs), tmem_base, D);
            commit_pair(smem_u32(mbar + (g0 & 1)));
        }
#endif

        float bh[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) bh[h] = h < rep ? a.bias[g * rep + h] : 0.f;

#if !HFA_TCGEN05
        // plain-CUDA stand-in for the score GEMM (sm_120 correctness build): K row from gmem, Q row h from the Q tile
        // of CTA h / QR (local, or the peer's over DSMEM) -- the rows the pair MMA reads
        auto score_plain = [&](int j, bool valid, float *x) {
#pragma unroll
            for (int h = 0; h < NH; ++h) x[h] = 0.f;
            if (!valid) return;
            const bf16 *krow = (j < a.Nr ? a.k : a.kc) + (size_t)sx[j] * D;
            for (int ch = 0; ch < cpr; ++ch) {
                const uint4 kk = *(const uint4 *)(krow + ch * 8);
                const bf16 *kp = (const bf16 *)&kk;
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const uint32_t off = swz(h & (QR - 1), ch, QR);
                    const uint4 qq = (h / QR) == (int)rank ? *(const uint4 *)(qs + off) : ld_cluster_b128(qs_peer + off);
                    const bf16 *qp = (const bf16 *)&qq;
#pragma unroll
                    for (int e = 0; e < 8; ++e) x[h] += __bfloat162float(qp[e]) * __bfloat162float(kp[e]);
                }
            }
        };
#endif

        // ---- pass 1: score tiles into tmem; running (max, sum) per head over this CTA's keys kept per key warp in
        // registers (online rescale per tile, warp shuffles only, no block barrier per tile), merged once at the end
        float x[NH], mw[NH], lw[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) { mw[h] = -INFINITY; lw[h] = 0.f; }
        for (int i = 0; i < nt; ++i) {
            // buffer of stream tile g0+i+2 = that of tile g0+i-1, read by the score MMA of tile i-1, waited by every
            // thread (of both CTAs: one MMA, multicast commit) in iteration i-1 (i = 0: the previous query is done)
            if (tid >= NT / 2) pump(g0 + i + 2, gend);
            if (i + 1 < nt) {  // score MMA of tile i+1 issued BEFORE the softmax of tile i: issue + execution overlap it
                wait_full(g0 + i + 1);
                fence_async_proxy();
                cluster_sync();  // K tile i+1 of both CTAs landed (the MMA reads the peer's smem too)
#if HFA_TCGEN05
                if (issuer) {
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    mma_tile(smem_u32(kvbuf(g0 + i + 1)), smem_u32(qs), tmem_base + NH * (i + 1), D);
                    commit_pair(smem_u32(mbar + ((g0 + i + 1) & 1)));
                }
#endif
            }
            const int j = i * TP + (int)rank * TK + tid;
            const bool valid = warp < KW && j < N && sx[j] >= 0;
#if HFA_TCGEN05
            wait_mma(g0 + i);  // score MMA of tile i (commit g0+i) done
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
            if (warp < KW) score_plain(j, valid, x);
#endif
            if (warp < KW) {
                const float bb = j >= a.Nr ? 1.f : 0.f;
#pragma unroll
                for (int h = 0; h < NH; ++h) x[h] = valid ? x[h] * a.scale + bb * bh[h] : -INFINITY;
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const float mn = fmaxf(mw[h], warp_max(x[h]));  // -inf only while every key of the warp was empty
                    const float alpha = (mn == -INFINITY) ? 0.f : __expf(mw[h] - mn);
                    const float p = valid ? __expf(x[h] - mn) : 0.f;
                    lw[h] = lw[h] * alpha + warp_sum(p);
                    mw[h] = mn;
                }
            } else if (i == 0 && has_next) {
                // warps KW..7 (idle during the softmax of tile 0): the next query's slot rows into the other copy;
                // visible to the issuing threads at the __syncthreads after pass 1, first used in pass 2
                load_sidx(qi + ncl, sxn, tid - KW * 32, NT - KW * 32);
            }
        }
        // V tiles 0 and 1 (stream g0+nt, g0+nt+1) in flight before the merge (unless pass 1 issued them already):
        // their buffers were read by score MMAs only, and every score MMA is done (the last one waited above)
        if (tid >= NT / 2) pump(g0 + nt + 1, gend);
        if (warp < KW && lane == 0) {
#pragma unroll
            for (int h = 0; h < NH; ++h) { red[warp * NH + h] = mw[h]; red[(KW + warp) * NH + h] = lw[h]; }
        }
        __syncthreads();  // per-warp (max, sum) in red; the next query's sidx copy complete
        if (tid < NH) {   // merge the KW key warps -> (mrow, lrow) of this CTA
            float m = red[tid];
#pragma unroll
            for (int w = 1; w < KW; ++w) m = fmaxf(m, red[w * NH + tid]);
            float l = 0.f;
#pragma unroll
            for (int w = 0; w < KW; ++w) {
                const float mwv = red[w * NH + tid];
                l += (mwv == -INFINITY) ? 0.f : red[(KW + w) * NH + tid] * __expf(mwv - m);
            }
            mrow[tid] = m;
            lrow[tid] = l;
        }
        __syncthreads();  // (mrow, lrow) of this CTA final

        // ---- merge the (max, sum) halves of the pair: each CTA pushes its pair into the peer's (xm, xl)
        if (tid < NH) {
            const uint32_t pm = mapa(smem_u32(xm + tid), peer), pl = mapa(smem_u32(xl + tid), peer);
            st_cluster_f32(pm, mrow[tid]);
            st_cluster_f32(pl, lrow[tid]);
        }
        cluster_sync();
        if (tid < NH) {
            const float m0 = mrow[tid], m1 = xm[tid], mn = fmaxf(m0, m1);
            const float l = (m0 == -INFINITY ? 0.f : lrow[tid] * __expf(m0 - mn)) + (m1 == -INFINITY ? 0.f : xl[tid] * __expf(m1 - mn));
            mrow[tid] = mn;                                 // global max (identical in both CTAs)
            lrow[tid] = l > 0.f ? 1.f / l : 0.f;            // 1 / global sum
        }
#if HFA_TCGEN05
        // every score MMA of this query is done (pair-wide: one MMA, waited by all): the Q tile is free for the next
        // query's heads (waited by cp_async_wait<0> at its setup); sm_120: pass 2 re-reads Q, loaded after it
        if (has_next) load_q(qi + ncl);
#endif

        // ---- pass 2: V tiles; P^T = exp(x - m) as bf16 [QR][TP] swizzled tiles (this CTA's heads local, the other
        // heads straight into the peer's tile); O^T[256 dims over the pair, NH] += V^T . P^T on the pair (sm_120:
        // plain loop over the local V tile and the local / peer P^T tiles, thread = output dim).  V tile i is stream
        // tile s = g0 + nt + i (two in flight); P^T of tile i is computed BEFORE the wait for the P.V MMA of tile i-1
        // (P buffer i&1 was read by MMA i-2, waited in iteration i-1), so MMA i-1 overlaps it; the wait then frees
        // the buffer of tile i-1 for the gather of stream tile s+2 (a V tile, or a K tile of the next query).
        float o[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) o[h] = 0.f;
        __syncthreads();     // mrow / lrow (pair max, 1 / pair sum) final
        float mreg[NH];      // the pair's max per head, in registers (a smem read per head inside the store loop
#pragma unroll            // serialises the exp / shuffle / store chain of the 16 heads: iter 6 measurement)
        for (int h = 0; h < NH; ++h) mreg[h] = mrow[h];
        for (int i = 0; i < nt; ++i) {
            const int s = g0 + nt + i;
            unsigned char *pb = (i & 1) ? ps1 : ps0;
            const uint32_t pb_peer = (i & 1) ? ps1_peer : ps0_peer;
            const int kk = (int)rank * TK + tid;  // key column of this thread in the pair tile
            const int j = i * TP + kk;
            const bool valid = warp < KW && j < N && sx[j] >= 0;
#if HFA_TCGEN05
            if (warp < KW) tmem_ld16(tmem_base + ((uint32_t)(warp * 32) << 16) + NH * i, x);
#else
            if (warp < KW) score_plain(j, valid, x);
#endif
            if (warp < KW) {  // key column kk: P^T[h][kk] at swz(h % QR, kk / 8, QR) + (kk % 8) * 2 of CTA h / QR
                const float bb = j >= a.Nr ? 1.f : 0.f;
                const uint32_t coff = ((uint32_t)(kk & 7) << 1);
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const float p = valid ? __expf(x[h] * a.scale + bb * bh[h] - mreg[h]) : 0.f;
                    const bf16 pv = __float2bfloat16(p);
                    const uint32_t off = swz(h & (QR - 1), kk >> 3, QR) + coff;
                    if ((h / QR) == (int)rank) *(bf16 *)(pb + off) = pv;
                    else st_cluster_b16(pb_peer + off, pv);
                }
            }
#if HFA_TCGEN05
            if (i > 0) wait_mma(s - 1);  // P.V MMA of tile i-1 (commit s-1) done: buffer (s+2) % NBUF = (s-1) % NBUF free
#endif
            if (tid >= NT / 2) pump(s + 2, has_next ? gend + nt : gend);
            wait_full(s);         // V tile i landed
            fence_async_proxy();  // V tile i + P^T writes (local and into the peer) -> MMA
            cluster_sync();       // both V tiles landed, both P^T tiles complete
#if HFA_TCGEN05
            if (issuer) {
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                mma_pv(smem_u32(kvbuf(s)), smem_u32(pb), tmem_base + tmem_o, i != 0);
                commit_pair(smem_u32(mbar + (s & 1)));
            }
#else
            if (dd < DH && d0 + dd < D) {
                const unsigned char *vt = kvbuf(s) + (dd >> 6) * TP * 128 + ((dd & 7) << 1);
                const int vcc = (dd >> 3) & 7;
                for (int key = 0; key < TP; ++key) {
                    const float v = __bfloat162float(*(const bf16 *)(vt + key * 128 + ((vcc ^ (key & 7)) << 4)));
                    const uint32_t koff = ((uint32_t)(key & 7) << 1);
#pragma unroll
                    for (int h = 0; h < NH; ++h) {
                        const uint32_t off = swz(h & (QR - 1), key >> 3, QR) + koff;
                        const bf16 pv = (h / QR) == (int)rank ? *(const bf16 *)(pb + off) : ld_cluster_b16(pb_peer + off);
                        o[h] += __bfloat162float(pv) * v;
                    }
                }
            }
            cluster_sync();  // P (both tiles) and V reads done before the next tile overwrites them
#endif
        }
#if HFA_TCGEN05
        wait_mma(gend - 1);  // last P.V MMA (commit g0+2nt-1) done
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (dd < DH) tmem_ld16(tmem_base + tmem_o + ((uint32_t)(warp * 32) << 16), o);
#endif
        if (dd < DH && d0 + dd < D) {
#pragma unroll
            for (int r = 0; r < NH; ++r)
                if (r < rep) a.out[qrow0 + (size_t)r * a.Tq * D + d0 + dd] = __float2bfloat16(o[r] * lrow[r]);
        }
#if !HFA_TCGEN05
        if (has_next) load_q(qi + ncl);  // both CTAs' pass-2 reads of the Q tiles ended at the last cluster barrier
#endif
        // no end-of-query cluster barrier: the peer touches this CTA's smem (xm / xl, P^T tiles) and tmem (the MMAs)
        // of the next query only after the next query's setup / merge cluster barriers, which this CTA reaches after
        // every read above; lrow / red / mrow are rewritten after the next query's __syncthreads
        g0 = gend;
    }
    cluster_sync();  // all tmem reads and all remote smem traffic of the pair done
#if HFA_TCGEN05
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(tmem_base), "r"(TMEM_COLS));
#endif
}

extern "C" int hfa_fwd(const void *q, const void *k, const void *v, const void *kc, const void *vc,
                       const int *raw_idx, const int *cmp_idx, const float *bias, void *out, float scale,
                       int B, int H, int Hkv, int T, int Tq, int NB, int D, int Nr, int Nc) {
    if (H % Hkv || H / Hkv > NH) return -1;
    if (D % (HFA_SM100 ? 128 : 64) || D > DMAX || D < 64) return -2;
    if (Nr + Nc < 1 || (HFA_SM100 && Nr + Nc > ((TMEM_COLS - NH) / NH) * TP)) return -3;
    // 2D tensor maps [rows x D] of k, kc, v, vc for the gather4 TMA (box = 4 rows x 64 columns, 128B swizzle);
    // encoded through the driver entry point (no -lcuda) and cached while the pointers / shapes do not change
    static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    static CUtensorMap maps[4];
    static const void *mptr[4] = {nullptr, nullptr, nullptr, nullptr};
    static uint64_t mrows[4] = {0, 0, 0, 0}, mD = 0;
    if (!encode) {
        void *fn = nullptr;
        cudaDriverEntryPointQueryResult qr;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &qr) != cudaSuccess || !fn)
            return -4;
        encode = (PFN_cuTensorMapEncodeTiled_v12000)fn;
    }
    const void *ptrs[4] = {k, kc, v, vc};
    const uint64_t rows[4] = {(uint64_t)B * Hkv * T, (uint64_t)B * Hkv * NB, (uint64_t)B * Hkv * T, (uint64_t)B * Hkv * NB};
    for (int m = 0; m < 4; ++m) {
        if (ptrs[m] == mptr[m] && rows[m] == mrows[m] && (uint64_t)D == mD) continue;
        const cuuint64_t gdim[2] = {(cuuint64_t)D, (cuuint64_t)rows[m]};
        const cuuint64_t gstride[1] = {(cuuint64_t)D * 2};
        const cuuint32_t box[2] = {64, 1}, estr[2] = {1, 1};
        if (encode(&maps[m], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void *)ptrs[m], gdim, gstride, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
            mptr[m] = nullptr;
            return -5;
        }
        mptr[m] = ptrs[m];
        mrows[m] = rows[m];
    }
    mD = (uint64_t)D;
    Args a{(const bf16 *)q, (const bf16 *)k, (const bf16 *)v, (const bf16 *)kc, (const bf16 *)vc, raw_idx, cmp_idx,
           bias, (bf16 *)out, scale, B, H, Hkv, T, Tq, NB, D, Nr, Nc};
    const size_t smem = 1024 + (size_t)NBUF * TILE_BYTES + QR * DMAX * 2 + 2 * QR * TP * 2 + 2 * KW * NH * 4 + 4 * NH * 4 +
                        (2 + NBUF) * 8 + 8 + 2 * (size_t)(Nr + Nc) * 4;  // + two slot index vectors (current / next query)
    if (smem > (size_t)(HFA_SM100 ? 227 : 99) * 1024) return -3;  // ~211 KB + 8 B per slot on sm_100a: <= ~2700 slots
    cudaError_t e = cudaFuncSetAttribute(hfa_fwd_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if (e != cudaSuccess) return (int)e;
    // persistent grid: as many CTA pairs as can be resident at once (1 CTA per SM, pairs within a GPC), each looping
    // over the queries with that stride; queried once per smem size and cached
    static size_t ncl_smem = 0;
    static int ncl_max = 0;
    const int Q = B * Hkv * Tq;
    if (ncl_smem != smem) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(2u * (unsigned)Q, 1, 1);
        cfg.blockDim = dim3(NT, 1, 1);
        cfg.dynamicSmemBytes = smem;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, hfa_fwd_v1, &cfg) != cudaSuccess || n < 1) return -6;
        ncl_max = n;
        ncl_smem = smem;
    }
    const int ncl = ncl_max < Q ? ncl_max : Q;
    hfa_fwd_v1<<<2 * ncl, NT, smem>>>(a, maps[0], maps[1], maps[2], maps[3]);
    return (int)cudaGetLastError();
}
