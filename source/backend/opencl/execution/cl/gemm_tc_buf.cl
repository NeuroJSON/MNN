/*
 * Tensor-core 1x1 convolution (a GEMM) for NVIDIA GPUs (sm_70+) through
 * inline PTX, as conv_3d_tc_buf.cl: the host builds it only on NVIDIA
 * devices, with -DMNN_NV_SM=<compute capability>.
 *
 * out[m][n] = sum_k in[m][k] w[n][k] + bias[n], M = batch * H * W, K = Cin,
 * N = Cout, on fp32 buffers in the OpenCL backend's NC4HW4 order, channel
 * quads outermost: element (m, c) at ((c/4) * M + m) * 4 + c%4, so threads on
 * consecutive m read and write consecutive float4s. Per k-step a BM x BK tile of the input is read,
 * rounded to fp16 into local memory, and multiplied by a BK x BN fp16
 * weight tile with fp32 accumulation. Weights are packed on the host one
 * contiguous tile per step:
 *
 *     W16[N/BN][K/BK][BK][BN]
 *
 * Paths (TC_PATH, from the compute capability):
 *   0  sm_70   wmma m16n16k16, the epilogue through local memory (64 columns at a time)
 *   1  sm_75   ldmatrix + mma.sync m16n8k8, registers straight to global
 *   2  sm_80+  ldmatrix + mma.sync m16n8k16, registers straight to global
 * RELU / RELU6 as the other conv kernels. The host requires K % BK == 0,
 * N % BN == 0.
 *
 * Global size (ceil(M/BM) * NT, N/BN), local size (NT, 1).
 *
 * With -DSPARSE the kernel is sparse_conv_tc instead, SparseConv3D's gather GEMM:
 * row-major fp32 input [B][Nin][Ci] and output [B][MB][Co] (M = B * MB rows), and
 * K = KV * Ci, step s reading input row nbr[k][m] (k = s / (Ci / BK); absent when out
 * of [0, Nin): zeros) of the same batch item: the neighbours' rows gathered into the
 * A tiles, nothing materialised. The host requires Ci % BK == 0, Co % BN == 0.
 */
#ifdef MNN_NV_SM

#ifndef TC_PATH
#if MNN_NV_SM >= 80
#define TC_PATH 2
#elif MNN_NV_SM >= 75
#define TC_PATH 1
#else
#define TC_PATH 0
#endif
#endif

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 128
#endif
#define BK 32
#ifndef NWM
#define NWM 4
#endif
#ifndef NWN
#define NWN 2
#endif
#define NT (32 * NWM * NWN)
#define FM (BM / 16 / NWM)
#define FN (BN / 16 / NWN)
#define LDA (BK + 8)
#define LDB (BN + 8)
#if TC_PATH == 0 && BN > 64
#define CW 64                           /* the epilogue's local tile: 64 columns at a time */
#else
#define CW BN
#endif
#define LDC (CW + 4)
#define NAV (BM * BK / 4)               /* input float4s a step */
#define APT (NAV / NT)
#define NBV (BK * BN / 8)               /* weight uint4s a step */
#define BPT ((NBV + NT - 1) / NT)
#define A_TILE (BM * LDA)
#define B_TILE (BK * LDB)
#define SMEM_AB ((2 * A_TILE + 2 * B_TILE) * 2)
#if TC_PATH == 0
#define SMEM_C (BM * LDC * 4)
#else
#define SMEM_C 0
#endif
#define SMEM (SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C)

static inline uint lds_addr(__local const void* p) {
    return (uint)(size_t)p;
}

#if TC_PATH == 0
static inline void wmma_lda(uint* a, uint addr, int ldm) {
    asm volatile("wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]), "=r"(a[4]), "=r"(a[5]), "=r"(a[6]), "=r"(a[7])
                 : "r"(addr), "r"(ldm));
}

static inline void wmma_ldb(uint* b, uint addr, int ldm) {
    asm volatile("wmma.load.b.sync.aligned.row.m16n16k16.shared.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]), "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
                 : "r"(addr), "r"(ldm));
}

static inline void wmma_mma(float* c, const uint* a, const uint* b) {
    asm volatile("wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11,%12,%13,%14,%15}, "
                 "{%16,%17,%18,%19,%20,%21,%22,%23}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]),
                   "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]));
}

static inline void wmma_stc(uint addr, const float* c, int ldm) {
    asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.shared.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "r"(addr), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]),
                    "r"(ldm)
                 : "memory");
}

#ifdef SPARSE
/* row-major output on Volta: the accumulators start from the bias (a C fragment of a
   16-row bias tile) and full row tiles go straight from registers to global memory */
#define DIRECT_C 1
static inline void wmma_ldc(float* c, uint addr, int ldm) {
    asm volatile("wmma.load.c.sync.aligned.row.m16n16k16.shared.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]), "=f"(c[4]), "=f"(c[5]), "=f"(c[6]), "=f"(c[7])
                 : "r"(addr), "r"(ldm) : "memory");
}

static inline void wmma_stc_global(__global float* p, const float* c, int ldm) {
    asm volatile("wmma.store.d.sync.aligned.row.m16n16k16.global.f32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(p), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]), "f"(c[4]), "f"(c[5]), "f"(c[6]), "f"(c[7]),
                    "r"(ldm)
                 : "memory");
}
#endif
#else
static inline void ldsm_x4(uint* r, uint addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

static inline void ldsm_x4_trans(uint* r, uint addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

#if TC_PATH == 2
static inline void mma_16816(float* c, const uint* a, uint b0, uint b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
static inline void mma_1688(float* c, uint a0, uint a1, uint b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
#endif
#endif

/* the tile slot of this thread's i-th input float4: row (of BM), quad (of BK/4); NC4HW4
   input: consecutive threads on consecutive rows (consecutive float4s), row-major
   (SPARSE): BK/4 consecutive threads on one row's quads */
#ifdef SPARSE
#define A_ROW(e) ((e) / (BK / 4))
#define A_QUAD(e) ((e) % (BK / 4))
#else
#define A_ROW(e) ((e) % BM)
#define A_QUAD(e) ((e) / BM)
#endif

static inline void load_a(const int s, float4* ra, __global const float4* restrict input, const int m,
                          const int M) {
#pragma unroll
    for (int i = 0; i < APT; ++i) {
        const int q = s * (BK / 4) + A_QUAD(get_local_id(0) + i * NT);
        ra[i] = m < M ? input[(size_t)q * M + m] : (float4)(0.0f);
    }
}

#ifdef SPARSE
/* the input quads of step s: for each of this thread's APT slots, input row nbr[k][mm]
   (or mm without a table: NO_NBR) of its row's batch item (base = item * Nin) */
static inline void load_a_sparse(const int s, float4* ra, __global const float4* restrict input,
                                 __global const int* restrict nbr, const int* rm, const int* rb,
                                 const int MB, const int Nin, const int Ci4) {
    const int spo = (Ci4 * 4) / BK;
    const int k = s / spo;
    const int qb = (s - k * spo) * (BK / 4);
#pragma unroll
    for (int i = 0; i < APT; ++i) {
#ifdef NO_NBR
        const int r = rm[i];
#else
        const int r = rm[i] >= 0 ? nbr[(size_t)k * MB + rm[i]] : -1;
#endif
        const bool ok = r >= 0 && r < Nin;
        ra[i] = ok ? input[(size_t)(rb[i] + r) * Ci4 + qb + A_QUAD(get_local_id(0) + i * NT)] : (float4)(0.0f);
    }
}
#define LOAD_A(s) load_a_sparse((s), ra, input, nbr, arm, arb, MB, Nin, Ci4)
#else
#define LOAD_A(s) load_a((s), ra, input, am, M)
#endif

static inline void store_a(const float4* ra, __local ushort* as) {
#pragma unroll
    for (int i = 0; i < APT; ++i) {
        const int e = get_local_id(0) + i * NT;
        vstore_half4_rte(ra[i], 0, (__local half*)(as + A_ROW(e) * LDA + A_QUAD(e) * 4));
    }
}

static inline void load_b(__global const uint4* restrict wp, uint4* rb, const int tid) {
#pragma unroll
    for (int i = 0; i < BPT; ++i) {
        const int e = tid + i * NT;
        if (e < NBV) {
            rb[i] = wp[e];
        }
    }
}

static inline void store_b(const uint4* rb, __local ushort* bs, const int tid) {
#pragma unroll
    for (int i = 0; i < BPT; ++i) {
        const int e = tid + i * NT;
        if (e < NBV) {
            *(__local uint4*)(bs + ((e * 8) / BN) * LDB + (e * 8) % BN) = rb[i];
        }
    }
}

static inline float act(float v) {
#ifdef RELU
    v = fmax(v, 0.0f);
#endif
#ifdef RELU6
    v = clamp(v, 0.0f, 6.0f);
#endif
    return v;
}

__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
#ifdef SPARSE
void sparse_conv_tc(__global const float4* restrict input,
                    __global const int* restrict nbr,
                    __global const uint4* restrict weight16,
                    __global const float* restrict bias,
                    __global float* restrict output,
                    __private const int M,
                    __private const int MB,
                    __private const int Nin,
                    __private const int Ci4,
                    __private const int KV,
                    __private const int Co) {
#else
void conv1x1_tc(__global const float4* restrict input,
                __global const uint4* restrict weight16,
                __global const float* restrict bias,
                __global float* restrict output,
                __private const int M,
                __private const int K4) {
#endif
    __local uint4 smem4[(SMEM + 15) / 16] __attribute__((aligned(32)));
    __local ushort* As = (__local ushort*)smem4;     /* As[2][BM][LDA] */
    __local ushort* Bs = As + 2 * A_TILE;            /* Bs[2][BK][LDB] */

    const int tid  = get_local_id(0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp % NWM;
    const int wn   = warp / NWM;
    /* the groups in launch order with the N block fastest: the BN-wide blocks of one BM row
       tile run together and share its fp32 input in L2 (row tile fastest, each N block read
       all of the input again: 49 -> 111 TFLOPS at M 17280, K 4096, N 1024 on an RTX 4090) */
    const int glin = get_group_id(0) + get_group_id(1) * get_num_groups(0);
    const int m0   = (glin / get_num_groups(1)) * BM;
    const int nblk = glin % get_num_groups(1);

    /* this thread's input row (the same for all its quads: NT is a multiple of BM) */
    const int am = m0 + A_ROW(tid);

#ifdef SPARSE
    /* each slot's output row within its batch item (-1 past M) and the item's first input row */
    int arm[APT], arb[APT];
#pragma unroll
    for (int i = 0; i < APT; ++i) {
        const int m = m0 + A_ROW(tid + i * NT);
        arm[i] = m < M ? m % MB : -1;
        arb[i] = m < M ? (m / MB) * Nin : 0;
    }
    const int nsteps = KV * ((Ci4 * 4) / BK);
#else
    const int nsteps = (K4 * 4) / BK;
#endif
    __global const uint4* wblk = weight16 + (size_t)nblk * nsteps * NBV;

#if TC_PATH == 0
    float acc[FM][FN][8];
#define ACC_N FN
#define ACC_E 8
#else
    float acc[FM][2 * FN][4];
#define ACC_N (2 * FN)
#define ACC_E 4
#endif
#ifdef DIRECT_C
    {
        /* a 16 x BN tile of this block's bias rows in local memory, then each fragment from it */
        __local float* bt = (__local float*)smem4;
        for (int e = tid; e < 16 * BN; e += NT) {
            bt[(e / BN) * (BN + 4) + e % BN] = bias[nblk * BN + e % BN];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                wmma_ldc(acc[i][j], lds_addr(bt + (wn * FN + j) * 16), BN + 4);
            }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < ACC_N; ++j)
#pragma unroll
            for (int e = 0; e < ACC_E; ++e) {
                acc[i][j][e] = 0.0f;
            }
#endif

    float4 ra[APT];
    uint4 rb[BPT];
    LOAD_A(0);
    load_b(wblk, rb, tid);
    store_b(rb, Bs, tid);
    store_a(ra, As);
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 0; s < nsteps; ++s) {
        const int cur = s & 1;
        const bool more = s + 1 < nsteps;
        __local ushort* as = As + cur * A_TILE;
        __local ushort* bs = Bs + cur * B_TILE;
        if (more) {
            load_b(wblk + (size_t)(s + 1) * NBV, rb, tid);
            LOAD_A(s + 1);
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
#if TC_PATH == 0
            uint a[FM][8];
            uint b[FN][8];
#pragma unroll
            for (int i = 0; i < FM; ++i) {
                wmma_lda(a[i], lds_addr(as + ((wm * FM + i) * 16) * LDA + kk * 16), LDA);
            }
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                wmma_ldb(b[j], lds_addr(bs + (kk * 16) * LDB + (wn * FN + j) * 16), LDB);
            }
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j) {
                    wmma_mma(acc[i][j], a[i], b[j]);
                }
#else
            uint a[FM][4];
            uint b[FN][4];
#pragma unroll
            for (int i = 0; i < FM; ++i) {
                ldsm_x4(a[i], lds_addr(as + ((wm * FM + i) * 16 + (lane & 15)) * LDA + kk * 16 + (lane >> 4) * 8));
            }
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                ldsm_x4_trans(b[j], lds_addr(bs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB +
                                             (wn * FN + j) * 16 + (lane >> 4) * 8));
            }
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j)
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
#if TC_PATH == 2
                        mma_16816(acc[i][2 * j + t], a[i], b[j][2 * t], b[j][2 * t + 1]);
#else
                        mma_1688(acc[i][2 * j + t], a[i][0], a[i][1], b[j][2 * t]);
                        mma_1688(acc[i][2 * j + t], a[i][2], a[i][3], b[j][2 * t + 1]);
#endif
                    }
#endif
        }
        if (more) {
            store_a(ra, As + (cur ^ 1) * A_TILE);
            store_b(rb, Bs + (cur ^ 1) * B_TILE, tid);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#if TC_PATH == 0
#ifdef DIRECT_C
    if (m0 + BM <= M) {
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
            for (int j = 0; j < FN; ++j) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[i][j][e] = act(acc[i][j][e]);
                }
                wmma_stc_global(output + (size_t)(m0 + (wm * FM + i) * 16) * Co + nblk * BN + (wn * FN + j) * 16,
                                acc[i][j], Co);
            }
        return;
    }
#endif
    /* accumulators -> local memory -> float4 stores, CW columns at a time (a warp's FN
       fragments lie in one CW-wide slice when BN > 64: BN / NWN == 64) */
    __local float* Cs = (__local float*)smem4;
#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += CW) {
        if (c0 > 0) {
            barrier(CLK_LOCAL_MEM_FENCE);           /* the last slice's reads are done */
        }
        if ((wn * FN * 16) / CW == c0 / CW) {
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j) {
                    wmma_stc(lds_addr(Cs + ((wm * FM + i) * 16) * LDC + (wn * FN + j) * 16 - c0), acc[i][j], LDC);
                }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int i = 0; i < (BM * CW / 4) / NT; ++i) {
            const int e = tid + i * NT;
#ifdef SPARSE
            /* row-major output: consecutive threads along a row (contiguous stores) */
            const int r = e / (CW / 4), q = e % (CW / 4);
#else
            /* NC4HW4: consecutive threads down a channel quad (contiguous there) */
            const int r = e % BM, q = e / BM;
#endif
            const int m = m0 + r;
            if (m < M) {
                const int n4 = nblk * (BN / 4) + c0 / 4 + q;
#ifdef DIRECT_C
                float4 v = vload4(0, Cs + r * LDC + q * 4);     /* the bias is in already */
#else
                float4 v = vload4(0, Cs + r * LDC + q * 4) + vload4(n4, bias);
#endif
                v = (float4)(act(v.x), act(v.y), act(v.z), act(v.w));
#ifdef SPARSE
                vstore4(v, 0, output + (size_t)m * Co + n4 * 4);
#else
                vstore4(v, (size_t)n4 * M + m, output);
#endif
            }
        }
    }
#else
    /* m16n8 C fragment: rows lane/4 and lane/4+8, columns 2*(lane%4)+{0,1}; the two
       columns are in one channel quad, so a float2 store */
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + (wm * FM + i) * 16 + (lane >> 2) + h * 8;
            if (m < M) {
#pragma unroll
                for (int j = 0; j < ACC_N; ++j) {
                    const int n = nblk * BN + (wn * ACC_N + j) * 8 + (lane & 3) * 2;
                    const float2 bv = vload2(0, bias + n);
                    const float2 v = (float2)(act(acc[i][j][2 * h] + bv.x), act(acc[i][j][2 * h + 1] + bv.y));
#ifdef SPARSE
                    vstore2(v, 0, output + (size_t)m * Co + n);
#else
                    vstore2(v, 0, output + ((size_t)(n >> 2) * M + m) * 4 + (n & 3));
#endif
                }
            }
        }
#endif
}

#endif /* MNN_NV_SM */
