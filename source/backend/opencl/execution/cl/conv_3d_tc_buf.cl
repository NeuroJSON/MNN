/*
 * Tensor-core Conv3D for NVIDIA GPUs (sm_70+) through inline PTX WMMA.
 *
 * NVIDIA's OpenCL compiler is NVVM and passes asm() PTX to ptxas, so the
 * tensor-core instructions are usable from OpenCL C even though the driver
 * has no cl_khr_fp16. The host builds this file only on NVIDIA devices,
 * with -DMNN_NV_SM=<compute capability>; anywhere else it compiles to
 * nothing, since other compilers reject the asm.
 *
 * Implicit GEMM: M = output voxels (Dout*Hout*Wout flattened), N = Cout,
 * K = Cin * Kvol. Per k-step, a BM x BK tile of the NC4DHW4 fp32 input is
 * gathered, rounded to fp16 into local memory, and multiplied by a BK x BN
 * fp16 weight tile on the tensor cores with fp32 accumulation. The MMA
 * instructions follow the compute capability (TC_PATH, overridable):
 *
 *   0  sm_70      wmma.mma m16n16k16
 *   1  sm_75      ldmatrix + mma.sync m16n8k8
 *   2  sm_80+     ldmatrix + mma.sync m16n8k16 (cp.async weight tiles
 *                 with -DTC_USE_CPASYNC)
 *
 * Local tiles are double-buffered: step s+1 is fetched (input through
 * registers, weights through registers or cp.async) while step s runs, with
 * one barrier per step. All three paths measure within ~10% of each
 * other: the input gather, not the MMA issue rate, is the limit. Weights
 * are packed on the host in k-step order, one contiguous tile per step:
 *
 *     W16[Cout/BN][Cin/BK][Kvol][BK][BN]
 *
 * (channel chunk outer, kernel position inner: consecutive steps reread the
 * same input planes, which keeps the 3x3x3 halo in L2). Output is NC4DHW4
 * fp32 plus bias. The host requires Cout % BN == 0; Cin is zero-padded to a
 * multiple of BK (the input's channel blocks past in_cblock read as 0, the
 * packed weights are 0 there).
 *
 * Variants of the same GEMM (host-side build options):
 *
 *   TC_FLAT_CIN=<Cin>  NCHW input with few channels (a network's first
 *                      convolution): K = kernel position * Cin + channel is
 *                      packed densely into BK-wide steps instead of padding
 *                      every kernel position to BK channels (Cin 1: 1 step
 *                      instead of 27). Weights W16[Cout/BN][steps][BK][BN],
 *                      with TC_KH / TC_KW the kernel size.
 *   TC_DECONV_OC4=<Cout/4>  transposed convolution with kernel == stride and
 *                      no padding: M = input voxels, N = Kvol * Cout, a 1x1x1
 *                      GEMM whose output rows are scattered to the Kvol
 *                      output voxels of each input voxel (TC_SD, TC_SH,
 *                      TC_SW the stride). out_d/h/w are the input's dims.
 *   TC_IN2=<blocks>    the input's channels are split over two buffers (a
 *                      decoder's Concat, read in place): the first <blocks>
 *                      channel blocks (a multiple of BK / 4) in `input`, the
 *                      others in `input2`.
 *
 * Global size (ceil(M/BM) * NT, Cout/BN), local size (NT, 1).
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
/* cp.async weight tiles (sm_80+) are opt-in with -DTC_USE_CPASYNC: they
 * measured no faster than the register path on the 4090 / 5090, slightly
 * slower on the largest layers */
#if TC_PATH == 2 && defined(TC_USE_CPASYNC)
#define TC_CPASYNC 1
#else
#define TC_CPASYNC 0
#endif

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 64
#endif
#ifndef BK
#define BK 32
#endif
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
#define LDC (BN + 4)
#define TPV (NT / BM)
#define QPT ((BK / 4) / TPV)
#define NBV (BK * BN / 8)
#define BPT ((NBV + NT - 1) / NT)
#define A_TILE (BM * LDA)
#define B_TILE (BK * LDB)
#define SMEM_AB ((2 * A_TILE + 2 * B_TILE) * 2)
#define SMEM_C (BM * LDC * 4)
#define SMEM (SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C)

/* a __local pointer's low 32 bits are its .shared address */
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
#else
/* four 8x8 b16 matrices; lane l supplies the address of row l */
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

#if TC_CPASYNC
static inline void cp_async16(uint dst, __global const uint4* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

static inline void cp_async_commit(void) {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

static inline void cp_async_wait_all(void) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
#endif

/* input quads of k-step s into registers (zero outside the volume) */
/* the input: NC4DHW4 float4s, or (TC_NCHW_IN) the planar NCHW floats of a
 * network input read in place; in_cb is the channel-block count (NC4DHW4) or
 * the channel count (NCHW) */
#ifdef TC_FLAT_CIN
#define TC_NCHW_IN
#endif
#ifdef TC_NCHW_IN
#define TC_INPUT_T float
#else
#define TC_INPUT_T float4
#endif

static inline void load_a(const int s, float4* ra, __global const TC_INPUT_T* restrict input1,
                          __global const TC_INPUT_T* restrict input2, const int in_cb,
                          const int q0, const bool mvalid, const int iz0, const int iy0, const int ix0,
                          const int in_d, const int in_h, const int in_w, const int in_dhw,
                          const int kvol, const int kh, const int kw) {
#ifdef TC_FLAT_CIN
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
        float t[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e  = s * BK + (q0 + i * TPV) * 4 + j;
            const int kp = e / TC_FLAT_CIN, c = e - kp * TC_FLAT_CIN;
            const int kz = kp / (TC_KH * TC_KW), kr = kp - kz * TC_KH * TC_KW;
            const int iz = iz0 + kz, iy = iy0 + kr / TC_KW, ix = ix0 + kr % TC_KW;
            const bool v = mvalid && kp < kvol && iz >= 0 && iz < in_d && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w;
            const size_t o = v ? (size_t)c * in_dhw + (iz * in_h + iy) * in_w + ix : 0;
            const float f = input1[o];
            t[j] = v ? f : 0.0f;
        }
        ra[i] = (float4)(t[0], t[1], t[2], t[3]);
    }
#else
    const int cc   = s / kvol;
#ifdef TC_IN2
    const bool second = cc * (BK / 4) >= TC_IN2;
    __global const TC_INPUT_T* restrict input = second ? input2 : input1;
    const int cb0 = second ? TC_IN2 : 0;
#else
    __global const TC_INPUT_T* restrict input = input1;
    const int cb0 = 0;
#endif
    const int kpos = s - cc * kvol;
    const int kz   = kpos / (kh * kw);
    const int kr   = kpos - kz * kh * kw;
    const int ky   = kr / kw;
    const int kx   = kr - ky * kw;
    const int iz = iz0 + kz, iy = iy0 + ky, ix = ix0 + kx;
    const bool v = mvalid && iz >= 0 && iz < in_d && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w;
    const int sp = (iz * in_h + iy) * in_w + ix;
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
        const int cb = cc * (BK / 4) + q0 + i * TPV - cb0;
#if defined(TC_NCHW_IN)
        const size_t o = (size_t)(cb * 4) * in_dhw + sp;
        const int c = cb * 4;
        ra[i] = v ? (float4)(c < in_cb ? input[o] : 0.0f, c + 1 < in_cb ? input[o + in_dhw] : 0.0f,
                             c + 2 < in_cb ? input[o + 2 * (size_t)in_dhw] : 0.0f,
                             c + 3 < in_cb ? input[o + 3 * (size_t)in_dhw] : 0.0f)
                  : (float4)(0.0f);
#elif defined(TC_PAD_CIN)
        /* Cin % BK != 0 only: the guard costs the other layers ~2x (the
         * loads lose their vectorized form) */
        ra[i] = (v && cb + cb0 < in_cb) ? input[(size_t)cb * in_dhw + sp] : (float4)(0.0f);
#else
        ra[i] = v ? input[(size_t)cb * in_dhw + sp] : (float4)(0.0f);
#endif
    }
#endif
}

static inline void store_a(const float4* ra, __local ushort* as, const int vm, const int q0) {
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
        vstore_half4_rte(ra[i], 0, (__local half*)(as + vm * LDA + (q0 + i * TPV) * 4));
    }
}

/* weight tile of k-step s -> local buffer bs: direct (cp.async) or via registers */
#if TC_CPASYNC
static inline void copy_b(__global const uint4* restrict wp, __local ushort* bs, const int tid) {
#pragma unroll
    for (int i = 0; i < BPT; ++i) {
        const int e = tid + i * NT;
        if (e < NBV) {
            cp_async16(lds_addr(bs + ((e * 8) / BN) * LDB + (e * 8) % BN), wp + e);
        }
    }
    cp_async_commit();
}
#else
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
#endif

__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void conv_3d_buf_tc(__global const TC_INPUT_T* restrict input,
                    __global const uint4* restrict weight16,
                    __global const float4* restrict bias,
                    __global float4* restrict output,
                    __private const int in_cblock,
                    __private const int in_d,
                    __private const int in_h,
                    __private const int in_w,
                    __private const int out_d,
                    __private const int out_h,
                    __private const int out_w,
                    __private const int kd,
                    __private const int kh,
                    __private const int kw,
                    __private const int sd,
                    __private const int sh,
                    __private const int sw,
                    __private const int pd,
                    __private const int ph,
                    __private const int pw
#ifdef TC_IN2
                    , __global const TC_INPUT_T* restrict input2
#endif
                    ) {
#ifndef TC_IN2
    __global const TC_INPUT_T* restrict input2 = input;
#endif
    /* 32-byte aligned: wmma/ldmatrix/cp.async need aligned tile rows, and
     * the compiler would otherwise align a __local ushort[] to 2 bytes */
    __local uint4 smem4[(SMEM + 15) / 16] __attribute__((aligned(32)));
    __local ushort* As = (__local ushort*)smem4;     /* As[2][BM][LDA] */
    __local ushort* Bs = As + 2 * A_TILE;            /* Bs[2][BK][LDB] */
    __local float* Cs  = (__local float*)smem4;      /* epilogue, reuses the tiles */

    const int tid  = get_local_id(0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm   = warp % NWM;
    const int wn   = warp / NWM;
    const int mblk = get_group_id(0);
    const int nblk = get_group_id(1);

    const int out_hw  = out_h * out_w;
    const int out_dhw = out_d * out_hw;
    const int in_dhw  = in_d * in_h * in_w;

    /* this thread's output voxel in the A gather and the epilogue */
    const int vm = tid % BM;
    const int q0 = tid / BM;
    const int m  = mblk * BM + vm;
    const bool mvalid = m < out_dhw;
    const int od = m / out_hw;
    const int oh = (m - od * out_hw) / out_w;
    const int ow = m - od * out_hw - oh * out_w;
    const int iz0 = od * sd - pd;
    const int iy0 = oh * sh - ph;
    const int ix0 = ow * sw - pw;

    const int kvol   = kd * kh * kw;
#if defined(TC_FLAT_CIN)
    const int nsteps = (kvol * TC_FLAT_CIN + BK - 1) / BK;
#elif defined(TC_NCHW_IN)
    const int nsteps = kvol * ((in_cblock + BK - 1) / BK);       /* in_cblock = Cin */
#else
    const int nsteps = kvol * ((in_cblock * 4 + BK - 1) / BK);
#endif
    __global const uint4* wblk = weight16 + (size_t)nblk * nsteps * NBV;

#if TC_PATH == 0
    float acc[FM][FN][8];
#define ACC_N FN
#define ACC_E 8
#else
    float acc[FM][2 * FN][4];   /* m16n8 tiles */
#define ACC_N (2 * FN)
#define ACC_E 4
#endif
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < ACC_N; ++j)
#pragma unroll
            for (int e = 0; e < ACC_E; ++e) {
                acc[i][j][e] = 0.0f;
            }

    float4 ra[QPT];
#if !TC_CPASYNC
    uint4 rb[BPT];
#endif

    /* prologue: step 0 into buffer 0 */
    load_a(0, ra, input, input2, in_cblock, q0, mvalid, iz0, iy0, ix0, in_d, in_h, in_w, in_dhw, kvol, kh, kw);
#if TC_CPASYNC
    copy_b(wblk, Bs, tid);
#else
    load_b(wblk, rb, tid);
    store_b(rb, Bs, tid);
#endif
    store_a(ra, As, vm, q0);
#if TC_CPASYNC
    cp_async_wait_all();
#endif
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 0; s < nsteps; ++s) {
        const int cur = s & 1;
        const bool more = s + 1 < nsteps;
        __local ushort* as = As + cur * A_TILE;
        __local ushort* bs = Bs + cur * B_TILE;
        /* issue step s+1's global loads; they land while step s computes */
        if (more) {
#if TC_CPASYNC
            copy_b(wblk + (size_t)(s + 1) * NBV, Bs + (cur ^ 1) * B_TILE, tid);
#else
            load_b(wblk + (size_t)(s + 1) * NBV, rb, tid);
#endif
            load_a(s + 1, ra, input, input2, in_cblock, q0, mvalid, iz0, iy0, ix0, in_d, in_h, in_w, in_dhw, kvol, kh, kw);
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
            /* A 16x16: matrices (rows 0-7|8-15) x (k 0-7|8-15) = a0..a3;
             * B 16x16 transposed: (k 0-7|8-15) x (n 0-7|8-15) = b0..b3 */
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
            store_a(ra, As + (cur ^ 1) * A_TILE, vm, q0);
#if TC_CPASYNC
            cp_async_wait_all();
#else
            store_b(rb, Bs + (cur ^ 1) * B_TILE, tid);
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    /* accumulators -> local memory -> coalesced NC4DHW4 stores */
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < ACC_N; ++j) {
#if TC_PATH == 0
            wmma_stc(lds_addr(Cs + ((wm * FM + i) * 16) * LDC + (wn * FN + j) * 16), acc[i][j], LDC);
#else
            /* m16n8 C fragment: rows lane/4 and lane/4+8, columns 2*(lane%4)+{0,1} */
            __local float* c = Cs + ((wm * FM + i) * 16 + (lane >> 2)) * LDC + (wn * ACC_N + j) * 8 + (lane & 3) * 2;
            vstore2((float2)(acc[i][j][0], acc[i][j][1]), 0, c);
            vstore2((float2)(acc[i][j][2], acc[i][j][3]), 0, c + 8 * LDC);
#endif
        }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (mvalid) {
#pragma unroll
        for (int i = 0; i < (BN / 4) / TPV; ++i) {
            const int oq  = q0 + i * TPV;
            const int ocb = nblk * (BN / 4) + oq;
#ifdef TC_DECONV_OC4
            const int kp = ocb / TC_DECONV_OC4, oc = ocb - kp * TC_DECONV_OC4;
            const int kz = kp / (TC_SH * TC_SW), kr = kp - kz * (TC_SH * TC_SW);
            const int o = ((od * TC_SD + kz) * (out_h * TC_SH) + oh * TC_SH + kr / TC_SW) * (out_w * TC_SW) +
                          ow * TC_SW + kr % TC_SW;
            output[(size_t)oc * out_dhw * (TC_SD * TC_SH * TC_SW) + o] = vload4(0, Cs + vm * LDC + oq * 4) + bias[oc];
#else
            output[(size_t)ocb * out_dhw + m] = vload4(0, Cs + vm * LDC + oq * 4) + bias[ocb];
#endif
        }
    }
}

#endif /* MNN_NV_SM */
