/*
 * Tensor-core Conv3D for 3x3x3 kernels, by output bricks with a shared input
 * halo (NVIDIA sm_70+, inline PTX WMMA; see conv_3d_tc_buf.cl
 * for the general kernel, whose arguments and weight packing this one takes).
 *
 * The general kernel gathers a BM x BK input tile for every kernel position,
 * 27 per channel chunk, although neighboring positions read mostly the same
 * voxels; that gather, not the tensor cores, limits it. Here a work-group
 * computes a brick of TZ x TY x 16 output voxels and keeps the brick plus its
 * one-voxel halo, (TZ+2) x (TY+2) x 18, of 32 channels in local memory: one
 * gather per channel chunk. A 16-voxel run along x is a WMMA A fragment at any
 * offset, so kernel position (kz, ky, kx) is only another start address.
 *
 *  - The tile is read-only while the 27 positions run, so they need no barrier.
 *  - Weights go from global memory into WMMA fragments (wmma.load ... global),
 *    one position ahead.
 *  - Rows are LDA = 40 half floats apart, not 32, against local bank conflicts.
 *  - Input quads load from an always valid address and are zeroed after:
 *    a guarded load would be split into four scalar ones.
 *
 * The products are accumulated in the order of the general kernel: same bits.
 * The host requires Cin % 32 == 0, Cout % BN == 0, kernel 3x3x3. Strides
 * (SZ, SY, SX) widen the tile; a fragment's rows are then SX tile rows apart.
 *
 * TC_SLAB (with SH, SW, the output's height and width, and stride 1) is the
 * form for the deepest layers, of a few hundred voxels, where rows are shorter
 * than 16 and the general kernel's few work-groups spend their time waiting for
 * one barrier per step. The tile is a slab of TZ slices padded by one voxel on
 * all sides. Any 16 consecutive positions of the padded slab form an A
 * fragment, at every kernel offset; the outputs at padding positions are
 * computed and dropped. NSP work-groups share a weight block of BN columns, for
 * more parallelism, and QK weight steps are in flight.
 * Global size (ceil(D/TZ) * NT, Cout/BN * NSP).
 *
 * Global size (ceil(W/16) * ceil(H/TY) * ceil(D/TZ) * NT, Cout/BN), local (NT, 1).
 */
#ifdef MNN_NV_SM

static inline uint lds_addr(__local const void* p) { return (uint)(size_t)p; }
static inline void wmma_lda(uint* a, uint addr, int ldm) {
    asm volatile("wmma.load.a.sync.aligned.row.m16n16k16.shared.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]), "=r"(a[4]), "=r"(a[5]), "=r"(a[6]), "=r"(a[7])
                 : "r"(addr), "r"(ldm));
}
static inline void wmma_ldbg(uint* b, __global const void* p, int ldm) {
    asm volatile("wmma.load.b.sync.aligned.row.m16n16k16.global.f16 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]), "=r"(b[4]), "=r"(b[5]), "=r"(b[6]), "=r"(b[7])
                 : "l"(p), "r"(ldm));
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
                    "r"(ldm) : "memory");
}

#ifdef TC_SLAB
#ifndef BN
#define BN 64
#endif
#define BK 32
#ifndef NSP
#define NSP 2      /* work-groups per weight block of BN columns */
#endif
#define BNW (BN / NSP)
#ifndef FM
#define FM 3
#endif
#ifndef QK
#define QK 1
#endif
#define FN (BNW / 16)
#define HX (SW + 2)
#define HY (SH + 2)
#define HZ (TZ + 2)
#define HV (HX * HY * HZ)
#define SPAN (((TZ - 1) * HY + SH - 1) * HX + SW)
#define NWM ((SPAN + 16 * FM - 1) / (16 * FM))
#define NT (32 * NWM)
#define BM (16 * FM * NWM)
#ifndef LDA
#define LDA (BK + 8)
#endif
#define LDC (BNW + 4)
#define ROWS (BM + 2 * (HX * HY + HX + 1))
#define NQ (HV * BK / 4)
#define QT ((NQ + NT - 1) / NT)
#define QB 4
#define NBV (BK * BN / 8)
#define SMEM_A (ROWS * LDA * 2)
#define SMEM_C (BM * LDC * 4)
#define SMEM (SMEM_A > SMEM_C ? SMEM_A : SMEM_C)

/* the weights of QK kernel positions, from global memory into B fragments */
static inline void load_w(uint b[QK][2][FN][8], __global const ushort* wt) {
#pragma unroll
    for (int q = 0; q < QK; ++q)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int j = 0; j < FN; ++j) wmma_ldbg(b[q][kk][j], wt + (q * 32 + kk * 16) * BN + j * 16, BN);
}

__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void conv_3d_buf_tc_slab(__global const float4* restrict input, __global const uint4* restrict weight16,
                    __global const float4* restrict bias, __global float4* restrict output,
                    __private const int in_cblock, __private const int in_d, __private const int in_h,
                    __private const int in_w, __private const int out_d, __private const int out_h,
                    __private const int out_w, __private const int kd, __private const int kh, __private const int kw,
                    __private const int sd, __private const int sh, __private const int sw,
                    __private const int pd, __private const int ph, __private const int pw
#ifdef TC_IN2
                    , __global const float4* restrict input2
#endif
                    ) {
    __local uint4 smem4[(SMEM + 15) / 16] __attribute__((aligned(64)));
    __local ushort* As = (__local ushort*)smem4;
    __local float* Cs  = (__local float*)smem4;
    const int tid = get_local_id(0), wm = tid >> 5;
    const int g1 = get_group_id(1), nblk = g1 / NSP, n0 = (g1 % NSP) * BNW;
    const int bz = get_group_id(0) * TZ;
    const int dhw = in_d * SH * SW, csteps = in_cblock / 8;
    __global const uint4* wp = weight16 + (size_t)nblk * csteps * 27 * NBV;
    float acc[FM][FN][8];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
    __global const ushort* wt = (__global const ushort*)wp + n0;    /* the weights, QK steps ahead */
    uint b[QK][2][FN][8], bn[QK][2][FN][8];
    load_w(b, wt);
    for (int cc = 0; cc < csteps; ++cc) {
#ifdef TC_IN2
        const bool second = cc * (BK / 4) >= TC_IN2;
        __global const float4* src = second ? input2 : input;
        const int cb0 = cc * (BK / 4) - (second ? TC_IN2 : 0);
#else
        __global const float4* src = input;
        const int cb0 = cc * (BK / 4);
#endif
        for (int i0 = 0; i0 < QT; i0 += QB) {
            float4 ra[QB];
#pragma unroll
            for (int i = 0; i < QB; ++i) {
                const int e = tid + (i0 + i) * NT;
                const int q = e / HV, v = e - q * HV;
                const int hz = v / (HX * HY), r = v - hz * (HX * HY), hy = r / HX, hx = r - hy * HX;
                const int iz = bz - 1 + hz, iy = hy - 1, ix = hx - 1;
                const bool ok = e < NQ && iz >= 0 && iz < in_d && iy >= 0 && iy < SH && ix >= 0 && ix < SW;
                const int o = ok ? (cb0 + q) * dhw + (iz * SH + iy) * SW + ix : 0;
                const float4 f = src[o];
                ra[i] = ok ? f : (float4)(0.0f);
            }
#pragma unroll
            for (int i = 0; i < QB; ++i) {
                const int e = tid + (i0 + i) * NT;
                const int q = e / HV, v = e - q * HV;
                if (e < NQ) vstore_half4_rte(ra[i], 0, (__local half*)(As + v * LDA + q * 4));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int kz = 0, ky = 0, kx = 0;
        for (int k = 0; k < 27; k += QK) {
            wt += QK * BK * BN;
            /* (the next chunk's first tile follows this one's last) */
            if (cc < csteps - 1 || k + QK < 27) load_w(bn, wt);
#pragma unroll
            for (int q = 0; q < QK; ++q) {
                const int koff = (kz * HY + ky) * HX + kx;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                    for (int i = 0; i < FM; ++i) {
                        uint a[8];
                        wmma_lda(a, lds_addr(As + (koff + (wm * FM + i) * 16) * LDA + kk * 16), LDA);
#pragma unroll
                        for (int j = 0; j < FN; ++j) wmma_mma(acc[i][j], a, b[q][kk][j]);
                    }
                if (++kx == 3) { kx = 0; if (++ky == 3) { ky = 0; ++kz; } }
            }
#pragma unroll
            for (int q = 0; q < QK; ++q)
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                    for (int j = 0; j < FN; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e) b[q][kk][j][e] = bn[q][kk][j][e];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma_stc(lds_addr(Cs + ((wm * FM + i) * 16) * LDC + j * 16), acc[i][j], LDC);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int e = tid; e < SW * SH * TZ * (BNW / 4); e += NT) {
        const int oq = e / (SW * SH * TZ), v = e - oq * (SW * SH * TZ);
        const int z = v / (SW * SH), r = v - z * (SW * SH), y = r / SW, x = r - y * SW;
        if (bz + z < out_d) {
            /* (padded position (z+1, y+1, x+1) relative to the first output) */
            const int ocb = nblk * (BN / 4) + n0 / 4 + oq;
            output[(size_t)ocb * dhw + ((bz + z) * SH + y) * SW + x] =
                vload4(0, Cs + ((z * HY + y) * HX + x) * LDC + oq * 4) + bias[ocb];
        }
    }
}

#else /* bricks */
#ifndef TY
#define TY 4
#endif
#ifndef TZ
#define TZ 2
#endif
#ifndef BN
#define BN 64
#endif
#define BK 32
#define BM (16 * TY * TZ)
#ifndef NWM
#define NWM 4
#endif
#ifndef NWN
#define NWN 2
#endif
#define NT (32 * NWM * NWN)
#define FM (TY * TZ / NWM)
#define FN (BN / 16 / NWN)
#ifndef SX
#define SX 1
#define SY 1
#define SZ 1
#endif
#define HX (15 * SX + 3)
#define HY ((TY - 1) * SY + 3)
#define HZ ((TZ - 1) * SZ + 3)
#define HV (HX * HY * HZ)
#define LDC (BN + 4)
#define NQ (HV * BK / 4)
#define QT ((NQ + NT - 1) / NT)
#define NBV (BK * BN / 8)
#define LDA (BK + 8)
/* input quads in flight per thread */
#define QB 4
#define A_TILE (HV * LDA)
#define SMEM_AB (A_TILE * 2)
#define SMEM_C (BM * LDC * 4)
#define SMEM (SMEM_AB > SMEM_C ? SMEM_AB : SMEM_C)


__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void conv_3d_buf_tc_halo(__global const float4* restrict input, __global const uint4* restrict weight16,
                    __global const float4* restrict bias, __global float4* restrict output,
                    __private const int in_cblock, __private const int in_d, __private const int in_h,
                    __private const int in_w, __private const int out_d, __private const int out_h,
                    __private const int out_w, __private const int kd, __private const int kh, __private const int kw,
                    __private const int sd, __private const int sh, __private const int sw,
                    __private const int pd, __private const int ph, __private const int pw
#ifdef TC_IN2
                    , __global const float4* restrict input2
#endif
                    ) {
    __local uint4 smem4[(SMEM + 15) / 16] __attribute__((aligned(64)));
    __local ushort* As = (__local ushort*)smem4;
    __local float* Cs  = (__local float*)smem4;
    const int tid = get_local_id(0), warp = tid >> 5, wm = warp % NWM, wn = warp / NWM;
    const int nblk = get_group_id(1);
    const int nx = (out_w + 15) / 16, ny = (out_h + TY - 1) / TY;
    const int g = get_group_id(0);
    const int bx = (g % nx) * 16, by = ((g / nx) % ny) * TY, bz = (g / (nx * ny)) * TZ;
    const int in_dhw = in_d * in_h * in_w, out_dhw = out_d * out_h * out_w;
    const int kvol = 27, csteps = (in_cblock * 4 + BK - 1) / BK;
    __global const uint4* wp = weight16 + (size_t)nblk * csteps * kvol * NBV;

    float acc[FM][FN][8];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
    
    for (int cc = 0; cc < csteps; ++cc) {
        /* tile + halo of 32 channels: fp32 -> fp16 local */
        {
#ifdef TC_IN2
            /* channels split over two buffers, see conv_3d_tc_buf.cl */
            const bool second = cc * (BK / 4) >= TC_IN2;
            __global const float4* src = second ? input2 : input;
            const int cb0 = cc * (BK / 4) - (second ? TC_IN2 : 0);
#else
            __global const float4* src = input;
            const int cb0 = cc * (BK / 4);
#endif
            for (int i0 = 0; i0 < QT; i0 += QB) {
            float4 ra[QB];
#pragma unroll
            for (int i = 0; i < QB; ++i) {
                const int e = tid + (i0 + i) * NT;
                const int q = e / HV, v = e - q * HV;
                const int hz = v / (HX * HY), r = v - hz * (HX * HY), hy = r / HX, hx = r - hy * HX;
                const int iz = bz * SZ - pd + hz, iy = by * SY - ph + hy, ix = bx * SX - pw + hx;
                const bool ok = e < NQ && iz >= 0 && iz < in_d && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w;
                /* always a valid address: a guarded load is split into scalars */
                const int o = ok ? (cb0 + q) * in_dhw + (iz * in_h + iy) * in_w + ix : 0;
                const float4 f = src[o];
                ra[i] = ok ? f : (float4)(0.0f);
            }
#pragma unroll
            for (int i = 0; i < QB; ++i) {
                const int e = tid + (i0 + i) * NT;
                const int q = e / HV, v = e - q * HV;
                if (e < NQ) vstore_half4_rte(ra[i], 0, (__local half*)(As + v * LDA + q * 4));
            }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        /* weights straight from global memory into fragments, one step ahead;
         * the tile is read-only here, so the steps need no barrier */
        __global const ushort* wt = (__global const ushort*)(wp + (size_t)cc * 27 * NBV);
        uint b[2][FN][8];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int j = 0; j < FN; ++j) wmma_ldbg(b[kk][j], wt + kk * 16 * BN + (wn * FN + j) * 16, BN);
        int kz = 0, ky = 0, kx = 0;
        for (int k = 0; k < 27; ++k) {
            const int aoff = ((kz * HY + ky) * HX + kx) * LDA;
            uint bn[2][FN][8];
            wt += BK * BN;
            if (k < 26) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                    for (int j = 0; j < FN; ++j) wmma_ldbg(bn[kk][j], wt + kk * 16 * BN + (wn * FN + j) * 16, BN);

            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint a[FM][8];
#pragma unroll
                for (int i = 0; i < FM; ++i) {
                    const int f = wm * FM + i;
                    wmma_lda(a[i], lds_addr(As + aoff + ((f / TY) * SZ * HY + (f % TY) * SY) * HX * LDA + kk * 16), SX * LDA);
                }
#pragma unroll
                for (int j = 0; j < FN; ++j)
#pragma unroll
                    for (int i = 0; i < FM; ++i) wmma_mma(acc[i][j], a[i], b[kk][j]);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk)
#pragma unroll
                for (int j = 0; j < FN; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) b[kk][j][e] = bn[kk][j][e];
            if (++kx == 3) { kx = 0; if (++ky == 3) { ky = 0; ++kz; } }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    /* accumulators -> local memory -> coalesced NC4DHW4 stores */
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) {
            wmma_stc(lds_addr(Cs + ((wm * FM + i) * 16) * LDC + (wn * FN + j) * 16), acc[i][j], LDC);
        }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int e = tid; e < BM * (BN / 4); e += NT) {
        const int v = e % BM, oq = e / BM;
        const int ox = bx + (v & 15), oy = by + (v >> 4) % TY, oz = bz + (v >> 4) / TY;
        if (ox < out_w && oy < out_h && oz < out_d) {
            const int ocb = nblk * (BN / 4) + oq;
            output[(size_t)ocb * out_dhw + (oz * out_h + oy) * out_w + ox] = vload4(0, Cs + v * LDC + oq * 4) + bias[ocb];
        }
    }
}

#endif

#endif /* MNN_NV_SM */
