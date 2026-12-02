/*
 * Attention without a KV cache, any query and key lengths (cross attention),
 * an optional additive float mask broadcast over batch, heads and queries:
 *
 *   out[b, q, h, :] = softmax_j(scale * Q[b, q, h, :] . K[b, j, h, :] + mask[b, h, q, j]) V[b, j, h, :]
 *
 * Q [B, Lq, H, D], K and V [B, Lk, H, D], out [B, Lq, H * D], fp32 buffers
 * in plain (NCHW) order. mask element (b, h, q, j) at b * ms.x + h * ms.y +
 * q * ms.z + j (a stride 0 broadcasts); no mask: -DNO_MASK. D: -DHD (a
 * multiple of 16 for the tensor cores, of 4 otherwise).
 *
 * flash_attn_tc (NVIDIA sm_75+, inline PTX as conv_3d_tc_buf.cl; the host
 * builds it with -DMNN_NV_SM): FlashAttention-2. A work-group of 4 warps
 * takes 64 queries of one (b, h), a warp 16 of them; key / value tiles of 64
 * go through local memory in fp16; S = Q K^T and O += P V on the tensor
 * cores (fp32 accumulation) with the softmax online in registers: P's
 * accumulator fragments are the A fragments of the second product.
 * Global size (ceil(Lq / 64) * 128, H, B), local (128, 1, 1).
 *
 * flash_attn: the same online softmax in fp32 on any device, a work-item
 * per query, key / value tiles of 32 in local memory; buffers of MNN's FLOAT
 * (fp16 storage where the backend uses it).
 * Global size (ceil(Lq / 64) * 64, H, B), local (64, 1, 1).
 */
#ifndef HD
#define HD 64
#endif
#define LOG2E 1.4426950408889634f

#ifdef MNN_NV_SM
#if MNN_NV_SM >= 75
#define BQ 64
#define BKV 64
#define NTA 128
#define LDS (HD + 8)                 /* local row stride (halves) */
#define NKQ (BKV * HD / 4)           /* float4s of a K (or V) tile */
#define KPT (NKQ / NTA)

static inline uint lds_addr(__local const void* p) {
    return (uint)(size_t)p;
}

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

static inline void mma16816(float* c, uint a0, uint a1, uint a2, uint a3, uint b0, uint b1) {
#if MNN_NV_SM >= 80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a2), "r"(a3), "r"(b1));
#endif
}

/* two floats -> one register of two halves (lo in the low half) */
static inline uint pack_h2(float lo, float hi) {
    uint r;
    asm("{.reg .f16 l, h; cvt.rn.f16.f32 l, %1; cvt.rn.f16.f32 h, %2; mov.b32 %0, {l, h};}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

static inline float shfl_xor(float v, int m) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(m));
    return r;
}

/* rows [r0, r0 + 64) of a [L, H, D] matrix, head h -> registers (zero past L) */
static inline void load_tile(float4* r, __global const float4* restrict src, const int r0, const int L,
                             const int rowq, const int tid) {
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int e = tid + i * NTA;
        const int row = e / (HD / 4), q = e % (HD / 4);
        r[i] = r0 + row < L ? src[(size_t)(r0 + row) * rowq + q] : (float4)(0.0f);
    }
}

static inline void store_tile(const float4* r, __local ushort* t, const int tid) {
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int e = tid + i * NTA;
        vstore_half4_rte(r[i], 0, (__local half*)(t + (e / (HD / 4)) * LDS + (e % (HD / 4)) * 4));
    }
}

__kernel __attribute__((reqd_work_group_size(NTA, 1, 1)))
void flash_attn_tc(__global const float4* restrict Q,
                   __global const float4* restrict K,
                   __global const float4* restrict V,
                   __global const float* restrict mask,
                   __global float* restrict out,
                   __private const int Lq,
                   __private const int Lk,
                   __private const int4 ms,      /* mask strides: batch, head, query (0: broadcast) */
                   __private const float scale) {
    __local uint4 smem4[(3 * BQ * LDS * 2 + 15) / 16] __attribute__((aligned(32)));
    __local ushort* Qs = (__local ushort*)smem4;   /* [BQ][LDS], then K's double buffer */
    __local ushort* Ks = Qs + BQ * LDS;           /* [BKV][LDS] */
    __local ushort* Vs = Ks + BKV * LDS;          /* [BKV][LDS] */

    const int tid = get_local_id(0), lane = tid & 31, warp = tid >> 5;
    const int q0 = get_group_id(0) * BQ, h = get_group_id(1), b = get_group_id(2), H = get_num_groups(1);
    const int rowq = H * HD / 4;                  /* float4s from one token to the next */
    __global const float4* Qb = Q + ((size_t)b * Lq * H + h) * (HD / 4);
    __global const float4* Kb = K + ((size_t)b * Lk * H + h) * (HD / 4);
    __global const float4* Vb = V + ((size_t)b * Lk * H + h) * (HD / 4);

    float4 rk[KPT], rv[KPT];
    load_tile(rk, Qb, q0, Lq, rowq, tid);
    store_tile(rk, Qs, tid);
    barrier(CLK_LOCAL_MEM_FENCE);
    /* this warp's 16 query rows as A fragments, all of D */
    uint qa[HD / 16][4];
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
        ldsm_x4(qa[kk], lds_addr(Qs + (warp * 16 + (lane & 15)) * LDS + kk * 16 + (lane >> 4) * 8));
    }

    const int r0 = q0 + warp * 16 + (lane >> 2);   /* this lane's two rows: r0, r0 + 8 */
    const float sl = scale * LOG2E;
#ifndef NO_MASK
    __global const float* mrow0 = mask + (size_t)b * ms.x + (size_t)h * ms.y + (size_t)min(r0, Lq - 1) * ms.z;
    __global const float* mrow1 = mask + (size_t)b * ms.x + (size_t)h * ms.y + (size_t)min(r0 + 8, Lq - 1) * ms.z;
#endif
    float o[HD / 8][4];
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    }
    float mx0 = -1e30f, mx1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int ntiles = (Lk + BKV - 1) / BKV;
    load_tile(rk, Kb, 0, Lk, rowq, tid);
    load_tile(rv, Vb, 0, Lk, rowq, tid);
    for (int t = 0; t < ntiles; ++t) {
        const int k0 = t * BKV;
        barrier(CLK_LOCAL_MEM_FENCE);               /* the last tile's reads are done (and Q's) */
        store_tile(rk, Ks, tid);
        store_tile(rv, Vs, tid);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (t + 1 < ntiles) {                       /* the next tile lands while this one computes */
            load_tile(rk, Kb, k0 + BKV, Lk, rowq, tid);
            load_tile(rv, Vb, k0 + BKV, Lk, rowq, tid);
        }
        /* S = Q K^T: 16 x 64, eight n8 tiles */
        float s[BKV / 8][4];
#pragma unroll
        for (int n = 0; n < BKV / 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        }
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
#pragma unroll
            for (int n = 0; n < BKV / 16; ++n) {
                uint kb[4];
                ldsm_x4(kb, lds_addr(Ks + (n * 16 + (lane & 7) + ((lane >> 4) & 1) * 8) * LDS + kk * 16 +
                                     ((lane >> 3) & 1) * 8));
                mma16816(s[2 * n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], kb[0], kb[1]);
                mma16816(s[2 * n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], kb[2], kb[3]);
            }
        }
        /* scale, mask, the online softmax (log2 domain) */
        float m0 = mx0, m1 = mx1;
#pragma unroll
        for (int n = 0; n < BKV / 8; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = k0 + n * 8 + (lane & 3) * 2 + e;
                float v0 = s[n][e] * sl, v1 = s[n][2 + e] * sl;
#ifndef NO_MASK
                if (j < Lk) {
                    v0 += mrow0[j] * LOG2E;
                    v1 += mrow1[j] * LOG2E;
                }
#endif
                if (j >= Lk) {
                    v0 = v1 = -1e30f;
                }
                s[n][e] = v0;
                s[n][2 + e] = v1;
                m0 = fmax(m0, v0);
                m1 = fmax(m1, v1);
            }
        }
        m0 = fmax(m0, shfl_xor(m0, 1));
        m0 = fmax(m0, shfl_xor(m0, 2));
        m1 = fmax(m1, shfl_xor(m1, 1));
        m1 = fmax(m1, shfl_xor(m1, 2));
        const float c0 = native_exp2(mx0 - m0), c1 = native_exp2(mx1 - m1);
        mx0 = m0;
        mx1 = m1;
        l0 *= c0;
        l1 *= c1;
#pragma unroll
        for (int j = 0; j < HD / 8; ++j) {
            o[j][0] *= c0;
            o[j][1] *= c0;
            o[j][2] *= c1;
            o[j][3] *= c1;
        }
#pragma unroll
        for (int n = 0; n < BKV / 8; ++n) {
            s[n][0] = native_exp2(s[n][0] - m0);
            s[n][1] = native_exp2(s[n][1] - m0);
            s[n][2] = native_exp2(s[n][2] - m1);
            s[n][3] = native_exp2(s[n][3] - m1);
            l0 += s[n][0] + s[n][1];
            l1 += s[n][2] + s[n][3];
        }
        /* O += P V: P's C fragments, two n8 tiles a k16 step, are A fragments */
#pragma unroll
        for (int kk = 0; kk < BKV / 16; ++kk) {
            const uint a0 = pack_h2(s[2 * kk][0], s[2 * kk][1]);
            const uint a1 = pack_h2(s[2 * kk][2], s[2 * kk][3]);
            const uint a2 = pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            const uint a3 = pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                uint vb[4];
                ldsm_x4_trans(vb, lds_addr(Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDS + n * 16 +
                                           (lane >> 4) * 8));
                mma16816(o[2 * n], a0, a1, a2, a3, vb[0], vb[1]);
                mma16816(o[2 * n + 1], a0, a1, a2, a3, vb[2], vb[3]);
            }
        }
    }
    /* the row sums over the quad, then O / l */
    l0 += shfl_xor(l0, 1);
    l0 += shfl_xor(l0, 2);
    l1 += shfl_xor(l1, 1);
    l1 += shfl_xor(l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    __global float* ob = out + ((size_t)b * Lq * H + h) * HD;
#pragma unroll
    for (int j = 0; j < HD / 8; ++j) {
        const int d = j * 8 + (lane & 3) * 2;
        if (r0 < Lq) {
            vstore2((float2)(o[j][0] * i0, o[j][1] * i0), 0, ob + (size_t)r0 * H * HD + d);
        }
        if (r0 + 8 < Lq) {
            vstore2((float2)(o[j][2] * i1, o[j][3] * i1), 0, ob + (size_t)(r0 + 8) * H * HD + d);
        }
    }
}
#endif /* MNN_NV_SM >= 75 */
#endif /* MNN_NV_SM */

#define GQ 64
#define GKV 32

__kernel __attribute__((reqd_work_group_size(GQ, 1, 1)))
void flash_attn(__global const FLOAT4* restrict Q,
                __global const FLOAT4* restrict K,
                __global const FLOAT4* restrict V,
                __global const FLOAT* restrict mask,
                __global FLOAT4* restrict out,
                __private const int Lq,
                __private const int Lk,
                __private const int4 ms,
                __private const float scale) {
    __local float4 Kt[GKV][HD / 4];
    __local float4 Vt[GKV][HD / 4];
    const int tid = get_local_id(0);
    const int q = get_group_id(0) * GQ + tid, h = get_group_id(1), b = get_group_id(2), H = get_num_groups(1);
    const int rowq = H * HD / 4;
    __global const FLOAT4* Kb = K + ((size_t)b * Lk * H + h) * (HD / 4);
    __global const FLOAT4* Vb = V + ((size_t)b * Lk * H + h) * (HD / 4);
    float4 qv[HD / 4], o[HD / 4];
    const int qc = min(q, Lq - 1);
#pragma unroll
    for (int d = 0; d < HD / 4; ++d) {
        qv[d] = convert_float4(Q[((size_t)b * Lq * H + (size_t)qc * H + h) * (HD / 4) + d]) * (scale * LOG2E);
        o[d] = (float4)(0.0f);
    }
#ifndef NO_MASK
    __global const FLOAT* mrow = mask + (size_t)b * ms.x + (size_t)h * ms.y + (size_t)qc * ms.z;
#endif
    float mx = -1e30f, l = 0.0f;
    for (int k0 = 0; k0 < Lk; k0 += GKV) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = tid; e < GKV * HD / 4; e += GQ) {
            const int r = e / (HD / 4), c = e % (HD / 4);
            const bool in = k0 + r < Lk;
            Kt[r][c] = in ? convert_float4(Kb[(size_t)(k0 + r) * rowq + c]) : (float4)(0.0f);
            Vt[r][c] = in ? convert_float4(Vb[(size_t)(k0 + r) * rowq + c]) : (float4)(0.0f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int n = min(GKV, Lk - k0);
        for (int j = 0; j < n; ++j) {
            float4 a = (float4)(0.0f);
#pragma unroll
            for (int d = 0; d < HD / 4; ++d) {
                a = fma(qv[d], Kt[j][d], a);
            }
            float sv = a.x + a.y + a.z + a.w;
#ifndef NO_MASK
            sv += (float)mrow[k0 + j] * LOG2E;
#endif
            const float mn = fmax(mx, sv);
            const float c = native_exp2(mx - mn), p = native_exp2(sv - mn);
            mx = mn;
            l = l * c + p;
#pragma unroll
            for (int d = 0; d < HD / 4; ++d) {
                o[d] = fma((float4)(p), Vt[j][d], o[d] * c);
            }
        }
    }
    if (q < Lq) {
        const float il = 1.0f / l;
#pragma unroll
        for (int d = 0; d < HD / 4; ++d) {
            out[((size_t)b * Lq * H + (size_t)q * H + h) * (HD / 4) + d] = CONVERT_FLOAT4(o[d] * il);
        }
    }
}
