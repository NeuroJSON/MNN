#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

/*
 * InstanceNorm (ONNX InstanceNormalization) on the NC4HW4 buffer layout:
 * per (channel, batch) mean and variance over the spatial dims, then
 * y = x * scale + shift with scale = gamma / sqrt(var + eps) and
 * shift = beta - mean * scale. No layout change: the input is
 * [C/4][N][area][4], one "row" of `area` float4s per (channel block, batch),
 * each float4 lane a separate channel.
 *
 *   instancenorm_stats     one work-group per (row, chunk): per lane, the
 *                          chunk's count, mean and M2 (two passes, the second
 *                          over the values kept in registers)
 *   instancenorm_finalize  one work-group per row: merge the chunks (Chan et
 *                          al.), fold gamma / beta into scale / shift
 *   instancenorm_norm      one work-item per float4 of the output; with -DRELU
 *                          also the (leaky) ReLU the converter fused in
 *                          (BatchNorm.Adata = {slope}); with -DRESIDUAL a second
 *                          input of the same shape is added before the ReLU
 */
#ifndef SPLIT_LOCAL
#define SPLIT_LOCAL 256
#endif

/* float4s per work-item of a chunk (the host sizes the chunks by it) */
#ifndef PER_ITEM
#define PER_ITEM 8
#endif

__kernel void instancenorm_stats(__global const FLOAT4* restrict input,
                                 __global float4* restrict stats,
                                 __private const int area,
                                 __private const int chunk4,
                                 __private const int chunks) {
    __local float4 red[SPLIT_LOCAL];
    const int lid   = get_local_id(0);
    const int chunk = get_group_id(0);
    const int row   = get_global_id(1);
    const int begin = chunk * chunk4;
    const int end   = min(begin + chunk4, area);
    __global const FLOAT4* p = input + (size_t)row * area;
    const float n = (float)(end - begin);

    /* the item's values stay in registers for the second pass. Past the end:
     * an always valid address, and weight 0 */
    float4 v[PER_ITEM];
    float w[PER_ITEM];
    float4 s = (float4)0;
#pragma unroll
    for (int j = 0; j < PER_ITEM; ++j) {
        const int i = begin + lid + j * SPLIT_LOCAL;
        const bool ok = i < end;
        v[j] = convert_float4(p[ok ? i : begin]);
        w[j] = ok ? 1.0f : 0.0f;
        s += v[j] * w[j];
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = SPLIT_LOCAL / 2; k > 0; k >>= 1) {
        if (lid < k) red[lid] += red[lid + k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float4 mean = red[0] / n;
    barrier(CLK_LOCAL_MEM_FENCE);

    float4 q = (float4)0;
#pragma unroll
    for (int j = 0; j < PER_ITEM; ++j) {
        const float4 d = v[j] - mean;
        q += d * d * w[j];
    }
    red[lid] = q;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = SPLIT_LOCAL / 2; k > 0; k >>= 1) {
        if (lid < k) red[lid] += red[lid + k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        __global float4* o = stats + ((size_t)row * chunks + chunk) * 3;
        o[0] = (float4)n;
        o[1] = mean;
        o[2] = red[0];
    }
}

/* (n, mean, m2) += (nb, mb, m2b); an empty second part changes nothing */
#define INSTANCENORM_MERGE(n, mean, m2, nb, mb, m2b)            \
    if ((nb) > 0.0f) {                                          \
        const float tot_    = (n) + (nb);                       \
        const float4 delta_ = (mb) - (mean);                    \
        (m2) += (m2b) + delta_ * delta_ * ((n) * (nb) / tot_);  \
        (mean) += delta_ * ((nb) / tot_);                       \
        (n) = tot_;                                             \
    }

#define FIN_LOCAL 64
__kernel __attribute__((reqd_work_group_size(FIN_LOCAL, 1, 1)))
void instancenorm_finalize(__global const float4* restrict stats,
                           __global float4* restrict rowstat,
                           __global const float4* restrict gamma,
                           __global const float4* restrict beta,
                           __private const int chunks,
                           __private const int batch,
                           __private const float epsilon) {
    __local float ln[FIN_LOCAL];
    __local float4 lmean[FIN_LOCAL];
    __local float4 lm2[FIN_LOCAL];
    const int lid = get_local_id(0);
    const int row = get_group_id(0);
    __global const float4* s = stats + (size_t)row * chunks * 3;
    float n = 0.0f;
    float4 mean = (float4)0, m2 = (float4)0;
    for (int c = lid; c < chunks; c += FIN_LOCAL) {
        const float nb = s[c * 3].x;
        INSTANCENORM_MERGE(n, mean, m2, nb, s[c * 3 + 1], s[c * 3 + 2])
    }
    ln[lid] = n; lmean[lid] = mean; lm2[lid] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = FIN_LOCAL / 2; k > 0; k >>= 1) {
        if (lid < k) {
            const float nb = ln[lid + k];
            INSTANCENORM_MERGE(ln[lid], lmean[lid], lm2[lid], nb, lmean[lid + k], lm2[lid + k])
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const int cb = row / batch;                     /* rows are [C/4][N] */
        const float4 scale = gamma[cb] * rsqrt(lm2[0] / ln[0] + (float4)epsilon);
        rowstat[row * 2]     = scale;
        rowstat[row * 2 + 1] = beta[cb] - lmean[0] * scale;
    }
}

__kernel void instancenorm_norm(__private const int global_dim0,
                                __private const int global_dim1,
                                __global const FLOAT4* restrict input,
                                __global FLOAT4* restrict output,
                                __global const float4* restrict rowstat,
                                __private const int area,
                                __private const float slope
#ifdef RESIDUAL
                                , __global const FLOAT4* restrict residual
#endif
                                ) {
    const int x   = get_global_id(0);
    const int row = get_global_id(1);
    if (x >= global_dim0 || row >= global_dim1) return;
    const size_t i = (size_t)row * area + x;
    float4 v = convert_float4(input[i]) * rowstat[row * 2] + rowstat[row * 2 + 1];
#ifdef RESIDUAL
    v += convert_float4(residual[i]);
#endif
#ifdef RELU
    v = select(v * slope, v, isgreater(v, (float4)0));   /* the fused (Leaky)ReLU */
#endif
    output[i] = CONVERT_FLOAT4(v);
}
