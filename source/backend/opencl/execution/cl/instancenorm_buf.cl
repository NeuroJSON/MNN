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
 *                          chunk's count, mean and M2 (two passes over the
 *                          chunk, which stays in cache)
 *   instancenorm_finalize  one work-item per row: merge the chunks (Chan et
 *                          al.), fold gamma / beta into scale / shift
 *   instancenorm_norm      one work-item per float4 of the output; with -DRELU
 *                          also the (leaky) ReLU the converter fused in
 *                          (BatchNorm.Adata = {slope})
 */
#ifndef SPLIT_LOCAL
#define SPLIT_LOCAL 256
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

    float4 s = (float4)0;
    for (int i = begin + lid; i < end; i += SPLIT_LOCAL) {
        s += convert_float4(p[i]);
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
    for (int i = begin + lid; i < end; i += SPLIT_LOCAL) {
        const float4 d = convert_float4(p[i]) - mean;
        q += d * d;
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

__kernel void instancenorm_finalize(__global const float4* restrict stats,
                                    __global float4* restrict rowstat,
                                    __global const float4* restrict gamma,
                                    __global const float4* restrict beta,
                                    __private const int chunks,
                                    __private const int rows,
                                    __private const int batch,
                                    __private const float epsilon) {
    const int row = get_global_id(0);
    if (row >= rows) return;
    __global const float4* s = stats + (size_t)row * chunks * 3;
    float4 n = (float4)0, mean = (float4)0, m2 = (float4)0;
    for (int c = 0; c < chunks; ++c) {
        const float4 nb = s[c * 3], mb = s[c * 3 + 1], m2b = s[c * 3 + 2];
        const float4 tot = n + nb;
        const float4 delta = mb - mean;
        mean += delta * (nb / tot);
        m2 += m2b + delta * delta * (n * nb / tot);
        n = tot;
    }
    const int cb = row / batch;                     /* rows are [C/4][N] */
    const float4 scale = gamma[cb] * rsqrt(m2 / n + (float4)epsilon);
    rowstat[row * 2]     = scale;
    rowstat[row * 2 + 1] = beta[cb] - mean * scale;
}

__kernel void instancenorm_norm(__private const int global_dim0,
                                __private const int global_dim1,
                                __global const FLOAT4* restrict input,
                                __global FLOAT4* restrict output,
                                __global const float4* restrict rowstat,
                                __private const int area,
                                __private const float slope) {
    const int x   = get_global_id(0);
    const int row = get_global_id(1);
    if (x >= global_dim0 || row >= global_dim1) return;
    const size_t i = (size_t)row * area + x;
    float4 v = convert_float4(input[i]) * rowstat[row * 2] + rowstat[row * 2 + 1];
#ifdef RELU
    v = select(v * slope, v, isgreater(v, (float4)0));   /* the fused (Leaky)ReLU */
#endif
    output[i] = CONVERT_FLOAT4(v);
}
