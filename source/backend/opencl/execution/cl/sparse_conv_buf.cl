/*
 * SparseConv3D (see shape/ShapeSparseConv3D.cpp) without tensor cores: one work item
 * per output row and four output channels, the fp32 weights [KV][Ci][Co], the input
 * and output row-major in the backend's float type:
 *
 *     out[b][m][o] = bias[o] + sum_k sum_c in[b][nbr[k][m]][c] * w[k][c][o]
 *
 * nbr [KV][MB] int32; a neighbour out of [0, Nin) is absent (-DNO_NBR: row m reads
 * row m). Global size (ceil(Co / 4), B * MB).
 */
#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

__kernel void sparse_conv(__global const FLOAT* restrict input,
                          __global const int* restrict nbr,
                          __global const float* restrict weight,
                          __global const float* restrict bias,
                          __global FLOAT* restrict output,
                          __private const int M,
                          __private const int MB,
                          __private const int Nin,
                          __private const int Ci,
                          __private const int KV,
                          __private const int Co) {
    const int o = get_global_id(0) * 4;
    const int row = get_global_id(1);
    if (o >= Co || row >= M) {
        return;
    }
    const int b = row / MB, m = row - b * MB;
    const int n = min(4, Co - o);
    float acc[4];
    for (int j = 0; j < 4; ++j) {
        acc[j] = j < n ? bias[o + j] : 0.0f;
    }
    for (int k = 0; k < KV; ++k) {
#ifdef NO_NBR
        const int r = m;
#else
        const int r = nbr[(size_t)k * MB + m];
#endif
        if (r < 0 || r >= Nin) {
            continue;
        }
        __global const FLOAT* in = input + ((size_t)b * Nin + r) * Ci;
        __global const float* w = weight + (size_t)k * Ci * Co + o;
        for (int c = 0; c < Ci; ++c) {
            const float v = (float)in[c];
            __global const float* wc = w + (size_t)c * Co;
            for (int j = 0; j < 4; ++j) {
                if (j < n) {
                    acc[j] += v * wc[j];
                }
            }
        }
    }
    __global FLOAT* out = output + (size_t)row * Co + o;
    for (int j = 0; j < 4; ++j) {
        if (j < n) {
            out[j] = (FLOAT)acc[j];
        }
    }
}
