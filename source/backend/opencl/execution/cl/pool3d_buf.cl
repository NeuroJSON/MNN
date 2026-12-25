#ifdef MNN_SUPPORT_FP16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif

/* Average Pooling3D by kernel (KD, KH, KW) == stride, no padding, on NC4HW4:
 * global size (W, H, D * C/4) of the output */
__kernel void pool3d_avg(__global const FLOAT4* restrict input,
                         __global FLOAT4* restrict output,
                         __private const int out_d,
                         __private const int out_h,
                         __private const int out_w,
                         __private const int cblocks) {
    const int x = get_global_id(0), y = get_global_id(1), zc = get_global_id(2);
    if (x >= out_w || y >= out_h || zc >= out_d * cblocks) return;
    const int in_h = out_h * KH, in_w = out_w * KW;
    __global const FLOAT4* p = input + ((size_t)zc * KD * in_h + y * KH) * in_w + x * KW;
    float4 s = (float4)0;
#pragma unroll
    for (int k = 0; k < KD; ++k)
#pragma unroll
        for (int j = 0; j < KH; ++j)
#pragma unroll
            for (int i = 0; i < KW; ++i) {
                s += convert_float4(p[((size_t)k * in_h + j) * in_w + i]);
            }
    output[((size_t)zc * out_h + y) * out_w + x] = CONVERT_FLOAT4(s * (1.0f / (KD * KH * KW)));
}
