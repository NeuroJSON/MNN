#include "opencl_source_map.hpp" 
namespace MNN { 
#ifndef MNN_OPENCL_BUFFER_CLOSED
const char* pool3d_buf = 
"#ifdef MNN_SUPPORT_FP16\n"
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#endif\n"
"/* Average Pooling3D by kernel (KD,KH,KW) == stride,no padding,on NC4HW4:\n"
"*global size (W,H,D*C/4) of the output */\n"
"__kernel void pool3d_avg(__global const FLOAT4* restrict input,\n"
" __global FLOAT4* restrict output,\n"
" __private const int out_d,\n"
" __private const int out_h,\n"
" __private const int out_w,\n"
" __private const int cblocks) {\n"
" const int x=get_global_id(0),y=get_global_id(1),zc=get_global_id(2);\n"
" if (x >= out_w || y >= out_h || zc >= out_d*cblocks) return;\n"
" const int in_h=out_h*KH,in_w=out_w*KW;\n"
" __global const FLOAT4* p=input+((size_t)zc*KD*in_h+y*KH)*in_w+x*KW;\n"
" float4 s=(float4)0;\n"
"#pragma unroll\n"
" for (int k=0; k<KD; ++k)\n"
"#pragma unroll\n"
" for (int j=0; j<KH; ++j)\n"
"#pragma unroll\n"
" for (int i=0; i<KW; ++i) {\n"
" s += convert_float4(p[((size_t)k*in_h+j)*in_w+i]);\n"
" }\n"
" output[((size_t)zc*out_h+y)*out_w+x]=CONVERT_FLOAT4(s*(1.0f/(KD*KH*KW)));\n"
"}\n"
;
#endif
}
