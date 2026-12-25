//
//  Conv3DBufExecution.hpp
//  MNN
//
//  Native 3D convolution for MNN's OpenCL buffer backend.
//
//  Without this, MNN's converter rewrites every Conv3D into ~40 Conv2D
//  + Im2Col + Unpack + Transpose ops at conversion time
//  (Convolution3DTurn2D, in tools/converter/source/optimizer/merge/),
//  blowing a single forward pass of SIAM's ResEnc-UNet up to
//  ~3300 small kernel launches and creating a launch-bound GPU
//  profile that wastes ~90 % of GPU time waiting between dispatches.
//  Registering this Execution causes MNN's runtime op-creator path to
//  pick us up for OpType_Convolution3D, BUT for the runtime to even
//  see Conv3D ops, the .mnn must have been produced with
//  `mnnconvert --optimizeLevel 0` (or with the converter patched to
//  skip Convolution3DTurn2D for ops whose target backend has a native
//  Conv3D registered).
//
//  Supports the SIAM v0.3 ResEnc-UNet's full Conv3D shape set:
//      kernel 1x1x1   stride (1,1,1) pad (0,0,0)
//      kernel 3x3x3   stride (1,1,1) pad (1,1,1)
//      kernel 3x3x3   stride (2,2,2) pad (1,1,1)
//      kernel 3x3x3   stride (2,2,1) pad (1,1,1)
//  All group=1, dilation=1.

#ifndef MNN_OPENCL_BUFFER_CLOSED

#ifndef Conv3DBufExecution_hpp
#define Conv3DBufExecution_hpp

#include "backend/opencl/execution/image/CommonExecution.hpp"

namespace MNN {
namespace OpenCL {

class Conv3DBufExecution : public CommonExecution {
public:
    Conv3DBufExecution(const std::vector<Tensor*>& inputs,
                       const std::vector<Tensor*>& outputs,
                       const MNN::Op* op,
                       Backend* backend);
    virtual ~Conv3DBufExecution() = default;

    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs,
                                const std::vector<Tensor*>& outputs) override;

private:
    OpenCLBackend* mOpenCLBackend = nullptr;

    // Convolution3DCommon parameters (cached from the op at ctor time).
    int mKernelD = 0, mKernelH = 0, mKernelW = 0;
    int mStrideD = 0, mStrideH = 0, mStrideW = 0;
    int mPadD    = 0, mPadH    = 0, mPadW    = 0;
    int mOutputChannels = 0;
    int mInputChannels  = 0;

    // GPU-side weight + bias buffers, populated at construction time.
    // Weights are stored as a plain (Cout, Cin, Kd, Kh, Kw) FLOAT (fp16
    // or fp32 depending on precision) buffer matching the kernel's
    // access pattern.
    std::shared_ptr<cl::Buffer> mKernelBuffer;
    std::shared_ptr<cl::Buffer> mBiasBuffer;

    // Kernel variants:
    //   mKernelNC4    : NC4HW4 in/out, 1 output float4 per work-item
    //   mKernelNC4T22 : NC4HW4 in/out, 2x2 (H,W) output tile per work-item
    //                   (3-4x faster for the SIAM-dominant Cin/Cout=64..256
    //                    3x3x3 stride=1 shapes; same numerical output up to
    //                    fp32 reduction-order noise).
    //   mKernelNCHW   : NCHW reader for inputs taken directly from a
    //                   MEMORY_VIRTUAL Region's NCHW source.
    // Picked per-encode based on input layout + shape.
    // conv_3d_buf_tc (conv_3d_tc_buf.cl): NVIDIA sm_70+ tensor cores via inline
    // PTX WMMA, fp16 inputs / fp32 accumulation, with its own fp16 weight copy
    // packed W16[Cout/BN][Cin/32][Kvol][32][BN]. Used when mTcBN > 0.
    std::shared_ptr<KernelWrap> mKernelTC = nullptr;
    std::shared_ptr<KernelWrap> mKernelTCNchw = nullptr;   // NCHW (network-input) variant
    std::shared_ptr<cl::Buffer> mKernelBuffer16;
    int mTcBN = 0;
    // Two inputs (a Concat along the channels, read in place): the channels of the
    // first one. The tensor-core kernels take both buffers when it is a multiple of
    // 32; otherwise conv_3d_concat fills mConcat first.
    int mSplit = 0;
    bool mTcSplit = false;
    std::shared_ptr<Tensor> mConcat;
    // few-channel NCHW input (the network's first convolution), densely packed K
    std::shared_ptr<KernelWrap> mKernelTCFlat = nullptr;
    std::shared_ptr<cl::Buffer> mKernelBufferFlat;
    // 3x3x3 by output bricks or padded slabs with a shared halo
    // (conv_3d_tc_halo_buf.cl), same weights as mKernelTC. Picks the variant for
    // the output's size; false where the general kernel is as fast.
    bool haloKernel(int D, int H, int W);
    std::shared_ptr<KernelWrap> mKernelTCHalo = nullptr;
    bool mHaloOk = false;
    std::shared_ptr<KernelWrap> mKernelNC4    = nullptr;
    std::shared_ptr<KernelWrap> mKernelNC4T22 = nullptr;
    std::shared_ptr<KernelWrap> mKernelNCHW   = nullptr;
    uint32_t mMaxWGS_NC4    = 1;
    uint32_t mMaxWGS_NC4T22 = 1;
    uint32_t mMaxWGS_NCHW   = 1;
    // conv_3d_buf_opt (FLOAT4-typed, register-blocked) at three TW x TH tiles,
    // picked per output size in onEncode: large volumes {4,2}, mid {2,2},
    // small / deep layers {1,1} (more work-items).
    struct OptKernel {
        std::shared_ptr<KernelWrap> kernel;
        int tw = 1;
        int th = 1;
        uint32_t maxWGS = 1;
    };
    OptKernel mOpt[3];

    // Per-launch global / local work sizes resolved in onEncode().
    std::vector<uint32_t> mGWS{1, 1, 1};
    std::vector<uint32_t> mLWS{1, 1, 1};
    uint32_t mMaxWorkGroupSize = 1;
};

} // namespace OpenCL
} // namespace MNN
#endif /* Conv3DBufExecution_hpp */
#endif /* MNN_OPENCL_BUFFER_CLOSED */
