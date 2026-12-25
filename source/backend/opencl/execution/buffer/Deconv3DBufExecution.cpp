//
//  Deconv3DBufExecution.cpp
//  MNN
//
//  Native 3D transposed convolution for the OpenCL buffer backend.
//  See Deconv3DBufExecution.hpp for the why & how.

#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/execution/buffer/Deconv3DBufExecution.hpp"
#include "backend/opencl/execution/buffer/Conv3DTcCommon.hpp"
#include "core/Macro.h"
#include "core/Conv3DWeight.hpp"
#include "core/TensorUtils.hpp"

#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <map>
#include <tuple>
#include <vector>

namespace MNN {
namespace OpenCL {

typedef std::tuple<int, int, int, int, int, int, int, int> Deconv3DSig;

static inline int up_div(int x, int d) {
    return (x + d - 1) / d;
}

static inline uint16_t float_to_half(float f) {
    /* Same IEEE 754 round-to-nearest cast as Conv3DBufExecution; flushes
     * sub-normals to zero (ConvTranspose weights are bounded). */
    const uint32_t b   = *reinterpret_cast<const uint32_t*>(&f);
    const uint32_t sgn = (b >> 16) & 0x8000;
    const int32_t  e   = ((b >> 23) & 0xff) - 127 + 15;
    const uint32_t m   = b & 0x7fffff;

    if (e <= 0) {
        return static_cast<uint16_t>(sgn);
    }

    if (e >= 31) {
        return static_cast<uint16_t>(sgn | 0x7c00);
    }

    return static_cast<uint16_t>(sgn | (e << 10) | (m >> 13));
}

Deconv3DBufExecution::Deconv3DBufExecution(const std::vector<Tensor*>& inputs,
                                           const std::vector<Tensor*>& outputs,
                                           const MNN::Op* op,
                                           Backend* backend)
    : CommonExecution(backend, op) {
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
    auto runtime   = mOpenCLBackend->getOpenCLRuntime();
    mUnits.resize(1);
    auto& unit = mUnits[0];

    const auto* conv3d = op->main_as_Convolution3D();
    MNN_ASSERT(conv3d != nullptr);
    const auto* common = conv3d->common();

    mKernelD = common->kernels()->Get(0);
    mKernelH = common->kernels()->Get(1);
    mKernelW = common->kernels()->Get(2);
    mStrideD = common->strides()->Get(0);
    mStrideH = common->strides()->Get(1);
    mStrideW = common->strides()->Get(2);
    mPadD    = common->pads()->Get(0);
    mPadH    = common->pads()->Get(1);
    mPadW    = common->pads()->Get(2);

    mOutputChannels = common->outputCount();
    mInputChannels  = common->inputCount();

    if (mInputChannels == 0 && !inputs.empty()) {
        mInputChannels = inputs[0]->length(1);
    }

    if (mOutputChannels == 0 && !outputs.empty()) {
        mOutputChannels = outputs[0]->length(1);
    }

    const int Cin       = mInputChannels;
    const int Cout      = mOutputChannels;
    const int Cin_blk   = up_div(Cin, 4);
    const int Cout_blk  = up_div(Cout, 4);
    const int Kd        = mKernelD;
    const int Kh        = mKernelH;
    const int Kw        = mKernelW;

    std::vector<float> w_storage;   /* fp16-stored weights, expanded */
    const float* w_host = conv3dWeight(conv3d, w_storage);
    if (w_host == nullptr) {
        mValid = false;
        return;
    }
    const float* b_host = conv3d->bias() ? conv3d->bias()->data() : nullptr;

    /* Pack weights from ONNX (Cin, Cout, Kd, Kh, Kw) into the same
     * kernel-friendly layout Conv3DBufExecution uses:
     *   [Cout_blk, Kd, Kh, Kw, Cin_blk, 4_cin, 4_cout]
     * The kernel reads this exactly the same way as the Conv3D kernel
     * -- the only difference is the SOURCE addressing of the unpacked
     * weight (ONNX Conv3D = (Cout, Cin, ...); ConvTranspose3D = (Cin,
     * Cout, ...)). Tail rows where original Cin/Cout aren't multiples
     * of 4 stay zero so the kernel can ignore boundary handling. */
    const size_t packed_count = static_cast<size_t>(Cout_blk) * 4 * Kd * Kh * Kw * Cin_blk * 4;
    const size_t fbytes       = (mOpenCLBackend->getPrecision() == BackendConfig::Precision_Low)
                                ? sizeof(uint16_t)
                                : sizeof(float);

    std::vector<uint8_t> host_packed(packed_count * fbytes, 0);

    {
        const int Kvol = Kd * Kh * Kw;

        for (int ic = 0; ic < Cin; ++ic) {
            for (int oc = 0; oc < Cout; ++oc) {
                for (int kdi = 0; kdi < Kd; ++kdi) {
                    for (int khi = 0; khi < Kh; ++khi) {
                        for (int kwi = 0; kwi < Kw; ++kwi) {
                            /* ONNX ConvTranspose3D weight layout:
                             *   (Cin, Cout, Kd, Kh, Kw) */
                            const int src_idx =
                                ((ic * Cout + oc) * Kd + kdi) * Kh * Kw +
                                khi * Kw + kwi;

                            const int oc_blk    = oc / 4;
                            const int oc_inner  = oc % 4;
                            const int ic_blk    = ic / 4;
                            const int ic_inner  = ic % 4;

                            const int dst_idx =
                                ((((oc_blk * Kvol)
                                   + (kdi * Kh + khi) * Kw + kwi) * Cin_blk
                                  + ic_blk) * 16)
                                + ic_inner * 4 + oc_inner;

                            const float v = w_host[src_idx];

                            if (mOpenCLBackend->getPrecision() == BackendConfig::Precision_Low) {
                                reinterpret_cast<uint16_t*>(host_packed.data())[dst_idx] = float_to_half(v);
                            } else {
                                reinterpret_cast<float*>(host_packed.data())[dst_idx] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    mKernelBuffer.reset(new cl::Buffer(
        runtime->context(), CL_MEM_READ_WRITE,
        packed_count * fbytes));
    {
        cl_int err = runtime->commandQueue().enqueueWriteBuffer(
            *mKernelBuffer, CL_TRUE, 0, packed_count * fbytes, host_packed.data());
        MNN_CHECK_CL_SUCCESS(err, "write Deconv3D weight buffer");
    }

    const size_t bias_count = static_cast<size_t>(Cout_blk) * 4;
    std::vector<uint8_t> host_bias(bias_count * fbytes, 0);

    if (mOpenCLBackend->getPrecision() == BackendConfig::Precision_Low) {
        auto* dst = reinterpret_cast<uint16_t*>(host_bias.data());
        for (int c = 0; c < Cout; ++c) {
            dst[c] = float_to_half(b_host ? b_host[c] : 0.0f);
        }
    } else {
        auto* dst = reinterpret_cast<float*>(host_bias.data());
        for (int c = 0; c < Cout; ++c) {
            dst[c] = b_host ? b_host[c] : 0.0f;
        }
    }

    mBiasBuffer.reset(new cl::Buffer(
        runtime->context(), CL_MEM_READ_WRITE,
        bias_count * fbytes));
    {
        cl_int err = runtime->commandQueue().enqueueWriteBuffer(
            *mBiasBuffer, CL_TRUE, 0, bias_count * fbytes, host_bias.data());
        MNN_CHECK_CL_SUCCESS(err, "write Deconv3D bias buffer");
    }

    /* Kernel == stride, no padding (nnU-Net's upsampling): each output voxel
     * has one source voxel, so the op is a matrix product of the input voxels
     * with Kvol * Cout columns. NVIDIA sm_70+: on the tensor cores, NC4HW4. */
    const int nvsm = runtime->getNvComputeCapability(), Kvol = Kd * Kh * Kw, N = Kvol * Cout;
    if (conv3dTcEnabled() && nvsm >= 70 && mOpenCLBackend->getPrecision() != BackendConfig::Precision_Low &&
        Kd == mStrideD && Kh == mStrideH && Kw == mStrideW && mPadD == 0 && mPadH == 0 && mPadW == 0 &&
        Cin % 32 == 0 && Cout % 4 == 0 && N % 32 == 0) {
        const int BN = (N % 64 == 0) ? 64 : 32, BK = 32, csteps = Cin / BK;
        const std::set<std::string> tcOptions = {
            "-DMNN_NV_SM=" + std::to_string(nvsm), "-DBN=" + std::to_string(BN),
            "-DTC_DECONV_OC4=" + std::to_string(Cout / 4), "-DTC_SD=" + std::to_string(Kd),
            "-DTC_SH=" + std::to_string(Kh), "-DTC_SW=" + std::to_string(Kw)};
        mKernelTC = runtime->buildKernel("conv_3d_tc_buf", "conv_3d_buf_tc", tcOptions,
                                         mOpenCLBackend->getPrecision());
        if (mKernelTC != nullptr) {
            std::vector<uint16_t> w16(static_cast<size_t>(N) * Cin, 0);   /* [N/BN][Cin/BK][BK][BN] */
            conv3d_parallel_for(N, [&](int n) {
                const int k = n / Cout, oc = n % Cout;
                for (int ic = 0; ic < Cin; ++ic) {
                    const size_t row = (static_cast<size_t>(n / BN) * csteps + ic / BK) * BK + ic % BK;
                    w16[row * BN + n % BN] = float_to_half_rne(w_host[(static_cast<size_t>(ic) * Cout + oc) * Kvol + k]);
                }
            });
            mKernelBuffer16.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, w16.size() * 2));
            cl_int err = runtime->commandQueue().enqueueWriteBuffer(*mKernelBuffer16, CL_TRUE, 0, w16.size() * 2,
                                                                    w16.data());
            if (err == CL_SUCCESS) {
                mTcBN = BN;
            } else {
                mKernelBuffer16.reset();
            }
        }
    }

    std::set<std::string> buildOptions;
    mKernelNC4 = runtime->buildKernel("deconv_3d_buf", "deconv_3d_buf_nc4dhw4",
                                      buildOptions, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL_CTOR(mKernelNC4);
    mMaxWGS_NC4 = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelNC4));

    mKernelNCHW = runtime->buildKernel("deconv_3d_buf", "deconv_3d_buf_nchw",
                                       buildOptions, mOpenCLBackend->getPrecision());
    OPENCL_CHECK_KERNEL_CTOR(mKernelNCHW);
    mMaxWGS_NCHW = static_cast<uint32_t>(runtime->getMaxWorkGroupSize(mKernelNCHW));

    unit.kernel = mKernelNC4;
    mMaxWorkGroupSize = mMaxWGS_NC4;
}

ErrorCode Deconv3DBufExecution::onEncode(const std::vector<Tensor*>& inputs,
                                         const std::vector<Tensor*>& outputs) {
    auto& unit  = mUnits[0];
    Tensor* in  = inputs[0];
    Tensor* out = outputs[0];
    auto runtime = mOpenCLBackend->getOpenCLRuntime();

    const int Cin     = in->length(1);
    const int Din     = in->length(2);
    const int Hin     = in->length(3);
    const int Win     = in->length(4);
    const int Cout    = out->length(1);
    const int Dout    = out->length(2);
    const int Hout    = out->length(3);
    const int Wout    = out->length(4);
    const int Cinblk  = up_div(Cin, 4);
    const int Coutblk = up_div(Cout, 4);

    mGWS[0] = static_cast<uint32_t>(Wout);
    mGWS[1] = static_cast<uint32_t>(Dout * Hout);
    mGWS[2] = static_cast<uint32_t>(Coutblk);

    /* Select kernel variant by input layout:
     *   NC4HW4-tagged inputs use the packed-read / packed-write kernel.
     *   NCHW-tagged inputs (typical for SIAM where a ConvertTensor
     *   materializes the input into NCHW before ConvTranspose3D) use
     *   the strided-read / strided-write kernel.
     * Choice is per-op because each ConvTranspose3D's upstream
     * producer can differ across the network. */
    const auto in_fmt = TensorUtils::getDescribe(in)->dimensionFormat;
    const bool use_nchw_kernel = (in_fmt != MNN_DATA_FORMAT_NC4HW4);

    if (mTcBN > 0 && !use_nchw_kernel && Dout == Din * mStrideD && Hout == Hin * mStrideH && Wout == Win * mStrideW) {
        const int BM = 128, NT = 256;
        const long vox = static_cast<long>(Din) * Hin * Win;
        unit.kernel = mKernelTC;
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(in));
        ret |= unit.kernel->get().setArg(idx++, *mKernelBuffer16);
        ret |= unit.kernel->get().setArg(idx++, *mBiasBuffer);
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(out));
        const int iargs[] = {Cinblk, Din, Hin, Win, Din, Hin, Win, 1, 1, 1, 1, 1, 1, 0, 0, 0};
        for (int v : iargs) {
            ret |= unit.kernel->get().setArg(idx++, v);
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg Deconv3DBufExecution tc");
        mGWS = {static_cast<uint32_t>(UP_DIV(vox, BM) * NT),
                static_cast<uint32_t>(Cout * mKernelD * mKernelH * mKernelW / mTcBN), 1};
        mLWS = {static_cast<uint32_t>(NT), 1, 1};
        mOpenCLBackend->recordKernel3d(unit.kernel, mGWS, mLWS);
        unit.globalWorkSize = {mGWS[0], mGWS[1], mGWS[2]};
        unit.localWorkSize  = {mLWS[0], mLWS[1], mLWS[2]};
        return NO_ERROR;
    }

    if (use_nchw_kernel) {
        unit.kernel = mKernelNCHW;
        mMaxWorkGroupSize = mMaxWGS_NCHW;
    } else {
        unit.kernel = mKernelNC4;
        mMaxWorkGroupSize = mMaxWGS_NC4;
    }

    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, mGWS[0]);
    ret |= unit.kernel->get().setArg(idx++, mGWS[1]);
    ret |= unit.kernel->get().setArg(idx++, mGWS[2]);
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(in));
    ret |= unit.kernel->get().setArg(idx++, *mKernelBuffer);
    ret |= unit.kernel->get().setArg(idx++, *mBiasBuffer);
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(out));
    /* NC4HW4 kernel takes in_cblock; NCHW kernel takes raw Cin. */
    ret |= unit.kernel->get().setArg(idx++, use_nchw_kernel
                                            ? static_cast<int>(Cin)
                                            : static_cast<int>(Cinblk));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Din));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Hin));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Win));
    /* NCHW kernel needs out_c too (for tail boundary on Cout%4); the
     * NC4HW4 kernel ignores it (always writes full float4). */
    if (use_nchw_kernel) {
        ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Cout));
    }
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Dout));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Hout));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(Wout));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mKernelD));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mKernelH));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mKernelW));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mStrideD));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mStrideH));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mStrideW));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mPadD));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mPadH));
    ret |= unit.kernel->get().setArg(idx++, static_cast<int>(mPadW));
    MNN_CHECK_CL_SUCCESS(ret, "setArg Deconv3DBufExecution");

    mLWS = localWS3DDefault(mGWS, mMaxWorkGroupSize, runtime,
                            use_nchw_kernel ? "deconv_3d_buf_nchw"
                                            : "deconv_3d_buf_nc4dhw4",
                            unit.kernel,
                            mOpenCLBackend->getCLTuneLevel(),
                            "deconv_3d_buf").first;

    mOpenCLBackend->recordKernel3d(unit.kernel, mGWS, mLWS);
    unit.globalWorkSize = {mGWS[0], mGWS[1], mGWS[2]};
    unit.localWorkSize  = {mLWS[0], mLWS[1], mLWS[2]};
    return NO_ERROR;
}

ErrorCode Deconv3DBufExecution::onExecute(const std::vector<Tensor*>& inputs,
                                          const std::vector<Tensor*>& outputs) {
    /* Mirrors the MNN_CONV3D_PROBE pattern: set MNN_DECONV3D_PROBE=1
     * to print the first 4 output values per op for narrowing
     * down which decoder ConvTranspose first goes silent. */
    static int s_probe = -1;
    if (s_probe < 0) {
        const char* e = std::getenv("MNN_DECONV3D_PROBE");
        s_probe = (e && e[0] == '1') ? 1 : 0;
    }

    static int s_timing = -1;
    if (s_timing < 0) {
        const char* e = std::getenv("MNN_DECONV3D_TIMING");
        s_timing = (e && e[0] == '1') ? 1 : 0;
    }
    auto q = mOpenCLBackend->getOpenCLRuntime()->commandQueue();
    static std::map<Deconv3DSig, std::pair<double, int>> s_acc;
    double t0 = 0.0;
    if (s_timing) {
        q.finish();
        t0 = static_cast<double>(clock());
    }

    auto err = CommonExecution::onExecute(inputs, outputs);

    if (s_timing) {
        q.finish();
        double dt_us = (static_cast<double>(clock()) - t0) / CLOCKS_PER_SEC * 1.0e6;
        Deconv3DSig sig{mInputChannels, mOutputChannels,
                        outputs[0]->length(2), outputs[0]->length(3), outputs[0]->length(4),
                        mStrideD, mStrideH, mStrideW};
        auto& slot = s_acc[sig];
        slot.first  += dt_us;
        slot.second += 1;
        static bool s_registered = false;
        if (!s_registered) {
            s_registered = true;
            std::atexit([]() {
                fprintf(stderr, "\n[Deconv3D::timing] shape (Cin,Cout,Dout,Hout,Wout,sd,sh,sw)  n_calls  total_ms  avg_us\n");
                std::vector<std::pair<Deconv3DSig, std::pair<double, int>>> items(s_acc.begin(), s_acc.end());
                std::sort(items.begin(), items.end(),
                          [](const std::pair<Deconv3DSig, std::pair<double, int>>& a,
                             const std::pair<Deconv3DSig, std::pair<double, int>>& b) {
                              return a.second.first > b.second.first;
                          });
                double grand = 0;
                for (auto& it : items) grand += it.second.first;
                for (auto& it : items) {
                    auto& s = it.first;
                    fprintf(stderr, "  Cin=%-4d Cout=%-4d D=%-3d H=%-3d W=%-3d s=(%d,%d,%d)  n=%-4d total=%7.1f ms avg=%6.1f us  pct=%5.1f%%\n",
                            std::get<0>(s), std::get<1>(s), std::get<2>(s), std::get<3>(s), std::get<4>(s),
                            std::get<5>(s), std::get<6>(s), std::get<7>(s),
                            it.second.second, it.second.first / 1000.0,
                            it.second.first / it.second.second,
                            100.0 * it.second.first / grand);
                }
                fprintf(stderr, "  [Deconv3D total]: %.1f ms across %zu shapes\n",
                        grand / 1000.0, s_acc.size());
            });
        }
    }
    if (s_probe) {
        auto& out_buf = openCLBuffer(outputs[0]);
        float buf[8] = {0};
        auto q = mOpenCLBackend->getOpenCLRuntime()->commandQueue();
        cl_int cret = q.enqueueReadBuffer(out_buf, CL_TRUE, 0, sizeof(buf), buf);
        int nz = 0;
        for (int i = 0; i < 8; ++i) if (buf[i] != 0.0f) nz++;
        fprintf(stderr,
                "[Deconv3D::probe] Cin=%d Cout=%d s=(%d,%d,%d) out=(D=%d,H=%d,W=%d) "
                "read_ret=%d nz=%d/8 first4=(%g,%g,%g,%g)\n",
                mInputChannels, mOutputChannels,
                mStrideD, mStrideH, mStrideW,
                outputs[0]->length(2), outputs[0]->length(3), outputs[0]->length(4),
                (int)cret, nz, buf[0], buf[1], buf[2], buf[3]);
    }
    return err;
}

class Deconv3DBufCreator : public OpenCLBackend::Creator {
public:
    virtual ~Deconv3DBufCreator() = default;
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs,
                                const std::vector<Tensor*>& outputs,
                                const MNN::Op* op,
                                Backend* backend) const override {
        OPENCL_CREATOR_CHECK(new Deconv3DBufExecution(inputs, outputs, op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR(Deconv3DBufCreator, OpType_ConvTranspose3D, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_OPENCL_BUFFER_CLOSED */
