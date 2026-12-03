//
//  SparseConvBufExecution.cpp
//  MNN
//
//  SparseConv3D (see shape/ShapeSparseConv3D.cpp) on OpenCL buffers. On NVIDIA sm_70+ in
//  a session that opted in to the tensor cores (OpenCLBackend::useTensorCores, override
//  MNN_SPARSE_CONV_TC=0|1), with Ci % 32 == 0 and Co % 32 == 0: gemm_tc_buf.cl's
//  sparse_conv_tc, the neighbours' rows gathered straight into the fp16 A tiles of one
//  GEMM over K = KV * Ci; else sparse_conv_buf.cl's fp32 kernel. Without a neighbour
//  table (KV = 1) a linear layer on row-major rows.
//

#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "backend/opencl/execution/buffer/HalfRne.hpp"
#include "backend/opencl/execution/buffer/TcGemmLayout.hpp"
#include "core/ConvolutionCommon.hpp"
#include "core/Macro.h"
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <vector>

namespace MNN {
namespace OpenCL {

class SparseConvBufExecution : public CommonExecution {
public:
    SparseConvBufExecution(const MNN::Op* op, Backend* backend) : CommonExecution(backend, op) {
        mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto p = op->main_as_Convolution2D();
        mCi = p->common()->inputCount();
        mCo = p->common()->outputCount();
        mKV = p->common()->kernelX() * p->common()->kernelY();
        std::shared_ptr<ConvolutionCommon::Int8Common> quan;
        const float* w = nullptr;
        int nw = 0;
        ConvolutionCommon::getConvParameters(&quan, backend, op, &w, &nw);
        std::vector<float> bias(ROUND_UP(mCo, 4), 0.0f);
        if (p->bias() && (int)p->bias()->size() == mCo) {
            ::memcpy(bias.data(), p->bias()->data(), mCo * sizeof(float));
        }
        const int nvsm = runtime->getNvComputeCapability();
        if (nvsm >= 70 && mCi % 32 == 0 && mCo % 32 == 0 &&
            mOpenCLBackend->getPrecision() == BackendConfig::Precision_High &&
            mOpenCLBackend->useTensorCores("MNN_SPARSE_CONV_TC")) {
            /* W16[Co/BN][K/BK][BK][BN], K index k * Ci + c, as conv1x1_tc */
            /* sm_70: 128 wherever it divides (its own layout, TcGemmLayout.hpp) */
            int BN = nvsm < 75 ? tcGemmVoltaBN(mCo) : mCo % 64 == 0 ? 64 : 32;
            const char* eb = std::getenv("MNN_SPARSE_CONV_TC_BN");   /* 32 | 64 | 128 */
            if (eb && (atoi(eb) == 32 || atoi(eb) == 64 || atoi(eb) == 128) && mCo % atoi(eb) == 0) {
                BN = atoi(eb);
            }
            const int BK = 32, K = mKV * mCi, ksteps = K / BK;
            std::vector<uint16_t> w16((size_t)mCo * K);
            /* the fp32 weights row by row ([K][Co]: each thread its rows, read in order) */
            auto pack = [&](int t, int nt) {
                for (int kk = t; kk < K; kk += nt) {
                    const float* wr = w + (size_t)kk * mCo;
                    for (int o = 0; o < mCo; ++o) {
                        const size_t step = (size_t)(o / BN) * ksteps + kk / BK;
                        w16[(step * BK + kk % BK) * BN + o % BN] = float_to_half_rne(wr[o]);
                    }
                }
            };
            const int nt = (size_t)K * mCo < (1 << 18) ? 1 : std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int t = 0; t < nt; ++t) {
                th.emplace_back(pack, t, nt);
            }
            for (auto& x : th) {
                x.join();
            }
            mWeight.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY, w16.size() * 2));
            if (runtime->commandQueue().enqueueWriteBuffer(*mWeight, CL_TRUE, 0, w16.size() * 2, w16.data()) ==
                CL_SUCCESS) {
                mTcBN = BN;
            }
        }
        if (mTcBN == 0) {
            const size_t n = (size_t)mKV * mCi * mCo;
            mWeight.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY, n * sizeof(float)));
            runtime->commandQueue().enqueueWriteBuffer(*mWeight, CL_TRUE, 0, n * sizeof(float), w);
        }
        mBias.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY, bias.size() * sizeof(float)));
        runtime->commandQueue().enqueueWriteBuffer(*mBias, CL_TRUE, 0, bias.size() * sizeof(float), bias.data());
    }
    virtual ~SparseConvBufExecution() = default;

    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto x = inputs[0], y = outputs[0];
        auto nbr = inputs.size() > 1 ? inputs[1] : nullptr;   /* none: row m reads row m */
        const int d = x->dimensions();
        const int nin = x->length(d - 2), MB = nbr ? nbr->length(1) : nin;
        if ((nbr ? nbr->length(0) : 1) != mKV) {
            MNN_ERROR("SparseConv3D: %d neighbour lists, the weights have %d\n", nbr ? nbr->length(0) : 1, mKV);
            return INPUT_DATA_ERROR;
        }
        int B = 1;
        for (int i = 0; i < d - 2; ++i) {
            B *= x->length(i);
        }
        const int M = B * MB;
        mUnits.resize(1);
        auto& unit = mUnits[0];
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        std::vector<uint32_t> gws, lws;
        if (mTcBN > 0) {
            const TcGemmLayout lay = tcGemmLayout(runtime->getNvComputeCapability(), mTcBN);
            const int BM = lay.BM, NT = lay.NT;
            std::set<std::string> options = lay.options;
            options.emplace("-DMNN_NV_SM=" + std::to_string(runtime->getNvComputeCapability()));
            options.emplace("-DBN=" + std::to_string(mTcBN));
            options.emplace("-DSPARSE");
            if (nullptr == nbr) {
                options.emplace("-DNO_NBR");
            }
            unit.kernel = runtime->buildKernel("gemm_tc_buf", "sparse_conv_tc", options, mOpenCLBackend->getPrecision());
            if (nullptr == unit.kernel) {
                return NOT_SUPPORT;
            }
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(x));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(nbr ? nbr : x));   /* unread without one */
            ret |= unit.kernel->get().setArg(idx++, *mWeight);
            ret |= unit.kernel->get().setArg(idx++, *mBias);
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(y));
            ret |= unit.kernel->get().setArg(idx++, M);
            ret |= unit.kernel->get().setArg(idx++, MB);
            ret |= unit.kernel->get().setArg(idx++, nin);
            ret |= unit.kernel->get().setArg(idx++, mCi / 4);
            ret |= unit.kernel->get().setArg(idx++, mKV);
            ret |= unit.kernel->get().setArg(idx++, mCo);
            gws = {(uint32_t)(UP_DIV(M, BM) * NT), (uint32_t)(mCo / mTcBN)};
            lws = {(uint32_t)NT, 1};
        } else {
            std::set<std::string> options;
            if (nullptr == nbr) {
                options.emplace("-DNO_NBR");
            }
            unit.kernel = runtime->buildKernel("sparse_conv_buf", "sparse_conv", options, mOpenCLBackend->getPrecision(),
                                               x, y);
            if (nullptr == unit.kernel) {
                return NOT_SUPPORT;
            }
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(x));
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(nbr ? nbr : x));   /* unread without one */
            ret |= unit.kernel->get().setArg(idx++, *mWeight);
            ret |= unit.kernel->get().setArg(idx++, *mBias);
            ret |= unit.kernel->get().setArg(idx++, openCLBuffer(y));
            ret |= unit.kernel->get().setArg(idx++, M);
            ret |= unit.kernel->get().setArg(idx++, MB);
            ret |= unit.kernel->get().setArg(idx++, nin);
            ret |= unit.kernel->get().setArg(idx++, mCi);
            ret |= unit.kernel->get().setArg(idx++, mKV);
            ret |= unit.kernel->get().setArg(idx++, mCo);
            lws = {16, 8};
            gws = {(uint32_t)ROUND_UP(UP_DIV(mCo, 4), 16), (uint32_t)ROUND_UP(M, 8)};
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg SparseConvBufExecution");
        unit.globalWorkSize = {gws[0], gws[1]};
        unit.localWorkSize = {lws[0], lws[1]};
        mOpenCLBackend->recordKernel2d(unit.kernel, gws, lws);
        mOpenCLBackend->endRecord(mRecording);
        return NO_ERROR;
    }

private:
    OpenCLBackend* mOpenCLBackend;
    int mCi = 0, mCo = 0, mKV = 1, mTcBN = 0;
    std::shared_ptr<cl::Buffer> mWeight, mBias;
};

class SparseConvBufCreator : public OpenCLBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        auto p = op->main_as_Convolution2D();
        if (nullptr == p || nullptr == p->common()) {
            return nullptr;
        }
        std::shared_ptr<ConvolutionCommon::Int8Common> quan;
        const float* w = nullptr;
        int nw = 0;
        ConvolutionCommon::getConvParameters(&quan, backend, op, &w, &nw);
        const size_t kv = (size_t)p->common()->kernelX() * p->common()->kernelY();
        if (nullptr == w || kv * p->common()->inputCount() * p->common()->outputCount() != (size_t)nw) {
            return nullptr;
        }
        return new SparseConvBufExecution(op, backend);
    }
};

REGISTER_OPENCL_OP_CREATOR(SparseConvBufCreator, OpType_SparseConv3D, BUFFER);

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_OPENCL_BUFFER_CLOSED */
