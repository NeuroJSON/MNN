//
//  InstanceNormBufExecution.cpp
//  MNN
//
//  One-input InstanceNorm (ONNX InstanceNormalization, converted with
//  MNN_INSTANCENORM_NATIVE=1; an optional second input is a residual) on the NC4HW4 buffer layout: the statistics
//  are computed here, with no reshape / layout change around the op. See
//  instancenorm_buf.cl.
//

#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace OpenCL {

class InstanceNormBufExecution : public CommonExecution {
public:
    InstanceNormBufExecution(const MNN::Op* op, Backend* backend) : CommonExecution(backend, op) {
        mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto param = op->main_as_BatchNorm();
        mEpsilon = param->epsilon();
        if (param->Adata() && param->Adata()->size() == 1) {    // fused (Leaky)ReLU
            mRelu = true;
            mSlope = param->Adata()->Get(0);
        }
        const int channels = param->channels();
        std::vector<float> gamma(ALIGN_UP4(channels), 0.0f), beta(ALIGN_UP4(channels), 0.0f);
        for (int c = 0; c < channels; ++c) {
            gamma[c] = (param->slopeData() && c < (int)param->slopeData()->size()) ? param->slopeData()->Get(c) : 1.0f;
            beta[c]  = (param->biasData() && c < (int)param->biasData()->size()) ? param->biasData()->Get(c) : 0.0f;
        }
        cl_int err = CL_SUCCESS;
        mGamma.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    gamma.size() * sizeof(float), gamma.data(), &err));
        if (err == CL_SUCCESS) {
            mBeta.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       beta.size() * sizeof(float), beta.data(), &err));
        }
        if (err != CL_SUCCESS) {
            mValid = false;
        }
    }
    virtual ~InstanceNormBufExecution() = default;

    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto input = inputs[0];
        auto output = outputs[0];
        const int batch = input->length(0);
        const int cblocks = UP_DIV(input->length(1), 4);
        int area = 1;
        for (int i = 2; i < input->dimensions(); ++i) {
            area *= input->length(i);
        }
        const int rows = cblocks * batch;
        const int kLocal = 256;
        const int kPer   = 8;             // float4s per work-item
        const int chunk4 = kLocal * kPer; // float4s per work-group
        const int chunks = UP_DIV(area, chunk4);

        const size_t statsBytes = static_cast<size_t>(rows) * chunks * 3 * 4 * sizeof(float);
        const size_t rowBytes   = static_cast<size_t>(rows) * 2 * 4 * sizeof(float);
        if (nullptr == mStats || mStatsBytes < statsBytes) {
            mStats.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, statsBytes));
            mStatsBytes = statsBytes;
        }
        if (nullptr == mRow || mRowBytes < rowBytes) {
            mRow.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, rowBytes));
            mRowBytes = rowBytes;
        }

        std::set<std::string> options = {"-DSPLIT_LOCAL=" + std::to_string(kLocal), "-DPER_ITEM=" + std::to_string(kPer)};
        if (mRelu) {
            options.insert("-DRELU");
        }
        if (inputs.size() == 2) {
            options.insert("-DRESIDUAL");
        }
        mUnits.resize(3);
        cl_int ret = CL_SUCCESS;

        auto& stats = mUnits[0];
        stats.kernel = runtime->buildKernel("instancenorm_buf", "instancenorm_stats", options, mOpenCLBackend->getPrecision());
        if (nullptr == stats.kernel) {
            return NOT_SUPPORT;
        }
        uint32_t idx = 0;
        ret |= stats.kernel->get().setArg(idx++, openCLBuffer(input));
        ret |= stats.kernel->get().setArg(idx++, *mStats);
        ret |= stats.kernel->get().setArg(idx++, area);
        ret |= stats.kernel->get().setArg(idx++, chunk4);
        ret |= stats.kernel->get().setArg(idx++, chunks);
        std::vector<uint32_t> gws0 = {static_cast<uint32_t>(kLocal * chunks), static_cast<uint32_t>(rows)};
        std::vector<uint32_t> lws0 = {static_cast<uint32_t>(kLocal), 1};
        mOpenCLBackend->recordKernel2d(stats.kernel, gws0, lws0);
        stats.globalWorkSize = {gws0[0], gws0[1]};
        stats.localWorkSize  = {lws0[0], lws0[1]};

        auto& fin = mUnits[1];
        fin.kernel = runtime->buildKernel("instancenorm_buf", "instancenorm_finalize", options, mOpenCLBackend->getPrecision());
        if (nullptr == fin.kernel) {
            return NOT_SUPPORT;
        }
        idx = 0;
        ret |= fin.kernel->get().setArg(idx++, *mStats);
        ret |= fin.kernel->get().setArg(idx++, *mRow);
        ret |= fin.kernel->get().setArg(idx++, *mGamma);
        ret |= fin.kernel->get().setArg(idx++, *mBeta);
        ret |= fin.kernel->get().setArg(idx++, chunks);
        ret |= fin.kernel->get().setArg(idx++, batch);
        ret |= fin.kernel->get().setArg(idx++, mEpsilon);
        std::vector<uint32_t> gws1 = {static_cast<uint32_t>(rows * 64), 1};
        std::vector<uint32_t> lws1 = {64, 1};
        mOpenCLBackend->recordKernel2d(fin.kernel, gws1, lws1);
        fin.globalWorkSize = {gws1[0], gws1[1]};
        fin.localWorkSize  = {lws1[0], lws1[1]};

        auto& norm = mUnits[2];
        norm.kernel = runtime->buildKernel("instancenorm_buf", "instancenorm_norm", options, mOpenCLBackend->getPrecision());
        if (nullptr == norm.kernel) {
            return NOT_SUPPORT;
        }
        const uint32_t g0 = static_cast<uint32_t>(area), g1 = static_cast<uint32_t>(rows);
        idx = 0;
        ret |= norm.kernel->get().setArg(idx++, g0);
        ret |= norm.kernel->get().setArg(idx++, g1);
        ret |= norm.kernel->get().setArg(idx++, openCLBuffer(input));
        ret |= norm.kernel->get().setArg(idx++, openCLBuffer(output));
        ret |= norm.kernel->get().setArg(idx++, *mRow);
        ret |= norm.kernel->get().setArg(idx++, area);
        ret |= norm.kernel->get().setArg(idx++, mSlope);
        if (inputs.size() == 2) {
            ret |= norm.kernel->get().setArg(idx++, openCLBuffer(inputs[1]));
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg InstanceNormBufExecution");
        std::vector<uint32_t> gws2 = {static_cast<uint32_t>(ROUND_UP(area, 256)), g1};
        std::vector<uint32_t> lws2 = {256, 1};
        mOpenCLBackend->recordKernel2d(norm.kernel, gws2, lws2);
        norm.globalWorkSize = {gws2[0], gws2[1]};
        norm.localWorkSize  = {lws2[0], lws2[1]};
        return NO_ERROR;
    }

private:
    OpenCLBackend* mOpenCLBackend = nullptr;
    float mEpsilon = 1e-5f;
    bool mRelu = false;
    float mSlope = 0.0f;
    std::shared_ptr<cl::Buffer> mGamma, mBeta, mStats, mRow;
    size_t mStatsBytes = 0, mRowBytes = 0;
};

class InstanceNormBufCreator : public OpenCLBackend::Creator {
public:
    virtual ~InstanceNormBufCreator() = default;
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        // only the form whose statistics are computed by the op, on NC4HW4: x, and
        // optionally a residual of the same shape (added before the fused ReLU)
        if (inputs.empty() || inputs.size() > 2 || op->main_as_BatchNorm() == nullptr) {
            return nullptr;
        }
        for (auto t : inputs) {
            if (TensorUtils::getDescribe(t)->dimensionFormat != MNN_DATA_FORMAT_NC4HW4 ||
                t->elementSize() != inputs[0]->elementSize()) {
                return nullptr;
            }
        }
        OPENCL_CREATOR_CHECK(new InstanceNormBufExecution(op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR(InstanceNormBufCreator, OpType_InstanceNorm, BUFFER);

} // namespace OpenCL
} // namespace MNN

#endif /* MNN_OPENCL_BUFFER_CLOSED */
