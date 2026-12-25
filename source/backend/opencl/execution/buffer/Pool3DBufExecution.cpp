//
//  Pool3DBufExecution.cpp
//  MNN
//
//  Average Pooling3D with kernel == stride and no padding, on NC4HW4 buffers.
//  GeometryPooling3D sends only that form here; every other one is decomposed
//  into 2D poolings.
//

#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/execution/image/CommonExecution.hpp"
#include "core/Macro.h"
#include "core/TensorUtils.hpp"

namespace MNN {
namespace OpenCL {

class Pool3DBufExecution : public CommonExecution {
public:
    Pool3DBufExecution(const MNN::Op* op, Backend* backend) : CommonExecution(backend, op) {
        mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
        auto p = op->main_as_Pool3D();
        for (int i = 0; i < 3; ++i) {
            mK[i] = p->kernels()->Get(i);
        }
    }
    virtual ~Pool3DBufExecution() = default;

    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        auto runtime = mOpenCLBackend->getOpenCLRuntime();
        auto out = outputs[0];
        mUnits.resize(1);
        auto& unit = mUnits[0];
        const std::set<std::string> options = {"-DKD=" + std::to_string(mK[0]), "-DKH=" + std::to_string(mK[1]),
                                               "-DKW=" + std::to_string(mK[2])};
        unit.kernel = runtime->buildKernel("pool3d_buf", "pool3d_avg", options, mOpenCLBackend->getPrecision());
        if (nullptr == unit.kernel) {
            return NOT_SUPPORT;
        }
        const int D = out->length(2), H = out->length(3), W = out->length(4), cb = UP_DIV(out->length(1), 4);
        uint32_t idx = 0;
        cl_int ret = CL_SUCCESS;
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(inputs[0]));
        ret |= unit.kernel->get().setArg(idx++, openCLBuffer(out));
        for (int v : {D, H, W, cb}) {
            ret |= unit.kernel->get().setArg(idx++, v);
        }
        MNN_CHECK_CL_SUCCESS(ret, "setArg Pool3DBufExecution");
        std::vector<uint32_t> gws = {static_cast<uint32_t>(ROUND_UP(W, 16)), static_cast<uint32_t>(ROUND_UP(H, 4)),
                                     static_cast<uint32_t>(D * cb)};
        std::vector<uint32_t> lws = {16, 4, 1};
        mOpenCLBackend->recordKernel3d(unit.kernel, gws, lws);
        unit.globalWorkSize = {gws[0], gws[1], gws[2]};
        unit.localWorkSize  = {lws[0], lws[1], lws[2]};
        return NO_ERROR;
    }

private:
    OpenCLBackend* mOpenCLBackend = nullptr;
    int mK[3] = {1, 1, 1};
};

class Pool3DBufCreator : public OpenCLBackend::Creator {
public:
    virtual ~Pool3DBufCreator() = default;
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        OPENCL_CREATOR_CHECK(new Pool3DBufExecution(op, backend));
    }
};

REGISTER_OPENCL_OP_CREATOR(Pool3DBufCreator, OpType_Pooling3D, BUFFER);

} // namespace OpenCL
} // namespace MNN

#endif /* MNN_OPENCL_BUFFER_CLOSED */
