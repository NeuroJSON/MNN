//
//  FlashAttentionBufExecution.cpp
//  MNN
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED

#include "backend/opencl/execution/buffer/FlashAttentionBufExecution.hpp"
#include <cmath>
#include <cstdlib>

namespace MNN {
namespace OpenCL {

FlashAttentionBufExecution::FlashAttentionBufExecution(const MNN::Op* op, Backend* backend)
    : CommonExecution(backend, op) {
    mOpenCLBackend = static_cast<OpenCLBackend*>(backend);
}

ErrorCode FlashAttentionBufExecution::onEncode(const std::vector<Tensor*>& inputs,
                                               const std::vector<Tensor*>& outputs) {
    auto runtime = mOpenCLBackend->getOpenCLRuntime();
    auto query = inputs[0], key = inputs[1], value = inputs[2];
    const int B = query->length(0), Lq = query->length(1), H = query->length(2), D = query->length(3);
    const int Lk = key->length(1);
    const bool hasMask = inputs.size() > 3;
    if (D % 4 != 0) {
        return NOT_SUPPORT;
    }
    /* mask strides over (batch, head, query); 0 where the mask broadcasts */
    cl_int4 ms = {{0, 0, 0, 0}};
    if (hasMask) {
        auto mask = inputs[3];
        const int md = mask->dimensions();
        int stride = Lk;
        int* s[3] = {&ms.s[2], &ms.s[1], &ms.s[0]};   /* query, head, batch */
        for (int i = 0; i < 3 && md - 2 - i >= 0; ++i) {
            const int n = mask->length(md - 2 - i);
            *s[i] = n == 1 ? 0 : stride;
            stride *= n;
        }
    }
    /* tensor cores: NVIDIA sm_75+ (the runtime reports the compute capability only
     * there), fp32 buffers, a session that allows reduced precision (fp16 operands, fp32
     * sums), D a multiple of 16; MNN_ATTENTION_TC=0 disables them */
    static int s_tc = -1;
    if (s_tc < 0) {
        const char* e = std::getenv("MNN_ATTENTION_TC");
        s_tc = (e && e[0] == '0') ? 0 : 1;
    }
    const int nvsm = runtime->getNvComputeCapability();
    const bool tc = s_tc && nvsm >= 75 && D % 16 == 0 && D <= 128 &&
                    mOpenCLBackend->getPrecision() == BackendConfig::Precision_High &&
                    mOpenCLBackend->getRequestedPrecision() != BackendConfig::Precision_High;
    std::set<std::string> options = {"-DHD=" + std::to_string(D)};
    if (!hasMask) {
        options.emplace("-DNO_MASK");
    }
    if (tc) {
        options.emplace("-DMNN_NV_SM=" + std::to_string(nvsm));
    }
    mUnits.resize(1);
    auto& unit = mUnits[0];
    unit.kernel = runtime->buildKernel("attention_tc_buf", tc ? "flash_attn_tc" : "flash_attn", options,
                                       mOpenCLBackend->getPrecision(), inputs[0], outputs[0]);
    if (nullptr == unit.kernel) {
        return NOT_SUPPORT;
    }
    if (!hasMask && !mNoMask) {
        mNoMask.reset(new cl::Buffer(runtime->context(), CL_MEM_READ_WRITE, 16));
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    uint32_t idx = 0;
    cl_int ret = CL_SUCCESS;
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(query));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(key));
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(value));
    ret |= unit.kernel->get().setArg(idx++, hasMask ? openCLBuffer(inputs[3]) : *mNoMask);
    ret |= unit.kernel->get().setArg(idx++, openCLBuffer(outputs[0]));
    ret |= unit.kernel->get().setArg(idx++, Lq);
    ret |= unit.kernel->get().setArg(idx++, Lk);
    ret |= unit.kernel->get().setArg(idx++, ms);
    ret |= unit.kernel->get().setArg(idx++, scale);
    MNN_CHECK_CL_SUCCESS(ret, "setArg FlashAttentionBufExecution");
    const uint32_t nt = tc ? 128 : 64;
    std::vector<uint32_t> gws = {static_cast<uint32_t>(UP_DIV(Lq, 64)) * nt, static_cast<uint32_t>(H),
                                 static_cast<uint32_t>(B)};
    std::vector<uint32_t> lws = {nt, 1, 1};
    unit.globalWorkSize = {gws[0], gws[1], gws[2]};
    unit.localWorkSize = {lws[0], lws[1], lws[2]};
    mOpenCLBackend->recordKernel3d(unit.kernel, gws, lws);
    mOpenCLBackend->endRecord(mRecording);
    return NO_ERROR;
}

} // namespace OpenCL
} // namespace MNN
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
