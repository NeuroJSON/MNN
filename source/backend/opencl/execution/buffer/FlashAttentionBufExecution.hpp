//
//  FlashAttentionBufExecution.hpp
//  MNN
//
//  The general Attention (OpCommonUtils::isGeneralAttention): no KV cache, any query
//  and key lengths, an additive float mask broadcast over batch, heads and queries,
//  in one kernel (attention_tc_buf.cl): on the tensor cores on NVIDIA sm_75+, else
//  in fp32.
//

#ifdef MNN_SUPPORT_TRANSFORMER_FUSE
#ifndef MNN_OPENCL_BUFFER_CLOSED

#ifndef FlashAttentionBufExecution_hpp
#define FlashAttentionBufExecution_hpp

#include "backend/opencl/execution/image/CommonExecution.hpp"

namespace MNN {
namespace OpenCL {

class FlashAttentionBufExecution : public CommonExecution {
public:
    FlashAttentionBufExecution(const MNN::Op* op, Backend* backend);
    virtual ~FlashAttentionBufExecution() = default;
    virtual ErrorCode onEncode(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override;

private:
    OpenCLBackend* mOpenCLBackend;
    std::shared_ptr<cl::Buffer> mNoMask;   /* a placeholder argument without a mask */
};

} // namespace OpenCL
} // namespace MNN
#endif /* FlashAttentionBufExecution_hpp */
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_SUPPORT_TRANSFORMER_FUSE */
