//
//  GeometryAttention.cpp
//  MNN
//
//  The general Attention (OpCommonUtils::isGeneralAttention: no KV cache, cross
//  attention or a key padding mask) on backends without a fused kernel for it, as
//
//    S = (Q * scale) K^T + mask,  P = softmax(S),  out = P V
//
//  with BatchMatMul's geometry and a Softmax, the heads moved next to the batch by
//  region views. OpenCL keeps the op (its flash attention), and the LLM attention
//  (KV cache, or a full mask over equal lengths) goes to the backends as before.
//


#include <cmath>
#include <mutex>
#include "core/OpCommonUtils.hpp"
#include "geometry/GeometryComputer.hpp"
#include "geometry/GeometryComputerUtils.hpp"

namespace MNN {

/* one region of a view: [A, C, D] at srcOffset of src -> [C, A, D] at dstOffset */
static Tensor::InsideDescribe::Region swapRegion(Tensor* src, int A, int C, int D, int srcOffset, int dstOffset) {
    Tensor::InsideDescribe::Region r;
    r.origin = src;
    r.size[0] = C;
    r.size[1] = A;
    r.size[2] = D;
    r.src.offset = srcOffset;
    r.src.stride[0] = D;
    r.src.stride[1] = C * D;
    r.src.stride[2] = 1;
    r.dst.offset = dstOffset;
    r.dst.stride[0] = A * D;
    r.dst.stride[1] = D;
    r.dst.stride[2] = 1;
    return r;
}

static void makeVirtual(Tensor* t, std::vector<Tensor::InsideDescribe::Region>&& regions) {
    auto des = TensorUtils::getDescribe(t);
    des->memoryType = Tensor::InsideDescribe::MEMORY_VIRTUAL;
    des->regions = std::move(regions);
}

/* the ops the decomposition runs: BatchMatMul with K transposed, without, a Softmax on the last axis */
static const Op* helperOp(int which) {
    static std::vector<std::vector<uint8_t>> ops;
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 3; ++i) {
            flatbuffers::FlatBufferBuilder builder;
            if (i < 2) {
                BatchMatMulParamBuilder pb(builder);
                pb.add_adjX(false);
                pb.add_adjY(i == 0);
                auto main = pb.Finish().Union();
                OpBuilder ob(builder);
                ob.add_type(OpType_BatchMatMul);
                ob.add_main_type(OpParameter_BatchMatMulParam);
                ob.add_main(main);
                builder.Finish(ob.Finish());
            } else {
                AxisBuilder ab(builder);
                ab.add_axis(-1);
                auto main = ab.Finish().Union();
                OpBuilder ob(builder);
                ob.add_type(OpType_Softmax);
                ob.add_main_type(OpParameter_Axis);
                ob.add_main(main);
                builder.Finish(ob.Finish());
            }
            ops.emplace_back(builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize());
        }
    });
    return flatbuffers::GetRoot<Op>(ops[which].data());
}

class GeometryAttention : public GeometryComputer {
public:
    static bool decompose(const Op* op, const std::vector<Tensor*>& inputs, const Context& context) {
        return context.forwardType() != MNN_FORWARD_OPENCL && OpCommonUtils::isGeneralAttention(op, inputs);
    }
    virtual bool onRecompute(const Op* op, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                             Context& context, CommandBuffer& res) const override {
        if (decompose(op, inputs, context)) {
            return false;
        }
        auto origin = GeometryComputer::search(op->type(), Runtime::Compiler_Origin);
        return origin->onRecompute(op, inputs, outputs, context, res);
    }
    virtual bool onCompute(const Op* op, const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                           Context& context, CommandBuffer& res) const override {
        if (!decompose(op, inputs, context)) {
            auto origin = GeometryComputer::search(op->type(), Runtime::Compiler_Origin);
            return origin->onCompute(op, inputs, outputs, context, res);
        }
        auto query = inputs[0], key = inputs[1], value = inputs[2];
        const int B = query->length(0), Lq = query->length(1), H = query->length(2), D = query->length(3);
        const int Lk = key->length(1);
        auto make = [&res](const std::vector<int>& shape) {
            std::shared_ptr<Tensor> t(Tensor::createDevice<float>(shape, Tensor::CAFFE));
            res.extras.emplace_back(t);
            return t.get();
        };
        auto scale = context.allocConst(op, {1}, halide_type_of<float>());
        if (nullptr == scale) {
            return false;
        }
        scale->host<float>()[0] = 1.0f / std::sqrt(static_cast<float>(D));
        int ms[3] = {0, 0, 0};   /* mask strides: batch, head, query (0 where it has size 1) */
        if (inputs.size() > 3) {
            auto mask = inputs[3];
            const int md = mask->dimensions();
            int stride = Lk;
            for (int i = 0; i < 3 && md - 2 - i >= 0; ++i) {
                const int n = mask->length(md - 2 - i);
                ms[2 - i] = n == 1 ? 0 : stride;
                stride *= n;
            }
        }
        auto bmm = GeometryComputer::search(OpType_BatchMatMul, Runtime::Compiler_Loop);
        /* a batch item at a time, so the [H, Lq, Lk] scores of only one are alive */
        std::vector<Tensor::InsideDescribe::Region> outRegions;
        for (int b = 0; b < B; ++b) {
            /* heads before the tokens: [1, H, L, D] */
            auto qt = make({1, H, Lq, D});
            auto kt = make({1, H, Lk, D});
            auto vt = make({1, H, Lk, D});
            makeVirtual(qt, {swapRegion(query, Lq, H, D, b * Lq * H * D, 0)});
            makeVirtual(kt, {swapRegion(key, Lk, H, D, b * Lk * H * D, 0)});
            makeVirtual(vt, {swapRegion(value, Lk, H, D, b * Lk * H * D, 0)});
            auto qs = make({1, H, Lq, D});
            res.command.emplace_back(GeometryComputerUtils::makeBinary(BinaryOpOperation_MUL, qt, scale.get(), qs));
            auto sc = make({1, H, Lq, Lk});
            if (!bmm->onCompute(helperOp(0), {qs, kt}, {sc}, context, res)) {
                return false;
            }
            Tensor* logits = sc;
            if (inputs.size() > 3) {
                /* the mask broadcast to [1, H, Lq, Lk] */
                auto m4 = make({1, H, Lq, Lk});
                Tensor::InsideDescribe::Region r;
                r.origin = inputs[3];
                r.size[0] = H;
                r.size[1] = Lq;
                r.size[2] = Lk;
                r.src.offset = b * ms[0];
                r.src.stride[0] = ms[1];
                r.src.stride[1] = ms[2];
                r.src.stride[2] = 1;
                r.dst.offset = 0;
                r.dst.stride[0] = Lq * Lk;
                r.dst.stride[1] = Lk;
                r.dst.stride[2] = 1;
                makeVirtual(m4, {r});
                logits = make({1, H, Lq, Lk});
                res.command.emplace_back(GeometryComputerUtils::makeBinary(BinaryOpOperation_ADD, sc, m4, logits));
            }
            auto p = make({1, H, Lq, Lk});
            std::shared_ptr<Command> cmd(new Command);
            cmd->op = helperOp(2);
            cmd->inputs = {logits};
            cmd->outputs = {p};
            res.command.emplace_back(std::move(cmd));
            auto o = make({1, H, Lq, D});
            if (!bmm->onCompute(helperOp(1), {p, vt}, {o}, context, res)) {
                return false;
            }
            /* out [B, Lq, H * D]: the tokens back before the heads */
            outRegions.emplace_back(swapRegion(o, H, Lq, D, 0, b * Lq * H * D));
        }
        makeVirtual(outputs[0], std::move(outRegions));
        return true;
    }
};

static void _create() {
    std::shared_ptr<GeometryComputer> comp(new GeometryAttention);
    GeometryComputer::registerGeometryComputer(comp, {OpType_Attention}, Runtime::Compiler_Loop);
}

REGISTER_GEOMETRY(GeometryAttention, _create);

} // namespace MNN

