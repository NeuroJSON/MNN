//
//  GeometryAttention.cpp
//  MNN
//
//  The general Attention (OpCommonUtils::isGeneralAttention: no KV cache) on backends
//  without a fused kernel for it, as
//
//    S = (Q * scale) K^T + mask,  P = softmax(S),  out = P V
//
//  with BatchMatMul's geometry and a Softmax, the heads moved next to the batch by
//  region views; per batch item and group of heads, so that no score tensor passes 2^28
//  values (MNN's byte offsets are 32-bit: 12 heads of 8320 x 8320 scores, 3.3 GB,
//  crashed). OpenCL keeps the op (its flash attention), and the LLM attention (KV
//  cache) goes to the backends as before.
//


#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include "core/OpCommonUtils.hpp"
#include "geometry/GeometryComputer.hpp"
#include "geometry/GeometryComputerUtils.hpp"

namespace MNN {

/* one region of a view: size [3] from src (offset, strides) to (offset, strides) */
static Tensor::InsideDescribe::Region viewRegion(Tensor* src, const int size[3], int srcOffset, const int srcStride[3],
                                                 int dstOffset, const int dstStride[3]) {
    Tensor::InsideDescribe::Region r;
    r.origin = src;
    for (int i = 0; i < 3; ++i) {
        r.size[i] = size[i];
        r.src.stride[i] = srcStride[i];
        r.dst.stride[i] = dstStride[i];
    }
    r.src.offset = srcOffset;
    r.dst.offset = dstOffset;
    return r;
}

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
        /* G heads a step: G * Lq * Lk <= 2^28 (MNN_ATTENTION_SPLIT_LOG2: another power of
         * two, for tests). One head's scores over the budget: refused. Only whole-axis views
         * (the heads swapped with the tokens) and contiguous slices of real tensors: a view of
         * part of an axis, e.g. 3 of 4 heads straight from Q, read wrong rows */
        const char* se = std::getenv("MNN_ATTENTION_SPLIT_LOG2");
        const int64_t E = (int64_t)1 << (se ? std::max(1, std::min(40, atoi(se))) : 28);
        int G = (int)std::max<int64_t>(1, std::min<int64_t>(H, E / ((int64_t)Lq * Lk)));
        if (G < H && ms[1] != 0) {
            G = 1;   /* a mask per head: a view of some of its heads is part of an axis */
        }
        if ((int64_t)Lq * Lk > E) {
            MNN_ERROR("Attention: %d x %d scores a head, over the decomposition's 2^%d\n", Lq, Lk,
                      (int)std::log2((double)E));
            return false;
        }
        /* a contiguous slice [1, g, L, D] of a real [1, H, L, D] */
        auto slice = [&](Tensor* all, int h0, int g, int L) {
            auto t = make({1, g, L, D});
            const int size[3] = {1, 1, g * L * D}, st[3] = {0, 0, 1};
            makeVirtual(t, {viewRegion(all, size, h0 * L * D, st, 0, st)});
            return t;
        };
        /* a real copy of a virtual tensor: max(x, x) */
        auto real = [&](Tensor* v, const std::vector<int>& shape) {
            auto t = make(shape);
            res.command.emplace_back(GeometryComputerUtils::makeBinary(BinaryOpOperation_MAXIMUM, v, v, t));
            return t;
        };
        std::vector<Tensor::InsideDescribe::Region> outRegions;
        for (int b = 0; b < B; ++b) {
            /* heads before the tokens, whole (a view of part of an axis reads wrong rows):
               [1, H, L, D], real, the queries scaled */
            auto qv = make({1, H, Lq, D});
            auto kv = make({1, H, Lk, D});
            auto vv = make({1, H, Lk, D});
            makeVirtual(qv, {swapRegion(query, Lq, H, D, b * Lq * H * D, 0)});
            makeVirtual(kv, {swapRegion(key, Lk, H, D, b * Lk * H * D, 0)});
            makeVirtual(vv, {swapRegion(value, Lk, H, D, b * Lk * H * D, 0)});
            auto qs = make({1, H, Lq, D});
            res.command.emplace_back(GeometryComputerUtils::makeBinary(BinaryOpOperation_MUL, qv, scale.get(), qs));
            Tensor* kt = G < H ? real(kv, {1, H, Lk, D}) : kv;
            Tensor* vt = G < H ? real(vv, {1, H, Lk, D}) : vv;
            std::vector<Tensor::InsideDescribe::Region> oRegions;
            std::vector<Tensor*> os;
            for (int h0 = 0; h0 < H; h0 += G) {
                const int g = std::min(G, H - h0);
                Tensor* qg = G < H ? slice(qs, h0, g, Lq) : qs;
                Tensor* kg = G < H ? slice(kt, h0, g, Lk) : kt;
                Tensor* vg = G < H ? slice(vt, h0, g, Lk) : vt;
                auto sc = make({1, g, Lq, Lk});
                if (!bmm->onCompute(helperOp(0), {qg, kg}, {sc}, context, res)) {
                    return false;
                }
                Tensor* logits = sc;
                if (inputs.size() > 3) {
                    /* the mask broadcast to [1, g, Lq, Lk] */
                    auto m4 = make({1, g, Lq, Lk});
                    const int size[3] = {g, Lq, Lk}, ss[3] = {ms[1], ms[2], 1}, ds[3] = {Lq * Lk, Lk, 1};
                    makeVirtual(m4, {viewRegion(inputs[3], size, b * ms[0] + h0 * ms[1], ss, 0, ds)});
                    logits = make({1, g, Lq, Lk});
                    res.command.emplace_back(GeometryComputerUtils::makeBinary(BinaryOpOperation_ADD, sc, m4, logits));
                }
                auto p = make({1, g, Lq, Lk});
                std::shared_ptr<Command> cmd(new Command);
                cmd->op = helperOp(2);
                cmd->inputs = {logits};
                cmd->outputs = {p};
                res.command.emplace_back(std::move(cmd));
                auto o = make({1, g, Lq, D});
                if (!bmm->onCompute(helperOp(1), {p, vg}, {o}, context, res)) {
                    return false;
                }
                const int size[3] = {1, 1, g * Lq * D}, st[3] = {0, 0, 1};
                oRegions.emplace_back(viewRegion(o, size, 0, st, h0 * Lq * D, st));
                os.push_back(o);
            }
            /* the groups' outputs as one real [1, H, Lq, D], then the tokens back before the heads */
            Tensor* oall = os[0];
            if (os.size() > 1) {
                auto ov = make({1, H, Lq, D});
                makeVirtual(ov, std::move(oRegions));
                oall = real(ov, {1, H, Lq, D});
            }
            outRegions.emplace_back(swapRegion(oall, H, Lq, D, 0, b * Lq * H * D));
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

