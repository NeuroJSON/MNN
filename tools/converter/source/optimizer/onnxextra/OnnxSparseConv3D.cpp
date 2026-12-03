//
//  OnnxSparseConv3D.cpp
//  MNNConverter
//
//  A custom ONNX node SparseConv3D(x, nbr, weight, bias) (any domain; weight [KV, Ci, Co]
//  and bias [Co] constants) to MNN's SparseConv3D (see source/shape/ShapeSparseConv3D.cpp):
//  out[..., m, :] = bias + sum_k x[..., nbr[k, m], :] @ weight[k], a neighbour out of
//  [0, Nin) absent. An exporter emits it for a submanifold sparse convolution, nbr the
//  KV kernel offsets' input rows (int32, or cast to it here). SparseConv3D(x, weight
//  [1, Ci, Co], bias): no table, row m reads row m -- a linear layer kept row-major.
//

#include <MNN/expr/ExprCreator.hpp>
#include "MNN_generated.h"
#include "OnnxExtraManager.hpp"

namespace MNN {
namespace Express {

class OnnxSparseConv3DTransform : public OnnxExtraManager::Transform {
public:
    virtual EXPRP onExecute(EXPRP expr) const override {
        auto inputs = expr->inputs();
        /* SparseConv3D(x, nbr, weight[, bias]), or SparseConv3D(x, weight[, bias]): no table,
           a linear layer on row-major rows (KV = 1) */
        auto i1 = inputs.size() > 1 ? inputs[1]->getInfo() : nullptr;
        const bool linear = i1 && i1->type.code == halide_type_float;
        const int wi = linear ? 1 : 2;
        if ((int)inputs.size() < wi + 1) {
            MNN_ERROR("SparseConv3D %s: needs x, nbr and weight\n", expr->name().c_str());
            return nullptr;
        }
        auto w = inputs[wi];
        auto winfo = w->getInfo();
        auto wptr = w->readMap<float>();
        if (nullptr == winfo || nullptr == wptr || winfo->dim.size() != 3 || winfo->type.code != halide_type_float) {
            MNN_ERROR("SparseConv3D %s: the weight must be a float constant [KV, Ci, Co]\n", expr->name().c_str());
            return nullptr;
        }
        const int kv = winfo->dim[0], ci = winfo->dim[1], co = winfo->dim[2];
        std::unique_ptr<OpT> op(new OpT);
        op->type = OpType_SparseConv3D;
        op->main.type = OpParameter_Convolution3D;
        auto param = new Convolution3DT;
        op->main.value = param;
        param->common.reset(new Convolution3DCommonT);
        param->common->inputCount = ci;
        param->common->outputCount = co;
        param->common->kernels = kv == 27 ? std::vector<int>{3, 3, 3} : std::vector<int>{kv, 1, 1};
        param->weight.assign(wptr, wptr + (size_t)kv * ci * co);
        param->bias.assign(co, 0.0f);
        if ((int)inputs.size() > wi + 1) {
            auto binfo = inputs[wi + 1]->getInfo();
            auto bptr = inputs[wi + 1]->readMap<float>();
            if (nullptr == binfo || nullptr == bptr || binfo->size != co) {
                MNN_ERROR("SparseConv3D %s: the bias must be a float constant [Co]\n", expr->name().c_str());
                return nullptr;
            }
            param->bias.assign(bptr, bptr + co);
        }
        if (linear && kv != 1) {
            MNN_ERROR("SparseConv3D %s: without neighbours the weight must be [1, Ci, Co]\n", expr->name().c_str());
            return nullptr;
        }
        if (linear) {
            param->common->kernels = {1, 1, 1};
            auto newExpr = Expr::create(op.get(), {inputs[0]});
            newExpr->setName(expr->name());
            return newExpr;
        }
        auto nbr = inputs[1];
        auto ninfo = nbr->getInfo();
        if (nullptr == ninfo || ninfo->type.code != halide_type_int || ninfo->type.bits != 32) {
            nbr = _Cast<int32_t>(nbr);
        }
        auto newExpr = Expr::create(op.get(), {inputs[0], nbr});
        newExpr->setName(expr->name());
        return newExpr;
    }
};

static auto gRegister = []() {
    OnnxExtraManager::get()->insert("SparseConv3D",
                                    std::shared_ptr<OnnxExtraManager::Transform>(new OnnxSparseConv3DTransform));
    return true;
}();

} // namespace Express
} // namespace MNN
