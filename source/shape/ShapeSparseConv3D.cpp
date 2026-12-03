//
//  ShapeSparseConv3D.cpp
//  MNN
//
//  SparseConv3D: a submanifold sparse convolution as a gather and a GEMM.
//    inputs  x [..., Nin, Ci] (float), nbr [KV, M] (int32: the input row of each of
//            the KV kernel offsets of each output row; out of [0, Nin) = absent)
//    output  [..., M, Co] = bias + sum_k x[..., nbr[k, m], :] W[k]
//  The parameter is a Convolution2D (so the converter can store its weights outside
//  the model file, and fp16 or quantized): common inputCount Ci, outputCount Co,
//  KV = kernelX * kernelY, weight [KV][Ci][Co], bias [Co]. Without nbr (KV = 1)
//  row m reads row m: a linear layer on row-major rows (no NC4HW4 conversions).
//

#include "shape/SizeComputer.hpp"
#include "core/TensorUtils.hpp"

namespace MNN {

class SparseConv3DSizeComputer : public SizeComputer {
public:
    virtual bool onComputeSize(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                               const std::vector<Tensor*>& outputs) const override {
        if (inputs.size() < 1 || inputs.size() > 2 || outputs.size() != 1 ||
            op->main_type() != OpParameter_Convolution2D) {
            return false;
        }
        auto param = op->main_as_Convolution2D();
        auto x = inputs[0];
        auto nbr = inputs.size() > 1 ? inputs[1] : nullptr;
        const int d = x->dimensions();
        if (d < 2 || (nbr && nbr->dimensions() != 2) || nullptr == param->common()) {
            return false;
        }
        const int ci = param->common()->inputCount(), co = param->common()->outputCount();
        if (x->length(d - 1) != ci) {
            MNN_ERROR("SparseConv3D: %d input channels, the weights take %d\n", x->length(d - 1), ci);
            return false;
        }
        auto& ob = outputs[0]->buffer();
        ob.type = x->buffer().type;
        ob.dimensions = d;
        for (int i = 0; i < d - 2; ++i) {
            ob.dim[i].extent = x->length(i);
        }
        ob.dim[d - 2].extent = nbr ? nbr->length(1) : x->length(d - 2);
        ob.dim[d - 1].extent = co;
        TensorUtils::getDescribe(outputs[0])->dimensionFormat = TensorUtils::getDescribe(x)->dimensionFormat;
        return true;
    }
    virtual float onComputeFlops(const MNN::Op* op, const std::vector<Tensor*>& inputs,
                                 const std::vector<Tensor*>& outputs) const override {
        auto c = op->main_as_Convolution2D()->common();
        return (float)outputs[0]->elementSize() * (inputs.size() > 1 ? inputs[1]->length(0) : 1) * c->inputCount() / 1024.0f / 1024.0f;
    }
};

REGISTER_SHAPE(SparseConv3DSizeComputer, OpType_SparseConv3D);
} // namespace MNN
