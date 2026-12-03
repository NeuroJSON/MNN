//
//  CPUSparseConv3D.cpp
//  MNN
//
//  SparseConv3D (see shape/ShapeSparseConv3D.cpp) on the CPU: per output row, the bias
//  plus each present neighbour's input row times its kernel offset's [Ci][Co] weights,
//  the rows split over the threads.
//

#include "backend/cpu/CPUBackend.hpp"
#include "backend/cpu/compute/CommonOptFunction.h"
#include "core/Concurrency.h"
#include "core/ConvolutionCommon.hpp"
#include "core/Macro.h"
#include <cstring>
#include <vector>

namespace MNN {

class CPUSparseConv3D : public Execution {
public:
    CPUSparseConv3D(Backend* b, const Op* op) : Execution(b) {
        auto p = op->main_as_Convolution2D();
        mCi = p->common()->inputCount();
        mCo = p->common()->outputCount();
        mKV = p->common()->kernelX() * p->common()->kernelY();
        std::shared_ptr<ConvolutionCommon::Int8Common> quan;
        const float* w = nullptr;
        int n = 0;
        ConvolutionCommon::getConvParameters(&quan, b, op, &w, &n);
        if (w) {
            mWeight.assign(w, w + n);
        }
        mBias.assign(mCo, 0.0f);
        if (p->bias() && (int)p->bias()->size() == mCo) {
            ::memcpy(mBias.data(), p->bias()->data(), mCo * sizeof(float));
        }
    }
    bool valid() const {
        return (size_t)mKV * mCi * mCo == mWeight.size();
    }
    virtual ErrorCode onExecute(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs) override {
        auto x = inputs[0], y = outputs[0];
        auto nbr = inputs.size() > 1 ? inputs[1] : nullptr;   /* none: row m reads row m */
        const int d = x->dimensions();
        const int nin = x->length(d - 2), M = nbr ? nbr->length(1) : nin;
        if ((nbr ? nbr->length(0) : 1) != mKV) {
            MNN_ERROR("SparseConv3D: %d neighbour lists, the weights have %d\n", nbr ? nbr->length(0) : 1, mKV);
            return INPUT_DATA_ERROR;
        }
        int B = 1;
        for (int i = 0; i < d - 2; ++i) {
            B *= x->length(i);
        }
        const float* xp = x->host<float>();
        const int* np = nbr ? nbr->host<int>() : nullptr;
        float* yp = y->host<float>();
        const int rows = B * M, ci = mCi, co = mCo, kv = mKV;
        const float* w = mWeight.data();
        const float* bias = mBias.data();
        const int nt = static_cast<CPUBackend*>(backend())->threadNumber();
        MNN_CONCURRENCY_BEGIN(t, nt) {
            for (int r = (int)t; r < rows; r += nt) {
                const int b = r / M, m = r % M;
                float* __restrict out = yp + (size_t)r * co;
                ::memcpy(out, bias, co * sizeof(float));
                for (int k = 0; k < kv; ++k) {
                    const int s = np ? np[(size_t)k * M + m] : m;
                    if (s < 0 || s >= nin) {
                        continue;
                    }
                    const float* __restrict in = xp + ((size_t)b * nin + s) * ci;
                    const float* __restrict wk = w + (size_t)k * ci * co;
                    for (int c = 0; c < ci; ++c) {
                        const float v = in[c];
                        const float* __restrict wc = wk + (size_t)c * co;
                        for (int o = 0; o < co; ++o) {
                            out[o] += v * wc[o];
                        }
                    }
                }
            }
        }
        MNN_CONCURRENCY_END();
        return NO_ERROR;
    }

private:
    int mCi, mCo, mKV;
    std::vector<float> mWeight, mBias;
};

class CPUSparseConv3DCreator : public CPUBackend::Creator {
public:
    virtual Execution* onCreate(const std::vector<Tensor*>& inputs, const std::vector<Tensor*>& outputs,
                                const MNN::Op* op, Backend* backend) const override {
        if (static_cast<CPUBackend*>(backend)->functions()->bytes != 4 || nullptr == op->main_as_Convolution2D() ||
            nullptr == op->main_as_Convolution2D()->common()) {
            return nullptr;
        }
        auto e = new CPUSparseConv3D(backend, op);
        if (!e->valid()) {
            delete e;
            return nullptr;
        }
        return e;
    }
};

REGISTER_CPU_OP_CREATOR(CPUSparseConv3DCreator, OpType_SparseConv3D);
} // namespace MNN
