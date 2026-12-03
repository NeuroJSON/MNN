//
//  SparseConv3DTest.cpp
//  MNNTests
//
//  SparseConv3D (source/shape/ShapeSparseConv3D.cpp): random features, neighbour tables
//  with absent entries (-1 and Nin), a batch, against a direct fp64 computation. On
//  NVIDIA with MNN_SPARSE_CONV_TC=1 the channel counts that are multiples of 32 take
//  the tensor-core kernel (fp16 operands): hence the relative tolerance.
//
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "MNNTestSuite.h"
#include "MNN_generated.h"
#include "TestUtils.h"

using namespace MNN::Express;

class SparseConv3DTest : public MNNTestCase {
public:
    virtual ~SparseConv3DTest() = default;
    /* M == 0: no table, a linear layer (KV 1, row m reads row m) */
    static bool check(int B, int Nin, int M, int Ci, int Co) {
        const bool linear = M == 0;
        const int KV = linear ? 1 : 27;
        if (linear) {
            M = Nin;
        }
        auto rnd = [](float s) { return ((rand() % 2001) / 1000.0f - 1.0f) * s; };
        std::vector<float> x((size_t)B * Nin * Ci), w((size_t)KV * Ci * Co), bias(Co);
        for (auto& v : x) v = rnd(1.0f);
        for (auto& v : w) v = rnd(0.2f);
        for (auto& v : bias) v = rnd(1.0f);
        std::vector<int> nbr((size_t)KV * M);
        for (size_t i = 0; i < nbr.size(); ++i) {
            const int r = rand() % 10;
            nbr[i] = linear ? (int)i : r == 0 ? -1 : r == 1 ? Nin : rand() % Nin;
        }
        std::unique_ptr<MNN::OpT> op(new MNN::OpT);
        op->type = MNN::OpType_SparseConv3D;
        op->main.type = MNN::OpParameter_Convolution3D;
        auto p = new MNN::Convolution3DT;
        op->main.value = p;
        p->common.reset(new MNN::Convolution3DCommonT);
        p->common->inputCount = Ci;
        p->common->outputCount = Co;
        p->common->kernels = linear ? std::vector<int>{1, 1, 1} : std::vector<int>{3, 3, 3};
        p->weight = w;
        p->bias = bias;
        auto X = _Input({B, Nin, Ci}, NCHW, halide_type_of<float>());
        auto N = _Input({KV, M}, NCHW, halide_type_of<int>());
        ::memcpy(X->writeMap<float>(), x.data(), x.size() * 4);
        ::memcpy(N->writeMap<int>(), nbr.data(), nbr.size() * 4);
        auto Y = linear ? Variable::create(Expr::create(op.get(), {X}))
                        : Variable::create(Expr::create(op.get(), {X, N}));
        auto info = Y->getInfo();
        if (nullptr == info || info->dim != std::vector<int>({B, M, Co})) {
            MNN_ERROR("SparseConv3D: wrong output shape\n");
            return false;
        }
        auto y = Y->readMap<float>();
        if (nullptr == y) {
            MNN_ERROR("SparseConv3D: no output\n");
            return false;
        }
        double e2 = 0, r2 = 0, emax = 0;
        for (int b = 0; b < B; ++b) {
            for (int m = 0; m < M; ++m) {
                for (int o = 0; o < Co; ++o) {
                    double s = bias[o];
                    for (int k = 0; k < KV; ++k) {
                        const int r = nbr[(size_t)k * M + m];
                        if (r < 0 || r >= Nin) {
                            continue;
                        }
                        for (int c = 0; c < Ci; ++c) {
                            s += (double)x[((size_t)b * Nin + r) * Ci + c] * w[((size_t)k * Ci + c) * Co + o];
                        }
                    }
                    const double d = y[((size_t)b * M + m) * Co + o] - s;
                    if (!std::isfinite(d)) {
                        MNN_ERROR("SparseConv3D: not finite at [%d, %d, %d]\n", b, m, o);
                        return false;
                    }
                    e2 += d * d;
                    r2 += s * s;
                    emax = std::max(emax, std::fabs(d));
                }
            }
        }
        const double rel = std::sqrt(e2 / std::max(r2, 1e-30));
        if (getenv("SPARSE_CONV_TEST_VERBOSE")) {
            MNN_PRINT("SparseConv3D B %d Nin %d M %d Ci %d Co %d: rel err %.2e\n", B, Nin, M, Ci, Co, rel);
        }
        if (!(rel < 2e-3)) {
            MNN_ERROR("SparseConv3D B %d Nin %d M %d Ci %d Co %d: rel err %g (max %g)\n", B, Nin, M, Ci, Co, rel, emax);
            return false;
        }
        return true;
    }
    virtual bool run(int precision) {
        srand(2026);
        const int cases[][5] = {
            {1, 300, 257, 32, 64},   /* tensor cores: BN 64, a partial row tile */
            {2, 200, 130, 96, 96},   /* BN 32, a batch */
            {1, 100, 77, 8, 20},     /* the fp32 kernel: Ci, Co not multiples of 32 */
            {3, 64, 64, 64, 128},    /* the subdivided rows: as many outputs as inputs */
            {3, 300, 0, 64, 128},    /* no table: a linear layer, tensor cores */
            {1, 77, 0, 12, 20},      /* no table, the fp32 kernel */
        };
        for (auto& c : cases) {
            if (!check(c[0], c[1], c[2], c[3], c[4])) {
                return false;
            }
        }
        return true;
    }
};
MNNTestSuiteRegister(SparseConv3DTest, "op/sparse_conv3d");
