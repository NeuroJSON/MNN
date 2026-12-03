//
//  GeneralAttentionTest.cpp
//  MNNTests
//
//  The general Attention (OpCommonUtils::isGeneralAttention): no KV cache, self and
//  cross attention, additive float masks broadcast over batch, heads and queries --
//  OpenCL's flash attention, GeometryAttention's decomposition elsewhere -- against a
//  direct fp64 computation.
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

class GeneralAttentionTest : public MNNTestCase {
public:
    virtual ~GeneralAttentionTest() = default;
    /* mask: 0 none, 1 [Lk] keys (the last eighth -1e9), 2 [B, 1, Lq, Lk], 3 [1, H, 1, Lk] */
    static bool check(int B, int Lq, int Lk, int H, int D, int maskType, int precision) {
        auto rnd = [](std::vector<float>& v, float s) {
            for (auto& x : v) {
                x = ((rand() % 2001) / 1000.0f - 1.0f) * s;
            }
        };
        std::vector<float> q((size_t)B * Lq * H * D), k((size_t)B * Lk * H * D), v(k.size());
        rnd(q, 1.0f);
        rnd(k, 1.0f);
        rnd(v, 1.0f);
        std::vector<int> mshape;
        std::vector<float> m;
        if (maskType == 1) {
            mshape = {1, 1, 1, Lk};
            m.assign(Lk, 0.0f);
            for (int j = Lk - Lk / 8; j < Lk; ++j) {
                m[j] = -1e9f;
            }
        } else if (maskType == 2) {
            mshape = {B, 1, Lq, Lk};
            m.resize((size_t)B * Lq * Lk);
            rnd(m, 2.0f);
        } else if (maskType == 3) {
            mshape = {1, H, 1, Lk};
            m.resize((size_t)H * Lk);
            rnd(m, 2.0f);
        }
        auto Q = _Input({B, Lq, H, D}, NCHW, halide_type_of<float>());
        auto K = _Input({B, Lk, H, D}, NCHW, halide_type_of<float>());
        auto V = _Input({B, Lk, H, D}, NCHW, halide_type_of<float>());
        ::memcpy(Q->writeMap<float>(), q.data(), q.size() * 4);
        ::memcpy(K->writeMap<float>(), k.data(), k.size() * 4);
        ::memcpy(V->writeMap<float>(), v.data(), v.size() * 4);
        std::vector<VARP> ins = {Q, K, V};
        if (maskType) {
            auto M = _Input(mshape, NCHW, halide_type_of<float>());
            ::memcpy(M->writeMap<float>(), m.data(), m.size() * 4);
            ins.emplace_back(M);
        }
        std::unique_ptr<MNN::OpT> attention(new MNN::OpT);
        attention->type = MNN::OpType_Attention;
        attention->main.type = MNN::OpParameter_AttentionParam;
        attention->main.value = new MNN::AttentionParamT;
        attention->main.AsAttentionParam()->kv_cache = false;
        auto out = Variable::create(Expr::create(attention.get(), ins));
        auto info = out->getInfo();
        if (nullptr == info || info->dim.size() != 3 || info->dim[0] != B || info->dim[1] != Lq ||
            info->dim[2] != H * D) {
            MNN_ERROR("GeneralAttention: wrong output shape\n");
            return false;
        }
        auto y = out->readMap<float>();
        if (nullptr == y) {
            MNN_ERROR("GeneralAttention: no output\n");
            return false;
        }
        const double scale = 1.0 / std::sqrt((double)D);
        /* fp32: tight; fp16 storage or the tensor cores (fp16 operands): looser */
        const double tol = precision == 2 ? 2e-2 : 5e-3;
        std::vector<double> s(Lk);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < Lq; ++i) {
                    double mx = -1e300;
                    for (int j = 0; j < Lk; ++j) {
                        double d = 0;
                        for (int c = 0; c < D; ++c) {
                            d += (double)q[(((size_t)b * Lq + i) * H + h) * D + c] *
                                 k[(((size_t)b * Lk + j) * H + h) * D + c];
                        }
                        d *= scale;
                        if (maskType == 1) {
                            d += m[j];
                        } else if (maskType == 2) {
                            d += m[((size_t)b * Lq + i) * Lk + j];
                        } else if (maskType == 3) {
                            d += m[(size_t)h * Lk + j];
                        }
                        s[j] = d;
                        mx = std::max(mx, d);
                    }
                    double l = 0;
                    for (int j = 0; j < Lk; ++j) {
                        s[j] = std::exp(s[j] - mx);
                        l += s[j];
                    }
                    for (int c = 0; c < D; ++c) {
                        double o = 0;
                        for (int j = 0; j < Lk; ++j) {
                            o += s[j] * v[(((size_t)b * Lk + j) * H + h) * D + c];
                        }
                        o /= l;
                        const float got = y[(((size_t)b * Lq + i) * H + h) * D + c];
                        if (!(std::fabs(got - o) <= tol)) {
                            MNN_ERROR("GeneralAttention B %d Lq %d Lk %d H %d D %d mask %d: [%d, %d, %d, %d] %f, "
                                      "expected %f\n", B, Lq, Lk, H, D, maskType, b, i, h, c, got, o);
                            return false;
                        }
                    }
                }
            }
        }
        return true;
    }
    virtual bool run(int precision) {
        srand(2026);
        const int cases[][6] = {
            {1, 64, 48, 2, 64, 0},     /* cross attention, no mask */
            {2, 50, 50, 3, 32, 1},     /* self attention, a key padding mask */
            {2, 33, 70, 2, 64, 2},     /* a mask per batch and query */
            {1, 130, 77, 4, 16, 3},    /* a mask per head */
            {3, 100, 137, 2, 64, 1},   /* cross attention, several batch items, a key mask */
            {1, 96, 96, 2, 64, 2},     /* self attention, a full mask (e.g. windows) */
            {2, 70, 70, 3, 32, 0},     /* self attention, no mask */
        };
        /* then with GeometryAttention's budget at 2^15 scores a step: the heads in groups
           (the CPU's decomposition of 12 heads of 8320 x 8320 is split that way) */
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                setenv("MNN_ATTENTION_SPLIT_LOG2", "15", 1);
            }
            for (auto& c : cases) {
                if (!check(c[0], c[1], c[2], c[3], c[4], c[5], precision)) {
                    unsetenv("MNN_ATTENTION_SPLIT_LOG2");
                    return false;
                }
            }
        }
        unsetenv("MNN_ATTENTION_SPLIT_LOG2");
        return true;
    }
};
MNNTestSuiteRegister(GeneralAttentionTest, "op/attention_general");
