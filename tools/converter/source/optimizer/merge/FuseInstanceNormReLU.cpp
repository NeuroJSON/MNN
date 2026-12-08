//
//  FuseInstanceNormReLU.cpp
//  MNN
//
//  With MNN_INSTANCENORM_NATIVE=1 (see OnnxInstanceNormalTransform): fold a
//  ReLU / LeakyReLU that is the only consumer of a one-input InstanceNorm into
//  the norm, as BatchNorm.Adata = {slope} (Adata is otherwise unused by
//  InstanceNorm). nnU-Net's conv -> InstanceNorm -> LeakyReLU blocks then cost
//  one elementwise pass instead of two. Read by the CPU and OpenCL InstanceNorm
//  executors.
//

#include <cstdlib>

#include "../TemplateMerge.hpp"
#include "MNN_generated.h"

namespace MNN {
namespace Express {
static auto gRegister = []() {
    const char* e = std::getenv("MNN_INSTANCENORM_NATIVE");
    if (e == nullptr || e[0] != '1') {
        return true;
    }
    auto compare = [](EXPRP expr) {
        if (nullptr == expr->get() || expr->get()->type() != OpType_ReLU || expr->inputs().size() != 1) {
            return false;
        }
        auto norm = expr->inputs()[0]->expr().first;
        if (nullptr == norm->get() || norm->get()->type() != OpType_InstanceNorm ||
            norm->get()->main_type() != OpParameter_BatchNorm || norm->inputs().size() != 1 ||
            norm->outputs().size() != 1) {
            return false;
        }
        auto bn = norm->get()->main_as_BatchNorm();
        return bn->Adata() == nullptr || bn->Adata()->size() == 0;    // not fused yet
    };
    auto modify = [](EXPRP expr) {
        auto norm = expr->inputs()[0]->expr().first;
        const float slope = expr->get()->main_as_Relu() ? expr->get()->main_as_Relu()->slope() : 0.0f;
        std::unique_ptr<OpT> normOp(norm->get()->UnPack());
        normOp->main.AsBatchNorm()->Adata = {slope};
        auto newExpr = Expr::create(normOp.get(), norm->inputs());
        newExpr->setName(expr->name());
        Expr::replace(expr, newExpr);
        return true;
    };
    TemplateMerge::getInstance("Merge").insertTemplate("FuseInstanceNormReLU", compare, modify);
    return true;
}();
} // namespace Express
} // namespace MNN
