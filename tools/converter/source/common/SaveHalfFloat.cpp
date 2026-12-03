//
//  SaveHalfFloat.cpp
//  MNNConverter
//
//  Created by MNN on 2021/08/11.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#include "CommonUtils.hpp"
#include "half.hpp"
#include <math.h>

/* every value round-trips through half float unchanged (lossless) */
static bool exactInHalf(const std::vector<float>& v) {
    for (float w : v) {
        if (float(half_float::half(w)) != w) {
            return false;
        }
    }
    return true;
}

void CastParamsToHalf(std::unique_ptr<MNN::OpT>& op, bool lossless) {
    const auto opType = op->type;
    switch (opType) {
        case MNN::OpType_Convolution:
        case MNN::OpType_ConvolutionDepthwise:
        case MNN::OpType_Deconvolution:
        case MNN::OpType_DeconvolutionDepthwise:
        case MNN::OpType_SparseConv3D:   /* Convolution2D parameter, read by getConvParameters */
        {
            auto param           = op->main.AsConvolution2D();
            if (param->quanParameter != nullptr || (lossless && !exactInHalf(param->weight))) {
                break;
            }
            const int weightSize = param->weight.size();
            // const int biasSize = param->bias.size();
            std::vector<half_float::half> quantizedFp16Weight;
            quantizedFp16Weight.resize(weightSize);
            std::transform(param->weight.begin(), param->weight.end(), quantizedFp16Weight.begin(),
                            [](float w) {
                w = fmaxf(w, -65504.0f);
                w = fminf(w, 65504.0f);
                return half_float::half(w);
            });
            // std::vector<half_float::half> quantizedFp16Bias;
            // quantizedFp16Bias.resize(biasSize);
            // std::transform(param->bias.begin(), param->bias.end(), quantizedFp16Bias.begin(), [](float
            // b){return half_float::half(b); });
            param->weight.clear();
            // param->bias.clear();

            param->quanParameter.reset(new MNN::IDSTQuanT);
            param->quanParameter->type = 3;
            int8_t* halfWeight         = reinterpret_cast<int8_t*>(quantizedFp16Weight.data());
            param->quanParameter->buffer.assign(halfWeight, halfWeight + sizeof(half_float::half) * weightSize);
            break;
        }
        case MNN::OpType_Convolution3D:
        case MNN::OpType_ConvTranspose3D:
        {
            // fp16 weights in quanParameter (type 3), as for 2D; read back by
            // core/Conv3DWeight.hpp in every Conv3D / ConvTranspose3D executor
            auto param = op->main.AsConvolution3D();
            if (param == nullptr || param->quanParameter != nullptr || param->weight.empty() ||
                (lossless && !exactInHalf(param->weight))) {
                break;
            }
            const size_t weightSize = param->weight.size();
            std::vector<half_float::half> fp16Weight(weightSize);
            std::transform(param->weight.begin(), param->weight.end(), fp16Weight.begin(), [](float w) {
                w = fmaxf(w, -65504.0f);
                w = fminf(w, 65504.0f);
                return half_float::half(w);
            });
            param->weight.clear();
            param->quanParameter.reset(new MNN::IDSTQuanT);
            param->quanParameter->type = 3;
            int8_t* halfWeight = reinterpret_cast<int8_t*>(fp16Weight.data());
            param->quanParameter->buffer.assign(halfWeight, halfWeight + sizeof(half_float::half) * weightSize);
            break;
        }
        case MNN::OpType_Const: {
            auto blob = op->main.AsBlob();
            if (blob->dataType == MNN::DataType_DT_FLOAT && !(lossless && !exactInHalf(blob->float32s))) {
                blob->dataType = MNN::DataType_DT_HALF;
                blob->uint8s.resize(sizeof(half_float::half) * blob->float32s.size());
                auto size = blob->float32s.size();
                auto dst = (half_float::half*)blob->uint8s.data();
                for (int i=0; i<size; ++i) {
                    float v = blob->float32s[i];
                    v = fmaxf(v, -65504.0f);
                    v = fminf(v, 65504.0f);
                    dst[i] = v;
                }
                blob->float32s.clear();
            }
            break;
        }
        default:
            break;
    }
};
