//
//  conv3dToFp16.cpp
//  MNN
//
//  Rewrite an existing .mnn model with its Convolution3D / ConvTranspose3D
//  weights stored as fp16 (Convolution3D.quanParameter, type 3), the same
//  storage MNNConvert --fp16 now writes for them. Everything else (biases,
//  other ops, constants) is left untouched, in fp32. A model whose 3D
//  convolutions dominate its size (3D U-Nets) shrinks by about half; the
//  executors expand the weights back to fp32 at load (core/Conv3DWeight.hpp),
//  so the result equals running the fp32 model with fp16-rounded weights.
//
//  Header-only: needs schema/current and the flatbuffers headers, no libMNN.
//      conv3dToFp16 in_fp32.mnn out_fp16.mnn
//

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include "MNN_generated.h"

/* fp32 -> fp16, round to nearest even; |w| clamped to the fp16 range */
static uint16_t floatToHalf(float f) {
    f = std::fmax(std::fmin(f, 65504.0f), -65504.0f);
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000;
    const uint32_t a = x & 0x7fffffff;
    if (a > 0x7f800000) {
        return static_cast<uint16_t>(s | 0x7e00);           /* nan */
    }
    if (a < 0x38800000) {                                   /* fp16 subnormal or zero */
        if (a < 0x33000000) {
            return static_cast<uint16_t>(s);
        }
        const int e = static_cast<int>(a >> 23);
        const uint32_t m = (a & 0x7fffff) | 0x800000;
        const int sh = 126 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) {
            ++r;
        }
        return static_cast<uint16_t>(s | r);
    }
    uint32_t r = (a >> 13) - (112u << 10);
    const uint32_t rem = a & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) {
        ++r;
    }
    return static_cast<uint16_t>(s | r);
}

/* fp16 -> fp32, exact; to report what the rounding changed */
static float halfToFloat(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float f;
    if (e == 0) {
        f = static_cast<float>(m) * 5.9604644775390625e-8f;
        return s ? -f : f;
    }
    const uint32_t bits = s | (e == 31 ? (0x7f800000 | (m << 13)) : (((e + 112) << 23) | (m << 13)));
    std::memcpy(&f, &bits, 4);
    return f;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s in_fp32.mnn out_fp16.mnn\n", argv[0]);
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    flatbuffers::Verifier verifier(buf.data(), buf.size(), 64, 100000000);
    if (!MNN::VerifyNetBuffer(verifier)) {
        std::fprintf(stderr, "%s is not a valid MNN model\n", argv[1]);
        return 1;
    }
    std::unique_ptr<MNN::NetT> net(MNN::UnPackNet(buf.data()));

    size_t nops = 0, nweights = 0, ninexact = 0;
    double maxrel = 0.0;
    for (auto& op : net->oplists) {
        if (op->type != MNN::OpType_Convolution3D && op->type != MNN::OpType_ConvTranspose3D) {
            continue;
        }
        auto param = op->main.AsConvolution3D();
        if (param == nullptr || param->quanParameter != nullptr || param->weight.empty()) {
            continue;
        }
        if (!param->external.empty()) {
            std::fprintf(stderr, "op %s: external weights are not supported\n", op->name.c_str());
            return 1;
        }
        std::vector<int8_t> half(param->weight.size() * 2);
        for (size_t i = 0; i < param->weight.size(); ++i) {
            const float w = param->weight[i];
            const uint16_t h = floatToHalf(w);
            std::memcpy(half.data() + 2 * i, &h, 2);
            const float back = halfToFloat(h);
            if (back != w) {
                ++ninexact;
                if (w != 0.0f) {
                    maxrel = std::fmax(maxrel, std::fabs((double)back - w) / std::fabs((double)w));
                }
            }
        }
        nweights += param->weight.size();
        param->weight.clear();
        param->weight.shrink_to_fit();
        param->quanParameter.reset(new MNN::IDSTQuanT);
        param->quanParameter->type   = 3;
        param->quanParameter->buffer = std::move(half);
        ++nops;
    }

    flatbuffers::FlatBufferBuilder builder(1024);
    builder.Finish(MNN::Net::Pack(builder, net.get()));
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
    if (!out) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    std::printf("%zu Conv3D/ConvTranspose3D ops, %zu weights -> fp16; %zu -> %u bytes\n", nops, nweights,
                buf.size(), builder.GetSize());
    std::printf("%zu weights changed by the rounding (max relative change %.3g)%s\n", ninexact, maxrel,
                ninexact == 0 ? ": lossless" : "");
    return 0;
}
