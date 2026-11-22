//
//  Conv3DWeight.hpp
//  MNN
//
//  fp32 weights of a Convolution3D op, from either storage the schema allows:
//  the plain `weight` float array, or `quanParameter` type 3 (fp16 bit patterns
//  in `buffer`, written by the converter's --fp16 / the fp16 re-export), which
//  is expanded once here. Every Conv3D / ConvTranspose3D consumer reads its
//  weights through this.
//

#ifndef MNN_CONV3D_WEIGHT_HPP
#define MNN_CONV3D_WEIGHT_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "MNN_generated.h"

namespace MNN {

/* IEEE half -> float, exact (normals, subnormals, inf, nan) */
static inline float conv3dHalfToFloat(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ff;
    float f;
    if (e == 0) {                       /* zero / subnormal: m * 2^-24, exact */
        f = static_cast<float>(m) * 5.9604644775390625e-8f;
        uint32_t b;
        ::memcpy(&b, &f, 4);
        b |= s;
        ::memcpy(&f, &b, 4);
        return f;
    }
    const uint32_t bits = s | (e == 31 ? (0x7f800000 | (m << 13)) : (((e + 112) << 23) | (m << 13)));
    ::memcpy(&f, &bits, 4);
    return f;
}

/* The fp16 bit patterns of a Convolution3D stored with fp16 weights
 * (quanParameter type 3), and their count; nullptr if stored otherwise.
 * Not 2-byte aligned in general: read with memcpy. */
static inline const uint8_t* conv3dWeightHalf(const Convolution3D* conv, size_t* count) {
    *count = 0;
    if (conv == nullptr || (conv->weight() != nullptr && conv->weight()->size() > 0)) {
        return nullptr;
    }
    auto q = conv->quanParameter();
    if (q == nullptr || q->type() != 3 || q->buffer() == nullptr || q->buffer()->size() < 2) {
        return nullptr;
    }
    *count = q->buffer()->size() / 2;
    return reinterpret_cast<const uint8_t*>(q->buffer()->data());
}

/* Returns the op's fp32 weights ([Cout][Cin][Kd][Kh][Kw], or the transposed
 * conv's layout, exactly as stored) and their count in *count. Direct pointer
 * into the model for `weight`; fp16 weights are expanded into `storage`.
 * nullptr (count 0) if the op carries neither. */
static inline const float* conv3dWeight(const Convolution3D* conv, std::vector<float>& storage,
                                        size_t* count = nullptr) {
    if (count) {
        *count = 0;
    }
    if (conv == nullptr) {
        return nullptr;
    }
    if (conv->weight() != nullptr && conv->weight()->size() > 0) {
        if (count) {
            *count = conv->weight()->size();
        }
        return conv->weight()->data();
    }
    size_t n = 0;
    const uint8_t* b = conv3dWeightHalf(conv, &n);
    if (b == nullptr) {
        return nullptr;
    }
    storage.resize(n);
    /* expanded once per layer at session creation: split over threads */
    const size_t nt = std::max<size_t>(1, std::min<size_t>(16, std::min<size_t>(
                          std::thread::hardware_concurrency(), n / (1 << 18))));
    auto expand = [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
            uint16_t h;
            ::memcpy(&h, b + 2 * i, 2);
            storage[i] = conv3dHalfToFloat(h);
        }
    };
    if (nt <= 1) {
        expand(0, n);
    } else {
        std::vector<std::thread> pool;
        const size_t per = (n + nt - 1) / nt;
        for (size_t t = 0; t < nt; ++t) {
            pool.emplace_back(expand, std::min(n, t * per), std::min(n, (t + 1) * per));
        }
        for (auto& th : pool) {
            th.join();
        }
    }
    if (count) {
        *count = n;
    }
    return storage.data();
}

} // namespace MNN

#endif // MNN_CONV3D_WEIGHT_HPP
