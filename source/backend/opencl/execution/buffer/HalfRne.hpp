//
//  HalfRne.hpp
//  MNN
//
//  fp32 -> fp16 rounding for the tensor-core kernels' weights (Conv3D, 1x1 conv)
//

#ifndef HalfRne_hpp
#define HalfRne_hpp

#include <cstdint>
#include <cstring>

namespace MNN {
namespace OpenCL {

/* fp32 -> fp16, round to nearest even, with subnormals (tensor-core weights) */
static inline uint16_t float_to_half_rne(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000;
    const uint32_t a = x & 0x7fffffff;
    if (a >= 0x7f800000) {
        return static_cast<uint16_t>(s | 0x7c00 | (a > 0x7f800000 ? 0x200 : 0));
    }
    if (a >= 0x477ff000) {          /* rounds to >= 65520: overflow */
        return static_cast<uint16_t>(s | 0x7c00);
    }
    if (a < 0x38800000) {           /* fp16 subnormal or zero */
        if (a < 0x33000000) {
            return static_cast<uint16_t>(s);
        }
        const int e = static_cast<int>(a >> 23);
        const uint32_t m = (a & 0x7fffff) | 0x800000;
        const int sh = 126 - e;     /* 14..24 */
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) {
            ++r;
        }
        return static_cast<uint16_t>(s | r);
    }
    uint32_t r = ((a >> 13) - (112u << 10));
    const uint32_t rem = a & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) {
        ++r;
    }
    return static_cast<uint16_t>(s | r);
}

} // namespace OpenCL
} // namespace MNN
#endif
