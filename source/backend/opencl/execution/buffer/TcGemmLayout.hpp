//
//  TcGemmLayout.hpp
//  MNN
//
//  The work-group layout of gemm_tc_buf.cl's conv1x1_tc / sparse_conv_tc for a compute
//  capability and an N tile: BM rows a group, NT threads (32 * NWM * NWN warps), and the
//  build options that set them. sm_75+: 128 x BN, 8 warps (4 x 2). sm_70 (Volta's wmma,
//  limited by its fragment loads from local memory): 64 x BN with one warp row, each warp
//  64 x 32 (TITAN V, M 17280 K 1024 N 4096: 30 -> 42 TFLOPS at BN 128).
//

#ifndef TcGemmLayout_hpp
#define TcGemmLayout_hpp

#include <set>
#include <string>

namespace MNN {
namespace OpenCL {

struct TcGemmLayout {
    int BM = 128;
    int NT = 256;
    std::set<std::string> options;   /* -DBM / -DNWM / -DNWN where not the kernel's defaults */
};

/* the N tile sm_70 prefers: 128 when N allows it, else 64, else 32 */
static inline int tcGemmVoltaBN(int N) {
    return N % 128 == 0 ? 128 : N % 64 == 0 ? 64 : 32;
}

static inline TcGemmLayout tcGemmLayout(int nvsm, int BN) {
    TcGemmLayout l;
    if (nvsm < 75 && BN >= 64) {
        const int nwn = BN / 32;     /* warps across N, each 32 wide; one warp row of 64 */
        l.BM = 64;
        l.NT = 32 * nwn;
        l.options = {"-DBM=64", "-DNWM=1", "-DNWN=" + std::to_string(nwn)};
    }
    return l;
}

} // namespace OpenCL
} // namespace MNN
#endif /* TcGemmLayout_hpp */
