//
//  Conv3DTcCommon.hpp
//  MNN
//
//  Host-side helpers shared by the tensor-core paths of Conv3D and
//  ConvTranspose3D (conv_3d_tc_buf.cl).
//

#ifndef Conv3DTcCommon_hpp
#define Conv3DTcCommon_hpp

#include <atomic>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "backend/opencl/execution/buffer/HalfRne.hpp"

namespace MNN {
namespace OpenCL {

/* f(oc) for oc in [0, n), split over threads in contiguous chunks of 64
 * output channels (whole cache lines of both packed layouts per thread).
 * The packing loops below run once per layer at session creation and are
 * otherwise single-threaded over ~140M weights for SIAM. */
template <typename F>
static void conv3d_parallel_for(int n, const F& f) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int chunk = std::max(64, ((n + std::max(1, std::min(hw, 16)) - 1) / std::max(1, std::min(hw, 16)) + 63) / 64 * 64);
    const int nt = (n + chunk - 1) / chunk;
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) {
            f(i);
        }
        return;
    }
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t) {
        pool.emplace_back([&f, t, chunk, n]() {
            for (int i = t * chunk; i < std::min(n, (t + 1) * chunk); ++i) {
                f(i);
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
}

/* Pack [Cout][Cin][Kvol] weights for the tensor-core kernels:
 * [Cout/BN][steps][Kvol][BK][BN], steps = ceil(Cin/BK), missing input channels 0.
 * `at(i)` is the fp16 value of source element i. The destination is written in
 * order, one (BN output, BK input channels) block per task, which stays in L2. */
template <typename F>
static void conv3d_pack16(uint16_t* dst, int Cout, int Cin, int Kvol, int BN, int BK, const F& at) {
    const int steps = (Cin + BK - 1) / BK, blocks = Cout / BN * steps;
    const size_t blockSize = static_cast<size_t>(Kvol) * BK * BN;
    std::atomic<int> next{0};
    const auto work = [&]() {
        for (int b; (b = next++) < blocks;) {
            const int oc0 = b / steps * BN, ic0 = b % steps * BK;
            uint16_t* d = dst + b * blockSize;
            for (int k = 0; k < Kvol; ++k) {
                for (int i = 0; i < BK; ++i, d += BN) {
                    if (ic0 + i >= Cin) {
                        ::memset(d, 0, BN * sizeof(uint16_t));
                        continue;
                    }
                    const size_t stride = static_cast<size_t>(Cin) * Kvol;
                    const size_t src = oc0 * stride + static_cast<size_t>(ic0 + i) * Kvol + k;
                    for (int o = 0; o < BN; ++o) {
                        d[o] = at(src + o * stride);
                    }
                }
            }
        }
    };
    /* a thread per 256 KB: starting one costs about as much as packing 50 KB */
    const int hw = std::max(1, std::min(static_cast<int>(std::thread::hardware_concurrency()), 16));
    const int nt = std::min(std::min(hw, blocks), 1 + static_cast<int>(blocks * blockSize * 2 >> 18));
    std::vector<std::thread> pool;
    for (int t = 1; t < nt; ++t) {
        pool.emplace_back(work);
    }
    work();
    for (auto& th : pool) {
        th.join();
    }
}

/* MNN_CONV3D_TC=0 disables every tensor-core kernel */
static inline bool conv3dTcEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("MNN_CONV3D_TC");
        return !(e && e[0] == '0');
    }();
    return on;
}

/* The halo-brick kernel (conv_3d_tc_halo_buf.cl): on by default where it was
 * measured faster (sm_70, sm_86, sm_89, sm_120); on sm_75 it gains nothing.
 * MNN_CONV3D_HALO=1 / 0 forces it on / off. It is written with wmma, which
 * later GPUs also accept. */
static inline bool conv3dHaloEnabled(int sm) {
    static const int force = [] {
        const char* e = std::getenv("MNN_CONV3D_HALO");
        return (e == nullptr || e[0] == 0) ? -1 : (e[0] != '0' ? 1 : 0);
    }();
    return force >= 0 ? force == 1 : ((sm >= 70 && sm < 75) || sm >= 80);
}

} // namespace OpenCL
} // namespace MNN
#endif
