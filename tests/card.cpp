// A pretend card, to run attend.cu without one: every thread of a block is a real thread, and __syncthreads and the shuffles are real barriers.
// A thread that skips a barrier the others wait at hangs here as it would on a card.
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
struct Three { int x, y, z; };
static thread_local Three threadIdx, blockIdx;
struct ushort4 { unsigned short x, y, z, w; };
typedef _Float16 __half;
static inline float __half2float(__half x) { return (float)x; }
static inline __half __float2half(float x) { return (__half)x; }
static inline float rsqrtf(float x) { return 1.f / sqrtf(x); }
// The CUDA intrinsic shares its name with a glibc declaration.
#define __expf(x) expf(x)
static std::barrier<>*every, *warps[8];
static float passed[256];
static inline void __syncthreads() { every->arrive_and_wait(); }
static inline float __shfl_xor_sync(unsigned, float x, int k) {
    const int t = threadIdx.x;
    passed[t] = x;
    warps[t / 32]->arrive_and_wait();
    const float y = passed[t ^ k];
    warps[t / 32]->arrive_and_wait();
    return y;
}
#include "attend.cu"

template <class F> static void launch(int blocks, int threads, F kernel) {
    std::barrier<> all(threads), ends(threads);
    std::vector<std::unique_ptr<std::barrier<>>> w;
    every = &all;
    for (int i = 0; i < threads / 32; i++) w.push_back(std::make_unique<std::barrier<>>(32)), warps[i] = w.back().get();
    std::vector<std::thread> crew;
    for (int t = 0; t < threads; t++)
        crew.emplace_back([&, t] {
            threadIdx = {t, 0, 0};
            for (int b = 0; b < blocks; b++) blockIdx = {b, 0, 0}, kernel(), ends.arrive_and_wait();
        });
    for (auto& c : crew) c.join();
}
extern "C" {
#define EACH(B) if (bits == B)
void attend(int blocks, int bits, void* K, void* V, void* Ks, void* Vs, int W, int H, float* q, int* items, int* stop, float* acc, float* top, float* sum) {
#define A(B, KB, VB) EACH(B) launch(blocks, 256, [&] { attend_k<KB, VB>(K, V, (__half*)Ks, (__half*)Vs, W, H, q, items, stop, acc, top, sum); });
    A(4, 4, 4) A(84, 8, 4) A(8, 8, 8) A(16, 16, 16)
}
void prepare(int blocks, int bits, void* qkv, void* qw, void* kw, float* cs, int* pos, int* where, int H, int W, float eps, float scale, float* q, void* K, void* V,
             void* Ks, void* Vs) {
#define R(B, KB, VB) EACH(B) launch(blocks, 256, [&] { prepare_k<KB, VB>((__half*)qkv, (__half*)qw, (__half*)kw, cs, pos, where, H, W, eps, scale, q, K, V, (__half*)Ks, (__half*)Vs); });
    R(4, 4, 4) R(84, 8, 4) R(8, 8, 8) R(16, 16, 16)
}
void combine(int blocks, float* acc, float* top, float* sum, int* from, int* count, int* index, int H, void* out) {
    launch(blocks, 128, [&] { combine_k(acc, top, sum, from, count, index, H, (__half*)out); });
}
void add_norm(int blocks, void* h, void* x, void* w, int D, float eps, void* out) { launch(blocks, 256, [&] { add_norm_k((__half*)h, (__half*)x, (__half*)w, D, eps, (__half*)out); }); }
void gate(int blocks, void* x, int I, int rows, void* out) { launch(blocks, 256, [&] { gate_k((__half*)x, I, rows, (__half*)out); }); }
}
