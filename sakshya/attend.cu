// Kernels for writing words with Patram. Every shape is fixed when a step is recorded, and what changes (where a page lies, how long a row
// is) is read from card memory, so one recording serves every step.
//
// Memory for keys and values is one long arena of words per layer: [heads][words][128] numbers of 4, 8 or 16 bits. The small ones carry a
// scale for every 32 numbers, and those of 4 bits a lowest value too, so that all sixteen steps lie between the least and the greatest. Pages and rows are stretches of it. An "item" is up to 256 words of the arena read by up to 8 queries at once, so
// a page shared by several reads is fetched from memory once.
//
// Compiled when first needed, for the card at hand, with the compiler library that comes with PyTorch: see kernels.py.
#include <cuda_fp16.h>

#define DIM 128
#define CHUNK 256
#define MOST 8
#define LOW -1e30f

__device__ __forceinline__ float lanes_sum(float x) {
    for (int k = 16; k; k >>= 1) x += __shfl_xor_sync(0xffffffffu, x, k);
    return x;
}
__device__ __forceinline__ float lanes_max(float x) {
    for (int k = 16; k; k >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, k));
    return x;
}

// Four numbers of a key or value, starting at number 4 * at, not yet scaled.
template <int BITS> __device__ __forceinline__ void four(const void* base, long word, int at, float* x) {
    if (BITS == 8) {
        const int y = ((const int*)base)[word * (DIM / 4) + at];
        x[0] = (float)(signed char)y, x[1] = (float)(signed char)(y >> 8), x[2] = (float)(signed char)(y >> 16), x[3] = (float)(y >> 24);
    } else if (BITS == 4) {
        const unsigned y = ((const unsigned short*)base)[word * (DIM / 4) + at];
        x[0] = (float)(y & 15), x[1] = (float)(y >> 4 & 15), x[2] = (float)(y >> 8 & 15), x[3] = (float)(y >> 12);
    } else {
        const ushort4 y = ((const ushort4*)base)[word * (DIM / 4) + at];
        __half h[4];
        memcpy(h, &y, sizeof(h));
#pragma unroll
        for (int i = 0; i < 4; i++) x[i] = __half2float(h[i]);
    }
}
// The scale of numbers 32 * part to 32 * part + 31.
template <int BITS> __device__ __forceinline__ float scale(const __half* S, long word, int part) {
    return BITS == 16 ? 1.f : __half2float(BITS == 4 ? S[word * 8 + 2 * part] : S[word * 4 + part]);
}
// What 0 stands for in that stretch.
template <int BITS> __device__ __forceinline__ float lowest(const __half* S, long word, int part) {
    return BITS == 4 ? __half2float(S[word * 8 + 2 * part + 1]) : 0.f;
}

template <int KB, int VB, int NQ>
__device__ __forceinline__ void item(const void* K, const void* V, const __half* Ks, const __half* Vs, long first, const float* q, int H, int h,
                                     int w0, int n, int q0, int nq, int own, const int* stop, float* acc, float* top, float* sum, long slot,
                                     float* sq, float* p, float* part, float* whole) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < nq * DIM; i += CHUNK) sq[i] = q[(long)(q0 + i / DIM) * H * DIM + h * DIM + i % DIM];
    __syncthreads();
    if (KB == 4) {  // each stretch of a query added up: what the lowest value of a stretch of keys is multiplied by
        if (t < nq * 4) {
            float x = 0;
            for (int i = 0; i < 32; i++) x += sq[t * 32 + i];
            whole[t] = x;
        }
        __syncthreads();
    }
    // Keys: a thread to a word. Reading a word with a whole warp touches memory in order but must add up across the warp for every query, and was
    // up to 2.8 times slower on a V100.
    float s[NQ], m[NQ];
#pragma unroll
    for (int a = 0; a < NQ; a++) s[a] = 0;
    if (t < n) {
        for (int g = 0; g < 4; g++) {
            float u[NQ];
#pragma unroll
            for (int a = 0; a < NQ; a++) u[a] = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float x[4];
                four<KB>(K, first + w0 + t, g * 8 + j, x);
#pragma unroll
                for (int a = 0; a < NQ; a++)
#pragma unroll
                    for (int c = 0; c < 4; c++) u[a] += x[c] * sq[a * DIM + g * 32 + j * 4 + c];
            }
            const float k = scale<KB>(Ks, first + w0 + t, g), low = lowest<KB>(Ks, first + w0 + t, g);
#pragma unroll
            for (int a = 0; a < NQ; a++) s[a] += KB == 4 ? u[a] * k + low * whole[a * 4 + g] : u[a] * k;
        }
    }
#pragma unroll
    for (int a = 0; a < NQ; a++) {
        s[a] = t < n && a < nq && !(own && w0 + t >= stop[q0 + a]) ? s[a] : LOW;
        float x = lanes_max(s[a]);
        if (lane == 0) part[a * 8 + warp] = x;
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < NQ; a++) {
        m[a] = LOW;
#pragma unroll
        for (int k = 0; k < 8; k++) m[a] = fmaxf(m[a], part[a * 8 + k]);
    }
    __syncthreads();
#pragma unroll
    for (int a = 0; a < NQ; a++) {
        float e = s[a] > LOW ? __expf(s[a] - m[a]) : 0.f;
        p[a * CHUNK + t] = e;
        e = lanes_sum(e);
        if (lane == 0) part[a * 8 + warp] = e;
    }
    __syncthreads();
    if (t < nq) {
        float all = 0;
        for (int k = 0; k < 8; k++) all += part[t * 8 + k];
        sum[(slot + t) * H + h] = all;
    }
#pragma unroll
    for (int a = 0; a < NQ; a++)
        if (t == a && a < nq) top[(slot + a) * H + h] = m[a];
    __syncthreads();
    // Values: a warp reads one word at a time, 32 lanes of four numbers.
    float v[NQ][4];
#pragma unroll
    for (int a = 0; a < NQ; a++)
#pragma unroll
        for (int c = 0; c < 4; c++) v[a][c] = 0;
    for (int w = warp; w < n; w += 8) {
        float x[4];
        four<VB>(V, first + w0 + w, lane, x);
        const float k = scale<VB>(Vs, first + w0 + w, lane / 8), low = lowest<VB>(Vs, first + w0 + w, lane / 8);
#pragma unroll
        for (int a = 0; a < NQ; a++) {
            const float y = p[a * CHUNK + w] * k, z = p[a * CHUNK + w] * low;
#pragma unroll
            for (int c = 0; c < 4; c++) v[a][c] += VB == 4 ? y * x[c] + z : y * x[c];
        }
    }
#pragma unroll
    for (int a = 0; a < NQ; a++) {
        if (a < nq) {
#pragma unroll
            for (int c = 0; c < 4; c++) part[warp * DIM + lane * 4 + c] = v[a][c];
            __syncthreads();
            if (t < DIM) {
                float all = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) all += part[k * DIM + t];
                acc[((slot + a) * H + h) * DIM + t] = all;
            }
            __syncthreads();
        }
    }
}

template <int KB, int VB>
__global__ void attend_k(const void* K, const void* V, const __half* Ks, const __half* Vs, int W, int H, const float* q, const int* items, const int* stop,
                         float* acc, float* top, float* sum) {
    const int it = blockIdx.x / H, h = blockIdx.x % H;
    const int *I = items + 8 * it, w0 = I[0], n = I[1], q0 = I[2], nq = I[3], own = I[4];
    if (n <= 0) return;
    __shared__ float sq[MOST * DIM], p[MOST * CHUNK], part[8 * DIM], whole[MOST * 4];
    const long first = (long)h * W, slot = (long)it * MOST;
#define GO(NQ) item<KB, VB, NQ>(K, V, Ks, Vs, first, q, H, h, w0, n, q0, nq, own, stop, acc, top, sum, slot, sq, p, part, whole)
    if (nq == 1) GO(1);
    else if (nq == 2) GO(2);
    else if (nq <= 4) GO(4);
    else GO(8);
}

// Put the pieces of each query together: softmax over all of them, whatever page or row they came from.
__global__ void combine_k(const float* acc, const float* top, const float* sum, const int* from, const int* count, const int* index, int H, __half* out) {
    const int q = blockIdx.x / H, h = blockIdx.x % H, t = threadIdx.x, c0 = from[q], n = count[q];
    float m = LOW, all = 0, x = 0;
    for (int i = 0; i < n; i++) m = fmaxf(m, top[(long)index[c0 + i] * H + h]);
    for (int i = 0; i < n; i++) {
        const long s = (long)index[c0 + i] * H + h;
        const float w = __expf(top[s] - m);
        all += w * sum[s];
        x += w * acc[s * DIM + t];
    }
    out[((long)q * H + h) * DIM + t] = __float2half(all > 0 ? x / all : 0.f);
}

// Sixteen numbers of one head put away in so many bits. Two neighbouring threads hold a stretch of 32 and agree on its scale.
template <int BITS> __device__ __forceinline__ void put(void* to, __half* sc, long word, int e, const float* z) {
    if (BITS == 16) {
#pragma unroll
        for (int i = 0; i < 16; i++) ((__half*)to)[word * DIM + e * 16 + i] = __float2half(z[i]);
        return;
    }
    float least = z[0], most = z[0];
#pragma unroll
    for (int i = 1; i < 16; i++) least = fminf(least, z[i]), most = fmaxf(most, z[i]);
    least = fminf(least, __shfl_xor_sync(0xffffffffu, least, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
    if (BITS == 8) {
        const float m = fmaxf(-least, most);
        __half kept = __float2half(m / 127.f);
        if (!(__half2float(kept) > 0)) kept = __float2half(1.f);
        if (!(e & 1)) sc[word * 4 + e / 2] = kept;
#pragma unroll
        for (int i = 0; i < 16; i++) ((signed char*)to)[word * DIM + e * 16 + i] = (signed char)(int)rintf(fminf(127.f, fmaxf(-127.f, z[i] / __half2float(kept))));
        return;
    }
    const __half low = __float2half(least);
    __half kept = __float2half(fmaxf(most - __half2float(low), 0.f) / 15.f);
    if (!(__half2float(kept) > 0)) kept = __float2half(1.f);
    if (!(e & 1)) sc[word * 8 + e] = kept, sc[word * 8 + e + 1] = low;
    int n[16];
#pragma unroll
    for (int i = 0; i < 16; i++) n[i] = (int)rintf(fminf(15.f, fmaxf(0.f, (z[i] - __half2float(low)) / __half2float(kept))));
#pragma unroll
    for (int i = 0; i < 4; i++)
        ((unsigned short*)to)[word * (DIM / 4) + e * 4 + i] = (unsigned short)(n[4 * i] | n[4 * i + 1] << 4 | n[4 * i + 2] << 8 | n[4 * i + 3] << 12);
}

// From the joint projection to queries ready for use, and keys and values put away. Norm, rotation, 8 bits, storing: one launch.
template <int KB, int VB>
__global__ void prepare_k(const __half* qkv, const __half* qw, const __half* kw, const float* cs, const int* pos, const int* where, int H, int W, float eps,
                          float scale, float* q, void* K, void* V, __half* Ks, __half* Vs) {
    __shared__ float y[32 * DIM], red[8];
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, D = H * DIM;
    const __half* x = qkv + (long)r * 3 * D;
    const float* turn = cs + (long)pos[r] * DIM;  // 64 pairs of cosine and sine
    for (int which = 0; which < 3; which++) {
        const __half *z = x + (long)which * D, *w = which == 0 ? qw : kw;
        if (which < 2) {
            float s = 0;
            for (int i = t; i < D; i += 256) { float a = __half2float(z[i]); s += a * a; }
            s = lanes_sum(s);
            if (lane == 0) red[warp] = s;
            __syncthreads();
            s = 0;
            for (int k = 0; k < 8; k++) s += red[k];
            const float g = rsqrtf(s / D + eps);
            __syncthreads();
            for (int i = t; i < D / 2; i += 256) {
                const int h = i / 64, j = i % 64, a = h * DIM + j, b = a + 64;
                const float u = __half2float(z[a]) * g * __half2float(w[a]), v = __half2float(z[b]) * g * __half2float(w[b]);
                const float c = turn[2 * j], d = turn[2 * j + 1];
                y[a] = u * c - v * d, y[b] = v * c + u * d;
            }
        } else
            for (int i = t; i < D; i += 256) y[i] = __half2float(z[i]);
        __syncthreads();
        if (which == 0)
            for (int i = t; i < D; i += 256) q[(long)r * D + i] = y[i] * scale;
        else {
            // Eight threads to a head: two to each stretch of 32 numbers, sixteen numbers each.
            for (int h = t / 8; h < H; h += 32) {
                const int e = t % 8;
                const long word = (long)h * W + where[r];
                if (which == 1) put<KB>(K, Ks, word, e, y + h * DIM + e * 16);
                else put<VB>(V, Vs, word, e, y + h * DIM + e * 16);
            }
        }
        __syncthreads();
    }
}

// h + weight * norm(x)
__global__ void add_norm_k(const __half* h, const __half* x, const __half* w, int D, float eps, __half* out) {
    __shared__ float red[8];
    const int r = blockIdx.x, t = threadIdx.x;
    x += (long)r * D, h += (long)r * D, out += (long)r * D;
    float s = 0;
    for (int i = t; i < D; i += 256) { float a = __half2float(x[i]); s += a * a; }
    s = lanes_sum(s);
    if ((t & 31) == 0) red[t >> 5] = s;
    __syncthreads();
    s = 0;
    for (int k = 0; k < 8; k++) s += red[k];
    const float g = rsqrtf(s / D + eps);
    for (int i = t; i < D; i += 256) out[i] = __float2half(__half2float(h[i]) + __half2float(x[i]) * g * __half2float(w[i]));
}

// First half of each row times silu of the second.
__global__ void gate_k(const __half* x, int I, int rows, __half* out) {
    const long i = (long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long)I * rows) return;
    const long r = i / I, c = i % I;
    const float up = __half2float(x[r * 2 * I + c]), g = __half2float(x[r * 2 * I + I + c]);
    out[i] = __float2half(up * g / (1.f + __expf(-g)));
}
