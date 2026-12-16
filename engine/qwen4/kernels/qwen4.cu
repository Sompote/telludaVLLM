// CUDA kernels of the Telluda vLLM engine. Telluda translates the PTX of this file to Metal.
//
#include "telluda_cuda.h"

#define MAXC 8
typedef unsigned char u8;
typedef signed char s8;

// ---- Dense projections ------------------------------------------------------------------
// The host repacks Q8_0 and Q6_K rows into groups of 16 values: four words of signed bytes and
// one float scale. One block is one output row and each thread owns `g` groups, because the
// Radeon runs short per-thread loops far faster than long ones.
//   y[c * n_rows + r] = row(r) . x[c * n_in ...]   for c < n_cols <= MAXC
// Launch with one block per row and blockDim.x = n_in / 16 / g.
extern "C" __global__ void mm_i8(const unsigned* w, const float* x, float* y, int n_rows, int n_in, int n_cols, int g) {
    __shared__ float acc[MAXC * 256];
    unsigned r = blockIdx.x, k = threadIdx.x;
    float part[MAXC];
    for (int c = 0; c < MAXC; c++) part[c] = 0.f;
    const unsigned* p = w + (unsigned long long)r * (unsigned long long)(n_in / 16 * 5) + (unsigned long long)k * (g * 5);
    for (int gi = 0; gi < g; gi++) {
        float v[16];
        for (int i = 0; i < 4; i++) {
            unsigned q = p[i];
            v[4 * i] = (float)(int)(signed char)(q & 255u);
            v[4 * i + 1] = (float)(int)(signed char)((q >> 8) & 255u);
            v[4 * i + 2] = (float)(int)(signed char)((q >> 16) & 255u);
            v[4 * i + 3] = (float)(int)(signed char)(q >> 24);
        }
        union { unsigned u; float f; } sc; sc.u = p[4];
        unsigned base = (k * g + gi) * 16;
        for (int c = 0; c < n_cols; c++) {
            const float* xc = x + (unsigned long long)c * n_in + base;
            float s = 0.f;
            for (int i = 0; i < 16; i++) s += v[i] * xc[i];
            part[c] += s * sc.f;
        }
        p += 5;
    }
    for (int c = 0; c < n_cols; c++) acc[c * 256 + k] = part[c];
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (k < h) for (int c = 0; c < n_cols; c++) acc[c * 256 + k] += acc[c * 256 + k + h];
        __syncthreads();
    }
    if (k == 0) for (int c = 0; c < n_cols; c++) y[(unsigned long long)c * n_rows + r] = acc[c * 256];
}

// ---- Routed experts ------------------------------------------------------------------
// The host repacks IQ3 rows into 32-bit words so the kernels never read single bytes:
//   IQ3_XXS, per 32 values: [grid indices 0-3, grid indices 4-7, 28 sign bits, float scale]
//   IQ3_S,   per 32 values: [grid indices 0-3, grid indices 4-7, 4 sign bytes, 8 high index bits, float scale]
// A job is (expert slot, activation column). One thread owns one output row of one job.

__CM_F float word_float(unsigned u) { union { unsigned u; float f; } b; b.u = u; return b.f; }

__CM_F float dot8(unsigned g1, unsigned g2, unsigned sg, const float* x) {
    float s = 0.f;
    for (int j = 0; j < 4; j++) {
        float a = (float)((g1 >> (8 * j)) & 255u) * x[j];
        float b = (float)((g2 >> (8 * j)) & 255u) * x[j + 4];
        s += ((sg >> j) & 1u) ? -a : a;
        s += ((sg >> (j + 4)) & 1u) ? -b : b;
    }
    return s;
}

extern "C" {

// The Radeon runs short per-thread loops far faster than long ones (about 50 against 3 G weights/s
// in a matrix-vector test), so one block is one output row and each thread owns eight values.

// act[j][r] = silu(gate_e[r] . x_c) * (up_e[r] . x_c) for job j = (slot e, column c).
// Launch with blockDim.x = n_in / 8 and one block per (job, row).
__global__ void exp_gate_up(const unsigned* gate, const unsigned* up, const unsigned* grid, const float* x, const int* job,
                            float* act, int n_jobs, int n_in, int n_ff) {
    __shared__ float sg[256];
    __shared__ float su[256];
    unsigned j = blockIdx.x / (unsigned)n_ff, r = blockIdx.x % (unsigned)n_ff, k = threadIdx.x;
    if (j >= (unsigned)n_jobs) return;
    int nsb = n_in / 32;
    unsigned b = k >> 2, l = k & 3u;
    unsigned long long row = ((unsigned long long)job[2 * j] * n_ff + r) * (unsigned long long)(nsb * 4) + 4 * b;
    const float* xc = x + (unsigned long long)job[2 * j + 1] * n_in + 8 * k;
    float part[2];
    for (int m = 0; m < 2; m++) {
        const unsigned* w = (m == 0 ? gate : up) + row;
        // Seven stored sign bits, the eighth makes the parity even.
        unsigned s7 = (w[2] >> (7 * l)) & 127u;
        unsigned p = s7 ^ (s7 >> 4); p ^= p >> 2; p ^= p >> 1;
        unsigned q = w[l >> 1] >> ((l & 1u) * 16);
        part[m] = dot8(grid[q & 255u], grid[(q >> 8) & 255u], s7 | ((p & 1u) << 7), xc) * word_float(w[3]);
    }
    sg[k] = part[0]; su[k] = part[1];
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (k < h) { sg[k] += sg[k + h]; su[k] += su[k + h]; }
        __syncthreads();
    }
    if (k == 0) {
        float g = sg[0];
        act[(unsigned long long)j * n_ff + r] = g / (1.f + expf(-g)) * su[0];
    }
}

// out[j][r] = down_e[r] . act[j]. Launch with blockDim.x = n_ff / 8 and one block per (job, row).
__global__ void exp_down(const unsigned* down, const unsigned* grid, const float* act, const int* job, float* out,
                         int n_jobs, int n_ff, int n_out) {
    __shared__ float sd[256];
    unsigned j = blockIdx.x / (unsigned)n_out, r = blockIdx.x % (unsigned)n_out, k = threadIdx.x;
    if (j >= (unsigned)n_jobs) return;
    int nsb = n_ff / 32;
    unsigned b = k >> 2, l = k & 3u;
    const unsigned* w = down + ((unsigned long long)job[2 * j] * n_out + r) * (unsigned long long)(nsb * 5) + 5 * b;
    const float* a = act + (unsigned long long)j * n_ff + 8 * k;
    unsigned q = w[l >> 1] >> ((l & 1u) * 16);
    unsigned i1 = (q & 255u) | (((w[3] >> (2 * l)) & 1u) << 8);
    unsigned i2 = ((q >> 8) & 255u) | (((w[3] >> (2 * l + 1)) & 1u) << 8);
    sd[k] = dot8(grid[i1], grid[i2], (w[2] >> (8 * l)) & 255u, a) * word_float(w[4]);
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (k < h) sd[k] += sd[k + h];
        __syncthreads();
    }
    if (k == 0) out[(unsigned long long)j * n_out + r] = sd[0];
}

}

// ---- Device chain -------------------------------------------------------------------------
// Element-wise steps between the dense products, so one layer needs only a few host round trips.
// Buffers are column-major: a vector of column c starts at c times its length.
extern "C" {

// Grouped RMS norm: xn[b][i] = x[b][i] * gamma[s][i] / sqrt(mean_i x^2 + eps), b = column * hc + stream.
// One block per (column, stream), blockDim.x * per = n_embd, per <= 8.
__global__ void hc_norm(const float* res, const float* gamma, float* xn, int n_embd, int hc, int per, float eps) {
    __shared__ float acc[256];
    unsigned b = blockIdx.x, k = threadIdx.x;
    const float* x = res + (unsigned long long)b * n_embd + k * per;
    float v[8];
    float ss = 0.f;
    for (int i = 0; i < per; i++) { v[i] = x[i]; ss += v[i] * v[i]; }
    acc[k] = ss;
    __syncthreads();
    for (unsigned h = blockDim.x / 2; h > 0; h >>= 1) {
        if (k < h) acc[k] += acc[k + h];
        __syncthreads();
    }
    float scale = 1.f / sqrtf(acc[0] / (float)n_embd + eps);
    const float* g = gamma + (unsigned long long)(b % (unsigned)hc) * n_embd + k * per;
    float* o = xn + (unsigned long long)b * n_embd + k * per;
    for (int i = 0; i < per; i++) o[i] = v[i] * scale * g[i];
}

// lo[c][r] = silu(y[c][r] * inv) for the first n_lo rows of the down projection.
__global__ void prep_lo(const float* y, float* lo, int n_down, int n_lo, int cols, float inv) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = t / (unsigned)n_lo, r = t % (unsigned)n_lo;
    if (c >= (unsigned)cols) return;
    float v = y[(unsigned long long)c * n_down + r] * inv;
    lo[t] = v / (1.f + expf(-v));
}

// mixed[c][i] = mean over streams of xn[c][s][i] * sigmoid(gate[c][s][i]).
__global__ void gated_mean(const float* xn, const float* gate, float* mixed, int n_embd, int hc, int cols) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = t / (unsigned)n_embd, i = t % (unsigned)n_embd;
    if (c >= (unsigned)cols) return;
    unsigned long long base = (unsigned long long)c * hc * n_embd + i;
    float s = 0.f;
    for (int k = 0; k < hc; k++) {
        float g = gate[base + (unsigned long long)k * n_embd];
        s += xn[base + (unsigned long long)k * n_embd] / (1.f + expf(-g));
    }
    mixed[t] = s / (float)hc;
}

// res[c][s][i] += cur[c][i] * 2 * sigmoid(inject[c][s]), inject = rows n_lo.. of the down projection times inv.
__global__ void hc_combine(float* res, const float* cur, const float* y, int n_embd, int hc, int cols, int n_down, int n_lo, float inv) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned wide = (unsigned)(n_embd * hc);
    unsigned c = t / wide, r = t % wide;
    if (c >= (unsigned)cols) return;
    unsigned s = r / (unsigned)n_embd, i = r % (unsigned)n_embd;
    float inj = y[(unsigned long long)c * n_down + n_lo + s] * inv;
    res[t] += cur[(unsigned long long)c * n_embd + i] * 2.f / (1.f + expf(-inj));
}

// out[i] = silu(a[i]) * b[i].
__global__ void silu_mul(const float* a, const float* b, float* out, int n) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (unsigned)n) return;
    float g = a[t];
    out[t] = g / (1.f + expf(-g)) * b[t];
}

// cur[c][i] = routed[c][i] + shared[c][i] * gate[c]: routed experts from the host plus the gated shared expert.
__global__ void ffn_cur(const float* routed, const float* shared, const float* gate, float* cur, int n_embd, int cols) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned c = t / (unsigned)n_embd;
    if (c >= (unsigned)cols) return;
    cur[t] = routed[t] + shared[t] * gate[c];
}

}
