#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA Error at %s:%d -> %s\n", __FILE__,      \
                         __LINE__, cudaGetErrorString(err));                   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

constexpr int K_CLUSTERS = 5;
constexpr int BLOCK_SIZE = 256;
constexpr int MAX_ITERS = 100;
constexpr float TOL = 1e-5f;

struct RunMetrics {
    std::string mode;
    int iterations = 0;
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
    double sse_zscore = 0.0;
    std::vector<float> cx;
    std::vector<float> cy;
    std::vector<int> counts;
};

// GPU Naive: global memory centroid lookup + direct global atomicAdd per point
__global__ void kmeansNaiveKernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_cx,
    const float* __restrict__ d_cy,
    int* __restrict__ d_labels,
    float* __restrict__ d_sum_x,
    float* __restrict__ d_sum_y,
    int* __restrict__ d_cnt,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float px = d_x[idx];
    float py = d_y[idx];
    float best_dist = 3.402823466e+38f;
    int best_k = 0;

    #pragma unroll
    for (int j = 0; j < K_CLUSTERS; ++j) {
        float dx = px - d_cx[j];
        float dy = py - d_cy[j];
        float dist = dx * dx + dy * dy;
        if (dist < best_dist) {
            best_dist = dist;
            best_k = j;
        }
    }

    d_labels[idx] = best_k;
    atomicAdd(&d_sum_x[best_k], px);
    atomicAdd(&d_sum_y[best_k], py);
    atomicAdd(&d_cnt[best_k], 1);
}

// GPU Shared Memory: shared centroids + per-block shared reduction + grid-stride loop
__global__ void kmeansSharedKernel(
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_cx,
    const float* __restrict__ d_cy,
    int* __restrict__ d_labels,
    float* __restrict__ d_sum_x,
    float* __restrict__ d_sum_y,
    int* __restrict__ d_cnt,
    int n) {
    __shared__ float s_cx[K_CLUSTERS];
    __shared__ float s_cy[K_CLUSTERS];
    __shared__ float s_sum_x[K_CLUSTERS];
    __shared__ float s_sum_y[K_CLUSTERS];
    __shared__ int   s_cnt[K_CLUSTERS];

    if (threadIdx.x < K_CLUSTERS) {
        s_cx[threadIdx.x] = d_cx[threadIdx.x];
        s_cy[threadIdx.x] = d_cy[threadIdx.x];
        s_sum_x[threadIdx.x] = 0.0f;
        s_sum_y[threadIdx.x] = 0.0f;
        s_cnt[threadIdx.x] = 0;
    }
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        float px = d_x[idx];
        float py = d_y[idx];
        float best_dist = 3.402823466e+38f;
        int best_k = 0;

        #pragma unroll
        for (int j = 0; j < K_CLUSTERS; ++j) {
            float dx = px - s_cx[j];
            float dy = py - s_cy[j];
            float dist = dx * dx + dy * dy;
            if (dist < best_dist) {
                best_dist = dist;
                best_k = j;
            }
        }

        d_labels[idx] = best_k;
        atomicAdd(&s_sum_x[best_k], px);
        atomicAdd(&s_sum_y[best_k], py);
        atomicAdd(&s_cnt[best_k], 1);
    }
    __syncthreads();

    if (threadIdx.x < K_CLUSTERS && s_cnt[threadIdx.x] > 0) {
        atomicAdd(&d_sum_x[threadIdx.x], s_sum_x[threadIdx.x]);
        atomicAdd(&d_sum_y[threadIdx.x], s_sum_y[threadIdx.x]);
        atomicAdd(&d_cnt[threadIdx.x], s_cnt[threadIdx.x]);
    }
}

double computeSSE(const std::vector<float>& x, const std::vector<float>& y,
                  const std::vector<int>& labels,
                  const std::vector<float>& cx, const std::vector<float>& cy) {
    double sse = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        int c = labels[i];
        double dx = static_cast<double>(x[i]) - static_cast<double>(cx[c]);
        double dy = static_cast<double>(y[i]) - static_cast<double>(cy[c]);
        sse += dx * dx + dy * dy;
    }
    return sse;
}

// K-Means++ deterministik agar titik awal ketiga metode identik
void initCentroidsKMeansPP(const std::vector<float>& x, const std::vector<float>& y,
                           std::vector<float>& cx, std::vector<float>& cy, uint64_t seed) {
    const int n = static_cast<int>(x.size());
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> first_dist(0, n - 1);

    cx.resize(K_CLUSTERS);
    cy.resize(K_CLUSTERS);
    int first = first_dist(rng);
    cx[0] = x[first];
    cy[0] = y[first];

    std::vector<double> min_d2(n, std::numeric_limits<double>::max());
    for (int k = 1; k < K_CLUSTERS; ++k) {
        double total = 0.0;
        for (int i = 0; i < n; ++i) {
            double dx = static_cast<double>(x[i]) - cx[k - 1];
            double dy = static_cast<double>(y[i]) - cy[k - 1];
            double d2 = dx * dx + dy * dy;
            if (d2 < min_d2[i]) min_d2[i] = d2;
            total += min_d2[i];
        }
        std::uniform_real_distribution<double> u(0.0, total);
        double target = u(rng);
        double acc = 0.0;
        int chosen = n - 1;
        for (int i = 0; i < n; ++i) {
            acc += min_d2[i];
            if (acc >= target) {
                chosen = i;
                break;
            }
        }
        cx[k] = x[chosen];
        cy[k] = y[chosen];
    }
}

RunMetrics runCPU(const std::vector<float>& x, const std::vector<float>& y,
                  const std::vector<float>& init_cx, const std::vector<float>& init_cy,
                  std::vector<int>& out_labels) {
    const int n = static_cast<int>(x.size());
    out_labels.assign(n, 0);
    std::vector<float> cx = init_cx;
    std::vector<float> cy = init_cy;
    std::vector<double> sum_x(K_CLUSTERS), sum_y(K_CLUSTERS);
    std::vector<int> cnt(K_CLUSTERS);

    auto t0 = std::chrono::steady_clock::now();
    int iter = 0;
    for (iter = 1; iter <= MAX_ITERS; ++iter) {
        std::fill(sum_x.begin(), sum_x.end(), 0.0);
        std::fill(sum_y.begin(), sum_y.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);

        for (int i = 0; i < n; ++i) {
            float px = x[i];
            float py = y[i];
            float best_dist = std::numeric_limits<float>::max();
            int best_k = 0;
            for (int j = 0; j < K_CLUSTERS; ++j) {
                float dx = px - cx[j];
                float dy = py - cy[j];
                float dist = dx * dx + dy * dy;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = j;
                }
            }
            out_labels[i] = best_k;
            sum_x[best_k] += px;
            sum_y[best_k] += py;
            cnt[best_k]++;
        }

        float max_shift = 0.0f;
        for (int j = 0; j < K_CLUSTERS; ++j) {
            if (cnt[j] > 0) {
                float ncx = static_cast<float>(sum_x[j] / cnt[j]);
                float ncy = static_cast<float>(sum_y[j] / cnt[j]);
                float shift = std::hypot(ncx - cx[j], ncy - cy[j]);
                if (shift > max_shift) max_shift = shift;
                cx[j] = ncx;
                cy[j] = ncy;
            }
        }
        if (max_shift < TOL) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    RunMetrics m;
    m.mode = "CPU_Serial";
    m.iterations = iter;
    m.kernel_ms = ms;
    m.total_ms = ms;
    m.sse_zscore = computeSSE(x, y, out_labels, cx, cy);
    m.cx = cx;
    m.cy = cy;
    m.counts = cnt;
    return m;
}

RunMetrics runGPU(const std::vector<float>& x, const std::vector<float>& y,
                  const std::vector<float>& init_cx, const std::vector<float>& init_cy,
                  bool use_shared, std::vector<int>& out_labels) {
    const int n = static_cast<int>(x.size());
    out_labels.assign(n, 0);

    float *d_x = nullptr, *d_y = nullptr;
    float *d_cx = nullptr, *d_cy = nullptr;
    float *d_sum_x = nullptr, *d_sum_y = nullptr;
    int *d_cnt = nullptr, *d_labels = nullptr;

    size_t pts_bytes = static_cast<size_t>(n) * sizeof(float);
    size_t lbl_bytes = static_cast<size_t>(n) * sizeof(int);
    size_t k_fbytes  = K_CLUSTERS * sizeof(float);
    size_t k_ibytes  = K_CLUSTERS * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_x, pts_bytes));
    CUDA_CHECK(cudaMalloc(&d_y, pts_bytes));
    CUDA_CHECK(cudaMalloc(&d_cx, k_fbytes));
    CUDA_CHECK(cudaMalloc(&d_cy, k_fbytes));
    CUDA_CHECK(cudaMalloc(&d_sum_x, k_fbytes));
    CUDA_CHECK(cudaMalloc(&d_sum_y, k_fbytes));
    CUDA_CHECK(cudaMalloc(&d_cnt, k_ibytes));
    CUDA_CHECK(cudaMalloc(&d_labels, lbl_bytes));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    // H2D
    CUDA_CHECK(cudaEventRecord(ev_s));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), pts_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y.data(), pts_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_e));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    float h2d_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_s, ev_e));

    std::vector<float> cx = init_cx;
    std::vector<float> cy = init_cy;
    std::vector<float> h_sum_x(K_CLUSTERS), h_sum_y(K_CLUSTERS);
    std::vector<int> h_cnt(K_CLUSTERS);

    int grid_naive  = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int grid_shared = std::min(grid_naive, 256); // 16 SM * 16 block/SM

    // Warm-up 1 kernel launch untuk stabilitas clock GPU
    CUDA_CHECK(cudaMemcpy(d_cx, cx.data(), k_fbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cy, cy.data(), k_fbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_sum_x, 0, k_fbytes));
    CUDA_CHECK(cudaMemset(d_sum_y, 0, k_fbytes));
    CUDA_CHECK(cudaMemset(d_cnt, 0, k_ibytes));
    if (use_shared) {
        kmeansSharedKernel<<<grid_shared, BLOCK_SIZE>>>(d_x, d_y, d_cx, d_cy, d_labels, d_sum_x, d_sum_y, d_cnt, n);
    } else {
        kmeansNaiveKernel<<<grid_naive, BLOCK_SIZE>>>(d_x, d_y, d_cx, d_cy, d_labels, d_sum_x, d_sum_y, d_cnt, n);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Iterasi utama terukur
    float kernel_ms_total = 0.0f;
    int iter = 0;
    for (iter = 1; iter <= MAX_ITERS; ++iter) {
        CUDA_CHECK(cudaMemcpy(d_cx, cx.data(), k_fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cy, cy.data(), k_fbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sum_x, 0, k_fbytes));
        CUDA_CHECK(cudaMemset(d_sum_y, 0, k_fbytes));
        CUDA_CHECK(cudaMemset(d_cnt, 0, k_ibytes));

        CUDA_CHECK(cudaEventRecord(ev_s));
        if (use_shared) {
            kmeansSharedKernel<<<grid_shared, BLOCK_SIZE>>>(d_x, d_y, d_cx, d_cy, d_labels, d_sum_x, d_sum_y, d_cnt, n);
        } else {
            kmeansNaiveKernel<<<grid_naive, BLOCK_SIZE>>>(d_x, d_y, d_cx, d_cy, d_labels, d_sum_x, d_sum_y, d_cnt, n);
        }
        CUDA_CHECK(cudaEventRecord(ev_e));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventSynchronize(ev_e));

        float iter_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&iter_ms, ev_s, ev_e));
        kernel_ms_total += iter_ms;

        CUDA_CHECK(cudaMemcpy(h_sum_x.data(), d_sum_x, k_fbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sum_y.data(), d_sum_y, k_fbytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, k_ibytes, cudaMemcpyDeviceToHost));

        float max_shift = 0.0f;
        for (int j = 0; j < K_CLUSTERS; ++j) {
            if (h_cnt[j] > 0) {
                float ncx = h_sum_x[j] / static_cast<float>(h_cnt[j]);
                float ncy = h_sum_y[j] / static_cast<float>(h_cnt[j]);
                float shift = std::hypot(ncx - cx[j], ncy - cy[j]);
                if (shift > max_shift) max_shift = shift;
                cx[j] = ncx;
                cy[j] = ncy;
            }
        }
        if (max_shift < TOL) break;
    }

    // D2H
    CUDA_CHECK(cudaEventRecord(ev_s));
    CUDA_CHECK(cudaMemcpy(out_labels.data(), d_labels, lbl_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_e));
    CUDA_CHECK(cudaEventSynchronize(ev_e));
    float d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_s, ev_e));

    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_cx));
    CUDA_CHECK(cudaFree(d_cy));
    CUDA_CHECK(cudaFree(d_sum_x));
    CUDA_CHECK(cudaFree(d_sum_y));
    CUDA_CHECK(cudaFree(d_cnt));
    CUDA_CHECK(cudaFree(d_labels));

    RunMetrics m;
    m.mode = use_shared ? "GPU_CUDA_SharedMem" : "GPU_CUDA_Naive";
    m.iterations = iter;
    m.h2d_ms = h2d_ms;
    m.kernel_ms = kernel_ms_total;
    m.d2h_ms = d2h_ms;
    m.total_ms = h2d_ms + kernel_ms_total + d2h_ms;
    m.sse_zscore = computeSSE(x, y, out_labels, cx, cy);
    m.cx = cx;
    m.cy = cy;
    m.counts = h_cnt;
    return m;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Penggunaan: " << argv[0] << " <input_csv> <output_dir>\n";
        return 1;
    }
    const std::string input_csv = argv[1];
    const std::string out_dir   = argv[2];

    std::ifstream in(input_csv);
    if (!in.is_open()) {
        std::cerr << "Gagal membuka file input: " << input_csv << "\n";
        return 1;
    }

    std::string line;
    std::getline(in, line); // header

    std::vector<int64_t> ids;
    std::vector<std::string> regions;
    std::vector<std::string> golongans;
    std::vector<float> raw_kwh;
    std::vector<float> raw_kw;

    ids.reserve(1000000);
    regions.reserve(1000000);
    golongans.reserve(1000000);
    raw_kwh.reserve(1000000);
    raw_kw.reserve(1000000);

    double sum_x = 0.0, sum_y = 0.0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        size_t p1 = line.find(',');
        size_t p2 = line.find(',', p1 + 1);
        size_t p3 = line.find(',', p2 + 1);
        size_t p4 = line.find(',', p3 + 1);
        if (p1 == std::string::npos || p4 == std::string::npos) continue;

        ids.push_back(std::stoll(line.substr(0, p1)));
        regions.push_back(line.substr(p1 + 1, p2 - p1 - 1));
        golongans.push_back(line.substr(p2 + 1, p3 - p2 - 1));
        float kwh = std::stof(line.substr(p3 + 1, p4 - p3 - 1));
        float kw  = std::stof(line.substr(p4 + 1));
        raw_kwh.push_back(kwh);
        raw_kw.push_back(kw);
        sum_x += kwh;
        sum_y += kw;
    }
    in.close();

    const int n = static_cast<int>(ids.size());
    double mean_x = sum_x / n;
    double mean_y = sum_y / n;

    double var_x = 0.0, var_y = 0.0;
    for (int i = 0; i < n; ++i) {
        double dx = raw_kwh[i] - mean_x;
        double dy = raw_kw[i] - mean_y;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    double std_x = std::sqrt(var_x / n);
    double std_y = std::sqrt(var_y / n);

    std::vector<float> zx(n), zy(n);
    for (int i = 0; i < n; ++i) {
        zx[i] = static_cast<float>((raw_kwh[i] - mean_x) / std_x);
        zy[i] = static_cast<float>((raw_kw[i] - mean_y) / std_y);
    }

    // Urutkan info GPU
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "=== SMART GRID K-MEANS BENCHMARK (NIM 2330511100) ===\n";
    std::cout << "GPU Device  : " << prop.name << " (SM " << prop.major << "." << prop.minor
              << ", " << prop.multiProcessorCount << " SMs)\n";
    std::cout << "Total Baris : " << n << " | K = " << K_CLUSTERS << " | TOL = " << TOL << "\n";
    std::cout << std::fixed << std::setprecision(4)
              << "Z-Score kWh : mean=" << mean_x << ", std=" << std_x << "\n"
              << "Z-Score kW  : mean=" << mean_y << ", std=" << std_y << "\n\n";

    std::vector<float> init_cx, init_cy;
    initCentroidsKMeansPP(zx, zy, init_cx, init_cy, 100);

    std::vector<int> lbl_cpu, lbl_naive, lbl_shared;
    RunMetrics m_cpu    = runCPU(zx, zy, init_cx, init_cy, lbl_cpu);
    RunMetrics m_naive  = runGPU(zx, zy, init_cx, init_cy, false, lbl_naive);
    RunMetrics m_shared = runGPU(zx, zy, init_cx, init_cy, true,  lbl_shared);

    std::vector<RunMetrics> all_m = {m_cpu, m_naive, m_shared};

    std::cout << std::left << std::setw(20) << "Metode"
              << std::right << std::setw(6) << "Iter"
              << std::setw(10) << "H2D(ms)"
              << std::setw(12) << "Kernel(ms)"
              << std::setw(10) << "D2H(ms)"
              << std::setw(12) << "Total(ms)"
              << std::setw(12) << "Speedup_Tot"
              << std::setw(12) << "Speedup_Krn"
              << std::setw(15) << "SSE_Zscore" << "\n";
    std::cout << std::string(109, '-') << "\n";
    for (const auto& m : all_m) {
        double sp_tot = m_cpu.total_ms / m.total_ms;
        double sp_krn = m_cpu.kernel_ms / m.kernel_ms;
        std::cout << std::fixed << std::setprecision(3)
                  << std::left << std::setw(20) << m.mode
                  << std::right << std::setw(6) << m.iterations
                  << std::setw(10) << m.h2d_ms
                  << std::setw(12) << m.kernel_ms
                  << std::setw(10) << m.d2h_ms
                  << std::setw(12) << m.total_ms
                  << std::setw(11) << sp_tot << "x"
                  << std::setw(11) << sp_krn << "x"
                  << std::setprecision(2) << std::setw(15) << m.sse_zscore << "\n";
    }
    std::cout << "\nSpeedup SharedMem vs Naive (Kernel Only): "
              << std::setprecision(2) << (m_naive.kernel_ms / m_shared.kernel_ms) << "x\n";

    // Urutkan cluster ID berdasarkan konsumsi_kwh centroid ascending (0=terendah .. 4=tertinggi)
    std::vector<int> order(K_CLUSTERS);
    for (int j = 0; j < K_CLUSTERS; ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return m_shared.cx[a] < m_shared.cx[b];
    });
    std::vector<int> remap(K_CLUSTERS);
    for (int new_id = 0; new_id < K_CLUSTERS; ++new_id) {
        remap[order[new_id]] = new_id;
    }

    // Simpan benchmark CSV
    {
        std::ofstream f(out_dir + "/benchmark_metrics.csv");
        f << "mode,iterations,h2d_ms,kernel_ms,d2h_ms,total_ms,speedup_total,speedup_kernel,sse_zscore\n";
        f << std::fixed << std::setprecision(4);
        for (const auto& m : all_m) {
            f << m.mode << ',' << m.iterations << ',' << m.h2d_ms << ',' << m.kernel_ms << ','
              << m.d2h_ms << ',' << m.total_ms << ',' << (m_cpu.total_ms / m.total_ms) << ','
              << (m_cpu.kernel_ms / m.kernel_ms) << ',' << m.sse_zscore << '\n';
        }
    }

    // Simpan centroid CSV (sudah diurutkan 0..4 dari beban terendah ke tertinggi)
    {
        std::ofstream f(out_dir + "/centroids.csv");
        f << "cluster_id,centroid_kwh,centroid_kw,z_kwh,z_kw,count,pct\n";
        f << std::fixed << std::setprecision(4);
        std::cout << "\nCentroid Akhir (GPU Shared Memory, diurutkan konsumsi terendah -> tertinggi):\n";
        for (int new_id = 0; new_id < K_CLUSTERS; ++new_id) {
            int old_id = order[new_id];
            double ckwh = m_shared.cx[old_id] * std_x + mean_x;
            double ckw  = m_shared.cy[old_id] * std_y + mean_y;
            int cnt = m_shared.counts[old_id];
            double pct = (100.0 * cnt) / n;
            f << new_id << ',' << ckwh << ',' << ckw << ',' << m_shared.cx[old_id] << ','
              << m_shared.cy[old_id] << ',' << cnt << ',' << pct << '\n';
            std::cout << "  Cluster " << new_id << ": "
                      << std::setprecision(2) << std::setw(8) << ckwh << " kWh | "
                      << std::setw(5) << ckw << " kW | "
                      << cnt << " meter (" << pct << "%)\n";
        }
    }

    // Simpan seluruh assignment (untuk write-back ke 3 shard PostgreSQL)
    {
        std::ofstream f(out_dir + "/cluster_assignments.csv");
        f << "id_meter,cluster_id\n";
        for (int i = 0; i < n; ++i) {
            f << ids[i] << ',' << remap[lbl_shared[i]] << '\n';
        }
    }

    // Simpan sample scatter plot (20.000 titik merata)
    {
        std::ofstream f(out_dir + "/sample_scatter.csv");
        f << "region_code,golongan_tarif,konsumsi_kwh,beban_puncak_kw,cluster_id\n";
        f << std::fixed << std::setprecision(2);
        const int step = std::max(1, n / 20000);
        for (int i = 0; i < n; i += step) {
            f << regions[i] << ',' << golongans[i] << ',' << raw_kwh[i] << ','
              << raw_kw[i] << ',' << remap[lbl_shared[i]] << '\n';
        }
    }

    return 0;
}
