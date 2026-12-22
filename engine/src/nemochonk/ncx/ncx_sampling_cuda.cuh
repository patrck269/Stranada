#pragma once

#include "ncx_sampling.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

namespace ncx {
namespace sampling_cuda {

struct Candidates {
    int ids[sample_cap];
    float logits[sample_cap + 1];
    float last;
};

static __global__ void init_ids(int* ids, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) ids[i] = i;
}

static __global__ void gather(const int* ids, const float* logits, int vocab, int n, Candidates* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out->ids[i] = ids[i];
    if (i <= n && i < vocab) out->logits[i] = logits[i];
    // CUB sorts NaNs by their bit representation, so positive NaNs go to the
    // start and negative NaNs to the end. Both require the CPU legacy path.
    if (i == 0) out->last = logits[vocab - 1];
}

class Selector {
public:
    Selector() = default;
    Selector(const Selector&) = delete;
    Selector& operator=(const Selector&) = delete;
    ~Selector() {
        if (host_) cudaFreeHost(host_);
        if (compact_) cudaFree(compact_);
        if (scratch_) cudaFree(scratch_);
        if (sorted_) cudaFree(sorted_);
        if (ids_) cudaFree(ids_);
    }

    cudaError_t init(int vocab, cudaStream_t stream) {
        vocab_ = vocab;
        stream_ = stream;
        cudaError_t rc;
        if ((rc = cudaMalloc(&ids_, 2 * (size_t)vocab_ * sizeof(int))) != cudaSuccess) return rc;
        if ((rc = cudaMalloc(&sorted_, (size_t)vocab_ * sizeof(float))) != cudaSuccess) return rc;
        if ((rc = sort(nullptr, nullptr)) != cudaSuccess) return rc;  // CUB workspace query
        if ((rc = cudaMalloc(&scratch_, scratch_bytes_)) != cudaSuccess) return rc;
        if ((rc = cudaMalloc(&compact_, sizeof(Candidates))) != cudaSuccess) return rc;
        if ((rc = cudaMallocHost(&host_, sizeof(Candidates))) != cudaSuccess) return rc;
        init_ids<<<(vocab_ + 255) / 256, 256, 0, stream_>>>(ids_, vocab_);
        return cudaGetLastError();
    }

    cudaError_t select(const float* row, int n) {
        cudaError_t rc = sort(scratch_, row);
        if (rc != cudaSuccess) return rc;
        gather<<<(n + 256) / 256, 256, 0, stream_>>>(ids_ + vocab_, sorted_, vocab_, n, compact_);
        if ((rc = cudaGetLastError()) != cudaSuccess) return rc;
        if ((rc = cudaMemcpyAsync(host_, compact_, sizeof(Candidates), cudaMemcpyDeviceToHost, stream_)) != cudaSuccess) return rc;
        return cudaStreamSynchronize(stream_);
    }

    const Candidates& result() const { return *host_; }

private:
    cudaError_t sort(void* scratch, const float* row) {
        return cub::DeviceRadixSort::SortPairsDescending(scratch, scratch_bytes_, row, sorted_,
                                                        ids_, ids_ + vocab_, vocab_, 0, 32, stream_);
    }

    int vocab_ = 0;
    cudaStream_t stream_ = nullptr;
    size_t scratch_bytes_ = 0;
    int* ids_ = nullptr;
    float* sorted_ = nullptr;
    void* scratch_ = nullptr;
    Candidates* compact_ = nullptr;
    Candidates* host_ = nullptr;
};

}  // namespace sampling_cuda
}  // namespace ncx
