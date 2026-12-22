#include "ncx_sampling_cuda.cuh"
#include <cstdio>
#include <cstdlib>
#include <limits>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "%s\n", what); std::exit(1); }
}

static void cuda_check(cudaError_t rc) { check(rc == cudaSuccess, cudaGetErrorString(rc)); }

int main() {
    static constexpr int vocab = 262144;
    std::vector<float> row(vocab);
    std::vector<int> ids;
    auto token = [](int rank) { return (rank * 65537u + 71u) % vocab; };
    for (int i = 0; i < vocab; ++i) row[token(i)] = -i / 128.f;
    float* device = nullptr;
    cuda_check(cudaMalloc(&device, row.size() * sizeof(float)));
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream));
    {
        ncx::sampling_cuda::Selector selector;
        cuda_check(selector.init(vocab, stream));
        const auto upload = [&] { cuda_check(cudaMemcpy(device, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice)); };
        const auto ambiguous = [&](int n) {
            cuda_check(selector.select(device, n));
            const auto& got = selector.result();
            return !ncx::sample_candidates_unambiguous(got.logits, n, vocab, got.last);
        };
        upload();
        ncx::sample_candidates_cpu(row.data(), vocab, ids);
        const ncx::SamplingParams cases[] = {{1, 1, 0, 0}, {1, 0, 0, 1}, {1.4f, 0.9f, 0.005f, 19}, {0.02f, 1, 1, 1000}};
        for (const auto& s : cases) {
            const int n = s.count(vocab);
            check(!ambiguous(n), "unique GPU candidate prefix rejected");
            const auto& got = selector.result();
            for (int i = 0; i < n; ++i)
                check(got.ids[i] == ids[i] && got.logits[i] == row[ids[i]], "GPU exact candidate ID and value parity");
            ncx::SampleWeights a, b;
            ncx::sample_weights([&](int i) { return row[ids[i]]; }, n, s, a);
            ncx::sample_weights([&](int i) { return got.logits[i]; }, n, s, b);
            check(a.keep == b.keep && a.total == b.total && std::equal(a.p, a.p + n, b.p), "GPU filtered probability parity");
            for (unsigned seed = 0; seed < 40; ++seed) {
                std::mt19937_64 x(seed), y(seed);
                check(ncx::sample_draw(ids.data(), a, x) == ncx::sample_draw(got.ids, b, y) && x == y, "GPU seeded draw parity");
            }
        }

        row[token(512)] = row[token(511)];
        upload();
        check(ambiguous(512) && !ambiguous(511), "rank 512 tie must fall back only when visible");
        row[token(4)] = row[token(3)];
        upload();
        check(ambiguous(4) && ambiguous(5) && !ambiguous(3), "top-k edge and interior tie detection");
        row[token(1)] = -0.f;
        upload();
        check(ambiguous(1), "signed zeros tie");
        // Clear the earlier ties: with token(1) moved to the bottom, the rank 3/4 tie would sit at
        // positions 2/3 and be (correctly) refused for n = 3.
        row[token(4)] = -4 / 128.f;
        row[token(512)] = -512 / 128.f;
        row[token(1)] = -std::numeric_limits<float>::max();
        row[token(0)] = std::numeric_limits<float>::max();
        upload();
        check(!ambiguous(3), "finite extreme logits remain selectable");
        ncx::sample_candidates_cpu(row.data(), vocab, ids);
        for (int i = 0; i < 3; ++i)
            check(selector.result().ids[i] == ids[i] && selector.result().logits[i] == row[ids[i]], "extreme logits: GPU candidate parity");
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (float special : {nan, -nan, std::numeric_limits<float>::infinity()}) {
            row[token(vocab - 1)] = special;
            upload();
            check(ambiguous(1), "non-finite candidate selection must use legacy path");
        }
    }
    cuda_check(cudaStreamDestroy(stream));
    cuda_check(cudaFree(device));
    std::puts("ncx CUDA candidates: PASS");
}
