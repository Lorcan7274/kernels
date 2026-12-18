#define bM 64
#define bN 64
#define bK 64
#define tM 4
#define tN 4
#include <cstdio>
#include <cstdlib>
#include <vector>



__device__ __forceinline__ void mm(unsigned int m, unsigned int n, unsigned int k,
    float* a, unsigned int lda, float* b, unsigned int ldb, float c[][tN]) {
    #pragma unroll
    for (unsigned int row = 0; row < m; ++row) {
        #pragma unroll
        for (unsigned int col = 0; col < n; ++col) {
            #pragma unroll
            for (unsigned int i = 0; i < k; ++i) {
                c[row][col] += a[row*lda + i] * b[i*ldb + col];
            }
        }
    }
}


__global__ void kernel(float* a, float* b, float* c, unsigned int N, unsigned int M, unsigned int K)
{
    //block tile
    unsigned int bRow = blockIdx.y * bM;
    unsigned int bCol = blockIdx.x * bN;
    //thread tile
    unsigned int tilesPerBlock = bN/tN;
    unsigned int tx = threadIdx.x / tilesPerBlock;
    unsigned int ty = threadIdx.x % tilesPerBlock;
    unsigned int tRow = tx * tM;
    unsigned int tCol = ty * tN;

    //make output tile for one thread tile
    float cr[tM][tN] = {};

    //iterate over k/bk tiles

    for (int tile = 0; tile < (K + bK - 1) / bK; tile++)
    {
        //load A and B tiles to shared from global

        __shared__ float a_s[bM * bK];
        __shared__ float b_s[bN * bK];

        //pmpp has separate function but this is easier lol

        for (unsigned int i = threadIdx.x; i < bM*bK; i += blockDim.x)
        {
            unsigned int r = bRow + i/bK, c = tile*bK + i%bK;
            a_s[i] = (r < M && c < K) ? a[r*K + c] : 0.0f;
        }

        for (unsigned int i = threadIdx.x; i < bK*bN; i += blockDim.x)
        {
            unsigned int r = tile*bK + i/bN, c = bCol + i%bN;
            b_s[i] = (r < K && c < N) ? b[r*N + c] : 0.0f;
        }
        __syncthreads();

        // do the thread tile level mm
        mm(tM, tN, bK, &a_s[tRow * bK], bK, &b_s[tCol], bN, cr);
        __syncthreads();
    }

    #pragma unroll
    for (unsigned int row = 0; row < tM; ++row) {
        #pragma unroll
        for (unsigned int col = 0; col < tN; ++col) {
            unsigned int outRow = bRow + tRow + row;
            unsigned int outCol = bCol + tCol + col;
            if (outRow < M && outCol < N)
                c[outRow*N + outCol] = cr[row][col];
        }
    }
}


void call_kernel(float* a, float* b, float* c, unsigned int N, unsigned int M, unsigned int K)
{
    //alocate memory
    size_t a_datasize = sizeof(float) * M * K;
    size_t b_datasize = sizeof(float) * N * K;
    size_t c_datasize = sizeof(float) * N * M;
    float *a_d, *b_d, *c_d;
    cudaMalloc(&a_d, a_datasize);
    cudaMalloc(&b_d, b_datasize);
    cudaMalloc(&c_d, c_datasize);

    //copy
    cudaMemcpy(a_d, a, a_datasize, cudaMemcpyHostToDevice);
    cudaMemcpy(b_d, b, b_datasize, cudaMemcpyHostToDevice);
    cudaMemcpy(c_d, c, c_datasize, cudaMemcpyHostToDevice);

    // kernel
    dim3 grid((N + bN - 1) / bN, (M + bM - 1) / bM);
    unsigned int threads = (bM / tM) * (bN / tN);
    kernel<<<grid, threads>>>(a_d, b_d, c_d, N, M, K);
    cudaMemcpy(c, c_d, c_datasize, cudaMemcpyDeviceToHost);

    // free
    cudaFree(a_d);
    cudaFree(b_d);
    cudaFree(c_d);
}


int main()
{
    unsigned int sizes[][3] = {{64, 64, 64}, {128, 256, 192}, {100, 130, 70}, {7, 90, 65}, {1000, 500, 300}};

    for (auto& s : sizes)
    {
        unsigned int M = s[0], N = s[1], K = s[2];
        std::vector<float> a(M * K), b(K * N), c(M * N);
        for (auto& x : a) x = rand() % 10;
        for (auto& x : b) x = rand() % 10;

        call_kernel(a.data(), b.data(), c.data(), N, M, K);

        int wrong = 0;
        for (unsigned int row = 0; row < M; ++row)
            for (unsigned int col = 0; col < N; ++col)
            {
                float expected = 0;
                for (unsigned int i = 0; i < K; ++i)
                    expected += a[row*K + i] * b[i*N + col];
                if (c[row*N + col] != expected) wrong++;
            }

        printf("M=%u N=%u K=%u: %s (%d wrong)\n", M, N, K, wrong ? "FAIL" : "PASS", wrong);
    }
    return 0;
}
