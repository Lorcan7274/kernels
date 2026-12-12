#define TILE_WIDTH 16
#include <iostream>
#include <vector>

__global__ void tiled_matmul(float *M_d, float *N_d, float *P_d, int width) {
  // shared mem for tiles
  __shared__ float m_tile[TILE_WIDTH][TILE_WIDTH];
  __shared__ float n_tile[TILE_WIDTH][TILE_WIDTH];

  // index
  int Row = blockIdx.y * TILE_WIDTH + threadIdx.y;
  int Col = blockIdx.x * TILE_WIDTH + threadIdx.x;

  // loop
  float p{};
  for (int phase = 0; phase < (width + TILE_WIDTH - 1) / TILE_WIDTH; phase++) {
    if ((phase * TILE_WIDTH + threadIdx.x < width) && (Row < width))
      m_tile[threadIdx.y][threadIdx.x] =
          M_d[Row * width + phase * TILE_WIDTH + threadIdx.x];
    else
      m_tile[threadIdx.y][threadIdx.x] = 0.0f;

    if ((phase * TILE_WIDTH + threadIdx.x < width) &&
        (blockIdx.x * TILE_WIDTH + threadIdx.y < width))
      // took forever to figure out indexing ;-;
      n_tile[threadIdx.x][threadIdx.y] =
          N_d[(blockIdx.x * TILE_WIDTH + threadIdx.y) * width +
              phase * TILE_WIDTH + threadIdx.x];
    else
      n_tile[threadIdx.x][threadIdx.y] = 0.0f;
    __syncthreads();

    // dot product
    for (int k = 0; k < TILE_WIDTH; k++) {
      p += m_tile[threadIdx.y][k] * n_tile[k][threadIdx.x];
    }
    __syncthreads();
  }

  if (Row < width && Col < width)
    P_d[Row * width + Col] = p;
}

void call_tiled_matmul(float *M, float *N, float *P, int width) {
  float *M_d, *N_d, *P_d;
  int datasize{width * width};
  size_t float_bytes{sizeof(float) * datasize};

  // allocate
  cudaMalloc(&M_d, float_bytes);
  cudaMalloc(&N_d, float_bytes);
  cudaMalloc(&P_d, float_bytes);

  // copy
  cudaMemcpy(M_d, M, float_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(N_d, N, float_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(P_d, P, float_bytes, cudaMemcpyHostToDevice);

  // kernel
  dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
  dim3 gridDim((width + TILE_WIDTH - 1) / TILE_WIDTH,
               (width + TILE_WIDTH - 1) / TILE_WIDTH);
  tiled_matmul<<<gridDim, blockDim>>>(M_d, N_d, P_d, width);

  // copy back
  cudaMemcpy(P, P_d, float_bytes, cudaMemcpyDeviceToHost);

  cudaFree(N_d);
  cudaFree(M_d);
  cudaFree(P_d);
}

int main() {
  int width = 4096;
  std::vector<float> M(width * width, 1.0f), N(width * width), P(width * width);
  for (int i = 0; i < width * width; i++)
    N[i] = i / width;
  for (int i = 0; i < 3; i++)
    call_tiled_matmul(M.data(), N.data(), P.data(), width);
  for (int i = 0; i < width * width; i++)
    if (P[i] != width * (i % width)) {
      std::cout << "Wrong at " << i << '\n';
      return 1;
    }
  std::cout << "All correct\n";
}
