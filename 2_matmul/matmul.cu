// from pmpp
#include <iostream>
#include <vector>

__global__ void matmulRowKernel(float *M, float *N, float *P, int width) {
  int row = blockDim.x * blockIdx.x + threadIdx.x;
  if (row < width) {
    for (int col = 0; col < width; col++) {
      float sum{0};
      for (int k = 0; k < width; k++) {
        sum += M[row * width + k] * N[k * width + col];
      }
      P[row * width + col] = sum;
    }
  }
}

void matmulRow(float *M, float *N, float *P, int width) {

  // allocate space for m,n,p on gpu

  long long data_size = sizeof(float) * width * width;

  float *m_d, *n_d, *p_d;

  cudaMalloc(&m_d, data_size);
  cudaMalloc(&n_d, data_size);
  cudaMalloc(&p_d, data_size);

  // copy to gpu

  cudaMemcpy(m_d, M, data_size, cudaMemcpyHostToDevice);
  cudaMemcpy(n_d, N, data_size, cudaMemcpyHostToDevice);

  // kernel

  dim3 block(256);
  dim3 grid((width + 255) / 256);
  matmulRowKernel<<<grid, block>>>(m_d, n_d, p_d, width);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::cout << "Error: " << cudaGetErrorString(err) << '\n';
  }

  // copy output

  cudaMemcpy(P, p_d, data_size, cudaMemcpyDeviceToHost);

  // free mem

  cudaFree(m_d);
  cudaFree(n_d);
  cudaFree(p_d);
}

int main() {
  int width = 1024;

  std::vector<float> m_h(width * width, 1.0f);
  std::vector<float> n_h(width * width, 2.0f);
  std::vector<float> p_h(width * width);

  matmulRow(m_h.data(), n_h.data(), p_h.data(), width);

  return 0;
}
