#include <cstdio>

__global__ void vecadd_float4(float *a, float *b, float *c, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i * 4 + 4 <= n) {
    float4 a2 = ((float4 *)a)[i];
    float4 b2 = ((float4 *)b)[i];
    float4 c2;

    c2.x = a2.x + b2.x;
    c2.y = a2.y + b2.y;
    c2.z = a2.z + b2.z;
    c2.w = a2.w + b2.w;
    // write back;
    ((float4 *)c)[i] = c2;
  } else {
    int j = 4 * i;
    while (j < n) {
      c[j] = a[j] + b[j];
      j++;
    }
  }
}

void call_vecadd_float4(float *a, float *b, float *c, int n) {
  // allocate mem
  size_t datasize = sizeof(float) * n;
  float *a_d, *b_d, *c_d;
  cudaMalloc(&a_d, datasize);
  cudaMalloc(&b_d, datasize);
  cudaMalloc(&c_d, datasize);

  // copy over
  cudaMemcpy(a_d, a, datasize, cudaMemcpyHostToDevice);
  cudaMemcpy(b_d, b, datasize, cudaMemcpyHostToDevice);
  // call kernel
  int threadcount = (n + 3) / 4;
  int blocksize = 256;
  vecadd_float4<<<(threadcount + blocksize - 1) / blocksize, blocksize>>>(a_d, b_d, c_d, n);
  cudaMemcpy(c, c_d, datasize, cudaMemcpyDeviceToHost);

  // free mem
  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(c_d);
}

int main() {

  int n = 1 << 20;
  float *a = new float[n], *b = new float[n], *c = new float[n];
  for (int k = 0; k < n; k++) {
    a[k] = k;
    b[k] = 2 * k;
    c[k] = 0;
  }

  call_vecadd_float4(a, b, c, n);

  return 0;
}
