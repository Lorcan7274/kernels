// from pmpp
void blur(int *in, int *out, int h, int w) {

  // allocate space on device
  int *in_d, *out_d;
  cudaMalloc(&in_d, sizeof(int) * h * w);
  cudaMalloc(&out_d, sizeof(int) * h * w);

  // copy to device
  cudaMemcpy(in_d, in, sizeof(int) * h * w, cudaMemcpyHostToDevice);

  // kernel
  dim3 block(16, 16);
  dim3 grid((w + 15) / 16, (h + 15) / 16);

  blurk<<<grid, block>>>(in_d, out_d, h, w);
  cudaError_t err = cudaGetLastError();

  if (err != cudaSuccess) {
    std::cout << "Error: " << cudaGetErrorString(err) << '\n';
  }

  // copy back
  cudaMemcpy(out, out_d, sizeof(int) * h * w, cudaMemcpyDeviceToHost);

  // free
  cudaFree(in_d);
  cudaFree(out_d);
}
