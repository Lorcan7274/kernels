#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__atomic/scopes.h>
using namespace cooperative_groups;

__global__ void kernel(unsigned int *in, unsigned int *out, size_t N, unsigned int output_size)

{

  unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;

  if (i < N) {
    unsigned int val = in[i];
    // random condition
    if (val % 2 == 0) {
      coalesced_group activeThreads = coalesced_threads();
      if (activeThreads.thread_rank() == 0) // the active thread
      {
        unsigned int numActive = activeThreads.size();

        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> output_size_ref(output_size);
        unsigned int j;
        j = output_size_ref.fetch_add(numActive, cuda::memory_order_relaxed);
      }
      activeThreads.shfl(j, 0);

      unsigned int offset = activeThreads.thread_rank();

      out[j + offset] = val;
    }
  }
}

void call_kernel(unsigned int *in, unsigned int *out, size_t N) {

  // allocate mem
  unsigned int output_size = 0;
  unsigned int *output_size_d;
  unsigned int *in_d, *out_d;

  cudaMalloc(&in_d, N * sizeof(unsigned int));
  cudaMalloc(&out_d, N * sizeof(unsigned int));
  cudaMalloc(&output_size_d, sizeof(unsigned int));

  // copy over
  cudaMemcpy(output_size_d, &output_size, sizeof(unsigned int), cudaMemcpyHostToDevice);
  cudaMemcpy(in_d, in, N * sizeof(unsigned int), cudaMemcpyHostToDevice);
  cudaMemcpy(out_d, out, N * sizeof(unsigned int), cudaMemcpyHostToDevice);

  // kernel
  kernel<<<>>>(in_d, out_d, N, output_size);

  cudaMemcpy(&output_size, output_size_d, sizeof(unsigned int), cudaMemcpyDeviceToHost);
}

int main() {
  return 0;
}
