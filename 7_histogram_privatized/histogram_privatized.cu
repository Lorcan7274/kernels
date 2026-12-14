#define NUM_BINS 256
#include <cuda/atomic>
#include <vector>
#include <iostream>
#include <cstdlib>


__global__
void histogram_kernel(unsigned char* image, unsigned int* bins, unsigned int width, unsigned int height)
{
    // shared bins per block
    __shared__ unsigned int block_bin[NUM_BINS];

    //fill in private copy
    for (int j = threadIdx.x; j < NUM_BINS; j += blockDim.x)
    {
        block_bin[j] = 0;
    }
    __syncthreads();

    // indexing
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    //bounds check
    if (i < width * height)
    {
        unsigned int b = image[i];
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> block_bin_ref(block_bin[b]);
        block_bin_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();

    //merge private bins
    for (int j = threadIdx.x; j < NUM_BINS; j += blockDim.x)
    {
        if (block_bin[j] != 0)
        {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bin_ref(bins[j]);
            bin_ref.fetch_add(block_bin[j], cuda::memory_order_relaxed);
        }
    }
}

void call_kernel(unsigned char* image, unsigned int* bins, unsigned int width, unsigned int height)
{
    //allocate mem
    size_t image_datasize = (sizeof(unsigned char) * width * height);
    size_t bins_datasize = (sizeof(unsigned int) * NUM_BINS);
    unsigned char* image_d;
    unsigned int* bins_d;
    cudaMalloc(&image_d, image_datasize);
    cudaMalloc(&bins_d, bins_datasize);

    //copy
    cudaMemcpy(image_d, image, image_datasize, cudaMemcpyHostToDevice);
    cudaMemcpy(bins_d, bins, bins_datasize, cudaMemcpyHostToDevice);

    //kernel
    int blocksize = 256;
    int gridsize = (width * height + 255) / blocksize;

    histogram_kernel<<<gridsize, blocksize>>>(image_d, bins_d, width, height);

    //copy back
    cudaMemcpy(bins, bins_d, bins_datasize, cudaMemcpyDeviceToHost);

    //free mem
    cudaFree(image_d);
    cudaFree(bins_d);
}

int main()
{
    unsigned int width = 4096, height = 4096;
    std::vector<unsigned char> image(width * height);
    for (auto& p : image) p = rand() % 256;
    std::vector<unsigned int> bins(NUM_BINS), cpu(NUM_BINS);
    call_kernel(image.data(), bins.data(), width, height);
    for (auto p : image) cpu[p]++;
    std::cout << (bins == cpu ? "All correct\n" : "Wrong\n");
}
