#include <cuda_runtime.h>
#include <cstdio>
__global__ void set_value(int* value) { *value = 42; }
int main() {
    int* value = nullptr;
    if (cudaMallocManaged(&value, sizeof(int)) != cudaSuccess) return 1;
    set_value<<<1, 1>>>(value);
    if (cudaDeviceSynchronize() != cudaSuccess) return 2;
    const bool ok = *value == 42;
    cudaFree(value);
    std::puts(ok ? "CUDA_KERNEL_PASS" : "CUDA_KERNEL_FAIL");
    return ok ? 0 : 3;
}
