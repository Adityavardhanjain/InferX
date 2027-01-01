#include "inferx_cuda.h"

#include <cuda_runtime.h>

extern "C" {

int32_t inferx_cuda_get_device_info(inferx_cuda_device_info_t* out_info) {
    if (!out_info) return -1;
    out_info->device_count = 0;
    out_info->sm_major = 0;
    out_info->sm_minor = 0;
    out_info->multi_processor_count = 0;
    out_info->total_global_mem_bytes = 0;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return -2;
    }
    out_info->device_count = count;
    out_info->sm_major = prop.major;
    out_info->sm_minor = prop.minor;
    out_info->multi_processor_count = prop.multiProcessorCount;
    out_info->total_global_mem_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    return 0;
}

int32_t inferx_cuda_malloc(void** dev_ptr, size_t bytes) {
    if (!dev_ptr) return -1;
    if (bytes == 0) {
        *dev_ptr = nullptr;
        return 0;
    }
    return (cudaMalloc(dev_ptr, bytes) == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_free(void* dev_ptr) {
    if (!dev_ptr) return 0;
    return (cudaFree(dev_ptr) == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return 0;
    if (!dst_dev || !src_host) return -1;
    return (cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice) == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    if (!dst_host || !src_dev) return -1;
    return (cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost) == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_synchronize(void) {
    return (cudaDeviceSynchronize() == cudaSuccess) ? 0 : -2;
}

} // extern "C"
