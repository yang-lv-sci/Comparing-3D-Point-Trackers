/* Allocation transport only. All existing TAPIP3D operators still execute on the one assigned GPU. */
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/types.h>

/* Bound the process' managed footprint so multiple clips can fit host RAM. */
static _Atomic uint64_t reserved = 0;
static const uint64_t limit = 64ULL << 30;

void *week1_alloc(ssize_t size, int device, cudaStream_t stream) {
    (void)stream;
    if (size <= 0 || device != 0) return NULL;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device) return NULL;
    uint64_t length = (uint64_t)size;
    uint64_t previous = atomic_fetch_add_explicit(&reserved, length, memory_order_relaxed);
    if (length > limit || previous > limit - length) {
        atomic_fetch_sub_explicit(&reserved, length, memory_order_relaxed);
        fprintf(stderr, "Week1 managed allocator cap exceeded (live=%llu, request=%llu)\n",
                (unsigned long long)previous, (unsigned long long)length);
        return NULL;
    }
    void *ptr = NULL;
    cudaError_t rc = cudaMallocManaged(&ptr, (size_t)size, cudaMemAttachGlobal);
    if (rc != cudaSuccess) {
        atomic_fetch_sub_explicit(&reserved, length, memory_order_relaxed);
        fprintf(stderr, "Week1 managed allocator failure: %s\n", cudaGetErrorString(rc));
        return NULL;
    }
    return ptr;
}

void week1_free(void *ptr, ssize_t size, int device, cudaStream_t stream) {
    (void)stream;
    if (ptr == NULL || size <= 0 || device != 0) return;
    if (cudaFree(ptr) == cudaSuccess) {
        atomic_fetch_sub_explicit(&reserved, (uint64_t)size, memory_order_relaxed);
    }
}
