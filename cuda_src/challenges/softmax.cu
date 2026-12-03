#include <cuda_runtime.h>
#include <math_constants.h>

#define THREADS  256
#define WPT  8 
#define WARP_SIZE 32
#define SMEM_SIZE (THREADS / WARP_SIZE)

__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
    float old;
    old = (value >= 0) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
                       : __uint_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));
    return old;
}

__global__ void max_kernel(const float* input, float* d_max, int N) {
    const int tid = threadIdx.x; 
    const int start_idx = blockDim.x * blockIdx.x * WPT + tid; 
    __shared__ float smem[SMEM_SIZE];
    float amax = -CUDART_INF_F; 

    #pragma unroll 
    for (int i = 0; i < WPT; ++i) { 
        int idx = start_idx + i * blockDim.x; 
        if (idx < N) {
            amax = fmaxf(amax, input[idx]);
        }
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) { 
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, offset)); 
    }

    if ((tid & 31) == 0) { 
        smem[tid >> 5] = amax; 
    }
    __syncthreads(); 

    if (tid < 32) {
        amax = (tid < SMEM_SIZE) ? smem[tid] : -CUDART_INF_F;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) { 
            amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, offset)); 
        }
        if (tid == 0) {
            atomicMaxFloat(d_max, amax);
        }
    }
}

__global__ void exp_sum_kernel(const float* input, float* output, int N, const float* d_max, float* d_sum) {
    const int tid = threadIdx.x; 
    const int start_idx = blockDim.x * blockIdx.x * WPT + tid; 
    __shared__ float smem[SMEM_SIZE];

    const float max_val = *d_max;

    float sum = 0.0f;
    #pragma unroll 
    for (int i = 0; i < WPT; ++i) { 
        int idx = start_idx + i * blockDim.x; 
        if (idx < N) {
            float expo = __expf(input[idx] - max_val);
            output[idx] = expo; 
            sum += expo; 
        }
    }

    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) { 
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset); 
    }

    if ((tid & 31) == 0) { 
        smem[tid >> 5] = sum; 
    }
    __syncthreads();

    if (tid < 32) { 
        sum = (tid < SMEM_SIZE) ? smem[tid] : 0.0f;
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) { 
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset); 
        }

        if (tid == 0) {
            atomicAdd(d_sum, sum);
        }
    }
}

__global__ void softmax_kernel(float* output, int N, const float* d_sum) {
    const int tid = threadIdx.x; 
    const int start_idx = blockDim.x * blockIdx.x * WPT + tid; 
    const float inv_sum = 1.0f / (*d_sum);

    #pragma unroll 
    for (int i = 0; i < WPT; ++i) { 
        int idx = start_idx + i * blockDim.x; 
        if (idx < N) {
            output[idx] *= inv_sum; 
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;
    int work_per_block = WPT * THREADS;
    int blocksPerGrid = (N + work_per_block - 1) / work_per_block;

    float h_max = -__builtin_inff();
    float *d_max = nullptr, *d_sum = nullptr;

    cudaMalloc((void**)&d_max, sizeof(float));
    cudaMalloc((void**)&d_sum, sizeof(float));

    cudaMemcpyAsync(d_max, &h_max, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemsetAsync(d_sum, 0, sizeof(float));

    max_kernel<<<blocksPerGrid, THREADS>>>(input, d_max, N);
    exp_sum_kernel<<<blocksPerGrid, THREADS>>>(input, output, N, d_max, d_sum);
    softmax_kernel<<<blocksPerGrid, THREADS>>>(output, N, d_sum);

    cudaFree(d_max);
    cudaFree(d_sum);
    cudaDeviceSynchronize();
}
