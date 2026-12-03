#include <cuda_runtime.h>
#define WARP_SIZE 32


__global__ void square_sum_kernel(const float* __restrict__ input, int N, float* __restrict__ d_sum){
        __shared__ float smem[32];
        float sum = 0.0f; 
        const int tid = threadIdx.x ;
        const int idx = tid + blockIdx.x*blockDim.x; 
        const float4* in_vec = reinterpret_cast<const float4*>(input);
        if(idx < N/4){
            float4 val = in_vec[idx];
            sum += (val.x*val.x + val.y*val.y + val.z*val.z+ val.w*val.w); 
        }

        int r = (N/4)*4 + idx;
        if (r < N) {
            float val = input[r];
            sum += val * val;
        }
        for(int offset = WARP_SIZE/2; offset> 0; offset >>=1){
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset); 
        }

        if((tid & 31) == 0){ 
            smem[tid >> 5] = sum;
        }
        __syncthreads(); 
      
        if(tid <32){
            sum = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
            
            for(int offset = WARP_SIZE/2; offset> 0; offset >>=1){
                sum += __shfl_down_sync(0xFFFFFFFF, sum, offset); 
            }
           if(tid == 0){
            atomicAdd(d_sum, sum);
           }
        }
 
}
 __global__ void final_kernel(const float* __restrict__ input, float gamma, float beta,
                             float* __restrict__ output, int N, float eps,
                             const float* __restrict__ d_sum){
                const int tid = threadIdx.x ;
                const int idx = tid + blockIdx.x*blockDim.x; 
                const float4* in_vec = reinterpret_cast<const float4*>(input);
                float4* out_vec = reinterpret_cast<float4*>(output);
                const float product = gamma*rsqrtf((*d_sum / N) + eps);
                if(idx < N/ 4){
                    float4 val = in_vec[idx];
                    float4 out; 
                    out.x = val.x*product + beta;
                    out.y = val.y*product + beta;
                    out.z = val.z*product + beta;
                    out.w = val.w*product + beta;
                    out_vec[idx] = out;
                }
                int r = (N/4)*4 + idx; 
                if(r < N){
                    float val = input[r]; 
                    output[r] = val*product + beta;
                }

        }


extern "C" void solve(const float* input, float gamma, float beta, float* output, int N,
                      float eps) {
    static float* d_sum = nullptr;
    if (!d_sum) {
        cudaMalloc((void**)&d_sum, sizeof(float));
    }
    cudaMemsetAsync(d_sum, 0, sizeof(float));

    square_sum_kernel<<<(1023 + N) / 1024, 256>>>(input, N, d_sum);
    final_kernel<<<(1023 + N) / 1024, 256>>>(input, gamma, beta, output, N, eps, d_sum);
}
