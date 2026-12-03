#include <cuda_runtime.h>
#define THREADS 256
#define WPT 8
#define WARP_SIZE 32


__global__ void reduct(const float* __restrict__ input, float* __restrict__ output, const int N) { 

    const int tid = threadIdx.x; 
    const int start_idx = blockDim.x*blockIdx.x*WPT + tid; 

    const int smem_size = THREADS/ WARP_SIZE; 
    __shared__ float smem[smem_size];

    float sum = 0.0;

    // thread-level
    #pragma unroll
    for(int i = 0; i < WPT; ++i){
        int idx = start_idx + i * blockDim.x; 
        if(idx < N){ 
            sum+=input[idx];
        }
         
    }

    //Warp-level reduction 
    for(int offset = WARP_SIZE/2; offset > 0; offset >>=1 ){ 
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset); 
    }

    //WARP-Master writes its value in smem
    if((tid & 31) == 0){
        // divide by warp size 
        smem[tid >> 5] = sum; 
    }
    __syncthreads();

    if( tid < 32){ 
        if(tid < smem_size){
            sum = smem[tid]; 
        }
        else{
            sum = 0.0;
        }



        // Warp-0 does a reduction for the reductions over all warp masters results
        for(int offset = WARP_SIZE/2; offset > 0; offset >>=1 ){ 
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset); 
        }

        //Warp master writes final sum
        if(tid == 0){ 
            atomicAdd(output, sum); 
        }
    }


    
}

extern "C" void solve(const float* input, float* output, int N) {  
    if (N <= 0){return; }

    unsigned int work_per_block = THREADS*WPT; 
    unsigned int grid = (work_per_block -1 + N) / work_per_block; 

    cudaMemset(output, 0, sizeof(float)); 

    reduct<<<grid, THREADS>>>(input, output, N);


}
