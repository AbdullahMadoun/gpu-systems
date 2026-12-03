#include <cuda_runtime.h>

#define WARP_SIZE 32
/*Every thread is responsible for an entire D elements*/
__global__ void tel_kernel(const int* token_ids, const int* position_ids, const float* token_embeddings,
                      const float* position_embeddings, const float* gamma, const float* beta,
                      float* output, int B, int T, int V, int P, int D, float eps){

        __shared__ float smem[2]; 
        const int lane = threadIdx.x;
        const int token = blockIdx.x; 
        const int t = token % T;
        const int b = token / T;  
        // Only works because D <=1024
        float arr[WARP_SIZE]{}; 
        #pragma unroll
        for(int i =0 ; i < WARP_SIZE; ++i){
            int col = lane + WARP_SIZE*i; 
            if (col < D){
                arr[i] = token_embeddings[token_ids[token]*D+ col] + position_embeddings[position_ids[t]*D + col]; 
            }
        }
        float sum = 0.0f; 
        #pragma unroll
        for(int i =0 ; i < WARP_SIZE; ++i){
                sum+= arr[i];
        }
        for(int offset = WARP_SIZE /2; offset >0; offset >>=1 ){ 
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset); 
        }
        if (lane == 0){ 
            smem[0] = sum /D; 
        }
        __syncthreads(); 
        float mu = smem[0];
        
        float un_sig = 0.0f;
        #pragma unroll
        for(int i =0 ; i < WARP_SIZE; ++i){
            int col = lane + WARP_SIZE*i; 
            if (col < D){
                float v =arr[i] -mu; 
                un_sig+=  v*v ;
            }
        }

        for(int offset = WARP_SIZE /2; offset >0; offset >>=1 ){ 
            un_sig += __shfl_down_sync(0xFFFFFFFFu, un_sig, offset); 
        }
         if (lane == 0){ 
            smem[1] = un_sig /D; 
        }
        __syncthreads();
        float sig = smem[1];

        #pragma unroll
        for(int i =0 ; i < WARP_SIZE; ++i){
            int col = lane + WARP_SIZE*i; 
            if (col < D){
                output[b*T*D+ t*D+ col] = gamma[col]* (arr[i] - mu) / __fsqrt_rn(sig + eps) + beta[col]; 
            }
        }



}
// token_ids, position_ids, token_embeddings, position_embeddings, gamma, beta, output are device
// pointers
extern "C" void solve(const int* token_ids, const int* position_ids, const float* token_embeddings,
                      const float* position_embeddings, const float* gamma, const float* beta,
                      float* output, int B, int T, int V, int P, int D, float eps) {
    // every warp is reposible for one row or D this is doable as
    // d is limited up to 1024

    tel_kernel<<<T*B ,32>>>(token_ids, position_ids, token_embeddings,
     position_embeddings, gamma, beta, output, B, T, V, P, D, eps
    ); 


}
