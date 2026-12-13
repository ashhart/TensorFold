#include <cuda_runtime.h>
#include "ds16.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <stdexcept>
#include <memory>

void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
void ok(int r){if(r)throw std::runtime_error(ds16_error());}
void expect(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
uint16_t* init(size_t count,float deviation){
    static std::mt19937 gen(108);
    std::normal_distribution<float> norm(0,deviation);
    std::vector<uint16_t> data(count);
    for(auto& x:data){
        float y=norm(gen);
        uint32_t bits;std::memcpy(&bits,&y,sizeof bits);
        x=bits>>16;
    }
    uint16_t* p=nullptr;
    ck(cudaMalloc(&p,count*2));
    ck(cudaMemcpy(p,data.data(),count*2,cudaMemcpyHostToDevice));
    return p;
}
