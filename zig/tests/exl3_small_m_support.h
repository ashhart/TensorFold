// Host-only instruments for the unchanged Metal row bodies and their actual source mutations.
#include "hc_native_support.h"
using uchar = unsigned char;
using ushort = unsigned short;
struct alignas(8) half4 {
    half x[4];
    half4() = default;
    explicit half4(int n) {for(auto& v:x)v=half(n);}
    half& operator[](uint i){return x[i];}
};
static unsigned long long exl3_decode_count;
static int exl3_source[32];
struct Exl3Shuffle {
    float value;int target,lane;
    bool await_ready()const{return false;}
    template<class P> void await_suspend(std::coroutine_handle<P>)const{
        cpu_values[lane]=value;exl3_source[lane]=target;cpu_phase[lane]=6;
    }
    float await_resume()const{return cpu_result[lane];}
};
static Exl3Shuffle exl3_shuffle(float v,int from){return {v,from,cpu_lane};}
static void exl3_tasks(Task* tasks){
    std::memset(cpu_phase,0,sizeof(cpu_phase));
    for(int i=0;i<32;++i){cpu_lane=i;tasks[i].handle.resume();}
    while(true){
        bool any=false,ready=true;
        for(int i=0;i<32;++i){any=any||!tasks[i].handle.done();ready=ready&&cpu_phase[i]==6;}
        if(!any)break;if(!ready)std::abort();
        for(int i=0;i<32;++i){if(exl3_source[i]<0||exl3_source[i]>=32)std::abort();cpu_result[i]=cpu_values[exl3_source[i]];}
        for(int i=0;i<32;++i){cpu_phase[i]=0;cpu_lane=i;tasks[i].handle.resume();}
    }
    for(int i=0;i<32;++i)tasks[i].handle.destroy();
}
