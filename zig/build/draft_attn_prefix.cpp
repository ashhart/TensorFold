#define rsqrtf host_rsqrtf
#define __expf host_expf
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define threadIdx uint3{(uint)cpu_lane,0,0}
static uint3 blockIdx;
struct alignas(16) uint4 { unsigned x,y,z,w; };
struct alignas(8) uint2c { unsigned x,y; };
#define uint2 uint2c
constexpr int HD=128;
struct DraftSegment { unsigned long long ring;long long begin,position; };
static float bf(bfloat x){return float(x);}
static float host_expf(float x){return expf(x);}
static float host_rsqrtf(float x){return 1.0f/sqrtf(x);}
static long long max(long long a,long long b){return a>b?a:b;}
static Await cpu_shuffle(float x,int offset){return {x,cpu_lane,100+offset};}
