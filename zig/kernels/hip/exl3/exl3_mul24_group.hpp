// Grouped small-M exact FP16 mul24 dense decode (M=1..32).

struct Exl3M24GroupMat {
    const __half* suh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int N;
    int nb_off;
    int k2;
    int _pad;
};

struct Exl3M24GroupArgs {
    const void* x;
    Exl3M24GroupMat mats[4];
    float* z;
    unsigned int* flags;
    int count;
    int x_kind;
    int y_kind;
    int M;
    int K;
    int SK;
};

__device__ __forceinline__ void m24_mm16_f16_group_body(const Exl3M24GroupArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ Exl3M24Mm16F16Sm sm;
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24GroupMat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    Exl3M24MmArgs one{};
    one.x = a.x;
    one.suh = m.suh;
    one.T = m.T;
    one.stride_k = m.stride_k;
    one.stride_nb = m.stride_nb;
    one.svh = m.svh;
    one.y = m.y;
    one.z = a.z;
    one.flags = a.flags;
    one.N = m.N;
    one.x_kind = a.x_kind;
    one.y_kind = a.y_kind;
    one.M = a.M;
    one.K = a.K;
    one.SK = a.SK;
    one.rot = 1;
    if (m.k2 == 8) m24_mm16_f16_slot<8>(one, nb, gnb, sm);
    else m24_mm16_f16_slot<12>(one, nb, gnb, sm);
#else
    (void)a;
    __builtin_trap();
#endif
}

__device__ __forceinline__ void m24_mm16_f16_group_m32_body(const Exl3M24GroupArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ Exl3M24Mm16F16Sm sm;
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24GroupMat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    Exl3M24MmArgs one{};
    one.x = a.x;
    one.suh = m.suh;
    one.T = m.T;
    one.stride_k = m.stride_k;
    one.stride_nb = m.stride_nb;
    one.svh = m.svh;
    one.y = m.y;
    one.z = a.z;
    one.flags = a.flags;
    one.N = m.N;
    one.x_kind = a.x_kind;
    one.y_kind = a.y_kind;
    one.M = a.M;
    one.K = a.K;
    one.SK = a.SK;
    one.rot = 1;
    if (m.k2 == 8) m24_mm16_f16_m32_slot<8>(one, nb, gnb, sm);
    else m24_mm16_f16_m32_slot<12>(one, nb, gnb, sm);
#else
    (void)a;
    __builtin_trap();
#endif
}
