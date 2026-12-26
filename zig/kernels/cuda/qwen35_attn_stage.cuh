#pragma once

// The paged and whole e4m3 loaders' put and tile reads on their own s, kr, vr, sr (no data here: layout unchanged).
template <class Tiles, int THREADS>
struct Fp8Stage {
    __device__ void put(bool keys) {
        Tiles& t = *static_cast<Tiles*>(this);
        TileStore& s = t.s;
        const int tid = threadIdx.x, part = tid & 15;
#pragma unroll
        for (int i = 0; i < Tiles::PER; i++) {
            const int u = (tid >> 4) + THREADS / 16 * i;
            if (keys) widen16(t.kr[i], &s.kt[swz(u, 2 * part)], &s.kt[swz(u, 2 * part + 1)]);
            widen16(t.vr[i], &s.vt[swz(u, 2 * part)], &s.vt[swz(u, 2 * part + 1)]);
        }
        if (keys && tid < 32) s.ksc[tid] = t.sr;
        else if (tid >= 32 && tid < 64) s.vsc[tid - 32] = t.sr;
    }
    __device__ const uint4* keys() const { return store().kt; }
    __device__ const uint4* values() const { return store().vt; }
    __device__ float kscale(int u) const { return store().ksc[u]; }
    __device__ float vscale(int u) const { return store().vsc[u]; }
    __device__ const TileStore& store() const { return static_cast<const Tiles*>(this)->s; }
};

// The paged and whole bf16 loaders' two tile buffers: put waits for fetch's copies and makes that buffer current.
template <class Tiles>
struct Bf16Stage {
    __device__ void put(bool) {
        qmm_frag::wait<0>();
        static_cast<Tiles*>(this)->cur ^= 1;
    }
    __device__ const uint4* keys() const { return tile(); }
    __device__ const uint4* values() const { return tile() + Tiles::TILE; }
    __device__ float kscale(int) const { return 1.0f; }
    __device__ float vscale(int) const { return 1.0f; }
    // the current buffer's key tile
    __device__ const uint4* tile() const {
        const Tiles& t = *static_cast<const Tiles*>(this);
        return t.s.kt + t.cur * 2 * Tiles::TILE;
    }
};
