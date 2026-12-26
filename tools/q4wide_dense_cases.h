#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cases {
using Byte = unsigned char;
using Word = unsigned short;
constexpr Word guard = 0xa5a5;
enum Pattern { normal, cancel, edges };

struct Data {
    TfWeightOnly p;
    int stride, offset;
    std::vector<Word> x;
    std::vector<Byte> w, s, b;

    static void put(Byte* dst, unsigned value, int bytes = 2) {
        for (int i = 0; i < bytes; ++i) dst[i] = Byte(value >> (8*i));
    }

    Data(TfWeightOnly params, int padding, Pattern mode, int misalign = 1, unsigned seed = 42)
        : p(params), stride(p.n + padding), offset(misalign), x(size_t(p.rows)*p.k + offset) {
        auto random = [&] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            return seed ^= seed << 5;
        };
        const size_t nk = size_t(p.n)*p.k;
        const int bits[] = {16,4,8,8,4,16};
        w.resize(nk*bits[p.format]/8 + offset);
        for (size_t i = offset; i < x.size(); ++i)
            x[i] = Word(0x3c00 + random()%1024 + (random() & 0x8000));
        for (size_t i = offset; i < w.size(); ++i) {
            if (bits[p.format] == 16) {
                put(&w[i], 0x3800 + random()%2048 + (random() & 0x8000));
                ++i;
            } else if (p.format == 3)
                w[i] = Byte(random()%96 + (random() & 128));
            else w[i] = Byte(random());
        }
        if (p.format == 4) {
            s.resize(nk/16 + offset);
            for (auto& v : s) v = Byte(1 + random()%96);
        } else if (p.format == 1 || p.format == 2) {
            const int bytes = p.scale_kind == 2 ? 4 : 2;
            s.resize(nk/p.group*bytes + offset);
            b.resize(s.size());
            const unsigned base[] = {0x3b80,0x1c00,0x3b800000};
            for (size_t i = offset; i < s.size(); i += bytes) {
                put(&s[i], base[p.scale_kind] + random()%256, bytes);
                put(&b[i], base[p.scale_kind] + random()%128 + (bytes == 4 ? 0x80000000u : 0x8000u), bytes);
            }
        }
        if (mode == cancel) {
            std::fill(x.begin(), x.end(), 0);
            x[offset] = 0x4c00;
            x[offset+1] = 0xcc00;
            x[offset+32] = 0x3f80;
            for (size_t i = offset; i < w.size(); i += 2) put(&w[i], 0x3f80);
        }
        if (mode == edges) {
            const Word values[] = {0,0x8000,1,0x8001,0x7f80,0xff80,0x7fc1,0x7f81,0x7f7f,0x0080};
            for (int i = 0; i < 10 && i < p.rows; ++i) x[offset+i*p.k+p.k-1] = values[i];
            if (p.format == 3) for (int i = 0; i < 256; ++i) w[offset+i] = Byte(i);
            if (p.format == 4) for (size_t i = offset; i < s.size(); ++i) s[i] = Byte(i-offset);
        }
    }

    void check(const std::vector<Word>& ref, const std::vector<Word>& got, const char* label) const {
        for (size_t i = 0; i < got.size(); ++i) {
            const size_t r = (i-1)/stride, c = (i-1)%stride;
            const Word want = r < size_t(p.rows) && c < size_t(p.n) ? ref[r*p.n+c] : guard;
            if (got[i] != want) {
                std::fprintf(stderr, "%s M%d N%d K%d fmt%d g%d meta%d [%zu,%zu] expected %04x got %04x\n",
                    label,p.rows,p.n,p.k,p.format,p.group,p.scale_kind,r,c,want,got[i]);
                std::exit(1);
            }
        }
    }
};

template<class Run>
void sweep(Run run) {
    run(Data({1,1,64,0,64,0,0,0,1}, 5, cancel), true);
    // Aligned production paths, including a complete 512-row raster.
    for (int n : {1,4,32,64}) {
        run(Data({128,n,192,0,64,0,0,0,1}, 5, cancel, 0), true);
        run(Data({128,n,192,0,64,0,0,0,1}, 7, edges, 0), false);
    }
    run(Data({512,128,192,0,64,0,0,0,1}, 9, normal, 0), false);
    run(Data({64,32,2048,0,64,0,0,0,1}, 12320, normal, 0), false);
    run(Data({65,4,8192,0,64,0,0,0,1}, 0, normal, 0), false);
    run(Data({128,64,64,0,64,0,0,0,1}, 0, normal, 0), false);
    run(Data({128,64,64,0,64,0,0,0,1}, 0, normal), false);
    Data ties({2,1,64,0,64,0,0,0,1}, 0, normal, 0);
    std::fill(ties.x.begin(),ties.x.end(),0);
    ties.x[0] = 0x3f80;
    ties.x[64] = 0x3f81;
    ties.x[32] = ties.x[96] = 0x3b80;
    for (int i = 0; i < 64; ++i) Data::put(&ties.w[2*i],0x3f80);
    run(ties,false);
    run(Data({513,32,2048,0,64,0,0,0,1}, 4160, normal, 0), false);
    run(Data({8192,1,65,3,64,0,0,0,0.0137f}, 0, normal), false);
    for (int m : {1,2,3,15,16,17,31,32,33,63,64,65,127,128,129,257}) {
        const int k = m == 1 ? 1 : m+64;
        run(Data({m, m%3 == 0 ? 33 : m%3 == 1 ? 7 : 31, k,0,64,0,0,0,1}, 9, normal), false);
    }
    for (int fmt : {1,2}) for (int group : {32,64,128}) for (int kind : {0,1,2})
        run(Data({35,35,3*group,fmt,group,kind,0,0,1}, 3, normal), false);
    for (int fmt : {0,3,4,5}) for (auto mode : {normal,edges})
        run(Data({129,35,fmt == 4 ? 144 : 161,fmt,64,0,0,0,0.0137f}, 7, mode), false);
}
}
