// Run the HIP row operators on the host. Model the shuffle trees and inspect WMMA input fragments directly.
#define __host__
#define __device__
#include "../../../kernels/hip/nemochonk/mxfp4_common.hpp"

using namespace tf::nc;

template <unsigned Width, class F>
static float reduce(F term) {
    float sums[Width];
    for (unsigned lane = 0; lane < Width; ++lane) sums[lane] = term(lane);
    for (unsigned i = 0; (1u << i) < Width; ++i) {
        const unsigned mask = xor_mask<Width>(i);
        for (unsigned lane = 0; lane < Width; ++lane)
            if ((lane & mask) == 0) sums[lane] += sums[lane | mask];
    }
    return sums[0];
}

extern "C" Bf16 nc_host_bf16(float x) { return bits(x); }

extern "C" float nc_host_decode(uint8_t code, uint8_t exponent, Bf16* out) {
    *out = scaled_bits(code, exponent);
    return e2m1(code) * e8m0(exponent);
}

extern "C" float nc_host_mx(const Bf16* x, const uint8_t* packed, const uint8_t* scales,
                             size_t n, size_t k, bool first) {
    const MxRow w = mx_row(packed, scales, n, k);
    if (first) return reduce<8>([&](unsigned lane) { return w.partial<8>(x, k, lane); });
    return reduce<32>([&](unsigned lane) { return w.partial<32>(x, k, lane); });
}

extern "C" void nc_host_tile(const uint8_t* packed, const uint8_t* scales, size_t n, size_t k,
                              size_t offset, Bf16* out) {
    const auto f = mx_row(packed, scales, n, k).fragment(offset);
    __builtin_memcpy(out, &f, sizeof(f));
}

extern "C" void nc_host_panel(const uint8_t* packed, uint8_t exponent, Bf16* out) {
    const Codes32 block = load<Codes32>(packed);
    const auto levels = mx_levels(exponent);
    for (unsigned j = 0; j < 4; ++j) {
        const auto w = level_pairs(block.v[j], levels);
        __builtin_memcpy(out + j * 8, &w, sizeof(w));
    }
}

extern "C" unsigned nc_host_panel_rows(const XpTile* tiles, size_t count, size_t t, size_t pairs) {
    return panel_rows(tiles, count, t, pairs);
}

template <unsigned Width, unsigned K>
static void mx_pair(MxRow w, const Bf16* x, float* out) {
    const Bf16* inputs[] = {x, x + K};
    float acc[Width][2]{};
    for (unsigned lane = 0; lane < Width; ++lane) w.batch<Width, K>(inputs, lane, acc[lane]);
    for (unsigned i = 0; i < 2; ++i)
        out[i] = reduce<Width>([&](unsigned lane) { return acc[lane][i]; });
}

extern "C" void nc_host_mx_pair(const Bf16* x, const uint8_t* packed, const uint8_t* scales,
                                 bool first, float* out) {
    if (first) mx_pair<8, 768>({packed, scales}, x, out);
    else mx_pair<32, 4096>({packed, scales}, x, out);
}

extern "C" unsigned nc_host_group(const uint32_t* ids, unsigned pairs, unsigned p, uint32_t* out) {
    DecodeGroup group{p};
    for (unsigned base = 0; base < pairs; base += 32) {
        uint32_t mask = 0;
        for (unsigned lane = 0; lane < 32 && base + lane < pairs; ++lane)
            if (ids[base + lane] == ids[p]) mask |= 1u << lane;
        if (group.visit(base, mask)) break;
    }
    for (unsigned i = 0; i < group.count; ++i) out[i] = group.at(i);
    return group.count;
}

extern "C" float nc_host_dense(const Bf16* x, const Bf16* w, const uint32_t* lut, size_t n, size_t k) {
    const DenseRow row = dense_row(w, lut, n, k);
    if (k <= 768) return reduce<8>([&](unsigned lane) { return row.partial<8>(x, k, lane); });
    return reduce<32>([&](unsigned lane) { return row.partial<32>(x, k, lane); });
}

template <unsigned Width, unsigned Rows>
static void batch(const Bf16* x, const Bf16* w, float* result, size_t k, size_t stride, unsigned count) {
    const DenseRow weight{w};
    float sums[Width][Rows]{};
    for (unsigned lane = 0; lane < Width; ++lane)
        weight.batch<Width>(x, k, lane, stride, count, sums[lane]);
    for (unsigned i = 0; i < count; ++i)
        result[i] = reduce<Width>([&](unsigned lane) { return sums[lane][i]; });
}

template <unsigned Width>
static void dense_rows(const Bf16* x, const Bf16* w, float* result, size_t k, size_t stride, unsigned count) {
    if (count == 1) return batch<Width, 1>(x, w, result, k, stride, count);
    if (count == 2) return batch<Width, 2>(x, w, result, k, stride, count);
    if (count <= 4) return batch<Width, 4>(x, w, result, k, stride, count);
    if (count <= 8) return batch<Width, 8>(x, w, result, k, stride, count);
    batch<Width, 16>(x, w, result, k, stride, count);
}

extern "C" void nc_host_dense_rows(const Bf16* x, const Bf16* w, float* result, size_t k, size_t stride, size_t rows) {
    if (k <= 768) dense_rows<8>(x, w, result, k, stride, unsigned(rows));
    else dense_rows<32>(x, w, result, k, stride, unsigned(rows));
}

extern "C" Bf16 nc_host_relu(float x, float scale) {
    Bf16 out;
    store(&out, x, scale);
    return out;
}

extern "C" float nc_host_relu_f32(float x, float scale) {
    float out;
    store(&out, x, scale);
    return out;
}

extern "C" Bf16 nc_host_swiglu(Bf16 gate, Bf16 up) { return swiglu(gate, up); }

extern "C" void nc_host_route(const float* logits, const float* bias, uint32_t* ids, float* weights, RouteArgs a) {
    RouterLane lanes[32];
    for (unsigned i = 0; i < 32; ++i) lanes[i].init(logits, bias, i, a);
    float sum = 0.0f;
    for (unsigned rank = 0; rank < a.topk; ++rank) {
        Pick winner = no_pick();
        for (unsigned i = 0; i < 32; ++i) winner = better(winner, lanes[i].best(i, a.experts));
        lanes[winner.id & 31].remove(winner.id);
        ids[rank] = winner.id;
        weights[rank] = winner.score;
        sum += winner.score;
    }
    for (unsigned rank = 0; rank < a.topk; ++rank) weights[rank] *= route_factor(sum, a.routed_scale);
}

extern "C" size_t nc_host_gather(const Bf16* x, const uint32_t* ids, uint32_t* where, Bf16* sorted,
                                 XpTile* tiles, size_t rows, size_t topk, size_t k) {
    const size_t pairs = rows * topk;
    size_t histogram[experts]{};
    for (size_t p = 0; p < pairs; ++p) {
        if (ids[p] < experts) ++histogram[ids[p]];
        else where[p] = nowhere;
    }
    size_t pos = 0, index = 0;
    for (unsigned e = 0; e < experts; ++e) {
        if (!histogram[e]) continue;
        index = emit_tiles(tiles, index, e, pos, histogram[e]);
        for (size_t base = 0; base < pairs; base += 32) {
            uint32_t active = 0;
            for (size_t i = 0; i < 32 && base + i < pairs; ++i)
                if (ids[base + i] == e) active |= 1u << i;
            const size_t start = pos;
            for (size_t lane = 0; lane < 32; ++lane)
                pos = gather_wave(x, where, sorted, topk, k, active, base, lane, start);
        }
    }
    return index;
}

extern "C" void nc_host_combine(const Bf16* xout, const uint32_t* where, const float* weights,
                                 Bf16* out, size_t r, size_t width, size_t topk) {
    for (size_t d = 0; d < width; ++d)
        out[d] = combine(xout, where, weights, r * topk, topk, width, d);
}

template <unsigned Pack>
static void normalize(const Bf16* x, const Bf16* w, Bf16* out, size_t dim, float eps) {
    float total = 0;
    for (unsigned wave = 0; wave < 8; ++wave) {
        total += reduce<32>([&](unsigned lane) {
            return variance_part<Pack>(x, dim, wave * 32 + lane);
        });
    }
    const float inv = rms_inverse(total, dim, eps);
    for (size_t d = 0; d < dim; ++d) out[d] = normalize_one(x[d], inv, w[d]);
}

extern "C" void nc_host_rms(const Bf16* x, const Bf16* w, Bf16* out, size_t dim, float eps) {
    normalize<4>(x, w, out, dim, eps);
}

extern "C" void nc_host_wide(Bf16* streams, const Bf16* update, const Bf16* extra, const Bf16* w1,
                              Bf16* y1, const Bf16* w2, Bf16* y2, WideFastArgs a) {
    for (size_t r = 0; r < a.rows; ++r) {
        const size_t base = r * a.D;
        float s1[256]{}, s2[256]{};
        for (unsigned t = 0; t < 256; ++t) {
            if (update) mix_part<true>(streams, update, extra, y1, y2, base, t, a, s1[t], s2[t]);
            else mix_part<false>(streams, nullptr, nullptr, y1, y2, base, t, a, s1[t], s2[t]);
        }
        auto finish = [&](const float* ss, const Bf16* w, Bf16* y) {
            float total = 0;
            for (unsigned wave = 0; wave < 8; ++wave)
                total += reduce<32>([&](unsigned lane) { return ss[wave * 32 + lane]; });
            const float inv = rms_inverse(total, a.D, a.eps);
            for (size_t d = 0; d < a.D; ++d) y[base + d] = normalize_one(y[base + d], inv, w[d]);
        };
        finish(s1, w1, y1);
        if (a.flags & 2) finish(s2, w2, y2);
    }
}
