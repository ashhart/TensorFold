// g++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off -c zig/tests/hip/nemochonk/gdp_dsa_ref_host.cpp -o "$W/ref.o"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../../kernels/hip/nemochonk/gdp_common.hpp"
#include "../../../kernels/hip/nemochonk/dsa_common.hpp"

namespace {
using namespace tf::nc;
namespace g = tf::nc::gdp;
namespace d = tf::nc::dsa;

#define REQUIRE(test) do { if (!(test)) return __LINE__; } while (0)

// Independent BF16 tie-to-even for finite fixtures.
float bf_ref(double input) {
    float x = float(input);
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    uint32_t hi = bits >> 16, lo = bits & 65535;
    if (lo > 32768 || (lo == 32768 && (hi & 1))) ++hi;
    bits = hi << 16;
    std::memcpy(&x, &bits, 4);
    return x;
}

float wave(float x[32]) {
    for (unsigned step = 16; step != 0; step >>= 1)
        for (unsigned i = 0; i < step; ++i) x[i] += x[i + step];
    return x[0];
}

template <class F>
F dot(const F* x, const F* y, unsigned n, F s = 0) {
    for (unsigned i = 0; i < n; ++i) s = std::fma(x[i], y[i], s);
    return s;
}

float dot128(const float* x, const float* y) {
    float parts[32];
    for (unsigned i = 0; i < 32; ++i) parts[i] = g::dot4(x + i * 4, y + i * 4);
    return wave(parts);
}

float sample(unsigned i) {
    uint32_t x = i * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u;
    return (int((x ^ (x >> 22)) & 511) - 256) / 256.f;
}

extern "C" int tf_nc_ref_conv() {
    const bf weights[] = {pack(0.25f), pack(-0.5f), pack(0.75f), pack(1.25f)};
    const unsigned parent[] = {0, 0, 0, 1, 2};
    const uint64_t accepted = 0x420;
    for (size_t c = 0; c < g::channels; ++c) {
        const size_t h = 23;
        const size_t col = c < 128 ? h * 128 + c : c < 512 ? 3072 + h * 384 + c - 128 : 12288 + h * 192 + c - 512;
        REQUIRE(g::column(h, c) == col);
        g::Window base{{pack(sample(c)), pack(sample(c + 10)), pack(sample(c + 20))}};
        const auto initial = base;
        g::Window saved[5];
        bf log[5];
        float acts[5];
        for (unsigned r = 0; r < 5; ++r) {
            auto current = r == 0 ? base : saved[parent[r]];
            log[r] = pack(sample(unsigned(704 * (r + 1) + c)));
            const double x = unpack(current.x[0]) * 0.25 - unpack(current.x[1]) * 0.5
                           + unpack(current.x[2]) * 0.75 + unpack(log[r]) * 1.25;
            acts[r] = current.apply(weights, log[r]);
            REQUIRE(acts[r] == bf_ref(x / (1 + std::exp(-x))));
            saved[r] = current;
        }
        REQUIRE(std::memcmp(&base, &initial, sizeof(base)) == 0);
        auto cold = initial;
        for (unsigned j = 0; j < 3; ++j) {
            const unsigned r = g::nibble(accepted, j);
            REQUIRE(r == 2 * j);
            base.push(log[r]);
            REQUIRE(cold.apply(weights, log[r]) == acts[r]);
        }
        REQUIRE(std::memcmp(&base, &cold, sizeof(base)) == 0);
        REQUIRE(std::memcmp(&base, &saved[4], sizeof(base)) == 0);
        REQUIRE(base.apply(weights, pack(0.25f)) == cold.apply(weights, pack(0.25f)));
    }
    REQUIRE(g::log_decay(21.f, 1.f, 0.f) == -22.f);
    for (float x : {-20.f, -3.25f, 0.f, 19.5f, 20.f, 21.f}) {
        const double softplus = x <= 20.f ? std::log1p(std::exp(double(x))) : x;
        REQUIRE(std::abs(g::log_decay(x - 0.25f, 0.25f, -2.f) + std::exp(-2.) * softplus) < 3e-7);
    }
    REQUIRE(g::norm_scale(0.f, 1.f) == 1.f / std::sqrt(1e-6f));
    REQUIRE(std::abs(g::norm_scale(1e-6f, g::q_scale) - 1. / std::sqrt(128. * 2e-6)) < 1e-5);
    return 0;
}

constexpr int K = 128, V = 64, C = 64, R = 21;

template <class F>
struct State {
    F s[V][K], out[R][V];
};

struct Panel {
    float k[C][K], v[C][V], q[R][K], beta[C], lg[C];
    int tokens;

    void fill(unsigned first, unsigned count) {
        *this = {};
        tokens = int(count);
        for (int r = 0; r < tokens; ++r) {
            const unsigned seed = (first + r + 1) * 1024;
            const float a = -2.f + sample(seed + 903), x = sample(seed + 904);
            lg[3 * r] = g::log_decay(x, 0.25f, a);
            for (int m = 0; m < 4; ++m) {
                const int t = 3 * r + m;
                float* z = m == 3 ? q[r] : k[t];
                for (int i = 0; i < K; ++i) z[i] = bf_ref(sample(seed + m * K + i));
                const float f = g::norm_scale(dot128(z, z), m == 3 ? g::q_scale : 1.f);
                for (int i = 0; i < K; ++i) z[i] *= f;
                if (m == 3) break;
                beta[t] = logistic(sample(seed + 905 + m));
                for (int j = 0; j < V; ++j) v[t][j] = bf_ref(sample(seed + 512 + m * V + j) / 2);
            }
        }
    }
};

// The oracle applies three actual rank-one updates, not a matrix inverse or delta replay.
void serial64(State<double>& ref, const Panel& p) {
    for (int t = 0; t < 3 * p.tokens; ++t) {
        for (int j = 0; j < V; ++j) {
            double* row = ref.s[j];
            double memory = 0;
            for (int i = 0; i < K; ++i) {
                row[i] *= std::exp(double(p.lg[t]));
                memory += row[i] * p.k[t][i];
            }
            const double u = p.beta[t] * (p.v[t][j] - memory);
            double result = 0;
            for (int i = 0; i < K; ++i) {
                row[i] += u * p.k[t][i];
                result += row[i] * p.q[t / 3][i];
            }
            if (t % 3 == 2) ref.out[t / 3][j] = result;
        }
    }
}

bool decode(State<float>& st, const Panel& p) {
    State<float> replay = st;
    float log[C][V];
    for (int t = 0; t < 3 * p.tokens; ++t) {
        for (int j = 0; j < V; ++j) {
            float* row = st.s[j];
            if (t % 3 == 0) for (int i = 0; i < K; ++i) row[i] *= std::exp(p.lg[t]);
            log[t][j] = (p.v[t][j] - dot128(row, p.k[t])) * p.beta[t];
            for (int i = 0; i < K; i += 4) g::update4(row + i, p.k[t] + i, log[t][j]);
            if (t % 3 == 2) st.out[t / 3][j] = dot128(row, p.q[t / 3]);
        }
    }
    for (int t = 0; t < 3 * p.tokens; ++t)
        for (int j = 0; j < V; ++j)
            for (int i = 0; i < K; ++i) {
                float& x = replay.s[j][i];
                if (t % 3 == 0) x *= std::exp(p.lg[t]);
                x = std::fma(log[t][j], p.k[t][i], x);
            }
    return std::memcmp(replay.s, st.s, sizeof(st.s)) == 0;
}

template <unsigned N, class F>
void combine(g::Lower<F>& l) {
    for (unsigned pair = 0; pair < 32 / N; ++pair) {
        for (unsigned i = 0; i < N; ++i)
            for (unsigned j = 0; j < N; ++j) l.template right<N>(pair, i, j);
        for (unsigned i = 0; i < N; ++i)
            for (unsigned j = 0; j < N; ++j) l.template left<N>(pair, i, j);
    }
}

// Double evaluates the WY identity. Float inserts the kernel's BF16 scratch boundaries.
template <class F>
void wy(State<F>& h, const Panel& p) {
    auto cut = [](F x) -> F { return sizeof(F) == 4 ? bf_ref(x) : x; };
    g::Lower<F> l{};
    F k[C][K], q[R][K], gp[C], t[C][C], net[V][C], kd[K][C], mask[R][C]{};
    for (int r = 0; r < R; ++r)
        for (int i = 0; i < K; ++i) q[r][i] = cut(p.q[r][i]);
    for (int a = 0; a < C; ++a) {
        gp[a] = p.lg[a] + (a ? gp[a - 1] : F(0));
        for (int i = 0; i < K; ++i) k[a][i] = cut(p.k[a][i]);
        l.a[a][a] = 1;
        for (int b = 0; b < a; ++b)
            l.a[a][b] = p.beta[a] * std::exp(gp[a] - gp[b]) * dot(k[a], k[b], K);
    }
    for (int base = 0; base < C; base += 16) {
        for (int i = 1; i < 16; ++i) {
            F vals[16];
            for (int j = 0; j < i; ++j) vals[j] = l.diagonal(base, i, j);
            for (int j = 0; j < i; ++j) l.a[base + i][base + j] = vals[j];
        }
    }
    combine<16>(l);
    combine<32>(l);
    for (int a = 0; a < C; ++a) {
        for (int b = 0; b < C; ++b) t[a][b] = cut(l.a[a][b]);
        for (int i = 0; i < K; ++i) kd[i][a] = cut(k[a][i] * std::exp(gp[C - 1] - gp[a]));
    }
    for (int r = 0; r < p.tokens; ++r) {
        const int end = 3 * r + 2;
        for (int b = 0; b <= end; ++b)
            mask[r][b] = cut(std::exp(gp[end] - gp[b]) * dot(q[r], k[b], K));
        for (int i = 0; i < K; ++i) q[r][i] = cut(q[r][i] * std::exp(gp[end]));
    }
    F w[C][K], scaled[C];
    for (int i = 0; i < K; ++i) {
        for (int a = 0; a < C; ++a) scaled[a] = cut(p.beta[a] * std::exp(gp[a]) * k[a][i]);
        for (int a = 0; a < C; ++a) w[a][i] = cut(dot(t[a], scaled, C));
    }
    for (int j = 0; j < V; ++j) {
        F state[K];
        for (int i = 0; i < K; ++i) state[i] = cut(h.s[j][i]);
        for (int a = 0; a < C; ++a) scaled[a] = cut(F(p.beta[a]) * p.v[a][j]);
        for (int a = 0; a < C; ++a)
            net[j][a] = cut(cut(dot(t[a], scaled, C)) - dot(w[a], state, K));
        for (int r = 0; r < p.tokens; ++r)
            h.out[r][j] = dot(mask[r], net[j], C, dot(q[r], state, K));
        for (int i = 0; i < K; ++i)
            h.s[j][i] = std::fma(std::exp(gp[C - 1]), h.s[j][i], dot(kd[i], net[j], C));
    }
}

extern "C" int tf_nc_ref_wy(unsigned rows) {
    State<double> ref{}, exact{};
    State<float> dec{}, panel{};
    for (int j = 0; j < V; ++j)
        for (int i = 0; i < K; ++i)
            ref.s[j][i] = exact.s[j][i] = dec.s[j][i] = panel.s[j][i] = sample(j * K + i) / 32;
    for (unsigned begin = 0; begin < rows; begin += R) {
        Panel p;
        p.fill(begin, std::min(unsigned(R), rows - begin));
        serial64(ref, p);
        REQUIRE(decode(dec, p));
        wy(exact, p);
        wy(panel, p);
        for (int j = 0; j < V; ++j) {
            for (int i = 0; i < K; ++i) {
                REQUIRE(std::abs(exact.s[j][i] - ref.s[j][i]) < 1e-12);
                REQUIRE(std::abs(dec.s[j][i] - ref.s[j][i]) < 2e-6);
                REQUIRE(std::abs(panel.s[j][i] - ref.s[j][i]) < 1.f / 512);
            }
            for (int r = 0; r < p.tokens; ++r) {
                REQUIRE(std::abs(exact.out[r][j] - ref.out[r][j]) < 1e-12);
                REQUIRE(std::abs(dec.out[r][j] - ref.out[r][j]) < 2e-7);
                REQUIRE(std::abs(panel.out[r][j] - ref.out[r][j]) < 1.f / 4096);
                const bf x = pack(sample(17 * r + j));
                const double gate = unpack(x) / (1 + std::exp(-double(unpack(x))));
                REQUIRE(std::abs(g::gated(dec.out[r][j], x) - bf_ref(dec.out[r][j]) * gate) < 1e-8);
            }
        }
    }
    return 0;
}

double reference8(unsigned code) {
    const int e = (code >> 3) & 15, f = code & 7;
    const double mag = std::ldexp(double(e == 0 ? f : 8 + f), std::max(e, 1) - 10);
    return code & 128 ? -mag : mag;
}

// Exercise the four-wave LayerNorm reduction at zero variance, near epsilon and across the full index width.
extern "C" int tf_nc_ref_index_norm() {
    for (float scale : {0.f, 0x1p-10f, 1.f, 32.f}) {
        float x[128], partial[4];
        double mean = 0, variance = 0;
        for (int i = 0; i < 128; ++i) {
            x[i] = bf_ref(sample(i + 73) * scale + (scale == 0 ? 2.f : 0.f));
            mean += x[i] / 128.;
        }
        for (float f : x) variance += (f - mean) * (f - mean) / 128.;
        auto reduce = [&](auto value) {
            for (int w = 0; w < 4; ++w) {
                float lanes[32];
                for (int l = 0; l < 32; ++l) lanes[l] = value(x[w * 32 + l]);
                partial[w] = wave(lanes);
            }
            return d::index_mean(partial);
        };
        const float mu = reduce([](float f) { return f; });
        const float var = reduce([mu](float f) { return (f - mu) * (f - mu); });
        REQUIRE(std::abs(mean - mu) < 1e-7);
        REQUIRE(std::abs(variance - var) <= 2e-7 * variance);
        for (int i = 0; i < 128; ++i) {
            const bf w = pack(1.f + sample(i)), b = pack(sample(i + 111));
            const double normalized = (x[i] - mean) / std::sqrt(variance + 1e-6);
            REQUIRE(d::index_norm(x[i] - mu, var, w, b) == bf_ref(normalized * unpack(w) + unpack(b)));
        }
    }
    return 0;
}

extern "C" int tf_nc_ref_fp8() {
    for (unsigned sign : {0u, 128u}) {
        for (unsigned i = 0; i <= 126; ++i) {
            const unsigned b = i | sign;
            const double x = reference8(b);
            REQUIRE(d::quantize(float(x)) == b);
            REQUIRE(d::decode_byte(b) == x);
            if (i == 126) continue;
            const float mid = float((x + reference8(b + 1)) * 0.5);
            REQUIRE(d::quantize(mid) == b + (b & 1u));
            REQUIRE(d::quantize(std::nextafter(mid, float(x))) == b);
            REQUIRE(d::quantize(std::nextafter(mid, float(reference8(b + 1)))) == b + 1);
        }
    }
    REQUIRE(d::quantize(1000.f) == 126 && d::quantize(-1000.f) == 254);
    REQUIRE(std::isnan(d::decode_byte(127)) && std::isnan(d::decode_byte(255)));
    REQUIRE(d::index_scale(0) == std::exp2(std::ceil(std::log2(1e-10 / 448))));
    REQUIRE(d::index_scale(7.f) == 1.f / 64 && d::index_scale(7.5f) == 1.f / 32);
    for (unsigned row = 0; row < 32; ++row) {
        float key[128], amax = 0;
        for (int i = 0; i < 128; ++i) {
            key[i] = sample(row * 257 + i) * 2;
            amax = std::max(amax, std::abs(key[i]));
        }
        const float sc = d::index_scale(amax);
        REQUIRE(sc == std::exp2(std::ceil(std::log2(double(amax) / 448))));
        d::IndexKey record{};
        record.scale = sc;
        for (int i = 0; i < 128; ++i) record.bytes[i] = d::quantize(key[i] / sc);
        float score = 0;
        double expected = 0;
        for (int h = 0; h < 4; ++h) {
            const bf weight = pack(sample(row + h + 18));
            double product = 0;
            float parts[32];
            for (int l = 0; l < 32; ++l) {
                float q[4], k[4];
                for (int i = 0; i < 4; ++i) {
                    const int col = 4 * l + i;
                    q[i] = sample(33 * row + h * 128 + col);
                    k[i] = d::decode_byte(record.bytes[col]) * sc;
                    product += q[i] * reference8(record.bytes[col]) * sc;
                }
                parts[l] = d::index_dot4(q, k);
            }
            score = d::weighted(score, unpack(weight) * d::weight_scale, wave(parts));
            expected += unpack(weight) * std::max(0., product) / std::sqrt(512.);
        }
        REQUIRE(std::abs(score - expected) < 3e-7);
    }
    return 0;
}

extern "C" int tf_nc_ref_topk(unsigned n) {
    const unsigned k = std::min(n, 2048u);
    REQUIRE(d::ordered(-INFINITY) < d::ordered(-1.f) && d::ordered(-1.f) < d::ordered(-0.f));
    REQUIRE(d::ordered(-0.f) < d::ordered(0.f) && d::ordered(0.f) < d::ordered(0x1p-149f));
    REQUIRE(d::ordered(0x1p-149f) < d::ordered(1.f) && d::ordered(1.f) < d::ordered(INFINITY));
    struct Key { float value; uint32_t id; };
    auto* all = static_cast<Key*>(std::malloc(sizeof(Key) * n));
    REQUIRE(all != nullptr);
    for (unsigned mode = 0; mode < 3; ++mode) {
        for (unsigned i = 0; i < n; ++i) {
            const float x = mode == 0 ? 0.f : mode == 1 ? sample(i) : sample(i) + sample(i + 73) * 0x1p-12f;
            all[i] = {x, i};
        }
        uint32_t selected[2048], written = 0;
        if (n <= k) {
            for (unsigned i = 0; i < n; ++i) selected[written++] = i;
        } else {
            d::Cut cut{0, k};
            for (unsigned pass = 0; pass < 4; ++pass) {
                uint32_t hist[256]{};
                for (unsigned stripe = 0; stripe < 64; ++stripe) {
                    const auto span = d::part(n, stripe, 64);
                    for (unsigned j = span.begin; j < span.end; ++j) {
                        const unsigned key = d::ordered(all[j].value);
                        if (cut.matches(key, pass)) ++hist[d::digit(key, pass)];
                    }
                }
                cut.select(hist, pass);
            }
            unsigned gt[64]{}, eq[64]{};
            for (unsigned s = 0; s < 64; ++s) {
                const auto p = d::part(n, s, 64);
                for (unsigned j = p.begin; j < p.end; ++j) {
                    const auto key = d::ordered(all[j].value);
                    gt[s] += key > cut.prefix;
                    eq[s] += key == cut.prefix;
                }
            }
            // Scatter stripes out of order. Prefixes and tie ranks come from absolute key order.
            for (int s = 63; s >= 0; --s) {
                const auto p = d::part(n, s, 64);
                unsigned above = 0, equal = 0;
                for (int i = 0; i < s; ++i) { above += gt[i]; equal += eq[i]; }
                for (unsigned j = p.begin; j < p.end; ++j) {
                    const auto key = d::ordered(all[j].value);
                    const unsigned pos = cut.offset(above, equal);
                    if (cut.take(key, equal)) {
                        REQUIRE(pos < k);
                        selected[pos] = j;
                        ++written;
                    }
                    above += key > cut.prefix;
                    equal += key == cut.prefix;
                }
            }
        }
        REQUIRE(written == k);
        std::partial_sort(all, all + k, all + n, [](Key a, Key b) {
            return a.value == b.value ? a.id < b.id : a.value > b.value;
        });
        std::sort(all, all + k, [](Key a, Key b) { return a.id < b.id; });
        for (unsigned i = 0; i < k; ++i) REQUIRE(selected[i] == all[i].id);
    }
    std::free(all);
    return 0;
}

extern "C" int tf_nc_ref_tree() {
    d::Row row{9, 2052, 0b100101u, 2047};
    REQUIRE(d::visible_count(row) == 2050);
    REQUIRE(d::key_at(row, 2046) == 2046);
    REQUIRE(d::key_at(row, 2047) == 2047);
    REQUIRE(d::key_at(row, 2048) == 2049);
    REQUIRE(d::key_at(row, 2049) == 2052);
    REQUIRE(!d::visible(row, 2048) && !d::visible(row, 2051));
    REQUIRE(d::visible(row, 2052) && d::visible(row, 1));
    row = {7, 1048575, 0x80000001u, 1048544};
    REQUIRE(d::key_at(row, 1048545) == 1048575);
    REQUIRE(d::entry(row, 1048576, row.pos) * 1024 == (uint64_t(8) << 30) - 1024);
    row.slot = 8191;
    REQUIRE(d::entry(row, 1048576, row.pos) == (uint64_t(1) << 33) - 1);
    REQUIRE(d::entry(row, 1048576, row.pos) * 132 == (uint64_t(132) << 33) - 132);
    REQUIRE(sizeof(d::IndexKey) == 132 && offsetof(d::IndexKey, scale) == 128);
    REQUIRE(d::entry(row, 1048576, row.pos) * sizeof(d::Bf16IndexKey) == (uint64_t(256) << 33) - 256);
    alignas(4) d::Bf16IndexKey keys[2]{};
    for (unsigned i = 0; i < d::ix_width; ++i) keys[1].values[i] = bf(0x3f80 + i);
    for (unsigned i = 0; i < 32; ++i) {
        float k[4];
        d::load_key(reinterpret_cast<const d::IndexKey*>(keys), 1, i, 2, k);
        for (unsigned j = 0; j < 4; ++j) REQUIRE(k[j] == 1.f + float(4 * i + j) / 128.f);
    }
    REQUIRE(sizeof(g::Segment) == 48 && sizeof(g::ChunkArgs) == 104);
    return 0;
}

extern "C" int tf_nc_ref_mqa(unsigned n) {
    constexpr int D = 256, P = 16;
    for (unsigned h = 0; h < 16; ++h) {
        float q[D], values[D], total[P][D]{}, direct[D]{};
        double scores[2048], peak = -INFINITY, sum = 0, want[D]{};
        d::Softmax stats[P]{}, full{};
        for (int i = 0; i < D; ++i) q[i] = sample(h * D + i) * (h == 15 ? 16.f : 1.f);
        for (unsigned j = 0; j < n; ++j) {
            double dot_ref = 0;
            float parts[32];
            for (int l = 0; l < 32; ++l) {
                float lane = 0;
                for (int x = l * 8; x < (l + 1) * 8; ++x) {
                    const float key = sample(j * 513 + x + 117);
                    values[x] = sample(j * 513 + x + 373);
                    dot_ref += double(q[x]) * key / std::sqrt(double(D));
                    lane = std::fma(q[x] * d::attn_scale, key, lane);
                }
                parts[l] = lane;
            }
            scores[j] = dot_ref;
            peak = std::max(peak, dot_ref);
            const unsigned s = j / ((n + P - 1) / P);
            const auto part = d::part(n, s, P);
            REQUIRE(j >= part.begin && j < part.end);
            const float score = wave(parts);
            const auto f = full.add(score), t = stats[s].add(score);
            for (int i = 0; i < D; ++i) {
                direct[i] = f.mix(direct[i], values[i]);
                total[s][i] = t.mix(total[s][i], values[i]);
            }
        }
        for (unsigned j = 0; j < n; ++j) {
            const double p = std::exp(scores[j] - peak);
            sum += p;
            for (int i = 0; i < D; ++i) want[i] += p * sample(j * 513 + i + 373);
        }
        float partial[P * (D + 2)], first[D];
        for (int run = 0; run < 2; ++run) {
            for (int a = 0; a < P; ++a) {
                const int s = run ? P - 1 - a : a;
                float* record = partial + size_t(s) * (D + 2);
                std::memcpy(record, total[s], sizeof(total[s]));
                record[D] = stats[s].m;
                record[D + 1] = stats[s].l;
            }
            for (int i = 0; i < D; ++i) {
                const float y = d::merge(partial, P, i);
                if (run == 0) first[i] = y;
                REQUIRE(std::memcmp(&y, &first[i], 4) == 0);
                REQUIRE(std::abs(y - want[i] / sum) < 5e-6);
                REQUIRE(std::abs(direct[i] / full.l - want[i] / sum) < 5e-6);
                REQUIRE(std::abs(unpack(pack(y)) - want[i] / sum) < 0x1p-9 + 5e-6);
            }
        }
    }
    return 0;
}
}  // namespace
