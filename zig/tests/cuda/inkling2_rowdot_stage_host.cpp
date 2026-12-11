#include "inkling2/rowdot_stage.cuh"
#include <cstring>
#include <vector>

struct alignas(16) Word { uint16_t v[8]; };

extern "C" int rowdot_stage_loads() {
    for (int rows : {1, 16, 32, 128, 129, 159, 2048}) {
        for (int outs : {16, 24, 32, 33, 40, 384, 3072}) {
            const int cols = 384;
            std::vector<uint16_t> x(static_cast<size_t>(rows) * cols);
            std::vector<uint16_t> w(static_cast<size_t>(outs) * cols);
            for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<uint16_t>(i * 29 + 7);
            for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint16_t>(i * 31 + 19);
            const uint16_t *xd = x.data(), *wd = w.data();
            for (int r0 : {0, (rows - 1) / 32 * 32}) for (int j0 : {0, (outs - 1) / 16 * 16}) {
                Word next[256][2][2];
                uint16_t stage[48][128];
                for (int t = 0; t < 256; ++t) for (int s = 0; s < 2; ++s) for (int h = 0; h < 2; ++h)
                    next[t][s][h] = ink2_stage::load<Word>(xd, wd, rows, outs, cols, r0, j0, 0, t, s, h);
                for (int c0 = 0; c0 < cols; c0 += 128) {
                    bool seen[48][16] = {};
                    int live = 0;
                    for (int t = 0; t < 256; ++t) for (int s = 0; s < 2; ++s) {
                        const auto p = ink2_stage::piece(t, s);
                        if (p.row >= 48) continue;
                        ++live;
                        if (p.row < 0 || p.column < 0 || p.column + 32 >= 128) return 1;
                        if (p.column % 8 || p.column % 64 >= 32) return 1;
                        for (int h = 0; h < 2; ++h) {
                            const int c = p.column + 32 * h;
                            if (seen[p.row][c / 8]) return 2;
                            seen[p.row][c / 8] = true;
                            std::memcpy(&stage[p.row][c], next[t][s][h].v, 16);
                            const int c1 = c0 + 128;
                            next[t][s][h] = ink2_stage::load<Word>(xd, wd, rows, outs, cols, r0, j0, c1, t, s, h);
                        }
                    }
                    if (live != ink2_stage::live) return 5;
                    for (int r = 0; r < 48; ++r) for (int c = 0; c < 128; ++c) {
                        const bool weight = r >= 32;
                        const int source = weight ? j0 + r - 32 : r0 + r;
                        const uint16_t want = source >= (weight ? outs : rows) ? 0 :
                            (weight ? w : x)[static_cast<size_t>(source) * cols + c0 + c];
                        if (stage[r][c] != want) return 3;
                    }
                }
                const Word zero{};
                for (int t = 0; t < 256; ++t) for (int s = 0; s < 2; ++s) for (int h = 0; h < 2; ++h)
                    if (std::memcmp(&next[t][s][h], &zero, sizeof(Word))) return 4;
            }
        }
    }
    return 0;
}

extern "C" int rowdot_stage_empty() {
    const Word zero{};
    for (int t = 0; t < 256; ++t) for (int s = 0; s < 2; ++s) for (int h = 0; h < 2; ++h) {
        const auto empty = ink2_stage::load<Word>(nullptr, nullptr, 129, 384, 0, 0, 0, 0, t, s, h);
        const auto masked = ink2_stage::load<Word>(nullptr, nullptr, 0, 0, 128, 0, 0, 0, t, s, h);
        const auto unused = ink2_stage::piece(t, s).row >= 48
            ? ink2_stage::load<Word>(nullptr, nullptr, 1 << 20, 1 << 20, 128, 0, 0, 0, t, s, h) : zero;
        if (std::memcmp(&empty, &zero, sizeof(Word)) || std::memcmp(&masked, &zero, sizeof(Word)) ||
            std::memcmp(&unused, &zero, sizeof(Word))) return 1;
    }
    return 0;
}
