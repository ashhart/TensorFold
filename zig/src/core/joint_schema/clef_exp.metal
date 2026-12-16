#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Shared with exp.zig. Each 1/64 interval of GB10 EX2 uses a quadratic scaled by 4, 2 and 4.
constant int clef_ex2_coeff[64][3] = {
    {182200, 91346, 494}, {549566, 92341, 501}, {920935, 93346, 506}, {1296347, 94363, 511},
    {1675847, 95390, 518}, {2059481, 96429, 521}, {2447290, 97479, 527}, {2839324, 98540, 532},
    {3235624, 99613, 541}, {3636242, 100698, 546}, {4041222, 101795, 551}, {4450611, 102903, 559},
    {4864460, 104024, 564}, {5282815, 105156, 568}, {5705723, 106301, 577}, {6133239, 107459, 583},
    {6565409, 108629, 589}, {7002285, 109812, 596}, {7443920, 111008, 600}, {7890362, 112217, 609},
    {8341666, 113439, 615}, {8797885, 114674, 622}, {9259072, 115923, 627}, {9725281, 117185, 633},
    {10196565, 118461, 641}, {10672983, 119751, 647}, {11154587, 121055, 655}, {11641438, 122373, 661},
    {12133587, 123706, 670}, {12631097, 125053, 677}, {13134023, 126414, 686}, {13642429, 127791, 691},
    {14156369, 129183, 699}, {14675907, 130589, 705}, {15201099, 132011, 715}, {15732013, 133449, 721},
    {16268706, 134902, 730}, {16811244, 136371, 739}, {17359690, 137856, 748}, {17914110, 139357, 753},
    {18474565, 140875, 763}, {19041122, 142409, 773}, {19613852, 143959, 779}, {20192817, 145527, 787},
    {20778086, 147112, 796}, {21369727, 148714, 806}, {21967813, 150333, 813}, {22572410, 151970, 822},
    {23183591, 153625, 833}, {23801427, 155298, 842}, {24425993, 156989, 849}, {25057359, 158698, 858},
    {25695597, 160426, 870}, {26340790, 162173, 877}, {26993005, 163939, 887}, {27652324, 165724, 896},
    {28318820, 167529, 909}, {28992576, 169353, 917}, {29673670, 171197, 925}, {30362177, 173062, 938},
    {31058185, 174946, 946}, {31761768, 176851, 959}, {32473015, 178777, 969}, {33192007, 180724, 980},
};

inline float clef_ex2(float x) {
    if (x >= 128.0f) return as_type<float>(0x7f800000u);
    if (x < -150.0f) return 0.0f;
    if (x != x) return x;
    bool subnormal = x < -126.0f;
    if (subnormal) x *= 0.5f;
    int scaled = int(x * 8388608.0f);
    int fixed = scaled - int(scaled < 0 && (scaled & 8388607) != 0);
    int h = (fixed >> 17) & 63;
    int t = (fixed & 131071) - 65536;
    // The SFU omits low partial products in the square of its signed fixed-point residual.
    int sq = (t >> 9) * (t >> 9);
    for (int d = 2; d <= 8; ++d) sq += 2 * ((t >> d) & 1) * (t >> (18 - d));
    int z = 2 * (sq - ((t >> 9) & 1) - ((t >> 1) & 1)) - (t & 1);
    int a = clef_ex2_coeff[h][0], b = clef_ex2_coeff[h][1], c = clef_ex2_coeff[h][2];
    // Split the linear term at bit 8 so that the full 17-bit rounding step fits in 32-bit math.
    int low = (a & 3) * 32768 + b * (t & 255) + c * z + 57224;
    int mant = (a >> 2) + ((b * (t >> 8) + (low >> 8)) >> 9);
    int exp_field = (fixed >> 23) + 127;
    float value = as_type<float>(uint((exp_field << 23) + mant));
    return subnormal ? value * value : value;
}

inline float clef_expf(float x) {
    if (!isfinite(x)) return x < 0.0f ? 0.0f : x;
    float y = saturate(fma(x, as_type<float>(0x3bbb989du), 0.5f));
    // Preserve round-down of the exact product, including values just below an integer.
    float e = floor(y * 252.0f);
    e -= 126.0f + float(fma(y, 252.0f, -e) < 0.0f);
    float z = fma(x, as_type<float>(0x32a57060u), fma(x, as_type<float>(0x3fb8aa3bu), -e));
    return clef_ex2(z) * as_type<float>(uint(int(e) + 127) << 23);
}
