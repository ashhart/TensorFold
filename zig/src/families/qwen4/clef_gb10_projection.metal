// GEMV split-K reduces adjacent pairs, then 128 lanes. The biased scorer adds its four partials in order.
inline float clef_split_mv(device const ushort *x, device const ushort *w, uint k, uint parts) {
    float sums[32] = {};
    for (uint p = 0; p < parts && p * 256 < k; ++p) {
        float lanes[32];
        for (uint i = 0; i < 32; ++i) {
            float q[4];
            for (uint j = 0; j < 4; ++j) {
                float a = 0, b = 0;
                for (uint d = p * 256 + j * 64 + i * 2; d < k; d += parts * 256) {
                    a += float(as_type<bfloat>(x[d])) * float(as_type<bfloat>(w[d]));
                    b += float(as_type<bfloat>(x[d+1])) * float(as_type<bfloat>(w[d+1]));
                }
                q[j] = a + b;
            }
            lanes[i] = (q[0] + q[2]) + (q[1] + q[3]);
        }
        for (uint gap = 16; gap; gap /= 2)
            for (uint i = 0; i < gap; ++i) lanes[i] += lanes[i+gap];
        sums[p] = lanes[0];
    }
    if (k == 1024) return ((sums[0] + sums[1]) + sums[2]) + sums[3];
    for (uint gap = 16; gap; gap /= 2)
        for (uint i = 0; i < gap; ++i) sums[i] += sums[i+gap];
    return sums[0];
}

// The long-record shared gate sums each lane's chunks before combining the lanes in index order.
inline float clef_chunked_mv(device const ushort *x, device const ushort *w, uint k, uint chunk) {
    float total = 0;
    for (uint lane = 0; lane < 16; ++lane) {
        float value = 0;
        for (uint base = 0; base < k; base += chunk) {
            float part = 0;
            for (uint j = base + lane; j < base + chunk; j += 16)
                part += float(as_type<bfloat>(x[j])) * float(as_type<bfloat>(w[j]));
            value += part;
        }
        total += value;
    }
    return total;
}

inline float clef_dot(device const ushort *x, device const ushort *w, uint k, uint chunk, uint mode, uint row, uint col, float init = 0.0f) {
    if (mode == 13) return clef_chunked_mv(x, w, k, chunk);
    if (mode == 12) return clef_split_mv(x, w, k, chunk);
    float total = init;
    if (mode >= 5) {
        uint i = mode == 7 ? (row >> 3) & 3 : mode == 8 ? ((row >> 3) & 1) | ((col >> 3) & 2) : mode == 9 ? (col >> 4) & 3 : 0;
        for (uint part = 0; part < chunk; ++part) {
            float a = 0, b = 0, c = 0;
            for (uint j = part * 64; j < k; j += chunk * 64) {
                a = step16(a, x+j, w+j);
                // Vision FC2 has K=4304. Its final 64-wide tile has only one group.
                if (j + 16 == k) break;
                if (mode == 5) {
                    a = step16(a, x+j+16, w+j+16);
                    a = step16(a, x+j+32, w+j+32);
                } else {
                    b = step16(b, x+j+16, w+j+16);
                    c = step16(c, x+j+32, w+j+32);
                }
                a = step16(a, x+j+48, w+j+48);
            }
            total += i == 1 ? (c+a)+b : i == 2 ? (b+c)+a : (a+b)+c;
        }
    } else {
        for (uint base = 0; base < k; base += chunk) {
            float acc = 0;
            for (uint j = base; j < min(k, base + chunk); j += 16) acc = step16(acc, x+j, w+j);
            total += (mode == 1 || mode == 3) ? float(bfloat(acc)) : acc;
            if (mode == 1 || mode == 4) total = float(bfloat(total));
        }
    }
    return total;
}

// Single-column and single-row GEMVs use FP32 lane reductions.
inline float clef_mv(device const ushort *x, device const ushort *w, uint k, uint lanes, bool contiguous) {
    float f[32] = {};
    for (uint j = 0; j < k / lanes; ++j) {
        for (uint i = 0; i < lanes; ++i) {
            uint d = contiguous ? i * (k / lanes) + j : j * lanes + i;
            f[i] += float(as_type<bfloat>(x[d])) * float(as_type<bfloat>(w[d]));
        }
    }
    for (uint gap = lanes/2; gap; gap /= 2)
        for (uint i = 0; i < gap; ++i) f[i] += f[i+gap];
    return f[0];
}

inline float expert_dot(device const ushort *x, device const ushort *w, uint n, uint row, uint col, uint k) {
    if (n == 1) return float(bfloat(clef_mv(x,w,k,k == 512 ? 32 : 16,k == 512)));
    uint mode = 0;
    if (k == 2048) {
        if (n >= 17 && n <= 80) mode = n <= 19 ? 7 : n <= 32 ? 6 : n <= 64 ? 8 : 7;
    } else if (n >= 17 && n <= 32) mode = n <= 21 ? 8 : 7;
    return float(bfloat(clef_dot(x,w,k,mode ? 1 : k,mode,row,col)));
}

inline bfloat projection(device const ushort *x, device const ushort *w, uint k, uint chunk, uint mode, uint row, uint col, float bias) {
    float dot = mode == 10 || mode == 11 ? clef_mv(x,w,k,chunk,mode == 11) :
                clef_dot(x,w,k,chunk,mode,row,col,mode == 4 ? bias : 0.0f);
    return bfloat(mode == 4 ? dot : dot + bias);
}
