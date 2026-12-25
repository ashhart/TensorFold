kernel void clef_expert_gate(device const ushort *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                             device bfloat *y [[buffer(2)]], device const uint *picks [[buffer(3)]],
                             constant uint &start [[buffer(4)]],
                             uint2 pos [[thread_position_in_grid]]) {
    uint pair = pos.y, j = start*8 + pair, id = picks[j], col = pos.x;
    x += pair/8 * 2048;
    w += (id*1024+col)*2048;
    float g = expert_dot(x,w,2048);
    float up = expert_dot(x,w+512*2048,2048);
    y[pair*512+col] = bfloat(float(bfloat(g / (1.0f + clef_expf(-g)))) * up);
}

kernel void clef_expert_down(device const ushort *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                             device bfloat *y [[buffer(2)]], device const uint *picks [[buffer(3)]],
                             constant uint &start [[buffer(4)]],
                             uint2 pos [[thread_position_in_grid]]) {
    uint pair = pos.y, j = start*8 + pair, id = picks[j], col = pos.x;
    y[pair*2048+col] = bfloat(expert_dot(x+pair*512,w+(id*2048+col)*512,512));
}
kernel void clef_act(device const bfloat *x [[buffer(0)]], device const bfloat *up [[buffer(1)]],
                     device bfloat *y [[buffer(2)]], constant uint &kind [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    float a = float(x[i]) * (kind == 2 ? 1.0f : 0.25f);
    float den = 1.0f + clef_expf(-a);
    float gate = float(bfloat(kind == 1 ? 1.0f / den : a / den));
    y[i] = bfloat(gate * (kind == 2 ? float(up[i]) : kind == 1 ? 2.0f : 1.0f));
}

[[max_total_threads_per_threadgroup(128)]]
kernel void clef_linear(device const ushort *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                        device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]],
                        uint2 pos [[thread_position_in_grid]]) {
    uint k = p[0], col = pos.x, row = pos.y;
    out[row*p[1]+p[2]+col] = projection(x+row*k,w+col*k,k,0.0f);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void clef_head(device const ushort *x [[buffer(0)]], device const ushort *w [[buffer(1)]],
                      device const bfloat *bias [[buffer(2)]], device bfloat *out [[buffer(3)]],
                      constant uint *p [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    uint k = p[0], col = pos.x, row = pos.y;
    out[row*p[1]+col] = projection(x+row*k,w+col*k,k,float(bias[col]));
}
