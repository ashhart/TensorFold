// Minimal reproduction of the supplied mixed-width input declaration diagnostic.
[[kernel]] void rows(device float* out [[buffer(0)]],
                    uint3 grid [[thread_position_in_grid]], uint2 group [[threadgroup_position_in_grid]]) {
    out[grid.x] = float(group.x);
}
