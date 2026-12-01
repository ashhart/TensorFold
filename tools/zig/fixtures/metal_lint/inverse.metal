// Minimal reproduction of the supplied undeclared indexed inverse diagnostic.
[[kernel]] void rows(device float* out [[buffer(0)]], uint row [[thread_position_in_grid]]) {
    out[row] = inverse[row];
}
