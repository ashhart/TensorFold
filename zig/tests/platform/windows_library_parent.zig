extern fn dllChildValue() c_int;

export fn dllParentValue() c_int {
    return dllChildValue();
}
