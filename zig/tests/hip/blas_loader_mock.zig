//! CPU-only BLAS exports. Only handle and plan setup/cleanup are called by the test.
const P = ?*anyopaque;
const Result = extern struct {
    data: [16]u8,
    max_workspace: usize,
    workspace: usize,
    state: c_int,
    waves: f32,
    reserved: [4]c_int,
};

extern fn tfHipBlasFixtureValue() c_int;
var handle: u8 = 0;

fn create(out: *P) callconv(.c) c_int {
    out.* = &handle;
    return if (tfHipBlasFixtureValue() == 42) 0 else 1;
}

fn destroy(_: P) callconv(.c) c_int {
    return 0;
}

export fn rocblas_set_stream(_: P, _: P) c_int {
    return 0;
}

export fn hipblasLtMatmulDescCreate(out: *P, _: c_int, _: c_int) c_int {
    return create(out);
}

export fn hipblasLtMatmulDescSetAttribute(_: P, _: c_int, _: ?*const anyopaque, _: usize) c_int {
    return 0;
}

export fn hipblasLtMatrixLayoutCreate(out: *P, _: c_int, _: u64, _: u64, _: i64) c_int {
    return create(out);
}

export fn hipblasLtMatmulAlgoGetHeuristic(_: P, _: P, _: P, _: P, _: P, _: P, _: P, _: c_int, result: *Result, count: *c_int) c_int {
    result.* = .{ .data = @splat(0), .max_workspace = 0, .workspace = 0, .state = 0, .waves = 0, .reserved = @splat(0) };
    count.* = 1;
    return 0;
}

fn unusedProduct() callconv(.c) c_int {
    return 1;
}

comptime {
    @export(&create, .{ .name = "rocblas_create_handle" });
    @export(&create, .{ .name = "hipblasLtCreate" });
    @export(&create, .{ .name = "hipblasLtMatmulPreferenceCreate" });
    @export(&destroy, .{ .name = "rocblas_destroy_handle" });
    @export(&destroy, .{ .name = "hipblasLtDestroy" });
    @export(&destroy, .{ .name = "hipblasLtMatmulDescDestroy" });
    @export(&destroy, .{ .name = "hipblasLtMatrixLayoutDestroy" });
    @export(&destroy, .{ .name = "hipblasLtMatmulPreferenceDestroy" });
    @export(&hipblasLtMatmulDescSetAttribute, .{ .name = "hipblasLtMatrixLayoutSetAttribute" });
    @export(&unusedProduct, .{ .name = "rocblas_gemm_ex" });
    if (@import("variant").complete) {
        @export(&unusedProduct, .{ .name = "rocblas_gemm_strided_batched_ex" });
        @export(&unusedProduct, .{ .name = "hipblasLtMatmul" });
    }
}
