//! Emit the actual Q4 preparation and projection bodies with all optional core primitives present.
const std = @import("std");
const M = @import("metal");
const B = @import("src/families/qwen4/metal_storage.zig").Backend(M);
const A = @import("src/families/qwen4/arena.zig").Arena(B);
const Top = struct {
    pub const contract = @import("core").bf16_topk;
};
const F = @import("src/families/qwen4/metal_dflash2_fast.zig").Fast(M, Top);
const Matrix = struct { weight: M.Buffer, scales: M.Buffer, biases: M.Buffer, params: @import("core").weight_only.Params };
export fn qwen4FastLoad(out: *F, backend: *B) void {
    out.* = F.load(std.heap.page_allocator, backend);
}
export fn qwen4FastPrepare(f: *F, matrix: *const Matrix, out: *?M.Buffer) bool {
    out.* = f.prepareQ4FromMlx8Head(matrix.*) catch return false;
    return true;
}
export fn qwen4FastProject(f: *F, matrix: *const Matrix, input: *const A.Tensor, arena: *A, out: *?A.Tensor) bool {
    out.* = f.projectQ4(matrix.*, input.*, arena, true) catch return false;
    return true;
}
export fn qwen4FastDrop(f: *F) void {
    f.deinit();
}
