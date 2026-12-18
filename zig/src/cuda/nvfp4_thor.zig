//! Thor prompt gate/up on one stream, using one expanded weight matrix for both GEMMs.
const std = @import("std");
const sys = @import("sys");
const lt = @import("cublaslt.zig");
const graph = @import("graph.zig");
const launch = @import("launch.zig");
const qmmf = @import("qmmf.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const Buffer = @import("memory.zig").DeviceBuffer;

pub const flag = "TF_QWEN35_CUDA_THOR_W4A16";
pub const rows = 4096;
pub const output = 17408;
pub const input = 5120;
pub const symbol = "tf_prompt_thor_nvfp4_bf16";
const weight_bytes = output * input * 2;
const workspace_limit = 32 << 20;

pub fn requested(capability: u32, sms: usize, width: usize, hidden: usize, scratch_rows: usize) !bool {
    return try sys.environment.read(bool, flag, false) and capacity(capability, sms, width, hidden, scratch_rows);
}

fn capacity(capability: u32, sms: usize, width: usize, hidden: usize, scratch_rows: usize) bool {
    return capability == 110 and sms == 20 and width == output and hidden == input and scratch_rows >= rows;
}

fn eligible(w: qmmf.Weight) bool {
    return w.mode == .fp4 and w.n == output and w.npad == output and w.k == input;
}

pub const Plan = struct {
    gpa: std.mem.Allocator,
    stream: Stream,
    library: lt.Library,
    gemm: lt.Gemm,
    unpack: Function,
    weights: Buffer,
    workspace: Buffer,

    pub fn init(gpa: std.mem.Allocator, module: *const Module, stream: Stream) !*Plan {
        const plan = try gpa.create(Plan);
        errdefer gpa.destroy(plan);
        plan.gpa = gpa;
        plan.stream = stream;
        plan.unpack = try module.function(symbol);
        plan.library = try lt.Library.open();
        errdefer plan.library.close();
        const handle = try lt.createHandle(&plan.library);
        errdefer _ = plan.library.api.cublasLtDestroy(handle);
        plan.gemm = try lt.Gemm.init(&plan.library, handle, .{
            .ta = .t,
            .m = output,
            .n = rows,
            .k = input,
            .a = .bf16,
            .b = .bf16,
            .c = .bf16,
            .lda = input,
            .ldb = input,
            .ldc = output,
        }, workspace_limit);
        errdefer plan.gemm.deinit();
        const api = plan.library.api;
        var split: c_int = 0;
        var reduction: c_int = 0;
        try plan.library.check(api.cublasLtMatmulAlgoConfigGetAttribute(&plan.gemm.algo, lt.algo_config_splitk, &split, @sizeOf(c_int), null), "get split K");
        try plan.library.check(api.cublasLtMatmulAlgoConfigGetAttribute(&plan.gemm.algo, lt.algo_config_reduction, &reduction, @sizeOf(c_int), null), "get reduction scheme");
        if (split > 1 or reduction != 0) return error.ThorW4A16SplitK;
        plan.weights = try Buffer.alloc(stream.d, weight_bytes);
        errdefer plan.weights.free();
        plan.workspace = try Buffer.alloc(stream.d, plan.gemm.workspace_need);
        return plan;
    }

    pub fn deinit(plan: *Plan) void {
        plan.stream.synchronize() catch {};
        plan.workspace.free();
        plan.weights.free();
        const handle = plan.gemm.handle;
        plan.gemm.deinit();
        _ = plan.library.api.cublasLtDestroy(handle);
        plan.library.close();
        plan.gpa.destroy(plan);
    }

    fn project(plan: *const Plan, w: qmmf.Weight, x: u64, y: u64) !void {
        var args: launch.Args = .{};
        args.add(w.codes);
        args.add(w.scales);
        args.add(plan.weights.ptr);
        args.add(w.n);
        args.add(w.k);
        try launch.launch(plan.unpack, .{
            .grid = .{ .x = (output * input / 2 + 255) / 256, .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
        }, plan.stream, &args);
        try plan.gemm.run(w.scale, plan.weights.ptr, x, 0, y, plan.workspace.ptr, plan.workspace.len, plan.stream.handle);
    }

    /// The caller owns the stream and the gate/up output rows. The second unpack follows the first GEMM.
    pub fn projectPair(plan: *const Plan, stream: Stream, m: usize, pair: [2]qmmf.Weight, x: u64, y: [2]u64) !bool {
        if (m != rows or !eligible(pair[0]) or !eligible(pair[1]) or stream.handle != plan.stream.handle or stream.d != plan.stream.d) return false;
        if (try graph.captureStatus(stream) != .none) return false;
        for (pair, y) |w, dest| try plan.project(w, x, dest);
        return true;
    }
};

test "Thor W4A16 admits one device class and one scratch geometry" {
    const t = std.testing;
    try t.expect(capacity(110, 20, output, input, rows));
    try t.expect(!capacity(121, 20, output, input, rows));
    try t.expect(!capacity(110, 21, output, input, rows));
    try t.expect(!capacity(110, 20, output + 128, input, rows));
    try t.expect(!capacity(110, 20, output, input, rows - 1));
    var w: qmmf.Weight = .{ .mode = .fp4, .codes = 0, .scales = 0, .n = output, .npad = output, .k = input };
    try t.expect(eligible(w));
    w.npad += 128;
    try t.expect(!eligible(w));
    w.npad = output;
    w.mode = .fp8;
    try t.expect(!eligible(w));
}
