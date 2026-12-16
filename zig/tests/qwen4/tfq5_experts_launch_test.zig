//! Real native TFQ5 dispatch and the shared Flash Next pass defaults under an owned recording CUDA driver.
const std = @import("std");
const cuda = @import("cuda");
const family = @import("qwen4").family;
const T = std.testing;
const Experts = @typeInfo(@FieldType(family.cuda_gpu.Gpu(cuda), "experts")).optional.child;
const Tensor = family.arena.Arena(struct {
    pub const Buffer = cuda.DeviceBuffer;
}).Tensor;
const Symbol = enum(usize) { route = 1, mix, pair_gu, pair_down, gu, finish, down, plan };
const Call = struct { symbol: Symbol, flags: ?u32, gx: u32, gy: u32, bx: u32, sums: ?u64, act: ?u64 };
const Trace = struct {
    var calls: std.ArrayList(Call) = .empty;
    fn arg(comptime V: type, args: ?[*]?*anyopaque, i: usize) V {
        return @as(*const V, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        std.debug.assert(gz == 1 and by == 1 and bz == 1 and shared == 0);
        const symbol: Symbol = @fromBackingInt(@intCast(@intFromPtr(f)));
        const at: ?usize = switch (symbol) {
            .pair_gu, .gu => 17,
            .pair_down => 14,
            .finish => 15,
            .down => 16,
            else => null,
        };
        const sums: ?usize = switch (symbol) {
            .gu => 9,
            .finish => 3,
            else => null,
        };
        const act: ?usize = switch (symbol) {
            .finish => 4,
            .down => 5,
            else => null,
        };
        const call: Call = .{ .symbol = symbol, .flags = if (at) |i| arg(u32, args, i) else null, .gx = gx, .gy = gy, .bx = bx, .sums = if (sums) |i| arg(u64, args, i) else null, .act = if (act) |i| arg(u64, args, i) else null };
        calls.append(T.allocator, call) catch @panic("recording trace allocation failed");
        return 0;
    }
};
fn function(d: *const cuda.Driver, symbol: Symbol) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(@backingInt(symbol)) };
}
fn grouped(d: *const cuda.Driver) cuda.tfq5_prompt.Grouped {
    return .{ .gu = function(d, .gu), .finish = function(d, .finish), .down = function(d, .down), .gu_mma = undefined, .down_mma = undefined };
}
fn router(d: *const cuda.Driver) cuda.grouped.Router {
    const f = function(d, .plan);
    return .{ .plan_small = f, .plan_rows = f, .plan_rank = f, .plan_offsets = f, .plan_scatter = f, .plan_rank_rows = f, .plan_scatter_rows = f };
}
const plan: cuda.grouped.Plan = .{ .members = 0x10000, .items = 0x20000, .counts = 0x30000, .rank = 0x40000, .hist = 0x50000 };
fn config() family.Config {
    var c: family.Config = undefined;
    c.hidden = 2048;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    return c;
}
fn tensor(d: *const cuda.Driver, rows: usize, width: usize, kind: family.arena.Kind) Tensor {
    return placed(d, 0x100000, rows, width, kind);
}
fn placed(d: *const cuda.Driver, ptr: u64, rows: usize, width: usize, kind: family.arena.Kind) Tensor {
    const bytes = rows * width * kind.bytes();
    return .{ .buffer = .{ .d = d, .ptr = ptr, .len = bytes }, .offset = 0, .rows = rows, .width = width, .kind = kind, .allocation_bytes = bytes };
}
fn layer() cuda.tfq5.MoeLayer {
    return .{ .words = 1, .scales = 2, .su_sv = 3, .metas = 4, .lut_fp16 = 5, .dims = 2048, .inter = 512, .experts = 256 };
}
test "Qwen4 TFQ5 launch: one cutoff owns scratch and real native BF16 dispatch, including 16 rows" {
    Trace.calls = .empty;
    defer Trace.calls.deinit(T.allocator);
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.launch;
    const stream = cuda.Stream.borrowed(&d, null);
    const c = config();
    var owned: cuda.tfq5.OwnedMoeLayer = undefined;
    owned.layer = layer();
    var kernels: cuda.tfq5.Kernels = undefined;
    kernels.moe_gu = function(&d, .pair_gu);
    kernels.moe_down = function(&d, .pair_down);
    var e: Experts = .{ .a = T.allocator, .tables = undefined, .kernels = kernels, .route = function(&d, .route), .mix = function(&d, .mix) };
    try e.layers.append(T.allocator, owned);
    defer e.layers.deinit(T.allocator);
    const scratch = try Experts.scratchBytes(&c, 128);
    const layout = try family.cuda_safetensors_experts.planLayout(128, c.experts, cuda.grouped.small);
    e.prompt = .{ .kernels = grouped(&d), .module = undefined, .router = router(&d), .buffer = undefined, .plan = plan, .scratch = 0x8000000, .bytes = scratch - layout.total, .rows = 128 };
    try T.expectEqual(@as(usize, 0), try Experts.scratchBytes(&c, 0));
    for (1..129) |rows| {
        const bytes = try Experts.scratchBytes(&c, rows);
        if (rows < 32) try T.expectEqual(@as(usize, 0), bytes) else {
            const pl = try family.cuda_safetensors_experts.planLayout(rows, c.experts, cuda.grouped.small);
            try T.expectEqual(pl.total + rows * c.top_k * cuda.tfq5_prompt.sumFloats(512) * 4, bytes);
            try T.expectEqual(pl.total + rows * c.top_k * (cuda.tfq5_prompt.pairFloats(512) - 512) * 4, bytes);
        }
        Trace.calls.clearRetainingCapacity();
        const x = tensor(&d, rows, c.hidden, .bf16);
        const logits = tensor(&d, rows, c.experts, .bf16);
        const gate = tensor(&d, rows, 1, .bf16);
        const picks = tensor(&d, rows, c.top_k, .i32);
        const weights = tensor(&d, rows, c.top_k, .bf16);
        const acts = placed(&d, 0x900000, rows, c.top_k * c.intermediate, .bf16);
        const ey = tensor(&d, rows, c.top_k * c.hidden, .bf16);
        try e.forward(.{ .c = &c, .backend = .{ .stream = stream } }, 0, x, logits, gate, x, picks, weights, acts, ey, x);
        const want: []const Symbol = if (rows < 32) &.{ .route, .pair_gu, .pair_down, .mix } else &.{ .route, .plan, .gu, .finish, .down, .mix };
        try T.expectEqual(want.len, Trace.calls.items.len);
        for (Trace.calls.items, want) |call, symbol| {
            try T.expectEqual(symbol, call.symbol);
            if (call.flags) |flags| try T.expectEqual(@as(u32, 0), flags);
            if (symbol == .pair_gu or symbol == .pair_down or symbol == .finish) try T.expectEqual(@as(u32, @intCast(rows * c.top_k)), call.gy);
            if (symbol == .gu or symbol == .down) try T.expectEqual(@as(u32, @intCast(cuda.grouped.maxItems(rows * c.top_k, c.experts, 16))), call.gy);
            if (symbol == .gu) try T.expectEqual(@as(u32, 8), call.gx);
            if (symbol == .finish) try T.expectEqual(@as(u32, 32), call.bx);
            if (symbol == .gu or symbol == .finish) try T.expectEqual(@as(?u64, 0x8000000), call.sums);
            if (symbol == .finish or symbol == .down) try T.expectEqual(@as(?u64, 0x900000), call.act);
        }
    }
}
test "Qwen4 TFQ5 launch: Flash Next default keeps FP32 activation and output flags" {
    defer Trace.calls.deinit(T.allocator);
    Trace.calls = .empty;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.launch;
    const p: cuda.tfq5_prompt.Pass = .{ .x = 1, .x_stride = 2048, .picks = 2, .pick_stride = 9, .ey = 3, .out_slot_stride = 9, .rows = 65, .top_k = 8, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = true };
    try T.expect(p.act_f32);
    try cuda.tfq5_prompt.launch(grouped(&d), router(&d), plan, cuda.Stream.borrowed(&d, null), layer(), p, 0x8000000, p.rows * p.top_k * cuda.tfq5_prompt.pairFloats(512) * 4);
    try T.expectEqual(@as(usize, 4), Trace.calls.items.len);
    for (Trace.calls.items, [_]Symbol{ .plan, .gu, .finish, .down }) |call, symbol| {
        try T.expectEqual(symbol, call.symbol);
        if (call.flags) |flags| try T.expectEqual(@as(u32, 6), flags);
        if (call.act) |act| try T.expectEqual(@as(u64, 0x8000000 + 65 * 8 * 2 * 512 * 4), act);
    }
}
test "Qwen4 TFQ5 launch: caller activations chunk by the smaller of sums and activations, at one fixed address" {
    defer Trace.calls.deinit(T.allocator);
    Trace.calls = .empty;
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.launch;
    const sums_row = 8 * cuda.tfq5_prompt.sumFloats(512) * 4;
    const cases = [_]struct { sums: usize, act: usize, act_f32: bool, takes: []const u32 }{
        .{ .sums = 65, .act = 65, .act_f32 = false, .takes = &.{65} },
        .{ .sums = 20, .act = 65, .act_f32 = false, .takes = &.{ 20, 20, 20, 5 } },
        .{ .sums = 65, .act = 30, .act_f32 = false, .takes = &.{ 30, 30, 5 } },
        .{ .sums = 65, .act = 60, .act_f32 = true, .takes = &.{ 30, 30, 5 } },
    };
    for (cases) |k| {
        Trace.calls.clearRetainingCapacity();
        const act: cuda.tfq5_prompt.Act = .{ .addr = 0x900000, .bytes = k.act * 8 * 512 * 2 };
        const p: cuda.tfq5_prompt.Pass = .{ .x = 1, .x_stride = 2048, .picks = 2, .pick_stride = 8, .ey = 3, .out_slot_stride = 8, .rows = 65, .top_k = 8, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = false, .act_f32 = k.act_f32, .act = act };
        try T.expectEqual(k.takes[0], cuda.tfq5_prompt.splitRows(k.sums * sums_row, act, 8, 512, k.act_f32));
        try cuda.tfq5_prompt.launch(grouped(&d), router(&d), plan, cuda.Stream.borrowed(&d, null), layer(), p, 0x8000000, k.sums * sums_row);
        try T.expectEqual(4 * k.takes.len, Trace.calls.items.len);
        for (k.takes, 0..) |take, i| {
            const chunk = Trace.calls.items[4 * i ..][0..4];
            for (chunk, [_]Symbol{ .plan, .gu, .finish, .down }) |call, symbol| try T.expectEqual(symbol, call.symbol);
            try T.expectEqual(@as(?u64, 0x8000000), chunk[1].sums);
            try T.expectEqual(@as(?u64, 0x8000000), chunk[2].sums);
            try T.expectEqual(@as(?u64, 0x900000), chunk[2].act);
            try T.expectEqual(@as(?u64, 0x900000), chunk[3].act);
            try T.expectEqual(take * 8, chunk[2].gy);
        }
    }
    const short: cuda.tfq5_prompt.Pass = .{ .x = 1, .x_stride = 2048, .picks = 2, .pick_stride = 8, .ey = 3, .out_slot_stride = 8, .rows = 65, .top_k = 8, .mode = .swiglu_plain, .in_f32 = false, .out_f32 = false, .act_f32 = false, .act = .{ .addr = 0x900000, .bytes = 8 * 512 * 2 - 1 } };
    try T.expectError(error.Tfq5ScratchNotReserved, cuda.tfq5_prompt.launch(grouped(&d), router(&d), plan, cuda.Stream.borrowed(&d, null), layer(), short, 0x8000000, 65 * sums_row));
}
