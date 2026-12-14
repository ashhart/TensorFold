//! TFQ3 prompt passes equal main's per-pair passes byte for byte: rotation, router, gate/up and down, 108 cases.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const contract = @import("contract_tfq3_prompt.zig");
const tf = cuda.tfq3;
const Prompt = tf.Prompt;
const Model = contract.Model;
const Bits = contract.Bits;
const Routing = contract.Routing;

const glm: Model = .{ .inter = 2048, .dims = 4096, .experts = 288, .top_k = 8 };
const flash_next: Model = .{ .inter = 640, .dims = 2560, .experts = 512, .top_k = 10 };
const inkling: Model = .{ .inter = 1152, .dims = 2304, .experts = 128, .top_k = 8 };
const small: Model = .{ .inter = 384, .dims = 256, .experts = 6, .top_k = 3 };

// `rank0`: TP2 rank 0, picks of the upper half of the experts are -1; `chunk`: the reserved scratch rows.
const Case = struct { m: Model, rows: usize, how: Routing, rank0: bool = false, chunk: usize = 2048 };
const cases = blk: {
    var out: []const Case = &.{};
    for ([_]usize{ 1, 17, 129, 257 }) |rows| for ([_]Routing{ .uniform, .skewed, .concentrated }) |how| {
        out = out ++ [_]Case{.{ .m = small, .rows = rows, .how = how }};
    };
    break :blk out ++ [_]Case{
        .{ .m = small, .rows = 257, .how = .skewed, .rank0 = true, .chunk = 64 },
        .{ .m = small, .rows = 257, .how = .uniform, .chunk = 17 },
        .{ .m = flash_next, .rows = 257, .how = .uniform },
        .{ .m = flash_next, .rows = 2048, .how = .skewed },
        .{ .m = flash_next, .rows = 513, .how = .skewed, .rank0 = true, .chunk = 512 },
        .{ .m = flash_next, .rows = 300, .how = .concentrated, .chunk = 64 },
        .{ .m = flash_next, .rows = 100, .how = .skewed, .chunk = 17 },
        .{ .m = inkling, .rows = 2048, .how = .skewed },
        .{ .m = inkling, .rows = 333, .how = .uniform, .rank0 = true, .chunk = 64 },
        .{ .m = inkling, .rows = 129, .how = .concentrated, .chunk = 17 },
        .{ .m = glm, .rows = 2048, .how = .skewed },
        .{ .m = glm, .rows = 2048, .how = .uniform, .rank0 = true },
        .{ .m = glm, .rows = 1025, .how = .uniform, .chunk = 512 },
        .{ .m = glm, .rows = 300, .how = .skewed, .chunk = 64 },
        .{ .m = glm, .rows = 77, .how = .concentrated, .chunk = 17 },
    };
};
const widths = [_]Bits{ .four, .three, .five, .mixed };

const Arms = struct { router: cuda.grouped.Router, current: Prompt.Kernels, planted: Prompt.Kernels };

/// Every case runs main's per-pair kernels, the prompt kernels and the planted reversed chain on the same inputs.
pub fn run(gpu: check.Gpu, k: *tf.Kernels, s: cuda.Stream) !void {
    var plan_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer plan_mod.unload();
    const arms: Arms = .{
        .router = try cuda.grouped.Router.resolve(plan_mod),
        .current = (try Prompt.Kernels.resolve(k.mod_moe)) orelse return error.Tfq3PromptUnavailable,
        .planted = .{
            .gate_up = try k.mod_moe.function("tf_tfq3_moe_prompt_gu_reversed"),
            .down = try k.mod_moe.function("tf_tfq3_moe_prompt_down_reversed"),
        },
    };
    try arms.planted.gate_up.allowDynamicShared(Prompt.gate_up_shared);
    try arms.planted.down.allowDynamicShared(Prompt.down_shared);
    // The widest scratch any case asks for: GLM's 2,048 rows.
    try k.reserve(2048 * glm.dims, 0, 2048 * glm.top_k * glm.inter);
    const tables = try contract.tables(gpu.gpa);
    defer gpu.gpa.free(tables);
    var dt = try cuda.DeviceBuffer.fromHost(gpu.d, tables);
    defer dt.free();
    var red: usize = 0;
    for (widths, 0..) |bits, w| for (cases, 0..) |c, i| {
        red += @intFromBool(try one(gpu, k, s, arms, dt.ptr, bits, c, 0x7f3 + w * 1000 + i));
    };
    const n = widths.len * cases.len;
    try check.expect(red == n, "tfq3 prompt bytes: the reversed chain is red in {d} of {d} cases", .{ red, n });
    check.pass("TFQ3 prompt bytes: {d} cases (3/4/5-bit and mixed, 4 models, 3 routings and TP2 rank 0, rows 1-2048, " ++
        "chunks 17-2048) equal main's per-pair passes in BF16 and FP32 slot rows and act_rot; reversed chain red in {d}/{d}", .{ n, red, n });
}

/// Returns whether the planted reversed chain changed the FP32 slot rows (or no member was routed).
fn one(gpu: check.Gpu, k: *tf.Kernels, s: cuda.Stream, arms: Arms, tables: u64, bits: Bits, c: Case, seed: u64) !bool {
    var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer arena.deinit();
    const temp = arena.allocator();
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const m = c.m;
    const stride = m.top_k + 1;
    const ex = try contract.experts(temp, rng, bits, m.dims, m.inter, m.experts);
    const x = try temp.alloc(u16, c.rows * m.dims);
    for (x) |*v| v.* = @truncate(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    const picks = try temp.alloc(i32, c.rows * stride);
    try contract.route(picks, c.rows, m, c.how, rng, temp);
    var routed = false;
    for (0..c.rows) |r| for (picks[r * stride ..][0..m.top_k]) |*p| {
        if (c.rank0 and p.* >= m.experts / 2) p.* = -1;
        routed = routed or p.* >= 0;
    };
    var bufs: [12]cuda.DeviceBuffer = undefined;
    var made: usize = 0;
    defer for (bufs[0..made]) |*b| b.free();
    const host = [_][]const u8{ std.mem.sliceAsBytes(ex.words), std.mem.sliceAsBytes(ex.scales), std.mem.sliceAsBytes(ex.metas), std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(picks) };
    for (host) |bytes| {
        bufs[made] = try cuda.DeviceBuffer.fromHost(gpu.d, bytes);
        made += 1;
    }
    const take = @min(c.rows, c.chunk);
    const pairs = take * stride;
    const ey_bytes = c.rows * stride * m.dims * 4;
    const items = cuda.grouped.maxItems(pairs, m.experts, Prompt.plan_tile);
    for ([_]usize{ ey_bytes, ey_bytes, pairs * 4, items * 12, 8, pairs * 4, (pairs + 1023) / 1024 * (m.experts + 1) * 4 }) |len| {
        bufs[made] = try cuda.DeviceBuffer.alloc(gpu.d, len);
        made += 1;
    }
    const want = bufs[5];
    const got = bufs[6];
    const layer: tf.MoeLayer = .{ .weights = bufs[0].ptr, .scales = bufs[1].ptr, .metas = bufs[2].ptr, .tables = tables, .experts = @intCast(m.experts), .dims = @intCast(m.dims), .inter = @intCast(m.inter) };
    const plan: cuda.grouped.Plan = .{ .members = bufs[7].ptr, .items = bufs[8].ptr, .counts = bufs[9].ptr, .rank = bufs[10].ptr, .hist = bufs[11].ptr };
    // Main's chunks are the scratch's rows, as tfq3.zig sizes them; the prompt pass gets the same scratch.
    var base = k.*;
    base.xrot_elems = take * m.dims;
    base.act_rot_elems = take * m.top_k * m.inter;
    const act = k.act_rot.?.ptr;
    const sc: Prompt.Scratch = .{ .xrot = k.xrot.?.ptr, .xrot_elems = base.xrot_elems, .act_rot = act, .act_rot_elems = base.act_rot_elems };
    var call: Prompt.Call = .{ .x_bf16 = bufs[3].ptr, .x_stride_bf16 = m.dims, .picks = bufs[4].ptr, .pick_stride = @intCast(stride), .out = got.ptr, .out_slot_stride = @intCast(stride), .rows = c.rows, .top_k = @intCast(m.top_k), .limit = 0, .act_mode = 1, .out_f32 = false };
    const name = try std.fmt.allocPrint(temp, "tfq3 prompt bytes {t} bits, {d} rows of {d}/{d}, {t}{s}, chunk {d}", .{ bits, c.rows, m.dims, m.inter, c.how, if (c.rank0) " TP2 rank 0" else "", c.chunk });
    const ey_want = try temp.alloc(u8, ey_bytes);
    const ey_got = try temp.alloc(u8, ey_bytes);
    const act_want = try temp.alloc(u8, base.act_rot_elems * 2);
    const act_got = try temp.alloc(u8, act_want.len);
    // BF16 slot rows with the clamp-free SwiGLU, then GLM's FP32 rows with limit 7.
    for ([_]bool{ false, true }) |f32_out| {
        call.out_f32 = f32_out;
        call.limit = if (f32_out) 7 else 0;
        call.act_mode = if (f32_out) 0 else 1;
        const out_bytes = c.rows * stride * m.dims * @as(usize, if (f32_out) 4 else 2);
        for ([_]u64{ want.ptr, got.ptr }) |b| try memset(gpu, s, b, 0x5a, ey_bytes);
        try memset(gpu, s, act, 0xa5, act_want.len);
        try base.moe(s, layer, call.x_bf16, m.dims, call.picks, call.pick_stride, want.ptr, call.out_slot_stride, c.rows, call.top_k, call.limit, call.act_mode, f32_out);
        try s.synchronize();
        try k.act_rot.?.download(0, act_want);
        try memset(gpu, s, act, 0xa5, act_want.len);
        try arms.current.run(k.fwht_x, arms.router, s, layer, plan, sc, call);
        try s.synchronize();
        try k.act_rot.?.download(0, act_got);
        try want.download(0, ey_want[0..out_bytes]);
        try got.download(0, ey_got[0..out_bytes]);
        try check.sameBytes(name, ey_got[0..out_bytes], ey_want[0..out_bytes]);
        try check.sameBytes(name, act_got, act_want);
    }
    try memset(gpu, s, got.ptr, 0x5a, ey_bytes);
    try arms.planted.run(k.fwht_x, arms.router, s, layer, plan, sc, call);
    try s.synchronize();
    try got.download(0, ey_got);
    return !routed or !std.mem.eql(u8, ey_got, ey_want);
}

fn memset(gpu: check.Gpu, s: cuda.Stream, ptr: u64, value: u8, len: usize) !void {
    try gpu.d.check(gpu.d.api.cuMemsetD8Async(ptr, value, len, s.handle), "cuMemsetD8Async");
}
