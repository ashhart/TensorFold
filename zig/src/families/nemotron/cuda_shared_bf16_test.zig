//! NVFP4 routed experts beside a bf16 shared expert: the load, its refusals and each path's launches, without a GPU.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const kern = @import("cuda_kernels.zig");
const state = @import("cuda_state.zig");
const W = @import("cuda_weights.zig");
const modelopt = @import("cuda_modelopt.zig");
const shared_bf16 = @import("cuda_shared_bf16.zig");
const Forward = @import("cuda_forward.zig").Forward;
const abi = cuda.abi;
const t = std.testing;

/// The kernels the fake driver names in its log.
const Fun = enum(usize) { router = 1, topk, plan, plan_routed, nv_up, nv_down, nv_prompt_up, nv_prompt_down, bf_up, bf_down, bf_prompt_up, bf_prompt_down, nv_pack, bf_pack, other };

/// Launches logged with their integer arguments; fills and copies land in host memory, allocations only get addresses.
const Fake = struct {
    const Launch = struct { fun: Fun, stream: usize, grid: [3]u32, args: [16]u64 };
    var log: [16]Launch = undefined;
    var count: usize = 0;
    var next: u64 = 0;
    var d: cuda.Driver = undefined;

    fn launch(f: abi.Function, x: c_uint, y: c_uint, z: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, s: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const fun: Fun = @fromBackingInt(@intCast(@intFromPtr(f)));
        const sizes: []const u8 = switch (fun) { // each kernel's parameters: 8 an address, 4 an integer
            .plan => &.{ 8, 4, 4, 4, 8, 8, 8 },
            .nv_up, .nv_down, .nv_prompt_up, .nv_prompt_down => &.{ 8, 4, 4, 8, 8, 4, 4, 8, 8, 8, 8, 4 },
            .bf_up, .bf_down, .bf_prompt_up, .bf_prompt_down => &.{ 8, 4, 4, 8, 4, 4, 8, 8, 8, 8, 4 },
            .bf_pack => &.{ 8, 8, 4, 4, 4, 4, 4, 4, 8 },
            else => &.{},
        };
        log[count] = .{ .fun = fun, .stream = @intFromPtr(s), .grid = .{ x, y, z }, .args = @splat(0) };
        for (sizes, log[count].args[0..sizes.len], args orelse &[0]?*anyopaque{}) |n, *a, p| a.* = if (n == 8) @as(*align(1) const u64, @ptrCast(p.?)).* else @as(*align(1) const u32, @ptrCast(p.?)).*;
        count += 1;
        return abi.success;
    }
    fn alloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        out.* = next;
        next += std.mem.alignForward(usize, n, 256) + 4096;
        return abi.success;
    }
    fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
        return abi.success;
    }
    fn fill(dst: abi.DevicePtr, v: c_uint, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        @memset(@as([*]u32, @ptrFromInt(dst))[0..n], v);
        return abi.success;
    }
    fn copy(dst: abi.DevicePtr, src: abi.DevicePtr, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        @memcpy(@as([*]u8, @ptrFromInt(dst))[0..n], @as([*]const u8, @ptrFromInt(src))[0..n]);
        return abi.success;
    }
    fn stage(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) abi.Result {
        out.* = std.c.malloc(n);
        return abi.success;
    }
    fn unstage(p: ?*anyopaque) callconv(.c) abi.Result {
        std.c.free(p);
        return abi.success;
    }
    fn eventInit(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        out.* = @ptrFromInt(1);
        return abi.success;
    }
    fn eventDone(_: abi.Event) callconv(.c) abi.Result {
        return abi.success;
    }
    fn upload(_: abi.DevicePtr, _: ?*const anyopaque, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }
    fn event(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }
    fn wait(_: abi.Stream, _: abi.Event, _: c_uint) callconv(.c) abi.Result {
        return abi.success;
    }
    fn sync(_: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }
    fn kernel(f: Fun) cuda.Function {
        return .{ .d = &d, .handle = @ptrFromInt(@backingInt(f)) };
    }

    /// Kernels whose every launch these paths reach is named; anything else is undefined and would fault.
    fn kernels() kern.Kernels {
        d = undefined;
        d.api.cuLaunchKernel = launch;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD32Async = fill;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuMemcpyHtoDAsync_v2 = upload;
        d.api.cuMemHostAlloc = stage;
        d.api.cuMemFreeHost = unstage;
        d.api.cuEventCreate = eventInit;
        d.api.cuEventQuery = eventDone;
        d.api.cuEventDestroy_v2 = eventDone;
        d.api.cuEventRecord = event;
        d.api.cuStreamWaitEvent = wait;
        d.api.cuStreamSynchronize = sync;
        next = 1 << 40;
        count = 0;
        var k: kern.Kernels = undefined;
        k.d = &d;
        k.triton = null;
        k.ck = null;
        k.ggml = null;
        k.discrete = false;
        k.wide = false;
        k.glue.router = kernel(.router);
        k.glue.router_rows = kernel(.router);
        k.moe.topk_score128_fn = kernel(.topk);
        k.router.plan_small = kernel(.plan);
        k.router.plan_wm = kernel(.plan);
        k.plan_routed = kernel(.plan_routed);
        var nv: cuda.experts.Nvfp4Experts = undefined;
        nv.warps = 4;
        nv.resident = @splat(1 << 20);
        nv.fns[1] = kernel(.nv_down);
        nv.fns[3] = kernel(.nv_up);
        nv.prompt_fns = .{ kernel(.nv_prompt_up), kernel(.other), kernel(.nv_prompt_down) };
        k.modelopt = .{ .lane = undefined, .gemm = undefined, .experts = nv, .pack = undefined };
        k.modelopt.?.pack.fp4_experts = kernel(.nv_pack);
        const o = kernel(.other);
        k.bf16x = .{ .mod = undefined, .fns = .{ .{ kernel(.bf_up), kernel(.bf_down), o, o }, .{ kernel(.bf_prompt_up), o, kernel(.bf_prompt_down), o } }, .resident = @splat(1 << 20), .pack_fn = kernel(.bf_pack) };
        return k;
    }

    fn stream(handle: usize) cuda.Stream {
        return .{ .d = &d, .handle = @ptrFromInt(handle) };
    }
    fn names(comptime n: usize) [n]Fun {
        var out: [n]Fun = undefined;
        for (&out, log[0..n]) |*o, l| o.* = l.fun;
        return out;
    }
};

/// Lightning's layers (Mamba, MoE, attention) cut to 3 experts of 32 on rows of 64.
fn small() !cfg.Config {
    var why: cfg.Why = .{};
    var c = try cfg.parse(t.allocator, cfg.lightning, &why);
    c.format = .modelopt;
    c.hidden = 64;
    c.experts = 3;
    c.top_k = 2;
    c.expert_width = 32;
    c.shared_width = 64;
    return c;
}

const Store = enum { nvfp4, bf16 };

/// The MoE layer 1 of `small` in `dir`: NVFP4 routed experts, the shared up [n, 64] and down as asked.
fn write(dir: std.Io.Dir, up: Store, down: Store, up_rows: usize) !void {
    const a = t.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    var end: usize = 0;
    try tensor(&header, &end, "gate.weight", "BF16", &.{ 3, 64 }, 2);
    try tensor(&header, &end, "gate.e_score_correction_bias", "F32", &.{3}, 4);
    var b: [64]u8 = undefined;
    for (0..3) |i| {
        try projection(&header, &end, try std.fmt.bufPrint(&b, "experts.{d}.up_proj", .{i}), .nvfp4, 32, 64);
        try projection(&header, &end, try std.fmt.bufPrint(&b, "experts.{d}.down_proj", .{i}), .nvfp4, 64, 32);
    }
    try projection(&header, &end, "shared_experts.up_proj", up, up_rows, 64);
    try projection(&header, &end, "shared_experts.down_proj", down, 64, 64);
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + end);
    defer a.free(out);
    @memset(out, 0);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = out });
}

fn projection(h: *std.ArrayList(u8), end: *usize, name: []const u8, store: Store, n: usize, k: usize) !void {
    var b: [96]u8 = undefined;
    const weight = try std.fmt.bufPrint(&b, "{s}.weight", .{name});
    if (store == .bf16) return tensor(h, end, weight, "BF16", &.{ n, k }, 2);
    try tensor(h, end, weight, "U8", &.{ n, k / 2 }, 1);
    try tensor(h, end, try std.fmt.bufPrint(&b, "{s}.weight_scale", .{name}), "F8_E4M3", &.{ n, k / 16 }, 1);
    try tensor(h, end, try std.fmt.bufPrint(&b, "{s}.weight_scale_2", .{name}), "F32", &.{}, 4);
}

fn tensor(h: *std.ArrayList(u8), end: *usize, name: []const u8, dtype: []const u8, shape: []const usize, size: usize) !void {
    var bytes = size;
    for (shape) |x| bytes *= x;
    try h.print(t.allocator, "{c}\"backbone.layers.1.mixer.{s}\":{{\"dtype\":\"{s}\",\"shape\":{f},\"data_offsets\":[{d},{d}]}}", .{ @as(u8, if (h.items.len == 0) '{' else ','), name, dtype, std.json.fmt(shape, .{}), end.*, end.* + bytes });
    end.* += bytes;
}

/// A checkpoint of `write`'s through detection and the MoE loader; the loader's tables by name stay in `w`.
fn loaded(w: *W.Weights, up: Store, down: Store, up_rows: usize) !W.MoE {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try write(tmp.dir, up, down, up_rows);
    var path: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var c = try small();
    c.shared_bf16 = try shared_bf16.stored(t.allocator, t.io, dir, c);
    try t.expectEqual(up == .bf16, c.shared_bf16);
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, dir);
    defer ck.close();
    const k = Fake.kernels();
    const ops: kern.Ops = .{ .k = &k, .s = Fake.stream(7) };
    var src = try W.Source.init(t.allocator, ops);
    defer src.deinit();
    try src.add(&ck);
    w.* = .{ .gpa = t.allocator, .config = c };
    errdefer w.deinit();
    var L: W.Loader = .{ .gpa = t.allocator, .ops = ops, .w = w, .src = &src, .scratch = try cuda.DeviceBuffer.alloc(k.d, 256) };
    defer {
        L.scratch.free();
        L.host.deinit(t.allocator);
        for (L.held.items) |x| t.allocator.free(x);
        L.held.deinit(t.allocator);
    }
    return modelopt.moe(&L, &ck, "m", "backbone.layers.1.mixer.", c);
}

fn named(w: *const W.Weights, name: []const u8) !W.Named {
    for (w.named.items) |n| if (std.mem.eql(u8, n.name, name)) return n;
    return error.NoSuchTable;
}

test "bf16 shared expert: loads as stored beside NVFP4 routed experts, its halves at ids E and E + 1" {
    var w: W.Weights = undefined;
    const m = try loaded(&w, .bf16, .bf16, 64);
    defer w.deinit();
    try t.expectEqual(@as(usize, 3), m.experts.experts);
    try t.expectEqual(.nvfp4, m.experts.format);
    const sh = m.shared.?;
    try t.expectEqual(.bf16, sh.format);
    try t.expectEqual(@as(usize, 5), sh.experts);
    const half = 32 * 64 * 2; // a half's bf16 bytes: nothing is repacked narrower
    const up = try named(&w, "m.shared.up");
    const down = try named(&w, "m.shared.down");
    try t.expectEqual(@as(usize, 2 * half), up.len);
    try t.expectEqual(up.ptr, sh.up + 3 * half);
    try t.expectEqual(down.ptr, sh.down + 3 * half);
    try t.expectEqual([_]Fun{ .nv_pack, .nv_pack, .bf_pack, .bf_pack, .bf_pack, .bf_pack }, Fake.names(6));
    try t.expectEqual(@as(usize, 6), Fake.count);
    // source, stride, row length, first output, first input, by input, outputs, inputs, blocks
    for ([4][8]u64{ .{ 0, 64, 0, 0, 0, 32, 64, up.ptr }, .{ 0, 64, 32, 0, 0, 32, 64, up.ptr + half }, .{ 0, 64, 0, 0, 0, 64, 32, down.ptr }, .{ 0, 64, 0, 32, 0, 64, 32, down.ptr + half } }, Fake.log[2..6]) |want, got|
        try t.expectEqualSlices(u64, &want, got.args[1..9]);
}

test "bf16 shared expert: an NVFP4 one keeps its place in the routed table" {
    var w: W.Weights = undefined;
    const m = try loaded(&w, .nvfp4, .nvfp4, 64);
    defer w.deinit();
    try t.expect(m.shared == null);
    try t.expectEqual(@as(usize, 5), m.experts.experts);
    try t.expectEqual([_]Fun{ .nv_pack, .nv_pack, .nv_pack, .nv_pack }, Fake.names(4));
    try t.expectEqual(@as(usize, 4), Fake.count);
    for ([_]u32{ 5, 3, 1, 1 }, Fake.log[0..4]) |experts, l| try t.expectEqual(experts, l.grid[2]);
}

test "bf16 shared expert: mixed projections and a wrong width are refused" {
    var w: W.Weights = undefined;
    try t.expectError(error.SharedExpertWidth, loaded(&w, .bf16, .nvfp4, 64));
    try t.expectError(error.SharedExpertWidth, loaded(&w, .nvfp4, .bf16, 64));
    try t.expectError(error.SharedExpertWidth, loaded(&w, .bf16, .bf16, 32));
}

const slots = 4; // small's two picks and the shared halves
var picks: [state.pass_rows * slots]u32 = undefined;

/// `small`'s MoE on fake kernels: the routed table at 0x1000 up and 0x2000 down, a bf16 one at 0x3000 and 0x4000.
const Rig = struct {
    k: kern.Kernels,
    b: state.Buffers = undefined,
    w: W.Weights = undefined,
    c: cfg.Config,
    m: W.MoE,

    fn init(r: *Rig, bf16: bool) !void {
        r.* = .{ .k = Fake.kernels(), .c = try small(), .m = undefined };
        r.c.shared_bf16 = bf16;
        const nv: kern.Experts = .{ .format = .nvfp4, .up = 0x1000, .down = 0x2000, .width = 32, .dims = 64, .experts = if (bf16) 3 else 5, .relu2 = true };
        const bf: kern.Experts = .{ .format = .bf16, .up = 0x3000, .down = 0x4000, .width = 32, .dims = 64, .experts = 5, .relu2 = true };
        r.m = .{ .router = 0x100, .bias = 0x200, .experts = nv, .shared = if (bf16) bf else null };
        inline for (.{ "y", "part", "pick", "wts", "act", "ymoe", "shared", "ck8", "lane_part" }, 0..) |f, i| @field(r.b, f) = 0x10000 * (i + 1);
        r.b.plan = .{ .members = 0xa0000, .items = 0xb0000, .counts = 0xc0000, .rank = 0, .hist = 0 };
        r.b.wide_plans = false;
        r.b.sids = @intFromPtr(&picks);
    }

    fn run(r: *Rig, rows: usize, prompt: bool, side: bool) !void {
        const ops: kern.Ops = .{ .k = &r.k, .s = Fake.stream(7) };
        var f = Forward.init(r.c, &r.w, &r.b, ops, 4096, 8, false);
        const e: cuda.Event = .{ .d = &Fake.d, .handle = @ptrFromInt(1) };
        if (side) f.side = .{ .s = Fake.stream(8), .fork = e, .join = e };
        Fake.count = 0;
        try f.experts(r.m, rows, prompt);
    }
};

test "bf16 shared expert: a pass plans the routed picks for NVFP4, then the shared halves alone for bf16" {
    var r: Rig = undefined;
    try r.init(true);
    @memset(&picks, 7);
    try shared_bf16.initPicks(.{ .k = &r.k, .s = Fake.stream(7) }, r.b.sids, r.c, state.pass_rows);
    for (0..state.pass_rows) |row| try t.expectEqualSlices(u32, &.{ 0xffff_ffff, 0xffff_ffff, 3, 4 }, picks[row * slots ..][0..slots]);
    for ([_]bool{ true, false }) |prompt| {
        try r.run(3, prompt, false);
        const want: [8]Fun = if (prompt) .{ .router, .topk, .plan, .nv_prompt_up, .nv_prompt_down, .plan, .bf_prompt_up, .bf_prompt_down } else .{ .router, .topk, .plan, .nv_up, .nv_down, .plan, .bf_up, .bf_down };
        try t.expectEqual(want, Fake.names(8));
        try t.expectEqual(@as(usize, 8), Fake.count);
        // the pairs, then the ids a plan takes: 0..3 (the halves' 3 and 4 fall out), then 0..5 of the shared picks
        try t.expectEqualSlices(u64, &.{ r.b.pick, 12, 3 }, Fake.log[2].args[0..3]);
        try t.expectEqualSlices(u64, &.{ r.b.sids, 12, 5 }, Fake.log[5].args[0..3]);
        for ([_]usize{ 3, 4, 6, 7 }, [_]u64{ 0x1000, 0x2000, 0x3000, 0x4000 }) |i, at| try t.expectEqual(at, Fake.log[i].args[3]);
        // both tables read the same rows and write their own pairs of the same slots
        try t.expectEqualSlices(u64, &.{ r.b.y, 64, slots }, Fake.log[6].args[0..3]);
        try t.expectEqual(r.b.act, Fake.log[6].args[9]);
        try t.expectEqual(r.b.ymoe, Fake.log[7].args[9]);
    }
}

test "bf16 shared expert: a decode window runs the halves on the side stream at their fixed plan" {
    var r: Rig = undefined;
    for ([_]bool{ true, false }) |bf16| {
        try r.init(bf16);
        try r.run(5, false, true);
        const up: Fun = if (bf16) .bf_up else .nv_up;
        const down: Fun = if (bf16) .bf_down else .nv_down;
        try t.expectEqual([_]Fun{ up, down, .router, .topk, .plan_routed, .nv_up, .nv_down }, Fake.names(7));
        try t.expectEqual(@as(usize, 7), Fake.count);
        for (Fake.log[0..7], 0..) |l, i| try t.expectEqual(@as(usize, if (i < 2) 8 else 7), l.stream);
        try t.expectEqual(@as(u64, if (bf16) 0x3000 else 0x1000), Fake.log[0].args[3]);
        try t.expectEqual(r.b.sharedPlan(5).items, Fake.log[0].args[if (bf16) 6 else 7]);
    }
}
