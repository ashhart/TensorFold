//! Which lane launches the real NVFP4 target pass and draft block make, by kernel, K slices, rows, input and outputs.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const df2 = @import("cuda_dflash2.zig");
const fake_lt = @import("cuda_fake_lt_test.zig");
const fwd = @import("cuda_forward.zig");
const kernels = @import("cuda_kernels.zig");
const kv_mod = @import("cuda_kv.zig");
const layout = @import("cuda_layout.zig");
const linear = @import("cuda_linear.zig");
const nv = @import("cuda_nvfp4.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const tp = @import("cuda_tp.zig");
const wts = @import("cuda_weights.zig");
const abi = cuda.abi;
const t = std.testing;

/// Function handles: a glue kernel, the lane's instances by row tile, the prompt GEMM and the prompt attention.
const Id = enum(usize) { glue = 1, tile = 10, fused64 = 16, tile_f32 = 20, fused16 = 30, many = 40, reduce = 50, prompt = 60, prompt_attention = 70 };

/// qmmf.cu's ManyParts, as the grouped launch passes it.
const Parts = extern struct { p: [4]extern struct { codes: u64, scales: u64, out: u64, scale: f32, n: i32, npad: i32, tiles: i32 }, count: i32 };

const Trace = struct {
    const Named = struct { at: u64, name: []const u8 };
    const row_tiles = [_][]const u8{ "16", "16c", "32", "32c", "64", "64c" };

    drv: cuda.Driver = .{ .lib = undefined, .api = undefined },
    text: [2048]u8 = undefined,
    used: usize = 0,
    names: [128]Named = undefined,
    named: usize = 0,
    allocs: [16]struct { at: u64, len: usize } = undefined,
    live: usize = 0,
    next: u64 = 1 << 32,
    var active: *Trace = undefined;

    fn init(p: *Trace) void {
        active = p;
        p.drv.api.cuLaunchKernel = plain;
        p.drv.api.cuLaunchKernelEx = extended;
        p.drv.api.cuMemAlloc_v2 = alloc;
        p.drv.api.cuMemFree_v2 = free;
        p.drv.api.cuMemcpyHtoD_v2 = upload;
        p.drv.api.cuMemcpyDtoDAsync_v2 = copy;
        p.drv.api.cuMemcpy2DAsync_v2 = joined;
        p.drv.api.cuModuleGetFunction = symbol;
    }

    /// The attention image holds both prompt entries, full then sliding.
    fn symbol(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        for ([_][]const u8{ "tf_mg_gqa_prefill_full", "tf_mg_gqa_prefill_sliding" }, 0..) |want, i| {
            if (!std.mem.eql(u8, std.mem.span(name), want)) continue;
            out.* = active.function(.prompt_attention, i).handle;
            return abi.success;
        }
        return abi.error_not_found;
    }

    fn function(p: *Trace, id: Id, i: usize) cuda.Function {
        return .{ .d = &p.drv, .handle = @ptrFromInt(@backingInt(id) + i) };
    }

    /// Every device address in `s` its own 4 GiB range named after its field, every kernel in it a glue kernel.
    fn fill(p: *Trace, s: anytype) void {
        const S = @TypeOf(s.*);
        inline for (comptime std.meta.fieldNames(S)) |name| {
            if (@FieldType(S, name) == cuda.Function) @field(s, name) = p.function(.glue, 0);
            if (@FieldType(S, name) == u64) {
                @field(s, name) = p.next;
                p.names[p.named] = .{ .at = p.next, .name = name };
                p.named += 1;
                p.next += 1 << 32;
            }
        }
    }

    fn lane(p: *Trace, clusters: bool) cuda.qmmf.Lane {
        var l: cuda.qmmf.Lane = .{ .mod = undefined, .fns = undefined, .f32_fns = undefined, .reduce = @splat(p.function(.reduce, 0)), .half = undefined, .clusters = clusters };
        for (0..7) |i| {
            l.fns[0][i] = p.function(.tile, i);
            l.f32_fns[0][i] = p.function(.tile_f32, i);
        }
        for (&l.many, 0..) |*f, i| f.* = p.function(.many, i);
        for (0..2) |i| l.fuse_s_fp4[0][i] = p.function(.fused16, i);
        return l;
    }

    fn put(p: *Trace, comptime fmt: []const u8, args: anytype) void {
        p.used += (std.fmt.bufPrint(p.text[p.used..], fmt, args) catch @panic("trace full")).len;
    }

    fn output(p: *Trace, at: u64) []const u8 {
        for (p.names[0..p.named]) |n| if (n.at == at) return n.name;
        return "?";
    }

    /// `at` as its range's name and the bytes past the range's start.
    fn where(p: *Trace, at: u64) void {
        for (p.names[0..p.named]) |n| if (at >= n.at and at - n.at < 1 << 32) {
            p.put("{s}", .{n.name});
            if (at != n.at) p.put("+{d}", .{at - n.at});
            return;
        };
        p.put("?", .{});
    }

    fn joined(c: *const abi.Memcpy2D, _: abi.Stream) callconv(.c) abi.Result {
        const p = active;
        p.put("copy ", .{});
        p.where(c.src);
        p.put(">", .{});
        p.where(c.dst);
        p.put(" {d}of{d}x{d}\n", .{ c.width, c.dst_pitch, c.height });
        std.debug.assert(c.src_pitch == c.width);
        return abi.success;
    }

    /// The projection whose codes, scales and scale a call reads, and the output it writes where the names differ.
    fn product(p: *Trace, codes: u64, scales: u64, scale: f32, at: u64) void {
        const out = p.output(at);
        const name = for (std.enums.values(Name)) |n| {
            const w = proj(n, 64, 64).nvfp4;
            if (w.codes == codes and w.scales == scales and w.scale == scale) break @tagName(n);
        } else "?";
        p.put(" {s}", .{name});
        if (std.mem.eql(u8, name, out)) return;
        p.put(">", .{});
        p.where(at);
    }

    /// The same for a lane or prompt launch: input, codes, scales, scale, output.
    fn single(p: *Trace, args: ?[*]?*anyopaque) void {
        p.product(arg(u64, args, 1), arg(u64, args, 2), arg(f32, args, 3), arg(u64, args, 4));
    }

    fn arg(comptime T: type, args: ?[*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(args.?[i].?))).*;
    }

    fn plain(f: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
        const p = active;
        const id = @intFromPtr(f.?);
        switch (id) {
            10...15, 20...25 => {
                p.put("tile{s} sk{d} r{d} {s}:", .{ row_tiles[id % 10], arg(i32, args, 9), arg(i32, args, 6), p.output(arg(u64, args, 0)) });
                p.single(args);
                const part = arg(u64, args, 5);
                if (part != 0) p.partials(part, @intCast(arg(i32, args, 9) * arg(i32, args, 6) * arg(i32, args, 7) * 4));
            },
            16, 30, 31 => {
                p.put("fused{s} sk{d} r{d} {s}:", .{ if (id == 16) "64" else if (id == 30) "16" else "32", arg(i32, args, 9), arg(i32, args, 6), p.output(arg(u64, args, 0)) });
                p.single(args);
            },
            40...45 => {
                const parts = arg(Parts, args, 1);
                p.put("many{s} sk{d} r{d} {s}:", .{ row_tiles[id - 40], arg(i32, args, 4), arg(i32, args, 2), p.output(arg(u64, args, 0)) });
                for (parts.p[0..@intCast(parts.count)]) |m| p.product(m.codes, m.scales, m.scale, m.out);
            },
            50 => {
                p.put("reduce sk{d}", .{arg(i32, args, 3)});
                p.put(" {s}", .{p.output(arg(u64, args, 1))});
            },
            60 => {
                p.put("prompt {s}:", .{p.output(arg(u64, args, 0))});
                p.single(args);
            },
            else => return abi.success,
        }
        p.put("\n", .{});
        return abi.success;
    }

    fn extended(c: *const abi.LaunchConfig, f: abi.Function, args: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) abi.Result {
        return plain(f, c.grid_x, c.grid_y, c.grid_z, c.block_x, c.block_y, c.block_z, c.shared_bytes, c.stream, args, extra);
    }

    /// A reducing call's slice partials must fit the scratch it was handed.
    fn partials(p: *Trace, at: u64, need: usize) void {
        for (p.allocs[0..p.live]) |b| if (b.at == at and need <= b.len) return;
        p.put(" OVERFLOW", .{});
    }

    fn alloc(out: *abi.DevicePtr, bytes: usize) callconv(.c) abi.Result {
        const p = active;
        p.next += 1 << 32;
        out.* = p.next;
        p.allocs[p.live] = .{ .at = p.next, .len = bytes };
        p.live += 1;
        return abi.success;
    }

    fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
        return abi.success;
    }

    fn upload(_: abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) abi.Result {
        return abi.success;
    }

    fn copy(_: abi.DevicePtr, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }

    fn expect(p: *Trace, want: []const u8) !void {
        try t.expectEqualStrings(want, p.text[0..p.used]);
        p.used = 0;
    }
};

const Name = enum(u32) { q = 1, k, v, gate, o, mlp_gate, mlp_up, down, head };

/// Each projection has its own codes, scales and scale, so a call that mixes two up shows in the trace.
fn proj(name: Name, n: usize, k: usize) cuda.qlinear.Weight {
    const i = @backingInt(name);
    return .{ .nvfp4 = cuda.nvfp4.weight(0x1000 * @as(u64, i), 0x1000 * @as(u64, i) + 0x800, @floatFromInt(i), n, k) };
}

/// One of `world` ranks' output rows of an [n, k] projection, as Stage.load packs them.
fn cut(name: Name, n: usize, k: usize, world: usize) !cuda.qlinear.Weight {
    return .{ .nvfp4 = try nv.sliced(proj(name, n / world, k).nvfp4, n) };
}

/// The 30B's text shapes in one layer.
fn config() cfg_mod.Config {
    var c: cfg_mod.Config = .{
        .layers = 1,
        .hidden = 6656,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .intermediate = 19968,
        .vocab = 202048,
        .max_position = 4096,
        .sliding_window = 2048,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.2,
        .final_logit_softcapping = 20.0,
        .dtype = .bf16,
        .quant = .modelopt_nvfp4,
    };
    c.layer_kind[0] = .full;
    c.layer_theta[0] = 0.0;
    return c;
}

/// SM counts either side of the fused split: a GB10, then 53 and up to 188, where fused calls would leave SMs short.
const fuses = [_]usize{ 1, 48, 52 };
const keeps = [_]usize{ 53, 82, 96, 104, 132, 170, 188 };

/// A one-layer engine of those shapes over the traced driver, with the scratch attach() gives it for 64-row rounds.
const Target = struct {
    trace: Trace = .{},
    ops: nv.Ops = undefined,
    glue: kernels.Ops = undefined,
    layers: [1]nv.Layer = undefined,
    weights: wts.Weights = undefined,
    kv: kv_mod.KvCache = undefined,
    bufs: [1]cuda.DeviceBuffer = undefined,
    engine: fwd.Engine = undefined,
    sm: u32 = 121,

    fn init(f: *Target, clusters: bool, sms: usize) !void {
        return f.initAt(clusters, sms, .{}, null);
    }

    /// The same engine at `place`, over `link` at --tp: its shapes are the rank's own.
    fn initAt(f: *Target, clusters: bool, sms: usize, place: cfg_mod.Tp, link: ?*tp.Link) !void {
        const p = &f.trace;
        p.init();
        f.ops.lane = p.lane(clusters);
        f.ops.embed_fn = p.function(.glue, 0);
        f.ops.prompt.lean = p.function(.prompt, 0);
        f.ops.prompt.lean_f32 = p.function(.prompt, 0);
        f.ops.prompt.sms = sms;
        f.ops.prompt.capability = f.sm;
        p.fill(&f.glue);
        f.glue.attn_mod = .{ .d = &p.drv, .handle = null };
        const w = place.world;
        const q = 4096;
        const kv = 256;
        const h = 6656;
        const i = 19968;
        f.layers[0] = .{ .q_proj = try cut(.q, q, h, w), .k_proj = try cut(.k, kv, h, w), .v_proj = try cut(.v, kv, h, w), .gate_proj = try cut(.gate, q, h, w), .o_proj = try cut(.o, h, q, w), .mlp_gate_proj = try cut(.mlp_gate, i, h, w), .mlp_up_proj = try cut(.mlp_up, i, h, w), .mlp_down_proj = try cut(.down, h, i, w) };
        f.weights = .{ .gpa = t.allocator, .config = try config().local(place), .nvfp4 = .{ .gpa = t.allocator, .lm_head = proj(.head, 202048, h), .layers = &f.layers } };
        f.bufs[0] = .{ .d = &p.drv, .ptr = p.next, .len = 0, .borrowed = true };
        f.kv = .{ .gpa = t.allocator, .d = &p.drv, .config = f.weights.config, .plan = try layout.kvPlanForChunk(&f.weights.config, 4096, 64), .streams = 1, .max_chunk_rows = 64, .stream_bufs = &f.bufs };
        const e = &f.engine;
        var q4: @typeInfo(@typeInfo(@TypeOf(e.q4_ops)).optional.child).pointer.child = undefined;
        // One literal: what this fixture does not name (cvec, drafter, active_tree) takes the engine's own default.
        e.* = .{
            .gpa = t.allocator,
            .d = &p.drv,
            .s = .{ .d = &p.drv, .handle = null },
            .ops = &f.glue,
            .q4_ops = &q4, // attach() asks for them at --tp; this pass has no taps to fuse
            .w = &f.weights,
            .kv = &f.kv,
            .lin = undefined, // the dense passes' alone
            .max_batch_rows = 64,
            .max_logit_rows = 64,
            .normed_cap_rows = 64,
            .logit_cap_rows = 64,
            .host_ids = &.{},
            .host_pos = &.{},
            .sc = undefined, // filled below
        };
        p.fill(&e.sc);
        try nv_fwd.attach(e, &f.ops, link);
        e.q4_ops = null;
        if (link != null) for ([_][]const u8{ "block", "wide" }, [_]u64{ e.nv.block, e.nv.wide }) |name, at| {
            p.names[p.named] = .{ .at = at, .name = name };
            p.named += 1;
        };
    }

    fn deinit(f: *Target) void {
        for (f.engine.buffers.items) |*b| b.free();
        f.engine.buffers.deinit(t.allocator);
    }

    /// One pass over a chain of each of `lens` rows.
    fn pass(f: *Target, lens: []const usize) !void {
        const tokens: [64]u32 = @splat(0);
        var chains: [4]fwd.Chain = undefined;
        var rows: usize = 0;
        for (lens, 0..) |len, i| {
            chains[i] = .{ .slot = 0, .p0 = @intCast(rows), .tokens = tokens[0..len] };
            rows += len;
        }
        try nv_fwd.run(&f.engine, chains[0..lens.len], rows, 0, rows, false, false);
    }
};

/// A clustered decode pass of `rows` rows: `split` is the form o and down take.
fn grouped(comptime rows: []const u8, comptime bm: []const u8, comptime split: []const u8) []const u8 {
    return "many" ++ bm ++ "c sk4 r" ++ rows ++ " normed: q gate\n" ++ "many" ++ bm ++ "c sk8 r" ++ rows ++ " normed: k v\n" ++
        split ++ " sk2 r" ++ rows ++ " attn_out: o>sublayer\n" ++ "many" ++ bm ++ " sk1 r" ++ rows ++ " normed: mlp_gate mlp_up\n" ++
        split ++ " sk2 r" ++ rows ++ " mlp_act: down>sublayer\n" ++ "tile" ++ bm ++ " sk1 r" ++ rows ++ " normed: head>logits\n";
}

test "muse_glimmer nvfp4 decode: without clusters split projections stay separate and their partials fit the scratch" {
    var f: Target = .{};
    try f.init(false, 48);
    defer f.deinit();
    inline for (.{ .{ 16, "16" }, .{ 64, "64" } }) |c| {
        try f.pass(&.{c[0]});
        const tile = "tile" ++ c[1];
        const r = " r" ++ c[1];
        try f.trace.expect(tile ++ " sk4" ++ r ++ " normed: q\nreduce sk4 q\n" ++ tile ++ " sk4" ++ r ++ " normed: gate\nreduce sk4 gate\n" ++
            tile ++ " sk8" ++ r ++ " normed: k\nreduce sk8 k\n" ++ tile ++ " sk8" ++ r ++ " normed: v\nreduce sk8 v\n" ++
            tile ++ " sk2" ++ r ++ " attn_out: o>sublayer\nreduce sk2 sublayer\n" ++ "many" ++ c[1] ++ " sk1" ++ r ++ " normed: mlp_gate mlp_up\n" ++
            tile ++ " sk2" ++ r ++ " mlp_act: down>sublayer\nreduce sk2 sublayer\n" ++ tile ++ " sk1" ++ r ++ " normed: head>logits\n");
    }
}

test "muse_glimmer nvfp4 decode: equal K slices share a launch; o and down fuse in passes of at most 32 rows" {
    for (fuses) |sms| {
        var f: Target = .{};
        try f.init(true, sms);
        defer f.deinit();
        inline for (.{ .{ 1, "1", "16" }, .{ 16, "16", "16" }, .{ 17, "17", "32" }, .{ 32, "32", "32" } }) |c| {
            try f.pass(&.{c[0]});
            try f.trace.expect(grouped(c[1], c[2], "fused" ++ c[2]));
        }
        inline for (.{ .{ 33, "33" }, .{ 64, "64" } }) |c| {
            try f.pass(&.{c[0]});
            try f.trace.expect(grouped(c[1], "64", "tile64c"));
        }
        // a shared pass is as wide as its chains together
        try f.pass(&.{ 16, 16 });
        try f.trace.expect(grouped("32", "32", "fused32"));
        try f.pass(&.{ 16, 1, 16 });
        try f.trace.expect(grouped("33", "64", "tile64c"));
        try t.expectEqual(@as(usize, 0), f.ops.lane.fuse_split_n); // the shared lane itself never changes
    }
}

test "muse_glimmer nvfp4 decode: a GPU the fused blocks would not fill twice keeps the cluster at every row tile" {
    for (keeps) |sms| {
        var f: Target = .{};
        try f.init(true, sms);
        defer f.deinit();
        inline for (.{ .{ 1, "1", "16" }, .{ 16, "16", "16" }, .{ 32, "32", "32" }, .{ 64, "64", "64" } }) |c| {
            try f.pass(&.{c[0]});
            try f.trace.expect(grouped(c[1], c[2], "tile" ++ c[2] ++ "c"));
        }
    }
}

test "muse_glimmer nvfp4 prompt: every projection takes the prompt GEMM alone, whether decode would fuse or not" {
    for ([_]usize{ 48, 170 }) |sms| {
        var f: Target = .{};
        try f.init(true, sms);
        defer f.deinit();
        f.engine.prompt_pass = true;
        for ([_]usize{ 16, 64 }) |rows| {
            try f.pass(&.{rows});
            try f.trace.expect("prompt normed: q\nprompt normed: k\nprompt normed: v\nprompt normed: gate\nprompt attn_out: o>sublayer\n" ++
                "prompt normed: mlp_gate\nprompt normed: mlp_up\nprompt mlp_act: down>sublayer\nprompt normed: head>logits\n");
        }
    }
}

/// A two-rank wire that only writes each all-gather into the trace.
const Wire = struct {
    fn multi() cuda.tp_group.Multi {
        return .{ .ctx = @ptrCast(@constCast(&tag)), .fits = fits, .gather = gather, .check = check, .abort = leave, .deinit = leave };
    }
    const tag: u8 = 0;
    fn fits(_: *anyopaque, _: usize) bool {
        return true;
    }
    fn gather(_: *anyopaque, _: abi.Stream, mine: abi.DevicePtr, all: abi.DevicePtr, bytes: usize) anyerror!void {
        const p = Trace.active;
        p.put("join ", .{});
        p.where(mine);
        p.put(">", .{});
        p.where(all);
        p.put(" {d}\n", .{bytes});
    }
    fn check(_: *anyopaque) anyerror!void {}
    fn leave(_: *anyopaque) void {}
};

/// The trace of one join at `rows` rows of `width` bytes a rank: one row lands in place, more go by way of the block.
fn joinText(w: anytype, r: usize, rows: usize, width: usize, from: []const u8, to: []const u8, in_place: bool) !void {
    const own = r * rows * width;
    try w.print("join {s}", .{if (in_place and rows > 1) "block" else from});
    if (in_place and own != 0) try w.print("+{d}", .{own});
    try w.print(">{s} {d}\n", .{ if (rows == 1) to else "block", rows * width });
    if (rows == 1) return;
    for (0..2) |i| {
        try w.print("copy block", .{});
        if (i != 0) try w.print("+{d}", .{rows * width});
        try w.print(">{s}", .{to});
        if (i != 0) try w.print("+{d}", .{width});
        try w.print(" {d}of{d}x{d}\n", .{ width, 2 * width, rows });
    }
}

test "muse_glimmer nvfp4 --tp 2: both ranks join o's and down's inputs, compute their half and join the outputs" {
    for ([_]usize{ 0, 1 }) |r| for ([_]bool{ false, true }) |prompt| for ([_]usize{ 1, 16, 64 }) |rows| {
        var group: cuda.tp_group.Group = .{ .lib = undefined, .comm = null, .rank = r, .world = 2, .multi = Wire.multi() };
        var f: Target = .{};
        var link: tp.Link = .{ .gpa = t.allocator, .io = undefined, .d = &f.trace.drv, .group = &group, .s = .{ .d = &f.trace.drv, .handle = null }, .dev = undefined, .host = &.{} };
        try f.initAt(true, 48, .{ .rank = @intCast(r), .world = 2 }, &link);
        defer f.deinit();
        f.engine.prompt_pass = prompt;
        try f.pass(&.{rows});
        var buf: [2048]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        const bm: usize = if (rows > 32) 64 else 16;
        if (prompt) try w.writeAll("prompt normed: q\nprompt normed: k\nprompt normed: v\nprompt normed: gate\n") else {
            try w.print("many{d}c sk4 r{d} normed: q gate\nmany{d}c sk8 r{d} normed: k v\n", .{ bm, rows, bm, rows });
        }
        for ([_][]const u8{ "attn_out", "mlp_act" }, [_][]const u8{ "o", "down" }, [_]usize{ 4096, 19968 }) |in, name, width| {
            try joinText(&w, r, rows, width, in, "wide", false);
            if (prompt) try w.print("prompt wide: {s}>", .{name}) else try w.print("tile{d}c sk2 r{d} wide: {s}>", .{ bm, rows, name });
            try w.writeAll(if (rows == 1) "sublayer" else "block");
            if (r != 0) try w.print("+{d}", .{rows * 6656});
            try w.writeAll("\n");
            try joinText(&w, r, rows, 6656, "sublayer", "sublayer", true);
            if (name.len > 1) break;
            if (prompt) try w.writeAll("prompt normed: mlp_gate\nprompt normed: mlp_up\n") else try w.print("many{d} sk1 r{d} normed: mlp_gate mlp_up\n", .{ bm, rows });
        }
        if (r == 0) if (prompt) try w.writeAll("prompt normed: head>logits\n") else try w.print("tile{d} sk1 r{d} normed: head>logits\n", .{ bm, rows });
        try f.trace.expect(w.buffered());
    };
}

test "muse_glimmer nvfp4 attach: one SM 121 GPU takes the prompt attention entries, a --tp 2 rank or SM 120 neither" {
    for ([_]u32{ 120, 121 }) |sm| for ([_]u32{ 1, 2 }) |world| for (0..world) |r| {
        var group: cuda.tp_group.Group = .{ .lib = undefined, .comm = null, .rank = r, .world = world, .multi = Wire.multi() };
        var f: Target = .{ .sm = sm };
        var link: tp.Link = .{ .gpa = t.allocator, .io = undefined, .d = &f.trace.drv, .group = &group, .s = .{ .d = &f.trace.drv, .handle = null }, .dev = undefined, .host = &.{} };
        try f.initAt(true, 48, .{ .rank = @intCast(r), .world = world }, if (world == 2) &link else null);
        defer f.deinit();
        for ([_]u32{ 0, 2048 }, 0..) |window, i| {
            const got = f.engine.prefill_mma.select(window);
            if (sm != 121 or world != 1) try t.expect(got == null) else try t.expectEqual(f.trace.function(.prompt_attention, i).handle, got.?.handle);
        }
    };
}

fn matmulNoop(_: cuda.cublaslt.Handle, _: cuda.cublaslt.MatmulDesc, _: ?*const anyopaque, _: abi.DevicePtr, _: cuda.cublaslt.Layout, _: abi.DevicePtr, _: cuda.cublaslt.Layout, _: ?*const anyopaque, _: abi.DevicePtr, _: cuda.cublaslt.Layout, _: abi.DevicePtr, _: cuda.cublaslt.Layout, _: ?*const cuda.cublaslt.Algo, _: abi.DevicePtr, _: usize, _: abi.Stream) callconv(.c) cuda.cublaslt.Status {
    return 0;
}

/// One draft block of the published assistant's shapes beside `f`'s target, over the lane open() hands the drafter.
fn draft(f: *Target) !void {
    const p = &f.trace;
    const lt = try fake_lt.FakeCublas.init(t.allocator);
    defer lt.deinit();
    lt.lib.api.cublasLtMatmul = matmulNoop;
    var lin: linear.LinearRunner = .{ .gpa = t.allocator, .lt = &lt.lib, .handle = try cuda.cublaslt.createHandle(&lt.lib), .dtype = .bf16, .workspace = .{ .d = &p.drv, .ptr = 1 << 20, .len = 4096, .borrowed = true } };
    defer {
        var it = lin.plans.valueIterator();
        while (it.next()) |g| g.deinit();
        lin.plans.deinit(t.allocator);
        _ = lt.lib.api.cublasLtDestroy(lin.handle);
    }
    var dr: df2.Drafter = undefined;
    p.named = 0;
    p.fill(&dr);
    p.fill(&dr.df_ops);
    dr.c = .{ .layers = 1, .ntaps = 5 };
    dr.base_ops = &f.glue;
    dr.lin = &lin;
    dr.ring_size = df2.default_ring_size;
    dr.out_mult = 1;
    dr.softcap = 0;
    const Layer = std.meta.Elem(@FieldType(df2.Drafter, "layers"));
    var layers: [1]Layer = undefined;
    layers[0] = std.mem.zeroInit(Layer, .{
        .q_proj = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.q, 4096, 6656) }),
        .k_proj = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.k, 1024, 6656) }),
        .v_proj = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.v, 1024, 6656) }),
        .o_proj = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.o, 6656, 4096) }),
        .mlp_gate = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.mlp_gate, 19968, 6656) }),
        .mlp_up = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.mlp_up, 19968, 6656) }),
        .mlp_down = @as(@FieldType(Layer, "q_proj"), .{ .nv = proj(.down, 6656, 19968) }),
    });
    dr.layers = &layers;
    var ring = [_]u64{1};
    dr.kc = &ring;
    dr.vc = &ring;
    dr.block = .{ .d = &p.drv, .ids = 1 };
    dr.mats = .{ .q4_ops = undefined, .lin = &lin, .nv_ops = &f.ops };
    const ly = &layers[0];
    const bytes = dr.mats.partBytes(16, &.{ ly.q_proj, ly.k_proj, ly.v_proj, ly.o_proj, ly.mlp_gate, ly.mlp_up, ly.mlp_down });
    if (bytes > 0) dr.mats.part = (try cuda.DeviceBuffer.alloc(&p.drv, bytes)).ptr;
    try dr.encodeDraftBody(f.engine.s, &f.weights, 0, 0, 0);
}

test "muse_glimmer nvfp4 assistant: k with v and the MLP pair each take one launch, q its own, and never the fused split" {
    for ([_]usize{ 48, 170 }) |sms| {
        var f: Target = .{};
        try f.init(true, sms);
        defer f.deinit();
        try f.pass(&.{16}); // a target pass that may fuse leaves the lane they share as it was
        f.trace.used = 0;
        try draft(&f);
        try f.trace.expect("tile16c sk4 r16 c16: q\nmany16c sk8 r16 c16: k>k_tmp v>v_tmp\ntile16c sk2 r16 attn_out: o\n" ++
            "many16 sk1 r16 c16: mlp_gate mlp_up\ntile16c sk2 r16 mlp_act: down>o\ntile16 sk1 r15 h: head>logits\n");
    }
}

test "muse_glimmer nvfp4 assistant: without clusters k and v stay separate and their partials fit the scratch" {
    var f: Target = .{};
    try f.init(false, 48);
    defer f.deinit();
    try draft(&f);
    try f.trace.expect("tile16 sk4 r16 c16: q\nreduce sk4 q\ntile16 sk8 r16 c16: k>k_tmp\nreduce sk8 k_tmp\n" ++
        "tile16 sk8 r16 c16: v>v_tmp\nreduce sk8 v_tmp\ntile16 sk2 r16 attn_out: o\nreduce sk2 o\n" ++
        "many16 sk1 r16 c16: mlp_gate mlp_up\ntile16 sk2 r16 mlp_act: down>o\nreduce sk2 o\ntile16 sk1 r15 h: head>logits\n");
}
