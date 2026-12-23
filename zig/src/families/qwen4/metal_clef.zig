//! Single-lane BF16 Clef-2 uses one tile workspace per decision and keeps its lexical tail in lane state.
const std = @import("std");
const Config = @import("config.zig").Config;
const Kind = @import("arena.zig").Kind;
const Gdn = @import("metal_clef_gdn.zig");

pub const tile_rows: usize = 64;
pub const tile_scratch = Gdn.scratch_bytes;
pub const tiled = Gdn.enabled;

pub fn check(c: *const Config) !void {
    if (c.layers != 40 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or
        c.top_k != 8 or c.experts != 256 or c.intermediate != 512 or c.quant.mode != .bf16 or
        c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or c.ngram != 3 or
        c.eps != 1e-6 or c.norm_weights != .hf_gamma or c.vocab != 248320) return error.Clef2IncompatibleBackbone;
    if (c.heads != 16 or c.kv_heads != 2 or c.head_dim != 256 or c.rotary != 64 or
        c.theta != 10000000) return error.Clef2IncompatibleBackbone;
    if (c.index_heads != 4 or c.index_dim != 128 or c.index_ratio != 4 or
        c.index_budget != 2048) return error.Clef2IncompatibleBackbone;
    if (c.ple_eos != 248044 or c.ngram_heads != 8 or c.ngram_parts != 128) return error.Clef2IncompatibleBackbone;
    for (c.kinds[0..c.layers], 0..) |kind, i| {
        if ((kind == .indexed_attention) != (i % 4 == 3)) return error.Clef2IncompatibleBackbone;
    }
    if (Gdn.enabled and (c.conv != 4 or c.key_heads != 16 or c.value_heads != 32 or
        c.key_dim != 128 or c.value_dim != 128 or c.gate != .sigmoid)) return error.Clef2IncompatibleBackbone;
}

pub fn Kernels(comptime M: type) type {
    return struct {
        const Self = @This();
        const Op = enum { expand, norm, combine, inject, route, experts, ple_gate, ple_conv, linear, act, ranks, expert_gate, expert_down, head };
        pipes: [std.enums.values(Op).len]M.Pipeline = undefined,
        count: usize = 0,
        delta: ?Gdn.Kernels(M) = null,
        record_rows: usize = 0,
        start: u32 = 0,
        // A failed drain retains ownership until the engine can close safely.
        retained: ?M.Buffer = null,

        pub fn load(device: M.Device, gb10: bool) !Self {
            if (comptime !@hasDecl(@import("core"), "joint_schema")) return error.Clef2IncompatibleBackbone;
            const src = @import("metal_clef_sources.zig");
            const lib = try M.Library.fromSource(device, src.select("text", gb10), src.options(M));
            defer lib.deinit();
            var k = Self{};
            errdefer k.deinit();
            inline for (std.enums.values(Op)) |field| {
                const pipe = try M.Pipeline.init(device, lib, "clef_" ++ @tagName(field), false);
                k.pipes[k.count] = pipe;
                k.count += 1;
                if (pipe.maxThreads() < 128 or pipe.simdWidth() != 32) return error.Clef2MetalThreads;
            }
            if (Gdn.enabled) k.delta = try Gdn.Kernels(M).load(device, gb10);
            return k;
        }

        pub fn deinit(k: *Self) void {
            if (k.retained) |buffer| buffer.deinit();
            if (k.delta) |*d| d.deinit();
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            k.* = undefined;
        }

        fn shape(t: anytype, rows: usize, width: usize, kind: Kind) !void {
            if (t.kind != kind or rows == 0 or rows > 8192 or t.rows != rows or t.width != width) return error.Clef2MetalShape;
            _ = try t.allocatedElements(t.buffer.length());
        }

        fn bind(k: *const Self, enc: M.ComputeEncoder, op: Op, views: anytype) void {
            enc.setPipeline(k.pipes[@backingInt(op)]);
            inline for (views, 0..) |t, i| {
                if (@TypeOf(t) == M.Buffer) enc.setBuffer(t, 0, i) else enc.setBuffer(t.buffer, t.offset, i);
            }
        }

        fn run(enc: M.ComputeEncoder, n: usize) void {
            enc.dispatchThreads(.{ .width = n }, .{ .width = 128 });
            enc.barrier();
        }

        pub fn headProduct(k: *const Self, enc: M.ComputeEncoder, x: anytype, w: anytype, bias: anytype, out: anytype, rows: usize, start_row: usize) !void {
            const n = out.width;
            if (x.width % 64 != 0 or start_row + x.rows > rows) return error.Clef2MetalShape;
            try shape(x, x.rows, x.width, .bf16);
            try shape(out, x.rows, n, .bf16);
            try shape(w, n, x.width, .bf16);
            try shape(bias, 1, n, .bf16);
            const split = @import("clef_split.zig").head(rows, n, x.width);
            const args = [_]u32{ @intCast(x.width), @intCast(n), @intCast(start_row), if (split[0] == 0) @intCast(x.width) else split[0], split[1] };
            k.bind(enc, .head, .{ x, w, bias, out });
            enc.setBytes(std.mem.asBytes(&args), 4);
            enc.dispatchThreads(.{ .width = n, .height = x.rows }, .{ .width = @min(n, 128) });
            enc.barrier();
        }
        pub fn linear(k: *const Self, enc: M.ComputeEncoder, w: anytype, x: anytype, out: anytype, col: usize) !void {
            const n: usize = @intCast(w.params.n);
            if (w.params.format != .bf16 or x.width != w.params.k or x.width % 64 != 0 or
                col + n > out.width or w.weight.length() < n * x.width * 2 or x.rows + k.start > k.record_rows) return error.Clef2MetalShape;
            try shape(x, x.rows, x.width, .bf16);
            try shape(out, x.rows, out.width, .bf16);
            const split = @import("clef_split.zig").split(k.record_rows, n, x.width);
            const args = [_]u32{ @intCast(x.width), @intCast(out.width), @intCast(col), if (split[0] == 0) @intCast(x.width) else split[0], split[1], k.start };
            k.bind(enc, .linear, .{ x, w.weight, out });
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchThreads(.{ .width = n, .height = x.rows }, .{ .width = @min(n, 128) });
            enc.barrier();
        }

        pub fn activate(k: *const Self, enc: M.ComputeEncoder, x: anytype, up: anytype, out: anytype, mode: u32) !void {
            try shape(x, x.rows, x.width, .bf16);
            try shape(up, x.rows, x.width, .bf16);
            try shape(out, x.rows, x.width, .bf16);
            k.bind(enc, .act, .{ x, up, out });
            enc.setBytes(std.mem.asBytes(&mode), 3);
            run(enc, x.rows * x.width);
        }

        pub fn route(k: *const Self, enc: M.ComputeEncoder, logits: anytype, picks: anytype, weights: anytype) !void {
            try shape(logits, k.record_rows, 256, .bf16);
            try shape(picks, k.record_rows, 8, .i32);
            try shape(weights, k.record_rows, 8, .bf16);
            const n: u32 = @intCast(k.record_rows);
            const args = [_]u32{ 256, 8, n, n * 256, n * 8, n * 8 };
            k.bind(enc, .route, .{ logits, picks, weights });
            enc.setBytes(std.mem.asBytes(&args), 3);
            enc.dispatchGroups(.{ .width = n }, .{ .width = 32 });
            enc.barrier();
        }

        pub fn ranks(k: *const Self, enc: M.ComputeEncoder, picks: anytype, counts: M.Buffer) !void {
            try shape(picks, k.record_rows, 8, .i32);
            if (counts.length() < (256 + k.record_rows * 8) * 4) return error.Clef2MetalShape;
            const n: u32 = @intCast(k.record_rows);
            k.bind(enc, .ranks, .{ picks, counts });
            enc.setBytes(std.mem.asBytes(&n), 2);
            run(enc, 256);
        }

        pub fn routedProducts(k: *const Self, enc: M.ComputeEncoder, w: anytype, x: anytype, picks: anytype, counts: M.Buffer, acts: anytype, routed_out: anytype) !void {
            try shape(x, x.rows, 2048, .bf16);
            try shape(acts, x.rows, 4096, .bf16);
            try shape(routed_out, x.rows, 16384, .bf16);
            try shape(picks, k.record_rows, 8, .i32);
            if (k.start + x.rows > k.record_rows or counts.length() < (256 + 8 * k.record_rows) * 4 or w.gate_up.length() < 256 * 1024 * 2048 * 2 or w.down.length() < 256 * 2048 * 512 * 2) return error.Clef2MetalShape;
            inline for (.{ Op.expert_gate, Op.expert_down }, .{ x, acts }, .{ w.gate_up, w.down }, .{ acts, routed_out }, .{ 512, 2048 }) |op, input, mat, output, cols| {
                k.bind(enc, op, .{ input, mat, output, picks, counts });
                enc.setBytes(std.mem.asBytes(&k.start), 5);
                enc.dispatchThreads(.{ .width = cols, .height = x.rows * 8 }, .{ .width = 128 });
                enc.barrier();
            }
        }

        pub fn expand(k: *const Self, enc: M.ComputeEncoder, embed: anytype, res: anytype) !void {
            try shape(embed, embed.rows, 8192, .bf16);
            try shape(res, embed.rows, 8192, .f32);
            k.bind(enc, .expand, .{ embed, res });
            run(enc, embed.rows * 8192);
        }

        pub fn norm(k: *const Self, enc: M.ComputeEncoder, h: anytype, scale: anytype, normalized: anytype, projected: anytype, first: bool) !void {
            try shape(h, h.rows, 8192, .f32);
            try shape(normalized, h.rows, 8192, .f32);
            try shape(projected, h.rows, 8192, .bf16);
            if (!scale.prepared or scale.buffer.length() < 8192 * 4) return error.Qwen4NormNotPrepared;
            k.bind(enc, .norm, .{ h, scale.buffer, normalized, projected });
            const head: u32 = @intFromBool(first);
            enc.setBytes(std.mem.asBytes(&head), 4);
            enc.dispatchGroups(.{ .width = h.rows * 4 }, .{ .width = 32 });
            enc.barrier();
        }

        pub fn combine(k: *const Self, enc: M.ComputeEncoder, high: anytype, normalized: anytype, mixed: anytype, first: bool) !void {
            try shape(high, high.rows, 8192, .bf16);
            try shape(normalized, high.rows, 8192, .f32);
            try shape(mixed, high.rows, 2048, .bf16);
            k.bind(enc, .combine, .{ high, normalized, mixed });
            const head: u32 = @intFromBool(first);
            enc.setBytes(std.mem.asBytes(&head), 3);
            run(enc, high.rows * 2048);
        }

        pub fn inject(k: *const Self, enc: M.ComputeEncoder, h: anytype, branch: anytype, injection: anytype, first: bool) !void {
            try shape(h, h.rows, 8192, .f32);
            if (branch.kind == .i32) return error.Clef2MetalShape;
            try shape(branch, h.rows, 2048, branch.kind);
            try shape(injection, h.rows, 4, .bf16);
            k.bind(enc, .inject, .{ h, branch, injection });
            const mode = [_]u32{ @intFromBool(first), @intFromBool(branch.kind == .f32) };
            enc.setBytes(std.mem.asBytes(&mode), 3);
            run(enc, h.rows * 8192);
        }

        pub fn routePipeline(k: *const Self) M.Pipeline {
            return k.pipes[@backingInt(Op.route)];
        }

        pub fn experts(k: *const Self, enc: M.ComputeEncoder, routed: anytype, weights: anytype, shared: anytype, gate: anytype, y: anytype) !void {
            try shape(routed, y.rows, 8 * 2048, .bf16);
            try shape(weights, y.rows, 8, .bf16);
            try shape(shared, y.rows, 2048, .bf16);
            try shape(gate, y.rows, 1, .bf16);
            try shape(y, y.rows, 2048, .f32);
            k.bind(enc, .experts, .{ routed, weights, shared, gate, y });
            run(enc, y.rows * 2048);
        }

        pub fn ple(k: *const Self, enc: M.ComputeEncoder, w: anytype, state: anytype, layer: usize, kv: anytype, h: anytype, delta: anytype, normalized: anytype, last: bool) !void {
            try shape(kv, h.rows, 10240, .bf16);
            try shape(h, h.rows, 8192, .f32);
            try shape(delta, h.rows, 8192, .f32);
            try shape(normalized, h.rows, 8192, .bf16);
            const slot = state.layout.layers[layer].ple;
            const tail = try state.current(slot);
            const next = try state.rowSpan(slot);
            const stride: u64 = if (last) 0 else state.layout.state_bytes / 2;
            if (tail.len < 9 * 8192 * 2 or next.len < 9 * 8192 * 2 + (h.rows - 1) * stride * 2 or
                w.key_norm.buffer.length() < 8192 * 4 or w.query_norm.buffer.length() < 8192 * 4 or
                w.conv_norm.buffer.length() < 8192 * 4 or w.conv.length() < 4 * 8192 * 4) return error.Qwen4PleBuffer;
            k.bind(enc, .ple_gate, .{ kv, h, w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer, delta, normalized });
            enc.dispatchGroups(.{ .width = h.rows * 4 }, .{ .width = 32 });
            enc.barrier();
            k.bind(enc, .ple_conv, .{ tail, normalized, w.conv, delta, h, next });
            enc.setBytes(std.mem.asBytes(&stride), 6);
            enc.dispatchThreads(.{ .width = 8192, .height = h.rows }, .{ .width = 128 });
            enc.barrier();
        }
    };
}

test "Clef-2 Metal locks carry kernels to the expected hidden, lexical and expert shapes" {
    _ = @import("clef_split.zig");
    const cfg = @import("config.zig");
    var problem = cfg.Problem{};
    var c = try cfg.parse(std.testing.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    try check(&c);
    inline for (.{ "vocab", "heads", "kv_heads", "head_dim", "rotary", "index_heads", "index_dim", "index_ratio", "index_budget", "ple_eos", "ngram_heads", "ngram_parts" }) |field| {
        @field(c, field) += 1;
        try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
        @field(c, field) -= 1;
    }
    c.theta = 1000000;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.theta = 10000000;
    c.norm_weights = .scale;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.norm_weights = .hf_gamma;
    c.kinds[0] = .indexed_attention;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.kinds[0] = .linear_attention;
    c.hidden = 4096;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.hidden = 2048;
    c.ple[1] = false;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.ple[1] = true;
    c.top_k = 4;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
    c.top_k = 8;
    c.quant.mode = .exl3;
    try std.testing.expectError(error.Clef2IncompatibleBackbone, check(&c));
}

test "Clef-2 Metal commits a 64-row tile and a one-row tail using one recurrent frame" {
    const cfg = @import("config.zig");
    const fixture = @import("state_test.zig");
    const t = std.testing;
    var problem = cfg.Problem{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    c.context = tile_rows + 1;
    var backend = fixture.Backend{};
    var state = try @import("state.zig").State(fixture.Backend).open(t.allocator, &backend, &c, c.context, 16, std.math.maxInt(u64));
    defer state.close() catch unreachable;
    try state.reset();
    const ids: [tile_rows + 1]u32 = @splat(1);
    try t.expectError(error.Qwen4StateCapacity, state.begin(tile_rows));
    const layer = state.layout.layers[0];
    for ([_][]const u32{ ids[0..tile_rows], ids[tile_rows..] }) |piece| {
        try state.beginMode(piece.len, true);
        for ([_]@import("state_layout.zig").Range{ layer.conv, layer.recurrent, layer.ple }) |slot| {
            try t.expectEqual(slot.bytes, (try state.rowSpan(slot)).len);
        }
        try fixture.complete(&state, piece);
        if (piece.len == tile_rows) try t.expectError(error.Qwen4StatePhase, state.keep(16));
        try state.keep(piece.len);
        const frame = try state.current(layer.recurrent);
        try t.expectEqual(@as(u8, @intCast(16 + piece.len)), frame.buffer[frame.offset]);
    }
    try t.expectEqualSlices(u32, &ids, state.history());
}

// Clef projections must run before either generic packed implementation, including packed-wide.
pub fn projectPacked(g: anytype, matrices: anytype, x: anytype, out: anytype) !bool {
    const k = if (g.clef) |*kernels| kernels else return false;
    var width: usize = 0;
    for (matrices) |w| {
        if (w.params.n <= 0 or w.params.n > out.width - width) return error.Clef2MetalShape;
        width += @intCast(w.params.n);
    }
    if (width != out.width) return error.Clef2MetalShape;
    var col: usize = 0;
    for (matrices) |w| {
        try k.linear(try g.encoder(), w, x, out, col);
        col += @intCast(w.params.n);
    }
    return true;
}

test "Clef-2 Metal packed projections use contiguous offsets and leave ordinary packed-wide dispatch untouched" {
    const Matrix = struct { params: struct { n: i32 } };
    const Probe = struct {
        offsets: [2]usize = undefined,
        calls: usize = 0,
        fn linear(p: *@This(), _: void, _: Matrix, _: void, _: anytype, col: usize) !void {
            p.offsets[p.calls] = col;
            p.calls += 1;
        }
    };
    const G = struct {
        clef: ?Probe = null,
        fn encoder(_: *@This()) !void {}
    };
    var gpu: G = .{};
    const matrices = [_]Matrix{ .{ .params = .{ .n = 3 } }, .{ .params = .{ .n = 5 } } };
    const out = .{ .width = @as(usize, 8) };
    try std.testing.expect(!try projectPacked(&gpu, &matrices, {}, out));
    gpu.clef = .{};
    for ([_]usize{ 7, 9 }) |width| {
        try std.testing.expectError(error.Clef2MetalShape, projectPacked(&gpu, &matrices, {}, .{ .width = width }));
    }
    try std.testing.expectEqual(@as(usize, 0), gpu.clef.?.calls);
    try std.testing.expect(try projectPacked(&gpu, &matrices, {}, out));
    try std.testing.expectEqualSlices(usize, &.{ 0, 3 }, &gpu.clef.?.offsets);
}
