//! PLE specializes maintained Flash Next bodies, with explicit F32 convolution weights and kept row tails.
const std = @import("std");
const edit = @import("../flashnext/geometry_source.zig");
const cfg = @import("config.zig");
const hc = @import("hc_layout.zig");
const wo = @import("core").weight_only;
pub const names = [_][]const u8{ "qwen4_ple_gate", "qwen4_ple_conv" };
pub fn source(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    return from(a, c, @embedFile("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal"), @embedFile("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal"));
}
pub fn treeSource(a: std.mem.Allocator, c: *const cfg.Config) ![]u8 {
    try (hc.Geometry{ .hidden = c.hidden, .streams = c.streams }).validate();
    if (c.ple_conv < 1 or c.ngram < 2) return error.Qwen4PleGeometry;
    return std.fmt.allocPrint(a,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\typedef bfloat bfloat16_t;
        \\[[max_total_threads_per_threadgroup(256)]] [[kernel]] void qwen4_ple_conv_tree(
        \\  const device bfloat16_t* TAIL [[buffer(0)]],
        \\  const device bfloat16_t* NORMED [[buffer(1)]],
        \\  const device float* CW [[buffer(2)]],
        \\  const device bfloat16_t* GATED [[buffer(3)]],
        \\  const device bfloat16_t* H [[buffer(4)]],
        \\  device bfloat16_t* HOUT [[buffer(5)]],
        \\  device bfloat16_t* OUT_TAIL [[buffer(6)]],
        \\  const constant int* TREE [[buffer(7)]],
        \\  constant ulong& TAIL_STRIDE [[buffer(8)]],
        \\  uint3 gid [[thread_position_in_grid]]) {{
        \\  constexpr int W = {d} * {d};
        \\  constexpr int TAPS = {d};
        \\  constexpr int DIL = {d};
        \\  constexpr int TROWS = (TAPS - 1) * DIL;
        \\  const int c = int(gid.x), r = int(gid.y);
        \\  if (c >= W) return;
        \\  const int depth = TREE[r * 18 + 1];
        \\  float y = 0.0f;
        \\  for (int j = 0; j < TAPS; j++) {{
        \\    const int at = depth + DIL * j;
        \\    const float xv = (at < TROWS)
        \\      ? float(TAIL[size_t(at) * W + c])
        \\      : float(NORMED[size_t(TREE[r * 18 + 2 + (at - TROWS)]) * W + c]);
        \\    y = fma(CW[c * TAPS + j], xv, y);
        \\  }}
        \\  const float yb = float(bfloat(y));
        \\  const float silu = float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))));
        \\  const size_t at_out = size_t(r) * W + c;
        \\  HOUT[at_out] = bfloat(float(H[at_out]) + float(bfloat(float(GATED[at_out]) + silu)));
        \\  const size_t dst_stride = TAIL_STRIDE ? (TAIL_STRIDE / 2) : size_t(TROWS) * W;
        \\  device bfloat16_t* ot = OUT_TAIL + size_t(r) * dst_stride;
        \\  for (int q = 0; q < TROWS; q++) {{
        \\    const int at = depth + 1 + q;
        \\    ot[size_t(q) * W + c] = (at < TROWS)
        \\      ? TAIL[size_t(at) * W + c]
        \\      : NORMED[size_t(TREE[r * 18 + 2 + (at - TROWS)]) * W + c];
        \\  }}
        \\}}
        \\
    , .{ c.streams, c.hidden, c.ple_conv, c.ngram });
}
pub fn from(a: std.mem.Allocator, c: *const cfg.Config, original: []const u8, conv: []const u8) ![]u8 {
    try (hc.Geometry{ .hidden = c.hidden, .streams = c.streams }).validate();
    if (c.ple_conv < 1 or c.ngram < 2) return error.Qwen4PleGeometry;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var gate: []const u8 = try edit.once(mem, try edit.reservedFunction(mem, original, "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t", "[[kernel]]", 256), "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t", names[0]);
    var body: []const u8 = try edit.once(mem, try edit.reservedFunction(mem, conv, "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t", "[[kernel]]", 256), "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t", names[1]);
    for ([_][2][]const u8{
        .{ "constexpr int S = 4;", try std.fmt.allocPrint(mem, "constexpr int S = {d};", .{c.streams}) },
        .{ "constexpr int D = 2560;", try std.fmt.allocPrint(mem, "constexpr int D = {d};", .{c.hidden}) },
    }) |e| {
        gate = try edit.once(mem, gate, e[0], e[1]);
        body = try edit.once(mem, body, e[0], e[1]);
    }
    body = try edit.once(mem, body, "constexpr int TAPS = 4;", try std.fmt.allocPrint(mem, "constexpr int TAPS = {d};", .{c.ple_conv}));
    body = try edit.once(mem, body, "constexpr int DIL = 3;", try std.fmt.allocPrint(mem, "constexpr int DIL = {d};", .{c.ngram}));
    gate = try edit.once(mem, gate, "float(bfloat(gd)) / float(bfloat(metal::precise::sqrt(float(D))))", "float(bfloat(gd)) / metal::precise::sqrt(float(D))");
    // torch SiLU reads the BF16 convolution result and rounds the activation once.
    body = try edit.once(mem, body, "float(bfloat(yb * bsig(yb)))", "float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))))");
    return std.mem.concat(a, u8, &.{ "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n", try edit.function(original, "inline float bsig("), "\n", gate, "\n", body, "\n" });
}
pub fn Kernels(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: metal.Buffer, offset: usize = 0, len: usize };
        device: metal.Device,
        c: *const cfg.Config,
        pipes: [2]metal.Pipeline = undefined,
        conv_tree: ?metal.Pipeline = null,
        count: usize = 0,
        control: @import("ple_control_source.zig").Control = .production,
        pub fn load(a: std.mem.Allocator, d: metal.Device, c: *const cfg.Config) !Self {
            return loadControl(a, d, c, .production);
        }
        pub fn loadControl(a: std.mem.Allocator, d: metal.Device, c: *const cfg.Config, control: @import("ple_control_source.zig").Control) !Self {
            const production = try source(a, c);
            defer a.free(production);
            const text = try @import("ple_control_source.zig").metal(a, production, control);
            defer a.free(text);
            const lib = try metal.Library.fromSource(d, text, metal.CompileOptions.mlx());
            defer lib.deinit();
            var out: Self = .{ .device = d, .c = c, .control = control };
            errdefer out.deinit();
            for (names, 0..) |name, i| {
                out.pipes[i] = try metal.Pipeline.init(d, lib, name, false);
                out.count += 1;
                if (out.pipes[i].maxThreads() < 256 or out.pipes[i].simdWidth() != 32) return error.Qwen4PleThreads;
            }
            return out;
        }
        /// The owner drains every inference command before releasing the pipelines.
        pub fn deinit(k: *Self) void {
            if (k.conv_tree) |pt| pt.deinit();
            for (k.pipes[0..k.count]) |pipe| pipe.deinit();
            k.* = undefined;
        }
        pub fn encode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize) !void {
            return k.encodeMode(session, rows, v, tail_stride, 0, false);
        }
        pub fn encodeLastOnly(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, last_only: bool) !void {
            return k.encodeMode(session, rows, v, tail_stride, 0, last_only);
        }
        /// TF_QWEN4_TREE only: the tree convolution; plain decode never loads or reads it.
        pub fn loadTree(k: *Self, a: std.mem.Allocator) void {
            if (k.control != .production or k.conv_tree != null) return;
            const tsrc = treeSource(a, k.c) catch return;
            defer a.free(tsrc);
            const tlib = metal.Library.fromSource(k.device, tsrc, metal.CompileOptions.mlx()) catch return;
            defer tlib.deinit();
            const pt = metal.Pipeline.init(k.device, tlib, "qwen4_ple_conv_tree", false) catch return;
            if (pt.maxThreads() >= 256 and pt.simdWidth() == 32) k.conv_tree = pt else pt.deinit();
        }
        /// A tree window takes the tree convolution; null keeps encodeLastOnly byte for byte.
        pub fn encodeWindow(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, last_only: bool, tree_table: ?[]const i32) !void {
            if (tree_table) |tt| return k.encodeTree(session, rows, v, tail_stride, tt);
            return k.encodeMode(session, rows, v, tail_stride, 0, last_only);
        }
        pub fn encodeTree(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, tree_table: []const i32) !void {
            const c = k.c;
            const wide = c.wide();
            const conv_tree = k.conv_tree orelse return error.Qwen4TreeUnsupported;
            const e = try session.encoder();
            e.setPipeline(k.pipes[0]);
            for (v[0..5], 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.setBytes(std.mem.asBytes(&c.eps), 5);
            e.setBuffer(v[5].buffer, v[5].offset, 6);
            e.setBuffer(v[6].buffer, v[6].offset, 7);
            e.dispatchGroups(metal.Size.of(c.streams, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(conv_tree);
            e.setBuffer(v[9].buffer, v[9].offset, 0);
            e.setBuffer(v[6].buffer, v[6].offset, 1);
            e.setBuffer(v[8].buffer, v[8].offset, 2);
            e.setBuffer(v[5].buffer, v[5].offset, 3);
            e.setBuffer(v[1].buffer, v[1].offset, 4);
            e.setBuffer(v[1].buffer, v[1].offset, 5);
            e.setBuffer(v[10].buffer, v[10].offset, 6);
            e.setBytes(std.mem.sliceAsBytes(tree_table), 7);
            const stride_u64: u64 = @intCast(tail_stride);
            e.setBytes(std.mem.asBytes(&stride_u64), 8);
            e.dispatchThreads(metal.Size.of(wide, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
        }
        pub fn testEncode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, repeat: u32) !void {
            return k.encodeMode(session, rows, v, tail_stride, repeat, false);
        }
        fn encodeMode(k: *const Self, session: anytype, rows: usize, v: [11]View, tail_stride: usize, repeat: u32, last_only: bool) !void {
            const c = k.c;
            const wide = c.wide();
            if (rows == 0 or rows > 8192 or rows * wide > std.math.maxInt(i32) or tail_stride % 16 != 0) return error.Qwen4PleGeometry;
            const tail = (c.ple_conv - 1) * c.ngram * wide * 2;
            const out_tail_need = if (last_only) tail else (rows - 1) * tail_stride + tail;
            const needs = [_]usize{ rows * (wide + c.hidden) * 2, rows * wide * 2, wide * 4, wide * 4, wide * 4, rows * wide * 2, rows * wide * 2, (tail + rows * wide * 2), wide * c.ple_conv * 4, tail, out_tail_need };
            if (session.queue.deviceId() != k.device.id) return error.Qwen4PleContext;
            var ranges: [11]wo.Range = undefined;
            for (v, needs, 0..) |view, n, i| {
                if (view.buffer.deviceId() != k.device.id) return error.Qwen4PleContext;
                if (view.offset > view.buffer.length() or view.len > view.buffer.length() - view.offset or view.len < n) return error.Qwen4PleBuffer;
                const address = try std.math.add(usize, @intCast(view.buffer.gpuAddress()), view.offset);
                if (address == 0 or address % @as(usize, if ((i >= 2 and i <= 4) or i == 8) 4 else 2) != 0) return error.Qwen4PleAlignment;
                _ = try std.math.add(usize, address, view.len);
                ranges[i] = .{ .address = address, .len = view.len };
            }
            for ([_]usize{ 5, 6, 7, 10 }) |i| for (0..11) |j| {
                if (i == j) continue;
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4PleAlias;
            };
            var e = try session.encoder();
            e.setPipeline(k.pipes[0]);
            if (k.control == .repeat) @import("metal_control.zig").bind(e, repeat);
            for (v[0..5], 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.setBytes(std.mem.asBytes(&c.eps), 5);
            e.setBuffer(v[5].buffer, v[5].offset, 6);
            e.setBuffer(v[6].buffer, v[6].offset, 7);
            e.dispatchGroups(metal.Size.of(c.streams, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            try session.copy(v[7].buffer, v[7].offset, v[9].buffer, v[9].offset, tail);
            try session.copy(v[7].buffer, v[7].offset + tail, v[6].buffer, v[6].offset, rows * wide * 2);
            e = try session.encoder();
            e.setPipeline(k.pipes[1]);
            if (k.control == .repeat) @import("metal_control.zig").bind(e, repeat);
            const bind = [_]View{ v[7], v[8], v[5], v[1], v[1] };
            for (bind, 0..) |view, i| e.setBuffer(view.buffer, view.offset, i);
            e.dispatchThreads(metal.Size.of(wide, rows, 1), metal.Size.of(256, 1, 1));
            e.barrier();
            if (last_only) {
                try session.copy(v[10].buffer, v[10].offset, v[7].buffer, v[7].offset + rows * wide * 2, tail);
            } else {
                for (0..rows) |r| try session.copy(v[10].buffer, v[10].offset + r * tail_stride, v[7].buffer, v[7].offset + (r + 1) * wide * 2, tail);
            }
        }
    };
}
