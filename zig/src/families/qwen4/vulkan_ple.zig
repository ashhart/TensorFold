//! Qwen4 per-layer lexical gate and dilated convolution over Vulkan inference state.
const std = @import("std");
const vk = @import("vulkan");
const cfg = @import("config.zig");
const Storage = @import("vulkan_storage.zig").Backend;
const Arena = @import("arena.zig").Arena(Storage);
const Tensor = Arena.Tensor;
const Ple = @import("model.zig").Model(Storage).Ple;
const State = @import("state.zig").State(Storage);
const Region = vk.tfq6_a8.Region;

pub const Shaders = struct {
    /// qwen4_ple.comp -DQ4_PLE_GATE: main's shared tree, the default.
    gate: []align(4) const u8,
    /// Also -DQ4_PLE_SHUFFLE: the subgroup butterfly, run only under vk.ple_path.choose.
    gate_shuffle: []align(4) const u8,
    conv: []align(4) const u8,
};

const Push = extern struct {
    hidden: u32,
    streams: u32,
    taps: u32,
    dilation: u32,
    eps: f32,
    at: [7]u32 = @splat(0),
};

const Plan = struct {
    params: Push,
    rows: usize,
    wide: usize,
    tail_rows: usize,
    tail_bytes: usize,
    row_bytes: usize,
    frames: usize,

    fn init(c: *const cfg.Config, rows: usize, frame_stride: usize) !Plan {
        try (@import("hc_layout.zig").Geometry{ .hidden = c.hidden, .streams = c.streams }).validate();
        if (rows == 0 or rows > 128 or c.ple_conv < 2 or c.ngram < 2 or !std.math.isFinite(c.eps) or c.eps <= 0)
            return error.Qwen4PleGeometry;
        const wide = c.wide();
        const tail_rows = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
        const row_bytes = try std.math.mul(usize, wide, 2);
        const tail_bytes = try std.math.mul(usize, tail_rows, row_bytes);
        if (frame_stride < tail_bytes or frame_stride % 4 != 0) return error.Qwen4PleState;
        _ = try elements(try std.math.add(usize, tail_rows, rows), wide);
        _ = try elements(c.ple_conv, wide);
        return .{
            .params = .{
                .hidden = @intCast(c.hidden),
                .streams = @intCast(c.streams),
                .taps = std.math.cast(u32, c.ple_conv) orelse return error.Qwen4PleGeometry,
                .dilation = std.math.cast(u32, c.ngram) orelse return error.Qwen4PleGeometry,
                .eps = c.eps,
            },
            .rows = rows,
            .wide = wide,
            .tail_rows = tail_rows,
            .tail_bytes = tail_bytes,
            .row_bytes = row_bytes,
            .frames = try std.math.add(usize, try std.math.mul(usize, rows - 1, frame_stride), tail_bytes),
        };
    }
};

fn elements(rows: usize, width: usize) !u32 {
    return std.math.cast(u32, try std.math.mul(usize, rows, width)) orelse error.Qwen4PleGeometry;
}

const View = struct {
    region: Region,
    count: u32,
    elem: u8,

    fn tensor(t: *const Tensor, rows: usize, width: usize) !View {
        if (t.kind != .bf16 or t.rows != rows or t.width != width or t.offset % 4 != 0) return error.Qwen4PleBuffer;
        return .{
            .region = .{ .buffer = &t.buffer, .byte_offset = t.offset },
            .count = try elements(rows, width),
            .elem = 2,
        };
    }

    fn weight(b: *const vk.Buffer, count: usize) !View {
        return .{ .region = .{ .buffer = b }, .count = try elements(1, count), .elem = 4 };
    }
};

pub const Kernels = struct {
    storage: *Storage,
    c: *const cfg.Config,
    gate: vk.dispatch.Pipeline,
    conv: vk.dispatch.Pipeline,
    /// Which gate image runs: main's shared tree unless TF_VULKAN_PLE_SHUFFLE=1 and the device admits the butterfly.
    path: vk.ple_path.Path,

    pub fn init(b: *Storage, c: *const cfg.Config, shaders: Shaders) !Kernels {
        const d = b.dev;
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        // A malformed TF_VULKAN_PLE_SHUFFLE is refused by name before any pipeline is built.
        const on = try vk.ple_path.fromProcess();
        const path = vk.ple_path.choose(on, caps(d));
        // An opt-in the device cannot take is named, so a quiet =1 run is one that ran the butterfly.
        if (on and path == .shared) std.log.warn("TF_VULKAN_PLE_SHUFFLE=1: this device does not admit the subgroup PLE gate; main's tree runs", .{});
        const code = vk.ple_path.image(.{ .shared = shaders.gate, .shuffle = shaders.gate_shuffle }, path);
        var gate = try pipeline(d, code, 512, .{ .bindings = 7, .push_bytes = @sizeOf(Push), .writes = 0b1100000 });
        errdefer gate.deinit();
        const conv = try pipeline(d, shaders.conv, 256, .{ .bindings = 4, .push_bytes = @sizeOf(Push), .writes = 0b1000 });
        return .{ .storage = b, .c = c, .gate = gate, .conv = conv, .path = path };
    }

    /// The butterfly's needs at local size 512, read from the device; a missing one selects main's tree.
    fn caps(d: *const vk.Device) vk.ple_path.Caps {
        const ops = d.v11.subgroupSupportedOperations;
        return .{
            .compute = d.v11.subgroupSupportedStages & vk.c.VK_SHADER_STAGE_COMPUTE_BIT != 0,
            .basic = ops & vk.c.VK_SUBGROUP_FEATURE_BASIC_BIT != 0,
            .shuffle = ops & vk.c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT != 0,
            .lanes32 = vk.subgroup.lanes32(d.features, d.v11, d.v13, .{ 512, 1, 1 }),
        };
    }

    fn pipeline(d: *const vk.Device, code: []align(4) const u8, size: u32, spec: vk.dispatch.Layout) !vk.dispatch.Pipeline {
        const local = try vk.dispatch.localSize(code);
        if (!std.mem.eql(u32, &local, &.{ size, 1, 1 })) return error.BadWorkgroup;
        return vk.dispatch.Pipeline.init(d, code, spec);
    }

    pub fn deinitDrained(k: *Kernels) void {
        k.conv.deinit();
        k.gate.deinit();
    }

    fn run(k: *Kernels, pipe: *vk.dispatch.Pipeline, params: Push, groups: [3]u32, views: []const View) !void {
        var p = params;
        var bindings: [7]vk.dispatch.Binding = undefined;
        for (views, 0..) |v, i| {
            const bound = try v.region.bind(k.storage.dev, v.count, v.elem);
            bindings[i] = bound.binding;
            p.at[i] = bound.element_offset;
        }
        try pipe.bind(bindings[0..views.len]);
        try vk.orExit(pipe.run(k.storage.commands, std.mem.asBytes(&p), groups, k.storage.timeout_ns));
    }

    pub fn ple(k: *Kernels, _: *Arena, w: Ple, state: *State, layer: usize, projections: Tensor, h: Tensor, gated: Tensor, normed: Tensor, cin: Tensor) !void {
        if (layer >= k.c.layers or !k.c.ple[layer]) return error.Qwen4PleLayer;
        if (!w.key_norm.prepared or !w.query_norm.prepared or !w.conv_norm.prepared) return error.Qwen4NormNotPrepared;
        const stride = state.layout.state_bytes;
        const p = try Plan.init(k.c, h.rows, stride);
        const l = state.layout.layers[layer].ple;
        const current = try state.current(l);
        const next = try state.rowSpan(l);
        if (current.len != p.tail_bytes or next.len != p.frames) return error.Qwen4PleState;
        const proj = try View.tensor(&projections, p.rows, p.wide + k.c.hidden);
        const hv = try View.tensor(&h, p.rows, p.wide);
        const gv = try View.tensor(&gated, p.rows, p.wide);
        const nv = try View.tensor(&normed, p.rows, p.wide);
        const cv = try View.tensor(&cin, p.tail_rows + p.rows, p.wide);
        const weights = try View.weight(&w.conv, p.wide * p.params.taps);

        try k.run(&k.gate, p.params, .{ p.params.streams, @intCast(p.rows), 1 }, &.{
            proj,
            hv,
            try View.weight(&w.key_norm.buffer, p.wide),
            try View.weight(&w.query_norm.buffer, p.wide),
            try View.weight(&w.conv_norm.buffer, p.wide),
            gv,
            nv,
        });
        try k.storage.copy(cin.buffer, cin.offset, current.buffer, current.offset, p.tail_bytes);
        try k.storage.copy(cin.buffer, cin.offset + p.tail_bytes, normed.buffer, normed.offset, p.rows * p.row_bytes);
        try k.run(&k.conv, p.params, .{ @intCast((p.wide + 255) / 256), @intCast(p.rows), 1 }, &.{ cv, weights, gv, hv });
        for (0..p.rows) |r| {
            try k.storage.copy(next.buffer, next.offset + r * stride, cin.buffer, cin.offset + (r + 1) * p.row_bytes, p.tail_bytes);
        }
    }
};

test "Qwen4 Ultra PLE keeps nine dilated tail rows and refuses too-short frame stride" {
    var c: cfg.Config = undefined;
    c.hidden = 2048;
    c.streams = 4;
    c.ple_conv = 4;
    c.ngram = 3;
    c.eps = 1e-6;
    const p = try Plan.init(&c, 2, 1_048_576);
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(Push));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(Push, "at"));
    try std.testing.expectEqual(@as(usize, 9), p.tail_rows);
    try std.testing.expectEqual(@as(usize, 147456), p.tail_bytes);
    try std.testing.expectEqual(@as(usize, 1_196_032), p.frames);
    try std.testing.expectError(error.Qwen4PleState, Plan.init(&c, 2, p.tail_bytes - 4));
    try std.testing.expectError(error.Qwen4PleGeometry, Plan.init(&c, 0, p.tail_bytes));
}
