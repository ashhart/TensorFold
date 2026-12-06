//! Looped Qwen3.8-27B adapter tensors: the names, dtypes and shapes a checkpoint must carry, checked on its header.
const std = @import("std");
const config = @import("looped_config.zig");

pub const Dims = @import("looped_dims.zig").Dims;

pub const Error = error{ MissingAdapterTensor, WrongAdapterTensor, UnexpectedAdapterTensor };

/// One side of a LoRA pair: `lora_a` is `[rank, in]`, `lora_b` is `[out, rank]`.
fn pair(ctx: anytype, base: []const u8, rank: usize, in: usize, out: usize) !void {
    var buf: [128]u8 = undefined;
    try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.lora_a", .{base}), &.{ rank, in });
    try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.lora_b", .{base}), &.{ out, rank });
}

pub const Proj = struct { name: []const u8, in: usize, out: usize };

/// The projections one layer's LoRA touches under `routing_and_out`; `linear` picks GatedDeltaNet over full attention.
pub fn projections(d: Dims, linear: bool, buf: *[6]Proj) []const Proj {
    var n: usize = 0;
    const mixer: []const Proj = if (linear) &.{
        .{ .name = "linear_attn.in_proj_qkv", .in = d.hidden, .out = d.qkv_out },
        .{ .name = "linear_attn.in_proj_a", .in = d.hidden, .out = d.gate_out },
        .{ .name = "linear_attn.in_proj_b", .in = d.hidden, .out = d.gate_out },
        .{ .name = "linear_attn.out_proj", .in = d.lin_in, .out = d.hidden },
    } else &.{
        .{ .name = "self_attn.q_proj", .in = d.hidden, .out = d.q_out },
        .{ .name = "self_attn.k_proj", .in = d.hidden, .out = d.kv_out },
        .{ .name = "self_attn.v_proj", .in = d.hidden, .out = d.kv_out },
        .{ .name = "self_attn.o_proj", .in = d.attn_in, .out = d.hidden },
    };
    for (mixer) |p| {
        buf[n] = p;
        n += 1;
    }
    buf[n] = .{ .name = "mlp.up_proj", .in = d.hidden, .out = d.intermediate };
    buf[n + 1] = .{ .name = "mlp.down_proj", .in = d.intermediate, .out = d.hidden };
    return buf[0 .. n + 2];
}

/// Every tensor the adapter must carry, as `ctx.visit(name, shape)` calls; all of them are F32 on disk.
pub fn expected(a: config.Adapter, d: Dims, ctx: anytype) !void {
    var buf: [128]u8 = undefined;
    const h = d.hidden;
    const ws = [_]struct { n: []const u8, s: []const usize }{
        .{ .n = "entry_a", .s = &.{ a.entry_rank, 2 * h } },
        .{ .n = "entry_b", .s = &.{ h, a.entry_rank } },
        .{ .n = "g_mix_base", .s = &.{h} },
        .{ .n = "g_mix_pass", .s = &.{ d.pass_rows, h } },
        .{ .n = "g_mix_rem", .s = &.{ d.pass_rows, h } },
        .{ .n = "g_state_base", .s = &.{h} },
        .{ .n = "g_state_pass", .s = &.{ d.pass_rows, h } },
        .{ .n = "g_state_rem", .s = &.{ d.pass_rows, h } },
        .{ .n = "norm_a.weight", .s = &.{h} },
        .{ .n = "norm_s.weight", .s = &.{h} },
    };
    for (ws) |w| try ctx.visit(try std.fmt.bufPrint(&buf, "workspace_entry.{s}", .{w.n}), w.s);
    var projs: [6]Proj = undefined;
    for (0..a.coreLen()) |i| {
        const linear = (a.core_start + i) % 4 != 3;
        const mix = [_]struct { n: []const u8, s: []const usize }{
            .{ .n = "gamma", .s = &.{h} },
            .{ .n = "gamma_pass", .s = &.{ d.pass_rows, h } },
            .{ .n = "gamma_rem", .s = &.{ d.pass_rows, h } },
            .{ .n = "delta_kappa", .s = &.{h} },
            .{ .n = "dkappa_pass", .s = &.{ d.pass_rows, h } },
            .{ .n = "dkappa_rem", .s = &.{ d.pass_rows, h } },
            .{ .n = "mix_a", .s = &.{ a.mixer_rank, h } },
            .{ .n = "mix_b", .s = &.{ h, a.mixer_rank } },
            .{ .n = "norm.weight", .s = &.{h} },
        };
        for (mix) |m| try ctx.visit(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.{s}", .{ i, m.n }), m.s);
        for (projections(d, linear, &projs)) |p| {
            var base: [96]u8 = undefined;
            const stem = try std.fmt.bufPrint(&base, "core_steps.{d}.layer.{s}", .{ i, p.name });
            try pair(ctx, stem, a.lora_rank, p.in, p.out);
            try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.pass_delta", .{stem}), &.{ d.pass_rows, a.lora_rank });
            try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.rem_delta", .{stem}), &.{ d.pass_rows, a.lora_rank });
        }
    }
    for (0..a.coda_lora_layers) |j| {
        const linear = (a.core_end + j) % 4 != 3;
        for (projections(d, linear, &projs)) |p| {
            var base: [96]u8 = undefined;
            try pair(ctx, try std.fmt.bufPrint(&base, "coda.{d}.{s}", .{ j, p.name }), a.coda_lora_rank, p.in, p.out);
        }
    }
}

/// Tensors the adapter must carry: `expected`'s count, to catch strays by number.
pub fn count(a: config.Adapter, d: Dims) !usize {
    const C = struct {
        n: usize = 0,
        fn visit(self: *@This(), _: []const u8, _: []const usize) !void {
            self.n += 1;
        }
    };
    var c: C = .{};
    try expected(a, d, &c);
    return c.n;
}

/// `[a, b]` for a shape, for a refusal message.
fn shapeText(buf: []u8, shape: []const usize) []const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.writeByte('[') catch {};
    for (shape, 0..) |d, i| w.print("{s}{d}", .{ if (i == 0) "" else ", ", d }) catch {};
    w.writeByte(']') catch {};
    return w.buffered();
}

/// Check a parsed header (`get`, `count`) against the base's widths; a refusal names the tensor and both shapes.
pub fn check(a: config.Adapter, d: Dims, header: anytype) Error!void {
    const C = struct {
        h: @TypeOf(header),
        fn visit(self: *@This(), name: []const u8, shape: []const usize) Error!void {
            var want_buf: [64]u8 = undefined;
            const want = shapeText(&want_buf, shape);
            const e = self.h.get(name) orelse {
                config.say("adapter tensor {s} is missing; the base checkpoint needs {s}", .{ name, want });
                return error.MissingAdapterTensor;
            };
            var got_buf: [64]u8 = undefined;
            const got = shapeText(&got_buf, e.shape[0..e.rank]);
            if (!std.mem.eql(u8, @tagName(e.dtype), "f32")) {
                config.say("adapter tensor {s} is {s}; it must be f32, shape {s}", .{ name, @tagName(e.dtype), want });
                return error.WrongAdapterTensor;
            }
            if (e.rank != shape.len or !std.mem.eql(usize, e.shape[0..e.rank], shape)) {
                config.say("adapter tensor {s} has shape {s}; the base checkpoint needs {s}", .{ name, got, want });
                return error.WrongAdapterTensor;
            }
        }
    };
    var c: C = .{ .h = header };
    expected(a, d, &c) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
        else => |e| return e,
    };
    const want = count(a, d) catch unreachable;
    if (header.count() != want) {
        config.say("the adapter has {d} tensors; it must carry {d}", .{ header.count(), want });
        return error.UnexpectedAdapterTensor;
    }
}
