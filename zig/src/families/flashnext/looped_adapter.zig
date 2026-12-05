//! Looped Flash Next v3 adapter tensors: exact names, dtypes, shapes and counts checked on a header.
const std = @import("std");
const config = @import("looped_config.zig");

pub const Dims = struct {
    hidden: usize = 2560,
    wide: usize = 10240,
    qkv_out: usize = 10240,
    z_out: usize = 6144,
    gate_out: usize = 48,
    attn_in: usize = 6144,
    q_out: usize = 12288,
    kv_out: usize = 512,
    router_out: usize = 512,
    shared_out: usize = 640,
};

pub const Error = error{ MissingAdapterTensor, WrongAdapterTensor, UnexpectedAdapterTensor };

fn pair(ctx: anytype, base: []const u8, rank: usize, in: usize, out: usize) !void {
    var buf: [160]u8 = undefined;
    try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.lora_a", .{base}), &.{ rank, in });
    try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.lora_b", .{base}), &.{ out, rank });
}

pub const Proj = struct { name: []const u8, in: usize, out: usize, router: bool = false };

pub fn projections(d: Dims, linear: bool, buf: *[9]Proj) []const Proj {
    var n: usize = 0;
    const attn: []const Proj = if (linear) &.{
        .{ .name = "linear_attn.in_proj_qkv", .in = d.hidden, .out = d.qkv_out },
        .{ .name = "linear_attn.in_proj_z", .in = d.hidden, .out = d.z_out },
        .{ .name = "linear_attn.in_proj_a", .in = d.hidden, .out = d.gate_out },
        .{ .name = "linear_attn.in_proj_b", .in = d.hidden, .out = d.gate_out },
        .{ .name = "linear_attn.out_proj", .in = d.attn_in, .out = d.hidden },
    } else &.{
        .{ .name = "self_attn.q_proj", .in = d.hidden, .out = d.q_out },
        .{ .name = "self_attn.k_proj", .in = d.hidden, .out = d.kv_out },
        .{ .name = "self_attn.v_proj", .in = d.hidden, .out = d.kv_out },
        .{ .name = "self_attn.o_proj", .in = d.attn_in, .out = d.hidden },
    };
    for (attn) |p| {
        buf[n] = p;
        n += 1;
    }
    buf[n] = .{ .name = "mlp.gate", .in = d.hidden, .out = d.router_out, .router = true };
    buf[n + 1] = .{ .name = "mlp.shared_expert.gate_proj", .in = d.hidden, .out = d.shared_out };
    buf[n + 2] = .{ .name = "mlp.shared_expert.up_proj", .in = d.hidden, .out = d.shared_out };
    buf[n + 3] = .{ .name = "mlp.shared_expert.down_proj", .in = d.shared_out, .out = d.hidden };
    return buf[0 .. n + 4];
}

fn elements(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    return n;
}

/// Visit every required tensor. All entries are F32 on disk; the nine bridges are not main-trunk additions.
pub fn expected(a: config.Adapter, d: Dims, ctx: anytype) !void {
    var buf: [192]u8 = undefined;
    const h = d.wide;
    const ws = [_]struct { n: []const u8, s: []const usize }{
        .{ .n = "entry_a", .s = &.{ a.entry_rank, 2 * h } },
        .{ .n = "entry_b", .s = &.{ h, a.entry_rank } },
        .{ .n = "g_mix_base", .s = &.{h} },
        .{ .n = "g_mix_pass", .s = &.{ config.pass_rows, h } },
        .{ .n = "g_mix_rem", .s = &.{ config.pass_rows, h } },
        .{ .n = "g_state_base", .s = &.{h} },
        .{ .n = "g_state_pass", .s = &.{ config.pass_rows, h } },
        .{ .n = "g_state_rem", .s = &.{ config.pass_rows, h } },
        .{ .n = "norm_a.weight", .s = &.{h} },
        .{ .n = "norm_s.weight", .s = &.{h} },
    };
    for (ws) |w| try ctx.visit(try std.fmt.bufPrint(&buf, "workspace_entry.{s}", .{w.n}), w.s);
    var projs: [9]Proj = undefined;
    for (0..config.core_len) |i| {
        const linear = (config.core_start + i) % 4 != 3;
        const mix = [_]struct { n: []const u8, s: []const usize }{
            .{ .n = "gamma", .s = &.{h} },
            .{ .n = "gamma_pass", .s = &.{ config.pass_rows, h } },
            .{ .n = "gamma_rem", .s = &.{ config.pass_rows, h } },
            .{ .n = "delta_kappa", .s = &.{h} },
            .{ .n = "dkappa_pass", .s = &.{ config.pass_rows, h } },
            .{ .n = "dkappa_rem", .s = &.{ config.pass_rows, h } },
            .{ .n = "mix_a", .s = &.{ a.mixer_rank, h } },
            .{ .n = "mix_b", .s = &.{ h, a.mixer_rank } },
            .{ .n = "norm.weight", .s = &.{h} },
        };
        for (mix) |m| try ctx.visit(try std.fmt.bufPrint(&buf, "core_steps.{d}.mixer.{s}", .{ i, m.n }), m.s);
        for (projections(d, linear, &projs)) |p| {
            var base: [160]u8 = undefined;
            const stem = try std.fmt.bufPrint(&base, "core_steps.{d}.layer.{s}", .{ i, p.name });
            const rank = if (p.router) a.router_lora_rank else a.lora_rank;
            try pair(ctx, stem, rank, p.in, p.out);
            try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.pass_delta", .{stem}), &.{ config.pass_rows, rank });
            try ctx.visit(try std.fmt.bufPrint(&buf, "{s}.rem_delta", .{stem}), &.{ config.pass_rows, rank });
        }
    }
    for (0..a.coda_lora_layers) |j| {
        const linear = (config.core_end + j) % 4 != 3;
        for (projections(d, linear, &projs)) |p| {
            var base: [160]u8 = undefined;
            const rank = if (p.router) a.coda_router_lora_rank else a.coda_lora_rank;
            try pair(ctx, try std.fmt.bufPrint(&base, "coda.{d}.{s}", .{ j, p.name }), rank, p.in, p.out);
        }
    }
    for ([_]usize{ 25, 35, 45 }) |layer| {
        try ctx.visit(try std.fmt.bufPrint(&buf, "dflash_bridges.layer_{d}.norm.weight", .{layer}), &.{d.hidden});
        try ctx.visit(try std.fmt.bufPrint(&buf, "dflash_bridges.layer_{d}.proj_a", .{layer}), &.{ 64, d.hidden });
        try ctx.visit(try std.fmt.bufPrint(&buf, "dflash_bridges.layer_{d}.proj_b", .{layer}), &.{ d.hidden, 64 });
    }
}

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

pub fn parameterCount(a: config.Adapter, d: Dims) !usize {
    const C = struct {
        n: usize = 0,
        fn visit(self: *@This(), _: []const u8, shape: []const usize) !void {
            self.n += elements(shape);
        }
    };
    var c: C = .{};
    try expected(a, d, &c);
    return c.n;
}

/// Check a parsed header with `get` and `count`; metadata counts must agree with the exact schema too.
pub fn check(a: config.Adapter, d: Dims, header: anytype) Error!void {
    const C = struct {
        h: @TypeOf(header),
        fn visit(self: *@This(), name: []const u8, shape: []const usize) Error!void {
            const e = self.h.get(name) orelse return error.MissingAdapterTensor;
            if (!std.mem.eql(u8, @tagName(e.dtype), "f32") or e.rank != shape.len) return error.WrongAdapterTensor;
            for (shape, 0..) |s, i| if (e.shape[i] != s) return error.WrongAdapterTensor;
        }
    };
    var c: C = .{ .h = header };
    expected(a, d, &c) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
        else => |e| return e,
    };
    const want = count(a, d) catch unreachable;
    if (want != a.num_tensors or header.count() != want) return error.UnexpectedAdapterTensor;
    const params = parameterCount(a, d) catch unreachable;
    if (params != a.num_parameters) return error.UnexpectedAdapterTensor;
}
