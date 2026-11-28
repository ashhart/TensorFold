//! Inkling 2's XPU glue under the contract: every registration (float64, baseline bytes, paths, controls).
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const rows_k = @import("contract_inkling2_glue_rows.zig");
const conv_k = @import("contract_inkling2_glue_conv.zig");
const pick_k = @import("contract_inkling2_glue_pick.zig");
const proj_k = @import("contract_inkling2_glue_proj.zig");

pub const Case = k_.Case;
pub const Options = k_.Options;
const c = k_.c;
const g = k_.g;
const Op = k_.Op;

const ops = [_]Op{ .embed, .mix, .conv, .keep, .router, .topk, .head, .proj };

/// Per op: float64 (or an exact model), the frozen baseline's bytes, the other path; Mini-tiny's image; the controls.
pub const registrations = blk: {
    var list: [64]Options = undefined;
    var n: usize = 0;
    for (ops) |op| {
        list[n] = .{ .op = op };
        list[n + 1] = .{ .op = op, .mode = .frozen };
        n += 2;
        if (op != .keep) {
            list[n] = .{ .op = op, .mode = .paths };
            n += 1;
        }
    }
    for (ops) |op| {
        list[n] = .{ .op = op, .tiny = true };
        n += 1;
        if (op != .keep) {
            list[n] = .{ .op = op, .mode = .paths, .tiny = true };
            n += 1;
        }
    }
    const planted = [_]Options{
        .{ .op = .embed, .mode = .frozen, .plant = .round },
        .{ .op = .conv, .mode = .frozen, .plant = .round },
        .{ .op = .mix, .mode = .frozen, .plant = .sum },
        .{ .op = .topk, .mode = .frozen, .plant = .tie },
        .{ .op = .head, .mode = .frozen, .plant = .recip },
        .{ .op = .router, .mode = .frozen, .plant = .slice },
        .{ .op = .proj, .mode = .frozen, .plant = .slice },
    };
    for (planted) |o| {
        list[n] = o;
        n += 1;
    }
    var out: [n]Options = undefined;
    @memcpy(&out, list[0..n]);
    break :blk out;
};

fn kernelName(comptime op: Op) []const u8 {
    return switch (op) {
        .embed => "ink2_embed",
        .mix => "ink2_mix + ink2_mix_norm",
        .conv => "ink2_conv",
        .keep => "ink2_conv_keep",
        .router => "ink2_dense (router scores)",
        .topk => "ink2_topk",
        .head => "ink2_proj head + ink2_softcap + ink2_top1",
        .proj => "ink2_proj",
    };
}

fn nameOf(comptime o: Options) []const u8 {
    const how = switch (o.mode) {
        .reference => if (o.op == .proj) "against the DPAS model of its K slices, bit for bit" else if (o.op == .keep) "against the log's rows" else "against float64",
        .frozen => "against the frozen ink-xpu-baseline kernel",
        .paths => if (o.op == .conv) "each stream apart, in windows of 8" else "each row apart",
    };
    const chip = if (o.tiny) " (Mini-tiny's image)" else "";
    const what = switch (o.plant) {
        .none => "",
        .sum => "control: the last sub-group's partial of a norm read as the first, ",
        .round => "control: a rounding to bf16 cut or dropped, ",
        .recip => "control: the soft cap's divide a multiply by the inverse, ",
        .tie => "control: ties to the higher id, ",
        .slice => "control: the last K slice read as the first, ",
    };
    return std.fmt.comptimePrint("{s}inkling2 xpu glue {s} {s}{s}", .{ what, kernelName(o.op), how, chip });
}

const names = blk: {
    var n: [registrations.len][]const u8 = undefined;
    for (registrations, 0..) |o, i| n[i] = nameOf(o);
    break :blk n;
};

fn depth(_: c.Shape) usize {
    return 1;
}

fn served(o: Options) []const c.Shape {
    return switch (o.op) {
        .embed => rows_k.embed.served(o.tiny),
        .mix => rows_k.mix.served(o.tiny),
        .conv => conv_k.conv.served(o.tiny),
        .keep => conv_k.keep.served(o.tiny),
        .router => pick_k.router.served(o.tiny),
        .topk => pick_k.topk.served(o.tiny),
        .head => pick_k.head.served(o.tiny),
        .proj => proj_k.proj.served(o.tiny),
    };
}

pub fn spec(o: Options, name: []const u8) c.Spec {
    return .{ .name = name, .accum = .none, .depth = depth, .out = .f32, .served = served(o), .nan = .{ .stated = k_.nan_rule }, .replaces = switch (o.mode) {
        .reference => null,
        .frozen => "ink-xpu-baseline's glue, dense and proj kernels, frozen in contract_inkling2_glue_upstream.cl",
        .paths => "the same op on each row (or each stream) alone",
    } };
}

pub fn kernel(self: *Case, i: usize) g.Kernel {
    return .{ .spec = spec(self.o, names[i]), .ctx = self, .vt = &vt, .control = if (self.o.plant != .none) .shapes else null };
}

const vt = g.hooks(Case);
