//! Inkling 2's XPU image tower under the contract: every registration (host model of the card's arithmetic, paths.
const std = @import("std");
const k_ = @import("contract_inkling2_vision_case.zig");
const ops_k = @import("contract_inkling2_vision_ops.zig");
const att_k = @import("contract_inkling2_vision_att.zig");

pub const Case = k_.Case;
pub const Options = k_.Options;
const c = k_.c;
const g = k_.g;
const Op = k_.Op;

const ops = [_]Op{ .gemm, .gemm_bf, .ln, .rope, .att, .embed, .gelu, .resid };

/// Per op: the host model, the other path; Mini-tiny's shapes; the controls.
pub const registrations = blk: {
    var list: [64]Options = undefined;
    var n: usize = 0;
    for ([_]bool{ false, true }) |tiny| for (ops) |op| {
        list[n] = .{ .op = op, .tiny = tiny };
        list[n + 1] = .{ .op = op, .mode = .paths, .tiny = tiny };
        n += 2;
    };
    const planted = [_]Options{
        .{ .op = .gemm, .plant = .kblock },
        .{ .op = .gemm_bf, .plant = .round },
        .{ .op = .ln, .plant = .sum },
        .{ .op = .ln, .plant = .round },
        .{ .op = .att, .plant = .score },
        .{ .op = .rope, .plant = .sign },
        .{ .op = .gelu, .plant = .merge },
        .{ .op = .embed, .plant = .pos },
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
        .gemm => "vit_gemm (XPU-VIT-GEMM-DPAS16, fp32 sums)",
        .gemm_bf => "vit_gemm (XPU-VIT-GEMM-DPAS16, bf16 rows)",
        .ln => "vit_ln (XPU-VIT-LN)",
        .rope => "vit_qkv (XPU-VIT-ROPE)",
        .att => "vit_score + vit_softmax + vit_pv (XPU-VIT-ATT)",
        .embed => "vit_embed + vit_pack",
        .gelu => "vit_bias_gelu + vit_gelu_rows (XPU-VIT-MERGE's activation)",
        .resid => "vit_residual",
    };
}

fn nameOf(comptime o: Options) []const u8 {
    const how = switch (o.mode) {
        .reference => switch (o.op) {
            .gemm, .gemm_bf => "against the DPAS model chained over K in blocks of 16, bit for bit",
            .ln => "against the fp32 model of its sums and the card's own rsqrt, bit for bit",
            .rope => "against the fp32 model of its bias, rounding and rotation, bit for bit",
            .att => "against the fp32 model of its dots, sums and the card's own exp, bit for bit",
            .embed => "against the fp32 model of its taps, bit for bit",
            .gelu => "against the fp32 model of its activation and the card's own erf, bit for bit",
            .resid => "against the fp32 model of its roundings, bit for bit",
        },
        .paths => if (o.op == .att) "each query apart" else if (o.op == .rope) "in chunks of 3 rows" else if (o.op == .embed) "each patch row apart" else "each row apart",
    };
    const chip = if (o.tiny) " (Mini-tiny's shapes)" else "";
    const what = switch (o.plant) {
        .none => "",
        .kblock => "control: the 16-wide K blocks chained last to first, ",
        .round => "control: the bf16 rounding cut to a truncation, ",
        .sum => "control: the last sub-group's partial of a norm read as the first, ",
        .score => "control: the score dot walked down the head dimension instead of up, ",
        .sign => "control: the rotary's partner term with the opposite sign, ",
        .merge => "control: the merger's activation left unrounded, ",
        .pos => "control: the summed position taps left unrounded before the patch row is added, ",
    };
    return std.fmt.comptimePrint("{s}inkling2 xpu vision {s} {s}{s}", .{ what, kernelName(o.op), how, chip });
}

const names = blk: {
    @setEvalBranchQuota(100000);
    var n: [registrations.len][]const u8 = undefined;
    for (registrations, 0..) |o, i| n[i] = nameOf(o);
    break :blk n;
};

fn depth(_: c.Shape) usize {
    return 1;
}

fn served(o: Options) []const c.Shape {
    return switch (o.op) {
        .gemm => ops_k.gemm.served(o.tiny),
        .gemm_bf => ops_k.gemm_bf.served(o.tiny),
        .ln => ops_k.ln.served(o.tiny),
        .rope => att_k.rope.served(o.tiny),
        .att => att_k.att.served(o.tiny),
        .embed => ops_k.embed.served(o.tiny),
        .gelu => ops_k.gelu.served(o.tiny),
        .resid => ops_k.resid.served(o.tiny),
    };
}

pub fn spec(o: Options, name: []const u8) c.Spec {
    return .{ .name = name, .accum = .none, .depth = depth, .out = .f32, .served = served(o), .nan = .{ .stated = k_.nan_rule }, .replaces = switch (o.mode) {
        .reference => null,
        .paths => "the same op on each row (or each query, patch row, chunk of rows) alone",
    } };
}

pub fn kernel(self: *Case, i: usize) g.Kernel {
    return .{ .spec = spec(self.o, names[i]), .ctx = self, .vt = &vt, .control = if (self.o.plant != .none) .shapes else null };
}

const vt = g.hooks(Case);
