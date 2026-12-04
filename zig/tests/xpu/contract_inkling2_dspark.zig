//! Inkling 2's XPU DSpark kernels under the contract: every registration (host model, baseline bytes, rows, controls).
const std = @import("std");
const k_ = @import("contract_inkling2_dspark_case.zig");

pub const Case = k_.Case;
pub const Options = k_.Options;
const c = k_.c;
const g = k_.g;

/// Per kernel: its host model (where there is one), the frozen baseline's bytes, each row apart; then the controls.
pub const registrations = blk: {
    var list: [64]Options = undefined;
    var n: usize = 0;
    const plain = [_]Options{
        .{ .op = .prep },
        .{ .op = .attn },
        .{ .op = .mix },
        .{ .op = .mix, .mode = .frozen },
        .{ .op = .mix, .mode = .rows },
        .{ .op = .addnorm },
        .{ .op = .addnorm, .mode = .frozen },
        .{ .op = .addnorm, .mode = .rows },
        .{ .op = .embed },
        .{ .op = .embed, .mode = .frozen },
        .{ .op = .prep, .mode = .frozen },
        .{ .op = .prep, .mode = .rows },
        .{ .op = .attn, .mode = .frozen },
        .{ .op = .silu },
        .{ .op = .silu, .mode = .frozen },
        .{ .op = .rnn },
        .{ .op = .rnn, .mode = .frozen },
        .{ .op = .gates },
        .{ .op = .gates, .mode = .frozen },
        .{ .op = .step },
        .{ .op = .step, .mode = .frozen },
    };
    const planted = [_]Options{
        .{ .op = .mix, .plant = .sum },
        .{ .op = .mix, .mode = .frozen, .plant = .sum },
        .{ .op = .addnorm, .plant = .sum },
        .{ .op = .step, .plant = .sum },
        .{ .op = .addnorm, .plant = .add },
        .{ .op = .addnorm, .mode = .frozen, .plant = .add },
        .{ .op = .silu, .plant = .silu },
        .{ .op = .silu, .mode = .frozen, .plant = .silu },
        .{ .op = .gates, .plant = .gate },
        .{ .op = .gates, .mode = .frozen, .plant = .gate },
        .{ .op = .step, .plant = .tie },
        .{ .op = .step, .mode = .frozen, .plant = .tie },
        .{ .op = .attn, .mode = .frozen, .plant = .merge },
        .{ .op = .mix, .plant = .math },
        .{ .op = .embed, .plant = .math },
        .{ .op = .silu, .plant = .math },
        .{ .op = .gates, .plant = .math },
        .{ .op = .step, .plant = .math },
        .{ .op = .attn, .mode = .frozen, .plant = .math },
        .{ .op = .prep, .plant = .sum },
        .{ .op = .prep, .plant = .math },
        .{ .op = .attn, .plant = .merge },
        .{ .op = .attn, .plant = .math },
    };
    for (plain ++ planted) |o| {
        list[n] = o;
        n += 1;
    }
    var out: [n]Options = undefined;
    @memcpy(&out, list[0..n]);
    break :blk out;
};

fn kernelName(o: Options) []const u8 {
    return switch (o.op) {
        .mix => "dsp_mix (XPU-DSPARK-MIX)",
        .addnorm => "dsp_addnorm (XPU-DSPARK-ADDNORM)",
        .embed => "dsp_embed (XPU-DSPARK-EMBED)",
        .prep => "dsp_prep (XPU-DSPARK-PREP)",
        .attn => "dsp_attn and dsp_merge (XPU-DSPARK-ATTN)",
        .silu => "dsp_silu (XPU-DSPARK-SILU)",
        .rnn => "dsp_rnn_in (XPU-DSPARK-RNN-IN)",
        .gates => "dsp_gates (XPU-DSPARK-GATES)",
        .step => "dsp_step_a and dsp_step_b (XPU-DSPARK-STEP)",
    };
}

fn nameOf(comptime o: Options) []const u8 {
    const how = switch (o.mode) {
        .reference => "against the host model of its arithmetic and the card's own exp, rsqrt and tanh, bit for bit",
        .frozen => "against the frozen ink-xpu-baseline kernel",
        .rows => "each row apart",
    };
    const what = switch (o.plant) {
        .none => "",
        .sum => "control: a work-group's sub-group partials added last to first, ",
        .add => "control: the residual sum cut to bf16 instead of rounded, ",
        .silu => "control: silu's own rounding dropped, ",
        .gate => "control: the gate's complement left unrounded, ",
        .tie => "control: a tie in the pick going to the highest id, ",
        .merge => "control: the attention chunks folded last to first, ",
        .math => "control: exp, rsqrt and tanh a ten-thousandth off, ",
    };
    return std.fmt.comptimePrint("{s}inkling2 xpu dspark {s} {s}", .{ what, kernelName(o), how });
}

const names = blk: {
    var n: [registrations.len][]const u8 = undefined;
    for (registrations, 0..) |o, i| n[i] = nameOf(o);
    break :blk n;
};

fn depth(_: c.Shape) usize {
    return 1;
}

pub fn spec(o: Options, name: []const u8) c.Spec {
    return .{ .name = name, .accum = .none, .depth = depth, .out = .f32, .served = Case.served(o.op), .nan = .{ .stated = k_.nan_rule }, .replaces = switch (o.mode) {
        .reference => null,
        .frozen => "ink-xpu-baseline's DSpark kernels, frozen in contract_inkling2_dspark_upstream.cl",
        .rows => "the same op on each row alone",
    } };
}

pub fn kernel(self: *Case, i: usize) g.Kernel {
    return .{ .spec = spec(self.o, names[i]), .ctx = self, .vt = &vt, .control = if (self.o.plant != .none) .shapes else null };
}

const vt = g.hooks(Case);
