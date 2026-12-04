//! Inkling 2's XPU loop under the contract: every registration (host model, baseline bytes, paths, rows, controls).
const std = @import("std");
const k_ = @import("contract_inkling2_loop_case.zig");
const gates_k = @import("contract_inkling2_loop_gates.zig");
const msg_k = @import("contract_inkling2_loop_msg.zig");

pub const Case = k_.Case;
pub const Options = k_.Options;
const c = k_.c;
const g = k_.g;
const Op = k_.Op;

/// Per op: the host model, the frozen baseline's bytes, the other path's, each row alone; then the planted controls.
pub const registrations = blk: {
    var list: [64]Options = undefined;
    var n: usize = 0;
    const plain = [_]Options{
        .{ .op = .down },
        .{ .op = .down, .mode = .frozen },
        .{ .op = .down, .mode = .rows },
        .{ .op = .up, .path = .decode },
        .{ .op = .up, .path = .decode, .mode = .frozen },
        .{ .op = .up, .path = .decode, .mode = .rows },
        .{ .op = .up, .path = .prompt },
        .{ .op = .up, .path = .prompt, .mode = .frozen },
        .{ .op = .up, .path = .prompt, .mode = .rows },
        .{ .op = .up, .mode = .paths },
        .{ .op = .msg },
        .{ .op = .msg, .mode = .frozen },
        .{ .op = .msg, .mode = .rows },
        .{ .op = .msg, .mode = .paths },
    };
    const planted = [_]Options{
        .{ .op = .down, .plant = .part },
        .{ .op = .down, .mode = .frozen, .plant = .part },
        .{ .op = .down, .plant = .round },
        .{ .op = .down, .mode = .frozen, .plant = .round },
        // the gate down as it was before it read the launch before it: red only when work runs before each launch
        .{ .op = .down, .plant = .cr0 },
    };
    // the same old form with nothing running before it passes: the control is red because of the work before each run
    const alone = [_]Options{
        .{ .op = .down, .plant = .cr0, .alone = true },
    };
    const planted2 = [_]Options{
        .{ .op = .up, .path = .decode, .plant = .block },
        .{ .op = .up, .path = .decode, .mode = .frozen, .plant = .block },
        .{ .op = .up, .path = .prompt, .plant = .block },
        .{ .op = .up, .path = .decode, .plant = .math },
        .{ .op = .up, .path = .prompt, .plant = .math },
        .{ .op = .msg, .plant = .sum },
        .{ .op = .msg, .mode = .frozen, .plant = .sum },
        .{ .op = .msg, .plant = .score },
        .{ .op = .msg, .plant = .state },
        .{ .op = .msg, .plant = .term },
        .{ .op = .msg, .mode = .frozen, .plant = .term },
        .{ .op = .msg, .plant = .recip },
        .{ .op = .msg, .plant = .math },
        .{ .op = .msg, .mode = .frozen, .plant = .math },
    };
    for (plain ++ planted ++ alone ++ planted2) |o| {
        list[n] = o;
        n += 1;
    }
    var out: [n]Options = undefined;
    @memcpy(&out, list[0..n]);
    break :blk out;
};

fn kernelName(o: Options) []const u8 {
    return switch (o.op) {
        .down => "ink2_gate_down (XPU-GATE-DOWN)",
        .up => if (o.path == .prompt) "ink2_gate_out_p (XPU-GATE-UP-R64, prompt rows)" else if (o.path == .decode) "ink2_gate_out (XPU-GATE-UP-R64, decode rows)" else "ink2_gate_out against ink2_gate_out_p (XPU-GATE-UP-R64)",
        .msg => "ink2_message (XPU-MSG)",
    };
}

fn nameOf(comptime o: Options) []const u8 {
    const how = switch (o.mode) {
        .reference => switch (o.op) {
            .down => "against the DPAS model of its twelve sub-group chains, bit for bit",
            .up => "against the DPAS model of its four k16 products and the card's own tanh, bit for bit",
            .msg => "against the fp32 model of its sums, softmax and norm and the card's own exp and rsqrt, bit for bit",
        },
        .frozen => "against the frozen ink-xpu-baseline kernel",
        .paths => if (o.op == .msg) "each layer apart" else "the decode kernel against the prompt kernel",
        .rows => "each row apart",
    };
    const what = switch (o.plant) {
        .none => "",
        .sum => "control: the last sub-group's partial of a norm read as the first, ",
        .part => "control: the first and last chains of the down projection swapped, ",
        .block => "control: the four 16-input blocks of a gate output chained last to first, ",
        .round => "control: the down projection cut to bf16 instead of rounded, ",
        .recip => "control: the softmax's and the norm's divide a multiply by the inverse, ",
        .score => "control: the score's scale folded before it is applied, ",
        .state => "control: the states of a message added last to first, ",
        .term => "control: a state's term scaled after its weight, ",
        .math => "control: exp, rsqrt and tanh a few ulp off, ",
        .cr0 => "control: the down projection as it was before it read the launch before it, ",
    };
    const alone = if (o.alone) " (nothing runs before it)" else "";
    return std.fmt.comptimePrint("{s}inkling2 xpu loop {s} {s}{s}", .{ if (o.alone) "the old form: " else what, kernelName(o), how, alone });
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
        .down => gates_k.down.served(),
        .up => gates_k.up.served(),
        .msg => msg_k.msg.served(),
    };
}

pub fn spec(o: Options, name: []const u8) c.Spec {
    return .{ .name = name, .accum = .none, .depth = depth, .out = .f32, .served = served(o), .nan = .{ .stated = k_.nan_rule }, .replaces = switch (o.mode) {
        .reference => null,
        .frozen => "ink-xpu-baseline's loop kernels, frozen in contract_inkling2_loop_upstream.cl",
        .paths => "the same op by its other path",
        .rows => "the same op on each row alone",
    } };
}

pub fn kernel(self: *Case, i: usize) g.Kernel {
    return .{ .spec = spec(self.o, names[i]), .ctx = self, .vt = &vt, .control = if (self.o.plant != .none and !self.o.alone) .shapes else null };
}

const vt = g.hooks(Case);
