//! Planted controls for Ling's TFQ6 kernels: one source edit a kernel, which gate 3 or 4 must report.
const std = @import("std");
const contract = @import("contract");
const ling = @import("ling_metal");

pub const Which = enum { rows, split, split_out, plan, swiglu, sum, window_dense, window_split };

pub fn function(w: Which) []const u8 {
    return switch (w) {
        .rows => "tf_ling_tfq6_rows_a16_bf16",
        .split => "tf_ling_tfq6_split_a16",
        .split_out => "tf_ling_tfq6_split_out_a16_bf16",
        .plan => "tf_ling_tfq6_plan",
        .swiglu => "tf_ling_tfq6_swiglu",
        .sum => "tf_ling_tfq6_sum",
        .window_dense => "tf_ling_tfq6_window_dense",
        .window_split => "tf_ling_tfq6_window_split",
    };
}

/// The routed experts' two decoders, with a form for slots of 1, 2, 2 or 3, and 2 or more pairs; then Ling's own two.
pub const Expert = enum { gate_up, down, window_gate_up, window_down };
pub const expert_forms = [4][]const u8{ "m1", "m2", "m23", "mu" };

pub fn expertFunction(w: Expert) []const u8 {
    return switch (w) {
        .gate_up => "tfq6_dsv41_gu_8sg_ks8",
        .down => "tfq6_dsv41_down_tr8_ks6",
        .window_gate_up => "tf_ling_tfq6_window_gate_up",
        .window_down => "tf_ling_tfq6_window_down",
    };
}

pub fn expertControlName(w: Expert) []const u8 {
    return switch (w) {
        .gate_up => "control: metal ling tfq6 experts' gate and up, block sums in FP16",
        .down => "control: metal ling tfq6 experts' down, block sums in FP16",
        .window_gate_up => "control: metal ling tfq6 window_gate_up, a slot's fifth row and later read its first four",
        .window_down => "control: metal ling tfq6 window_down, every block row takes the first one's scales",
    };
}

fn expertEdit(w: Expert) Edit {
    return switch (w) {
        // the shared files' default
        .gate_up, .down => .{ .from = "#define TFQ6_SUM4 float4", .to = "#define TFQ6_SUM4 half4" },
        .window_gate_up => .{ .from = "const device half* x = X + r * K;", .to = "const device half* x = X;" },
        .window_down => .{ .from = "scales + d.d_sc_off + rb * n_bc, act", .to = "scales + d.d_sc_off, act" },
    };
}

/// The routed experts' library, with `w`'s edit when `control`.
pub fn expertText(a: std.mem.Allocator, w: Expert, control: bool) ![]u8 {
    return edited(a, ling.tfq6_moe, if (control) expertEdit(w) else null);
}

fn edited(a: std.mem.Allocator, plain: []const u8, change: ?Edit) ![]u8 {
    const e = change orelse return a.dupe(u8, plain);
    if (std.mem.count(u8, plain, e.from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, plain, e.from, e.to);
}

/// The library `fun`, or a fixed-rate form of it, is built from.
pub fn source(fun: []const u8) error{UnknownLaunch}![]const u8 {
    for (std.enums.values(Expert)) |w| if (std.mem.startsWith(u8, fun, expertFunction(w))) return ling.tfq6_moe;
    for ([_]Which{ .plan, .swiglu, .sum, .window_dense, .window_split }) |w| if (std.mem.eql(u8, fun, function(w))) return ling.tfq6_moe;
    for ([_]Which{ .rows, .split, .split_out }) |w| if (std.mem.startsWith(u8, fun, function(w))) return ling.tfq6_dense;
    return error.UnknownLaunch;
}

pub fn controlName(w: Which) []const u8 {
    return switch (w) {
        .rows => "control: metal ling tfq6 rows, every group reads the first eight rows",
        .split => "control: metal ling tfq6 split, every block row takes the first one's scales",
        .split_out => "control: metal ling tfq6 split_out, every row finishes the first row's sums",
        .plan => "control: metal ling tfq6 plan, a slot's first pair ignores the experts before it",
        .swiglu => "control: metal ling tfq6 swiglu, up takes the gate's values",
        .sum => "control: metal ling tfq6 sum, a row's experts are read in pick order",
        .window_dense => "control: metal ling tfq6 window_dense, every block row takes the first one's scales",
        .window_split => "control: metal ling tfq6 window_split, a later pass takes the first one's scales",
    };
}

const Edit = struct { from: []const u8, to: []const u8 };

fn edit(w: Which) Edit {
    return switch (w) {
        .rows => .{ .from = "X_e = X_rot + ulong(m0) * P.k;", .to = "X_e = X_rot;" },
        .split => .{
            .from = "sc_row = scales + ulong(rb) * n_bc;\n    const float unit",
            .to = "sc_row = scales;\n    const float unit",
        },
        .split_out => .{ .from = "ys = Y + ulong(gid.y) * P.n + r0;", .to = "ys = Y + r0;" },
        .plan => .{ .from = "slots[slot + 1u] = before.x + done;", .to = "slots[slot + 1u] = done;" },
        .swiglu => .{ .from = "((ulong(a.n_pairs) + pos) * n_rb + rb)", .to = "(ulong(pos) * n_rb + rb)" },
        .sum => .{ .from = "eout[ulong(from[j]) * a.hidden", .to = "eout[(first + min(s + j, a.topk - 1u)) * a.hidden" },
        .window_dense => .{
            .from = "sc = scales + rb * n_bc;\n  const device float* x",
            .to = "sc = scales;\n  const device float* x",
        },
        .window_split => .{ .from = "float(sc[base + i]) * unit", .to = "float(sc[i]) * unit" },
    };
}

/// `w`'s library, with its control's edit when `control`.
pub fn text(a: std.mem.Allocator, w: Which, control: bool) ![]u8 {
    return edited(a, try source(function(w)), if (control) edit(w) else null);
}

test "ling tfq6 source control: each edit hits once, and every launch names its kernel" {
    const a = std.testing.allocator;
    for (std.enums.values(Which)) |w| {
        const plain = try text(a, w, false);
        defer a.free(plain);
        const faulty = try text(a, w, true);
        defer a.free(faulty);
        try std.testing.expect(!std.mem.eql(u8, plain, faulty));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, faulty, edit(w).from));
    }
    var launches: usize = 0;
    for (contract.registry.all_metal) |d| if (std.mem.startsWith(u8, d.name, "metal ling tfq6 ")) {
        const fun = d.name["metal ling tfq6 ".len..];
        try std.testing.expect(std.mem.indexOf(u8, try source(fun), fun) != null);
        launches += 1;
    };
    try std.testing.expectEqual(@as(usize, 23), launches);
    for (std.enums.values(Expert)) |w| {
        const faulty = try expertText(a, w, true);
        defer a.free(faulty);
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, faulty, expertEdit(w).from));
    }
}

test {
    _ = @import("metal_ling_tfq6_ref.zig");
    _ = @import("metal_ling_tfq6_experts_ref.zig");
}
