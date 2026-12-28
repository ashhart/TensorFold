//! Planted controls for Ling's TFQ6 kernels: one source edit a kernel, which gate 3 or 4 must report.
const std = @import("std");
const contract = @import("contract");
const ling = @import("ling_metal");

pub const Which = enum { rows, split, split_out, plan, swiglu, sum };

pub fn function(w: Which) []const u8 {
    return switch (w) {
        .rows => "tf_ling_tfq6_rows_a16_bf16",
        .split => "tf_ling_tfq6_split_a16",
        .split_out => "tf_ling_tfq6_split_out_a16_bf16",
        .plan => "tf_ling_tfq6_plan",
        .swiglu => "tf_ling_tfq6_swiglu",
        .sum => "tf_ling_tfq6_sum",
    };
}

/// The routed experts' two decoders; each has a form for slots of 1, 2, 2 or 3, and 2 or more pairs.
pub const Expert = enum { gate_up, down };
pub const expert_forms = [4][]const u8{ "m1", "m2", "m23", "mu" };

pub fn expertFunction(w: Expert) []const u8 {
    return switch (w) {
        .gate_up => "tfq6_dsv41_gu_8sg_ks8",
        .down => "tfq6_dsv41_down_tr8_ks6",
    };
}

pub fn expertControlName(w: Expert) []const u8 {
    return switch (w) {
        .gate_up => "control: metal ling tfq6 experts' gate and up, block sums in FP16",
        .down => "control: metal ling tfq6 experts' down, block sums in FP16",
    };
}

/// The routed experts' library; the control sums a block in FP16, the shared files' default.
pub fn expertText(a: std.mem.Allocator, control: bool) ![]u8 {
    if (!control) return a.dupe(u8, ling.tfq6_moe);
    const from = "#define TFQ6_SUM4 float4";
    if (std.mem.count(u8, ling.tfq6_moe, from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, ling.tfq6_moe, from, "#define TFQ6_SUM4 half4");
}

/// The library `fun`, or a fixed-rate form of it, is built from.
pub fn source(fun: []const u8) error{UnknownLaunch}![]const u8 {
    for (std.enums.values(Expert)) |w| if (std.mem.startsWith(u8, fun, expertFunction(w))) return ling.tfq6_moe;
    for ([_]Which{ .plan, .swiglu, .sum }) |w| if (std.mem.eql(u8, fun, function(w))) return ling.tfq6_moe;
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
        .sum => .{ .from = "ulong(where[first + s]) * a.hidden", .to = "(first + s) * a.hidden" },
    };
}

/// `w`'s library, with its control's edit when `control`.
pub fn text(a: std.mem.Allocator, w: Which, control: bool) ![]u8 {
    const plain = try source(function(w));
    if (!control) return a.dupe(u8, plain);
    const e = edit(w);
    if (std.mem.count(u8, plain, e.from) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, plain, e.from, e.to);
}

test "ling tfq6 source control: each edit hits once, and every launch names its kernel" {
    const a = std.testing.allocator;
    for (std.enums.values(Which)) |w| {
        const plain = try text(a, w, false);
        defer a.free(plain);
        const edited = try text(a, w, true);
        defer a.free(edited);
        try std.testing.expect(!std.mem.eql(u8, plain, edited));
        try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, edited, edit(w).from));
    }
    var launches: usize = 0;
    for (contract.registry.all_metal) |d| if (std.mem.startsWith(u8, d.name, "metal ling tfq6 ")) {
        const fun = d.name["metal ling tfq6 ".len..];
        try std.testing.expect(std.mem.indexOf(u8, try source(fun), fun) != null);
        launches += 1;
    };
    try std.testing.expectEqual(@as(usize, 19), launches);
    const fp16 = try expertText(a, true);
    defer a.free(fp16);
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, fp16, "#define TFQ6_SUM4 float4"));
}

test {
    _ = @import("metal_ling_tfq6_ref.zig");
    _ = @import("metal_ling_tfq6_experts_ref.zig");
}
