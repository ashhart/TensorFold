//! TFQ6 scalar A8 symbols as contract cases, bytes held to main's kernels and the host (shapes: contract_tfq6_matrix).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const tfq6 = @import("contract_tfq6.zig");
const matrix = @import("contract_tfq6_matrix.zig");
const Profile = @import("contract_entry.zig").Profile;

const c = core.contract.spec;
const Case = tfq6.Case;

/// A scalar A8 symbol named outright, its bytes held to main's copy and the host; a control: to main's alone.
pub fn case(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, fns: hip.tfq6.Fns, f: hip.Function, old: hip.Function, comptime sym: matrix.Symbol, comptime f32_io: bool, comptime pad: bool, comptime ctl: bool, profile: Profile) Case {
    var x = Case.init(a, r, s, fns, f, sym.op, true, f32_io, ctl, false, profile);
    x.old = old;
    x.one_item = true;
    x.pad = @intFromBool(pad);
    x.spec = comptime spec(sym, f32_io, pad, ctl);
    return x;
}

fn spec(comptime sym: matrix.Symbol, comptime f32_io: bool, comptime pad: bool, comptime ctl: bool) c.Spec {
    const io = if (f32_io) "fp32" else "bf16";
    const what = if (pad) "weights 4 bytes past 16" else "every strip path";
    const list = if (ctl) &[_]matrix.Shape{sym.planted} else if (pad) sym.misaligned else sym.served;
    var served: [list.len]c.Shape = undefined;
    for (list, &served) |x, *y| y.* = .{ .rows = x.rows, .n = x.n, .k = x.k };
    const done = served;
    return .{
        .name = if (ctl) "control: " ++ sym.control ++ " differs from main's " ++ sym.old else "hip " ++ sym.name ++ " == main's and host exact, " ++ what ++ " (" ++ io ++ ")",
        .accum = .none,
        .depth = tfq6.depthOf,
        .ops = if (sym.op == .gu) 24 else 16,
        .out = if (f32_io) .f32 else .bf16,
        .nan = .{ .stated = tfq6.nan_rule },
        .served = &done,
    };
}
