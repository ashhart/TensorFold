//! Compiled by the host runner. Device execution is restricted to the active gfx1151 ordinal.
const std = @import("std");
const hip = @import("hip");
const t = @import("trial.zig");
const Ops = @import("nemochonk_ops").Ops;
const Profile = @import("../contract_entry.zig").Profile;

pub const mxfp4 = runner(@import("contract_experts.zig").cases);
pub const dense = runner(@import("contract_dense.zig").cases);
pub const gdp = runner(@import("contract_gdp.zig").cases);
pub const dsa = runner(@import("contract_dsa.zig").cases);

fn runner(comptime cases: anytype) fn (std.mem.Allocator, std.Io, Profile) anyerror!t.g.Tally {
    return struct {
        fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!t.g.Tally {
            var r = try hip.Runtime.open();
            defer r.close();
            const Current = *const fn (*c_int) callconv(.c) hip.abi.Result;
            const get = r.lib.lookup(Current, "hipGetDevice") orelse return error.MissingSymbol;
            var ordinal: c_int = undefined;
            try hip.runtime.check(get(&ordinal));
            var ctx = try hip.Context.init(&r, ordinal);
            defer ctx.deinit();
            var stream = try hip.Stream.init(&r);
            defer stream.deinit();
            var ops = try Ops.load(&r, ordinal);
            defer ops.unload();
            var rig: t.Rig = .{ .a = a, .r = &r, .s = stream };
            defer rig.deinit();
            var suite: t.Suite = .{ .rig = &rig, .ops = &ops, .full = profile == .full };
            try cases(&suite);
            return suite.tally;
        }
    }.run;
}
