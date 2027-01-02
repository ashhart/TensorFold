//! Compare production launches against independent one-row launches on the same device.
const std = @import("std");
const t = @import("trial.zig");

pub const Check = struct {
    rig: *t.Rig,
    ops: *const @import("nemochonk_ops").Ops,
    a: std.mem.Allocator,
    rand: std.Random,
    compared: usize = 0,

    pub fn input(d: *Check, data: anytype) !u64 {
        return d.rig.input(std.mem.sliceAsBytes(data));
    }

    pub fn bf16(d: *Check, n: usize) ![]u16 {
        const data = try d.a.alloc(u16, n);
        for (data) |*x| {
            const sign = d.rand.int(u16) & 0x8000;
            x.* = sign | (0x3c00 + (d.rand.int(u16) & 0x3ff));
        }
        return data;
    }

    pub fn weights(d: *Check, n: usize) !u64 {
        return d.input(try d.bf16(n));
    }

    pub fn snapshot(d: *Check, address: u64, n: usize) ![]const u8 {
        return d.a.dupe(u8, try d.rig.bytes(address, n));
    }

    pub fn equal(d: *Check, address: u64, want: []const u8) !void {
        const got = try d.rig.bytes(address, want.len);
        if (!std.mem.eql(u8, got, want)) {
            const at = std.mem.findDiff(u8, got, want).?;
            std.debug.print("NemoChonk mismatch at byte {d} of {d}: {x} != {x}\n", .{ at, want.len, got[at], want[at] });
            return error.NemochonkDifferential;
        }
        d.compared += want.len;
    }

    pub fn different(d: *Check, address: u64, bad: []const u8) !void {
        if (std.mem.eql(u8, try d.rig.bytes(address, bad.len), bad)) return error.NemochonkIndistinguishableControl;
    }
};

pub fn run(s: *t.Suite, name: []const u8, comptime check: fn (*Check) anyerror!void) !void {
    if (@import("builtin").is_test or !s.full) return;
    s.rig.reset();
    defer s.rig.reset();
    var arena = std.heap.ArenaAllocator.init(s.rig.a);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0xcf04b);
    var d = Check{ .rig = s.rig, .ops = s.ops, .a = arena.allocator(), .rand = prng.random() };
    try check(&d);
    if (!try s.rig.intact() or s.rig.overlap() or d.compared == 0) return error.NemochonkDifferentialGuard;
    std.debug.print("NemoChonk differential {s}: {d} bytes identical, guards intact\n", .{ name, d.compared });
}
