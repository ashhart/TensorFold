//! SME2 dispatch foundation: runtime admission and an exact portable arithmetic contract, without SME instructions.
const std = @import("std");
const builtin = @import("builtin");
const rows = @import("cpu_rows.zig");
pub const native_instructions = false;
pub const required_hwcap2: u64 = (1 << 23) | (1 << 29) | (1 << 37);
pub const Capability = struct {
    aarch64_linux: bool = false,
    hwcap2: u64 = 0,
    pub fn ready(c: Capability) bool {
        return c.aarch64_linux and c.hwcap2 & required_hwcap2 == required_hwcap2;
    }
    pub fn require(c: Capability) !void {
        if (!c.ready()) return error.CpuSme2Unavailable;
    }
};
pub fn host() Capability {
    if (comptime builtin.cpu.arch == .aarch64 and builtin.os.tag == .linux) {
        const caps = std.os.linux.HWCAP.@"2";
        comptime std.debug.assert(required_hwcap2 == caps.SME | caps.SME_F32F32 | caps.SME2);
        const auxval = if (builtin.link_libc) std.c.getauxval else std.os.linux.getauxval;
        return .{ .aarch64_linux = true, .hwcap2 = auxval(std.elf.AT.HWCAP2) };
    }
    return .{};
}

// Keep this entry's eight-lane FMA order and BF16 rounding until a native replacement earns its own contract.
pub fn projectRange(t: rows.Tensor, x: []const f32, y: []f32, count: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    rows.projectRange(t, x, y, count, width, outputs, rounded, lo, hi);
}
pub fn project(t: rows.Tensor, x: []const f32, y: []f32, count: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
    try rows.projectOn(t, x, y, count, width, outputs, rounded, threads);
}

test "SME2 CPU capability: require aarch64 Linux and every OS-advertised SME2 F32 bit" {
    const t = std.testing;
    try t.expect(!native_instructions);
    try t.expectError(error.CpuSme2Unavailable, (Capability{}).require());
    try t.expectError(error.CpuSme2Unavailable, (Capability{ .hwcap2 = required_hwcap2 }).require());
    for ([_]u64{ 1 << 23, 1 << 29, 1 << 37 }) |missing| {
        try t.expectError(error.CpuSme2Unavailable, (Capability{ .aarch64_linux = true, .hwcap2 = required_hwcap2 & ~missing }).require());
    }
    try (Capability{ .aarch64_linux = true, .hwcap2 = required_hwcap2 }).require();
    if (builtin.cpu.arch != .aarch64 or builtin.os.tag != .linux) try t.expectError(error.CpuSme2Unavailable, host().require());
}
