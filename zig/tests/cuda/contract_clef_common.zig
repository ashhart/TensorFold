//! Shared CUDA launch and rounding operations for the Clef-2 contract fixtures.
const cuda = @import("cuda");
const c = @import("core").contract.spec;
const g = @import("core").contract.gates;
pub const Rig = @import("contract_rig.zig").Rig;

/// Release both the device allocations and the host arena after each kernel's gates.
pub fn hooks(comptime T: type) g.VTable {
    const H = struct {
        fn release(ctx: *anyopaque) void {
            const self: *T = @ptrCast(@alignCast(ctx));
            self.rig.finishGates();
            _ = self.arena.reset(.free_all);
        }
    };
    var vt = g.hooks(T);
    vt.release = H.release;
    return vt;
}

pub fn launch(rig: *Rig, f: cuda.Function, gx: usize, gy: usize, threads: usize, values: anytype) !void {
    var args: cuda.Args = .{};
    inline for (values) |v| args.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(gx), .y = @intCast(gy) }, .block = .{ .x = @intCast(threads) } }, rig.s, &args);
    try rig.s.synchronize();
}

/// Restore an in-place destination from a guarded, immutable input before each repeat.
pub fn copy(rig: *Rig, dst: u64, src: u64, bytes: usize) !void {
    const buffer: cuda.DeviceBuffer = .{ .d = rig.gpu.d, .ptr = dst, .len = bytes, .borrowed = true };
    try buffer.copyFrom(0, src, bytes, rig.s.handle);
}

pub fn bf(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub fn narrow(x: f64, acc: c.Accum) f64 {
    return switch (acc) {
        .none => x,
        .f32 => @as(f32, @floatCast(x)),
        .f16 => @as(f16, @floatCast(x)),
        .bf16 => bf(x),
    };
}
