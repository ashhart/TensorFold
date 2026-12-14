//! Compare the complete A8 prompt pipeline with the two scalar projections on the same guarded inputs.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const tfq6 = @import("contract_tfq6.zig");
const c = core.contract.spec;
const g = core.contract.gates;

pub const Scratch = struct {
    gu: hip.tfq6.FusedGuScratch = undefined,
    down: hip.tfq6.FusedDownScratch = undefined,
};

// Shapes describe gate/up. Down reverses n and k. Keep each strip intact across both LDS tile sizes.
const shapes = [_]c.Shape{
    .{ .rows = 8, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 256, .k = 128 },
    .{ .rows = 1, .n = 128, .k = 128 },
    .{ .rows = 16, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 256, .k = 128 },
    .{ .rows = 31, .n = 128, .k = 256 },
    .{ .rows = 32, .n = 128, .k = 256 },
    .{ .rows = 33, .n = 256, .k = 128 },
    .{ .rows = 63, .n = 128, .k = 256 },
    .{ .rows = 64, .n = 128, .k = 512 },
    .{ .rows = 97, .n = 256, .k = 128 },
    .{ .rows = 127, .n = 256, .k = 128 },
    .{ .rows = 128, .n = 512, .k = 2048 },
    .{ .rows = 129, .n = 128, .k = 256 },
};

const vt: g.VTable = blk: {
    var v = g.hooks(tfq6.Case);
    v.prepare = prepare;
    v.run = run;
    v.replaced = replaced;
    v.check = check;
    break :blk v;
};

pub fn kernel(x: *tfq6.Case) g.Kernel {
    x.one_item = true;
    x.pipeline = .{};
    return .{
        .ctx = x,
        .vt = &vt,
        .spec = .{
            .name = if (x.f32_io) "hip tfq6 prep + fused WMMA gate/up + down (f32)" else "hip tfq6 prep + fused WMMA gate/up + down (bf16)",
            .replaces = "tf_tfq6_moe_gu_a8 then tf_tfq6_moe_down_a8",
            .nan = .{ .stated = "byte-identical to scalar A8 with mixed finite and non-finite rows" },
            .out = if (x.f32_io) .f32 else .bf16,
            // Replacement contract: the two scalar entries test accumulation precision separately.
            .accum = .none,
            .depth = tfq6.depthOf,
            .served = if (x.profile == .smoke) shapes[0..2] else &shapes,
        },
    };
}

fn flags(x: *const tfq6.Case) hip.tfq6.Flags {
    return .{ .in_f32 = x.f32_io, .out_f32 = x.f32_io };
}

fn prepare(ctx: *anyopaque, shape: c.Shape, fill: g.Fill, seed: u64) anyerror!bool {
    const x: *tfq6.Case = @ptrCast(@alignCast(ctx));
    if (!try x.prepare(shape, fill, seed)) return false;
    const r = &x.rig;
    const gu_bytes = shape.rows * shape.k * 4;
    const dn_bytes = hip.tfq6.fusedDownScratchBytes(shape.rows, shape.n) orelse return error.Invalid;
    x.pipeline = .{
        .gu = hip.tfq6.fusedGuScratch(try r.scratch(gu_bytes), gu_bytes, shape.rows, shape.k) orelse return error.Invalid,
        .down = hip.tfq6.fusedDownScratch(try r.scratch(dn_bytes), shape.rows, shape.n) orelse return error.Invalid,
    };

    // Save an independent copy before the rig reuses its download buffer for the fused result.
    const elem: usize = if (x.f32_io) 4 else 2;
    const act = try r.scratch(shape.rows * shape.n * elem);
    const y = try r.scratch(x.count() * elem);
    try hip.tfq6.moeGuWith(r.r, x.fns.moe_gu_a8, x.layer, x.dx, x.ditems, x.dmembers, act, 1, x.x_div, x.layer.dims, x.act_mode, x.param0, x.param1, flags(x), r.s.handle);
    try hip.tfq6.moeDownWith(r.r, x.fns.moe_down_a8, x.layer, act, x.ditems, x.dmembers, y, 1, flags(x), r.s.handle);
    x.want_bytes = try x.arena.allocator().dupe(u8, try r.bytes(y, x.count() * elem));
    return true;
}

fn run(ctx: *anyopaque) anyerror!void {
    const x: *tfq6.Case = @ptrCast(@alignCast(ctx));
    const r = &x.rig;
    const sc = x.pipeline.?;
    try hip.tfq6.moePrepGuA8(r.r, x.fns, x.layer, x.dx, x.ditems, x.dmembers, sc.gu, 1, x.x_div, x.layer.dims, flags(x), r.s.handle);
    try hip.tfq6.moeGuA8WmmaFused(r.r, x.fns, x.layer, sc.gu, x.ditems, sc.down, 1, x.act_mode, x.param0, x.param1, flags(x), r.s.handle);
    try hip.tfq6.moeDownA8WmmaFused(r.r, x.fns, x.layer, sc.down, x.ditems, x.dmembers, x.dout, 1, flags(x), r.s.handle);
    try r.s.synchronize();
}

fn replaced(ctx: *anyopaque) anyerror![]const u8 {
    const x: *tfq6.Case = @ptrCast(@alignCast(ctx));
    return x.want_bytes;
}

fn check(ctx: *anyopaque, _: g.Gate) anyerror!?[]const u8 {
    const x: *tfq6.Case = @ptrCast(@alignCast(ctx));
    const got = try x.rig.outputBytes();
    if (!std.mem.eql(u8, got, x.want_bytes)) return "fused result differs from the scalar A8 projections";
    const stride: usize = if (x.f32_io) 4 else 2;
    var nonfinite: usize = 0;
    for (0..x.count()) |i| {
        const end = (i + 1) * stride;
        const hi = std.mem.readInt(u16, got[end - 2 ..][0..2], .little);
        if (hi & 0x7f80 == 0x7f80) nonfinite += 1;
    }
    if (nonfinite == 0 or nonfinite == x.count()) return "expected a mix of finite and non-finite outputs";
    return null;
}
