//! A BF16 shared expert as extra blocks of the TFQ5 MoE launches, with the lane matmul's sums and roundings.
const std = @import("std");
const builtin = @import("builtin");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const fmt = @import("tfq3_format.zig");
const tfq5 = fmt.tfq5;
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const module = @import("module.zig");
const qmmf = @import("qmmf.zig");
const moe = @import("tfq5_moe.zig");
const base = @import("tfq5.zig");

/// bf16 rows in, fp32 y out, fp32 activations: as Flash Next runs the routed experts.
const flags: u32 = 6;

/// tfq5_moe_shared.cuh Tfq5Shared, passed by value after the routed kernels' own arguments.
pub const Args = extern struct {
    gate: u64,
    up: u64,
    down: u64,
    x: u64,
    act: u64,
    y: u64,
    gate_scale: f32,
    up_scale: f32,
    down_scale: f32,
    rows: u32,
    dims: u32,
    width: u32,
    x_stride: u32,
    ldy: u32,
    slices: u32,
    extra: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 88);
}

/// The shared expert: three BF16 lane weights, its bf16 act rows and the first row's slot of y.
pub const Shared = struct { gate: qmmf.Weight, up: qmmf.Weight, down: qmmf.Weight, act: u64, y: u64, ldy: usize };

fn pdlSupported(d: *const Driver) bool {
    if (builtin.is_test) return false;
    var dev: abi.Device = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    var major: c_int = 0;
    if (d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) != abi.success) return false;
    return major >= 9;
}

/// The routed kernels with the shared expert's blocks ahead of theirs.
pub const Fns = struct {
    gu: module.Function,
    down: module.Function,
    pdl: bool = false,

    pub fn init(mod: module.Module) !Fns {
        return .{
            .gu = try mod.function("tf_tfq5_moe_gu_swiglu_sx"),
            .down = try mod.function("tf_tfq5_moe_down_sx"),
            .pdl = pdlSupported(mod.d),
        };
    }
};

/// Whether `sh` fits the kernels at `rows` x `dims`: BF16 gate/up of one shape and K slicing, down in one slice.
pub fn fits(sh: Shared, rows: usize, dims: usize) bool {
    const g = sh.gate;
    const sk = qmmf.slices(g);
    if (rows == 0 or rows > 64 or dims % 128 != 0 or g.mode != .bf16 or sh.up.mode != .bf16 or sh.down.mode != .bf16) return false;
    if (g.k != dims or sh.up.k != dims or sh.up.n != g.n or qmmf.slices(sh.up) != sk or g.n % 64 != 0) return false;
    if (sk == 0 or sk > 8 or (dims / 64) % sk != 0 or (g.n / 8) % (8 / sk) != 0) return false;
    return sh.down.k == g.n and sh.down.n == dims and qmmf.slices(sh.down) == 1;
}

/// Extra grid rows for `blocks` shared blocks in a grid of `x` by `z`.
pub fn extraRows(blocks: usize, x: usize, z: usize) u32 {
    return @intCast((blocks + x * z - 1) / (x * z));
}

/// Whether `rows` fit one chunk of launchMoe's activation scratch.
pub fn rowsFit(k: *const base.Kernels, l: moe.MoeLayer, top_k: u32, rows: usize) bool {
    const act = k.moe_act orelse return false;
    const scratch: moe.ActScratch = .{ .ptr = act.ptr, .elements = k.moe_act_floats, .fp32 = true };
    const cap = scratch.rowCapacity(top_k, l.inter) catch return false;
    return rows <= cap;
}

/// The shared expert's kernel arguments at `rows` (extra rows set by each launch).
pub fn args(sh: Shared, x: u64, x_stride: usize, rows: usize, dims: u32) Args {
    return .{
        .gate = sh.gate.codes,
        .up = sh.up.codes,
        .down = sh.down.codes,
        .x = x,
        .act = sh.act,
        .y = sh.y,
        .gate_scale = sh.gate.scale,
        .up_scale = sh.up.scale,
        .down_scale = sh.down.scale,
        .rows = @intCast(rows),
        .dims = dims,
        .width = sh.gate.n,
        .x_stride = @intCast(x_stride),
        .ldy = @intCast(sh.ldy),
        .slices = qmmf.slices(sh.gate),
    };
}

/// launchMoe (bf16 rows in, fp32 y out) for one chunk of `rows`, the shared expert in the same launches.
pub fn launch(k: *const base.Kernels, f: Fns, stream: Stream, l: moe.MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, mode: tfq5.MoeActMode, sh: Shared) !void {
    if (!fits(sh, rows, l.dims) or l.inter % 128 != 0 or x_stride < l.dims) return error.InvalidTfq5Geometry;
    if (!rowsFit(k, l, top_k, rows)) return error.Tfq5ScratchNotReserved;
    const act = k.moe_act.?.ptr;
    const s = args(sh, x, x_stride, rows, l.dims);
    try launchGu(f, stream, l, x, x_stride, picks, pick_stride, act, rows, top_k, mode, s);
    try launchDown(f, stream, l, act, picks, pick_stride, ey, out_slot_stride, rows, top_k, s);
}

/// Fused gate/up, as launchMoe runs it, with the shared gate/up and SwiGLU into `s.act`; fp32 `act`.
pub fn launchGu(f: Fns, stream: Stream, l: moe.MoeLayer, x: u64, x_stride: usize, picks: u64, pick_stride: u32, act: u64, rows: usize, top_k: u32, mode: tfq5.MoeActMode, shared: Args) !void {
    const slots: u32 = @intCast(rows * top_k);
    const gx = l.inter >> 7;
    var s = shared;
    s.extra = extraRows((s.width / 8) / (8 / s.slices), gx, 1);
    var a: launch_.Args = .{};
    for ([_]u64{ l.words, l.scales, l.su_sv, l.metas, l.lut_fp16, x, picks }) |v| a.add(v);
    a.add(act);
    for ([_]u32{ l.dims, l.inter, l.experts, top_k, pick_stride, @intCast(x_stride), @backingInt(mode) }) |v| a.add(v);
    a.add(@as(f32, 0.0));
    a.add(@as(f32, 0.0));
    a.add(flags);
    a.add(s);
    try launch_.launch(f.gu, .{ .grid = .{ .x = gx, .y = slots + s.extra }, .block = .{ .x = 256 }, .pdl = if (builtin.is_test) false else f.pdl }, stream, &a);
}

/// Down from fp32 `act` with the shared down into each row's slot `s.y`.
pub fn launchDown(f: Fns, stream: Stream, l: moe.MoeLayer, act: u64, picks: u64, pick_stride: u32, ey: u64, out_slot_stride: u32, rows: usize, top_k: u32, shared: Args) !void {
    var s = shared;
    s.extra = extraRows(l.dims / 128, l.dims >> 7, 1);
    var d: launch_.Args = .{};
    for ([_]u64{ l.words, l.scales, l.su_sv, l.metas, l.lut_fp16, act, picks, ey }) |v| d.add(v);
    for ([_]u32{ l.dims, l.inter, l.experts, top_k, pick_stride, out_slot_stride, flags }) |v| d.add(v);
    d.add(s);
    const slots: u32 = @intCast(rows * top_k);
    try launch_.launch(f.down, .{ .grid = .{ .x = l.dims >> 7, .y = slots + s.extra }, .block = .{ .x = 256 }, .pdl = if (builtin.is_test) false else f.pdl }, stream, &d);
}

test "shared in MoE: Qwen4-35B-A3B's shared expert fits up to 64 rows and takes 32 and 16 extra blocks" {
    const w = struct {
        fn bf16(n: u32, k: u32) qmmf.Weight {
            return .{ .mode = .bf16, .codes = 0x1000, .scales = 0, .n = n, .k = k, .npad = (n + 127) / 128 * 128 };
        }
    };
    const sh: Shared = .{ .gate = w.bf16(512, 2048), .up = w.bf16(512, 2048), .down = w.bf16(2048, 512), .act = 0, .y = 0, .ldy = 9 * 2048 };
    try std.testing.expectEqual(@as(u32, 4), qmmf.slices(sh.gate));
    try std.testing.expect(fits(sh, 1, 2048) and fits(sh, 64, 2048) and !fits(sh, 65, 2048) and !fits(sh, 1, 2560));
    try std.testing.expectEqual(@as(u32, 8), extraRows(32, 4, 1)); // fused gate/up
    try std.testing.expectEqual(@as(u32, 1), extraRows(16, 16, 1)); // down
    var fp4 = sh;
    fp4.down.mode = .fp4;
    try std.testing.expect(!fits(fp4, 1, 2048));
}
