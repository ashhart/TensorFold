//! Muse Glimmer's HIP head softcap, FP32 argmax, snap_copy and E4M3 widening under the gates.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const mg = @import("muse_glimmer_ops");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const m = @import("contract_muse_glimmer_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

fn depth(_: c.Shape) usize {
    return 0;
}

const softcap_smoke = [_]c.Shape{ .{ .rows = 1, .n = m.vocab, .k = 1 }, .{ .rows = 3, .n = m.vocab, .k = 1 } };
const softcap_full = softcap_smoke ++ [_]c.Shape{.{ .rows = 32, .n = m.vocab, .k = 1 }};

pub const Softcap = struct {
    const vt = g.hooks(Softcap);
    rig: Rig,
    ops: *const mg.Ops,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    x: []f64 = &.{},
    dev: struct { x: u64 = 0, out: u64 = 0 } = .{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, profile: Profile) Softcap {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *Softcap) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *Softcap) g.Kernel {
        const s: c.Spec = .{
            .name = "hip Muse Glimmer softcap",
            .accum = .none,
            .depth = depth,
            // scale, divide, clamp, tanh (two ulp), product
            .ops = 8,
            .out = .f32,
            .in_place = true,
            .nan = .{ .stated = "multiplies by output_multiplier, clamps u=scaled/cap to [-15,15], preserves NaN, saturates +/-Inf to +/-cap" },
            .served = m.pick(p.profile, &softcap_smoke, &softcap_full),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt };
    }

    pub fn count(p: *Softcap) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *Softcap, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.rows * shape.n > 64 << 20) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = p.count();
        const xf = try a.alloc(f32, n);
        // raw FP32 logits up to +-4000 cross the +-15 clamp after output_multiplier / cap
        m.randomF32(rng, xf, -4000, 4000);
        if (fill == .nonfinite) m.plantF32(xf, shape.n);
        p.x = try a.alloc(f64, n);
        for (p.x, xf) |*v, f| v.* = f;
        p.dev.x = try p.rig.input(std.mem.sliceAsBytes(xf));
        p.dev.out = try p.rig.output(n * 4);
        return true;
    }

    pub fn run(p: *Softcap) !void {
        const s = p.rig.s;
        const n = p.count();
        const dst: hip.DeviceBuffer = .{ .r = p.rig.r, .ptr = @ptrFromInt(p.dev.out), .len = n * 4 };
        try dst.copyFromAsync(0, p.dev.x, n * 4, s);
        try p.ops.softcap(s, p.dev.out, n, m.output_multiplier, m.softcap);
        try s.synchronize();
    }

    pub fn reference(p: *Softcap, want: []f64, mag: []f64) !void {
        const mult: f64 = m.output_multiplier;
        const cap: f64 = m.softcap;
        for (want, mag, p.x) |*w, *a, x| {
            const scaled = x * mult;
            if (std.math.isNan(scaled)) {
                w.* = std.math.nan(f64);
                a.* = 0;
                continue;
            }
            const u = std.math.clamp(scaled / cap, -15.0, 15.0);
            w.* = cap * std.math.tanh(u);
            a.* = @abs(w.*);
        }
    }
};

const argmax_smoke = [_]c.Shape{
    .{ .rows = 1, .n = m.vocab, .k = 1 },
    .{ .rows = 3, .n = 257, .k = 1 },
};
const argmax_full = argmax_smoke ++ [_]c.Shape{
    .{ .rows = 4, .n = 1024, .k = 1 },
    .{ .rows = 32, .n = m.vocab, .k = 1 },
};

/// `tf_mg_argmax_f32` under gates 1-4: exact FP32 first-max tie-break and first-NaN-wins ordering.
pub const ArgmaxF32 = struct {
    const vt = g.hooks(ArgmaxF32);
    rig: Rig,
    ops: *const mg.Ops,
    control: bool,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    want: []i32 = &.{},
    dev_x: u64 = 0,
    dev_out: u64 = 0,
    msg: [128]u8 = undefined,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, control: bool, profile: Profile) ArgmaxF32 {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .control = control, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *ArgmaxF32) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *ArgmaxF32) g.Kernel {
        const s: c.Spec = .{
            .name = if (p.control) "control: tf_mg_argmax_f32 drops last vocab element" else "hip Muse Glimmer argmax_f32",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "exact FP32 argmax: first NaN wins (as torch.argmax), else largest value with lowest-index tie-break" },
            .served = m.pick(p.profile, &argmax_smoke, &argmax_full),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null };
    }

    pub fn count(p: *ArgmaxF32) usize {
        return p.shape.rows * @sizeOf(i32);
    }

    pub fn prepare(p: *ArgmaxF32, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.rows * shape.n > 16 << 20) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = shape;
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4152);
        const rng = prng.random();
        const total = shape.rows * shape.n;
        const xf = try a.alloc(f32, total);
        m.randomF32(rng, xf, -20.0, 20.0);
        // Plant an exact maximum tie on row 0 and a last-element winner on the final row.
        if (shape.n >= 4) {
            xf[shape.n - 3] = 25.0;
            xf[shape.n - 1] = 25.0;
        }
        xf[total - 1] = 30.0;
        if (fill == .nonfinite) m.plantF32(xf, shape.n);
        p.want = try a.alloc(i32, shape.rows);
        for (0..shape.rows) |r| {
            const row = xf[r * shape.n ..][0..shape.n];
            var best: usize = 0;
            for (row, 0..) |v, i| {
                if (std.math.isNan(row[best])) break;
                if (std.math.isNan(v) or v > row[best]) best = i;
            }
            p.want[r] = @intCast(best);
        }
        p.dev_x = try p.rig.input(std.mem.sliceAsBytes(xf));
        p.dev_out = try p.rig.output(shape.rows * @sizeOf(i32));
        return true;
    }

    pub fn run(p: *ArgmaxF32) !void {
        const n = p.shape.n - @intFromBool(p.control and p.shape.n > 1);
        try p.ops.argmaxF32(p.rig.s, p.dev_x, p.shape.rows, n, p.dev_out);
        try p.rig.s.synchronize();
    }

    pub fn reference(_: *ArgmaxF32, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *ArgmaxF32, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        for (p.want, 0..) |w, r| {
            const actual = std.mem.readInt(i32, got[r * 4 ..][0..4], .little);
            if (actual != w) return try std.fmt.bufPrint(&p.msg, "row {d} argmax gave {d}, want {d}", .{ r, actual, w });
        }
        return null;
    }
};

pub const SnapMode = enum { scatter, gather, control_drop_last };

// rows = batch item count (up to snap_copy_max = 120), n = base slice bytes, k = unaligned offset (0 or 3).
const snap_smoke = [_]c.Shape{
    .{ .rows = 1, .n = 16384, .k = 0 },
    .{ .rows = 7, .n = 259, .k = 3 },
};
const snap_full = snap_smoke ++ [_]c.Shape{
    .{ .rows = 64, .n = 4096, .k = 0 },
    .{ .rows = mg.snap_copy_max, .n = 512, .k = 0 },
};

/// `tf_mg_snap_copy` under gates 1-4: scatter/gather, aligned & unaligned, nonfinite bit preservation, guard isolation.
pub const SnapCopy = struct {
    const vt = g.hooks(SnapCopy);
    rig: Rig,
    ops: *const mg.Ops,
    mode: SnapMode,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    batch: mg.SnapCopyBatch = .{},
    stage: u64 = 0,
    want: []u8 = &.{},

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, mode: SnapMode, profile: Profile) SnapCopy {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .mode = mode, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *SnapCopy) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *SnapCopy) g.Kernel {
        const s: c.Spec = .{
            .name = switch (p.mode) {
                .scatter => "hip Muse Glimmer snap_copy (scatter)",
                .gather => "hip Muse Glimmer snap_copy (gather)",
                .control_drop_last => "control: tf_mg_snap_copy drops last batch item",
            },
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "copies every byte verbatim, including NaN/Inf bit patterns, leaving untouched bytes intact" },
            .served = m.pick(p.profile, &snap_smoke, &snap_full),
        };
        return .{ .spec = s, .ctx = p, .vt = &vt, .control = if (p.mode == .control_drop_last) .shapes else null };
    }

    pub fn count(p: *SnapCopy) usize {
        return p.want.len;
    }

    pub fn prepare(p: *SnapCopy, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > mg.snap_copy_max or shape.n == 0) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x534e);
        const rng = prng.random();
        const pad: usize = shape.k;
        const item_stride = shape.n + pad + 16;
        const total = shape.rows * item_stride;
        const src_host = try a.alloc(u8, total);
        rng.bytes(src_host);
        if (fill == .nonfinite) {
            const bad = [_]u16{ 0x7fc0, 0x7f80, 0xff80, 0x8000, 0x7fff };
            for (0..shape.rows) |i| {
                const base = i * item_stride + pad;
                for (bad, 0..) |b, j| if (j * 2 + 2 <= shape.n) std.mem.writeInt(u16, src_host[base + j * 2 ..][0..2], b, .little);
            }
        }
        p.want = try a.alloc(u8, total);
        @memset(p.want, 0xff); // Rig poisons output buffers with 0xff
        for (0..shape.rows) |i| {
            const at = i * item_stride + pad;
            @memcpy(p.want[at..][0..shape.n], src_host[at..][0..shape.n]);
        }
        const scatter = p.mode != .gather;
        const src_dev = try p.rig.input(src_host);
        const dst_dev = try p.rig.output(total);
        p.stage = if (scatter) src_dev else dst_dev;
        const dev_base = if (scatter) dst_dev else src_dev;
        p.batch = .{ .count = @intCast(shape.rows), .way = if (scatter) 0 else 1 };
        for (0..shape.rows) |i| {
            const at: u32 = @intCast(i * item_stride + pad);
            p.batch.items[i] = .{ .dev = dev_base + at, .off = at, .len = @intCast(shape.n) };
        }
        return true;
    }

    pub fn run(p: *SnapCopy) !void {
        var b = p.batch;
        if (p.mode == .control_drop_last and b.count > 1) b.count -= 1;
        try p.ops.snapCopy(p.rig.s, p.stage, b);
        try p.rig.s.synchronize();
    }

    pub fn reference(_: *SnapCopy, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *SnapCopy, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        if (!std.mem.eql(u8, got, p.want)) return "snap_copy output bytes or untouched poison bytes differ";
        return null;
    }
};

const e4m3_smoke = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 1 },
    .{ .rows = 1, .n = 257, .k = 1 },
};
const e4m3_full = e4m3_smoke ++ [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 1 },
    .{ .rows = 1, .n = 4097, .k = 1 },
    .{ .rows = 1, .n = 65536, .k = 1 },
};

/// `tf_mg_e4m3_to_bf16` under gates 1-4: exhaustive 256-code OCP E4M3FN widening to BF16 and tail coverage.
pub const E4m3ToBf16 = struct {
    const vt = g.hooks(E4m3ToBf16);
    rig: Rig,
    ops: *const mg.Ops,
    control: bool,
    profile: Profile,
    arena: std.heap.ArenaAllocator,
    src_host: []u8 = &.{},
    src_dev: u64 = 0,
    dst_dev: u64 = 0,
    msg: [128]u8 = undefined,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, ops: *const mg.Ops, control: bool, profile: Profile) E4m3ToBf16 {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .ops = ops, .control = control, .profile = profile, .arena = .init(a) };
    }

    pub fn deinit(p: *E4m3ToBf16) void {
        p.rig.deinit();
        p.arena.deinit();
    }

    pub fn kernel(p: *E4m3ToBf16) g.Kernel {
        const s: c.Spec = .{
            .name = if (p.control) "control: tf_mg_e4m3_to_bf16 launched one element short" else "hip Muse Glimmer e4m3_to_bf16",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "exact OCP E4M3FN to BF16 widening; 0x7f/0xff become BF16 NaN, -0.0 stays -0.0" },
            .served = m.pick(p.profile, &e4m3_smoke, &e4m3_full),
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = p, .vt = &vt, .control = if (p.control) .shapes else null };
    }

    pub fn count(p: *E4m3ToBf16) usize {
        return p.src_host.len * 2;
    }

    pub fn prepare(p: *E4m3ToBf16, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const n = shape.rows * shape.n;
        if (n == 0 or n > 1 << 20) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        const a = p.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4534);
        const rng = prng.random();
        p.src_host = try a.alloc(u8, n);
        // First 256 elements sweep all 256 OCP E4M3FN byte values exhaustively; rest are random.
        for (p.src_host, 0..) |*b, i| {
            b.* = if (i < 256) @truncate(i) else rng.int(u8);
        }
        if (fill == .nonfinite) {
            const edges = [_]u8{ 0x7f, 0xff, 0x80, 0x00, 0x7e, 0xfe };
            for (edges, 0..) |e, i| if (i < n) {
                p.src_host[i] = e;
            };
        }
        p.src_dev = try p.rig.input(p.src_host);
        p.dst_dev = try p.rig.output(n * 2);
        return true;
    }

    pub fn run(p: *E4m3ToBf16) !void {
        const n = p.src_host.len - @intFromBool(p.control and p.src_host.len > 1);
        try p.ops.e4m3ToBf16(p.rig.s, p.src_dev, p.dst_dev, n);
        try p.rig.s.synchronize();
    }

    pub fn reference(_: *E4m3ToBf16, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *E4m3ToBf16, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        for (p.src_host, 0..) |b, i| {
            const actual = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
            if (b & 0x7f == 0x7f) {
                if ((actual & 0x7fff) <= 0x7f80) return try std.fmt.bufPrint(&p.msg, "index {d} E4M3 NaN 0x{x:0>2} gave non-NaN 0x{x:0>4}", .{ i, b, actual });
            } else {
                const v: f32 = @floatCast(core.quant.fp8.e4m3(b));
                const want: u16 = @truncate(@as(u32, @bitCast(v)) >> 16);
                if (actual != want) return try std.fmt.bufPrint(&p.msg, "index {d} byte 0x{x:0>2} gave 0x{x:0>4}, want 0x{x:0>4}", .{ i, b, actual, want });
            }
        }
        return null;
    }
};
