//! GLM-5.3 DFlash2's tap capture (glm_df2_tap_capture) under gates 1-4: a layer's residual rounded to bf16 in its tap.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

/// dflash2_types.zig's Df2TapArgs as dflash2_m5.metal binds it at buffer 2.
const TapArgs = extern struct { rows: u32, hidden: u32, tap_idx: u32, tap_count: u32 };

fn noSums(_: c.Shape) usize {
    return 0;
}

/// Rows a capture: one decode row, a drafted block and a prompt chunk; six tap planes of GLM-5.3's 6144 hidden.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 6, .k = 6144 },
    .{ .rows = 16, .n = 6, .k = 6144 },
    .{ .rows = 128, .n = 6, .k = 6144 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = "fp32 to bf16 round to nearest even, widened back to fp32: NaN and infinities keep their class; other tap planes untouched" },
        // captureTap launches hidden / 256 groups of 256: the served hidden is a multiple of 256
        .tiles = .{ .{}, .{}, .{ .size = 256, .step = 256, .min = 256 } },
        .served = &served,
    };
}

pub const Tap = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    control: ?g.Gate,
    shape: c.Shape = undefined,
    slot: u32 = 0,
    runs: usize = 0,
    h_host: []f32 = &.{},
    h: rig_.Ref = undefined,
    taps: rig_.Ref = undefined,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: ?g.Gate) !Tap {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try rig_.pipeline(device, sources.glm_dsa_dflash2_m5, "glm_df2_tap_capture"), .control = control };
    }

    pub fn deinit(t: *Tap) void {
        t.a.free(t.h_host);
        t.pipe.deinit();
        t.rig.deinit();
    }

    pub fn kernel(t: *Tap, name: []const u8) g.Kernel {
        return .{ .spec = spec(name), .ctx = t, .vt = &vt, .control = t.control };
    }

    const vt = g.hooks(Tap);

    pub fn prepare(t: *Tap, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2 or shape.k == 0 or shape.k % 256 != 0) return false;
        t.rig.reset();
        t.shape = shape;
        t.slot = @intCast((shape.n - 1) / 2);
        t.runs = 0;
        t.a.free(t.h_host);
        t.h_host = &.{};
        t.h_host = try t.a.alloc(f32, shape.rows * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (t.h_host, 0..) |*v, i| {
            const x = (rng.float(f32) * 2 - 1) * 8;
            // every 16th value sits halfway between two bf16 values, so the rounding's tie rule shows
            v.* = if (i % 16 == 5) @bitCast((@as(u32, @bitCast(x)) & 0xffff0000) | 0x8000) else x;
        }
        if (fill == .nonfinite) {
            const k = shape.k;
            const at = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 } };
            const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32) };
            for (at, put) |p, v| if (p[0] < shape.rows) {
                t.h_host[p[0] * k + p[1]] = v;
            };
        }
        const device_h = try t.a.dupe(f32, t.h_host);
        defer t.a.free(device_h);
        // planted: the device sees every non-finite input as zero, so the copy's classes differ
        if (t.control == .nonfinite) for (device_h) |*v| {
            if (!std.math.isFinite(v.*)) v.* = 0;
        };
        t.h = try t.rig.input(std.mem.sliceAsBytes(device_h));
        t.taps = try t.rig.output(t.count());
        return true;
    }

    pub fn run(t: *Tap) !void {
        defer t.runs += 1;
        const rows: u32 = @intCast(t.shape.rows);
        const hidden: u32 = @intCast(t.shape.k);
        // planted: every other run writes the next plane; or the launch leaves out the last row
        const slot = if (t.control == .repeat and t.runs % 2 == 1) t.slot + 1 else t.slot;
        const height = if (t.control == .shapes) rows - 1 else rows;
        const pass = t.rig.begin();
        // Drafter.captureTap's launch: hidden / 256 groups of 256 a row
        pass.e.setPipeline(t.pipe);
        pass.e.setBuffer(t.h.buf, t.h.off, 0);
        pass.e.setBuffer(t.taps.buf, t.taps.off, 1);
        pass.e.setValue(TapArgs{ .rows = rows, .hidden = hidden, .tap_idx = slot, .tap_count = @intCast(t.shape.n) }, 2);
        if (height > 0) pass.e.dispatchGroups(.{ .width = hidden / 256, .height = height }, .{ .width = 256 });
        try t.rig.finish(pass);
    }

    pub fn count(t: *Tap) usize {
        return t.shape.rows * t.shape.n * t.shape.k * 4;
    }

    pub fn reference(_: *Tap, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(t: *Tap, at: g.Gate) !?[]const u8 {
        const k = t.shape.k;
        const planes = t.shape.n;
        const got = std.mem.bytesAsSlice(u32, t.rig.bytes(t.taps, t.count()));
        for (0..t.shape.rows) |r| for (0..planes) |plane| for (0..k) |col| {
            const v = got[(r * planes + plane) * k + col];
            if (plane != t.slot) {
                if (v != 0xffffffff) return try std.fmt.bufPrint(&t.msg, "row {d} plane {d} col {d} overwritten: 0x{x}", .{ r, plane, col, v });
                continue;
            }
            const want = @as(u32, c.toBf16(t.h_host[r * k + col])) << 16;
            const same = if (at == .nonfinite) c.classOf(@as(f32, @bitCast(v))) == c.classOf(@as(f32, @bitCast(want))) else v == want;
            if (!same) return try std.fmt.bufPrint(&t.msg, "row {d} col {d}: got 0x{x}, want 0x{x}", .{ r, col, v, want });
        };
        return null;
    }
};

pub const list = [_]struct { control: ?g.Gate, name: []const u8 }{
    .{ .control = null, .name = "metal glm dsa df2 glm_df2_tap_capture" },
    .{ .control = .nonfinite, .name = "control: metal glm dsa df2 tap capture, non-finite inputs zeroed on the device" },
    .{ .control = .repeat, .name = "control: metal glm dsa df2 tap capture, every other run into the next plane" },
    .{ .control = .shapes, .name = "control: metal glm dsa df2 tap capture, the last row not launched" },
};
