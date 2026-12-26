//! Contract suite for Qwen4 Metal 4 two-pass argmax (qwen4_argmax_p1 / qwen4_argmax_p2) + planted controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const Control = enum { production, bad_nan, bad_tail };

fn depthOne(_: spec.Shape) usize {
    return 1;
}

const served_shapes = [_]spec.Shape{
    .{ .rows = 6, .n = 1, .k = 8192 },
    .{ .rows = 4, .n = 1, .k = 8195 },
    .{ .rows = 4, .n = 1, .k = 13 },
    .{ .rows = 2, .n = 1, .k = 16384 },
};

fn sourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = family.metal_draw.fast_argmax_source;
    return switch (control) {
        .production => a.dupe(u8, base),
        .bad_nan => blk: {
            const needle = "if (q4_nan(w.x) || q4_nan(w.y) || q4_nan(w.z) || q4_nan(w.w)) {";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            const s1 = try std.mem.replaceOwned(u8, a, base, needle, "if (false) {");
            defer a.free(s1);
            const needle2 = "if (q4_nan(s)) {";
            if (std.mem.indexOf(u8, s1, needle2) == null) return error.Qwen4ContractSourceChanged;
            break :blk try std.mem.replaceOwned(u8, a, s1, needle2, "if (false) {");
        },
        .bad_tail => blk: {
            const needle = "const uint lim = min(i + 4u, end);";
            if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
            break :blk try std.mem.replaceOwned(u8, a, base, needle, "const uint lim = i;");
        },
    };
}

const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    p1: mtl.Pipeline,
    p2: mtl.Pipeline,
    control: Control,
    shape: spec.Shape = served_shapes[0],
    chunks: u32 = 40,
    logits_ref: rig.Ref = undefined,
    pv_ref: rig.Ref = undefined,
    pi_ref: rig.Ref = undefined,
    out_ref: rig.Ref = undefined,
    want: std.ArrayList(u32) = .empty,

    fn deinit(c: *Case) void {
        c.want.deinit(c.a);
        c.rig.deinit();
        c.p2.deinit();
        c.p1.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        c.chunks = 40;
        const rows = s.rows;
        const v = s.k;
        const host = try c.a.alloc(u16, rows * v);
        defer c.a.free(host);
        c.want.clearRetainingCapacity();
        try c.want.resize(c.a, rows);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (host) |*x| x.* = spec.toBf16(rng.float(f32) * 8.0 - 4.0);
        const nan_b = spec.toBf16(std.math.nan(f32));
        const inf_b = spec.toBf16(std.math.inf(f32));
        const ninf_b = spec.toBf16(-std.math.inf(f32));
        if (fill == .nonfinite) {
            // Row 0: mixed NaN (finite peak at 7, single NaN near end) -> 0xffffffff.
            if (rows > 0) {
                host[7 % v] = spec.toBf16(12.0);
                host[v - 1] = nan_b;
            }
            // Row 1: all NaN -> 0xffffffff.
            if (rows > 1) @memset(host[v .. 2 * v], nan_b);
            // Row 2: all -INFINITY (zero NaNs) -> index 0 (earliest tie).
            if (rows > 2) @memset(host[2 * v .. 3 * v], ninf_b);
            // Row 3: mixed -INFINITY and one finite value -> that finite index.
            if (rows > 3) {
                @memset(host[3 * v .. 4 * v], ninf_b);
                host[3 * v + v / 2] = spec.toBf16(-2.0);
            }
            // Row 4: +INFINITY tie -> earlier index wins.
            if (rows > 4) {
                host[4 * v + (11 % v)] = inf_b;
                host[4 * v + v - 1] = inf_b;
            }
            // Row 5: finite tie -> earlier index wins.
            if (rows > 5) {
                const hi = spec.toBf16(64.0);
                host[5 * v + (5 % v)] = hi;
                host[5 * v + (v - 2)] = hi;
            }
        } else if ((v & 3) != 0) {
            // Place unique maximum inside the non-multiple-of-4 tail so tail drops always fail.
            for (0..rows) |r| {
                const tail_idx = v - 1 - (r % (v & 3));
                host[r * v + tail_idx] = spec.toBf16(32.0);
            }
        }
        for (0..rows) |r| {
            var best: f32 = -std.math.inf(f32);
            var at: u32 = 0xffffffff;
            var has_nan = false;
            for (0..v) |i| {
                const val = spec.fromBf16(host[r * v + i]);
                if (std.math.isNan(val)) {
                    has_nan = true;
                } else if (!has_nan and (val > best or (val == best and @as(u32, @intCast(i)) < at))) {
                    best = val;
                    at = @intCast(i);
                }
            }
            c.want.items[r] = if (has_nan) 0xffffffff else at;
        }
        c.logits_ref = try c.rig.input(std.mem.sliceAsBytes(host));
        c.pv_ref = try c.rig.scratch(rows * c.chunks * 4);
        c.pi_ref = try c.rig.scratch(rows * c.chunks * 4);
        c.out_ref = try c.rig.output(rows * 4);
        return true;
    }

    pub fn run(c: *Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        const vc = [_]u32{ @intCast(c.shape.k), c.chunks };
        e.setPipeline(c.p1);
        e.setBuffer(c.logits_ref.buf, c.logits_ref.off, 0);
        e.setBuffer(c.pv_ref.buf, c.pv_ref.off, 1);
        e.setBuffer(c.pi_ref.buf, c.pi_ref.off, 2);
        e.setBytes(std.mem.asBytes(&vc), 3);
        e.dispatchGroups(.{ .width = c.chunks, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        e.barrier();
        e.setPipeline(c.p2);
        e.setBuffer(c.pv_ref.buf, c.pv_ref.off, 0);
        e.setBuffer(c.pi_ref.buf, c.pi_ref.off, 1);
        e.setBuffer(c.out_ref.buf, c.out_ref.off, 2);
        e.setBytes(std.mem.asBytes(&c.chunks), 3);
        e.dispatchGroups(.{ .width = c.shape.rows, .height = 1, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        try c.rig.finish(pass);
    }

    pub fn count(c: *Case) usize {
        return c.shape.rows;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {}

    pub fn check(c: *Case, _: g.Gate) !?[]const u8 {
        const out = try c.rig.outputBytes();
        for (c.want.items, 0..) |w, r| {
            const got = std.mem.readInt(u32, out[4 * r ..][0..4], .little);
            if (got != w) return "argmax token mismatch (NaN/tail/-inf/tie contract violated)";
        }
        return null;
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthOne,
                .out = .raw,
                .nan = .{ .stated = "any NaN in a row returns 0xffffffff; all -inf returns 0; ties pick lowest index" },
                .served = &served_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_tail => .shapes,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [3]Case = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (std.enums.values(Control)) |ctrl| {
            const label = "metal Qwen4 argmax " ++ @tagName(ctrl);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const src = try sourceFor(a, ctrl);
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const p1 = try mtl.Pipeline.init(device, lib, "qwen4_argmax_p1", false);
                errdefer p1.deinit();
                const p2 = try mtl.Pipeline.init(device, lib, "qwen4_argmax_p2", false);
                errdefer p2.deinit();
                const c = &s.cases[s.made];
                c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .p1 = p1, .p2 = p2, .control = ctrl };
                s.made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
