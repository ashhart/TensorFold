//! Magenta RealTime 3 Metal kernels under the contract (gates 1-4) and source resolver for gate 5.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows = contract.rows;
const dense = contract.dense;

/// Return a magenta_rt3 Metal source with mrt3_common.h inlined, keyed by gate-5 label ("magenta_rt3 <file> <fn>").
pub fn source(a: std.mem.Allocator, label: []const u8) ![]u8 {
    const m = if (@hasDecl(sources, "magenta_rt3")) sources.magenta_rt3 else sources;
    const files = .{ .{ "dense", m.dense }, .{ "attn", m.attn }, .{ "codec", m.codec } };
    var it = std.mem.tokenizeScalar(u8, label, ' ');
    _ = it.next();
    const file = it.next() orelse return error.UnknownLaunch;
    inline for (files) |f| if (std.mem.eql(u8, file, f[0])) return std.mem.replaceOwned(u8, a, f[1], "#include \"mrt3_common.h\"", m.common);
    return error.UnknownLaunch;
}

fn normDepth(s: c.Shape) usize {
    return (s.k + 255) / 256 + 13;
}

fn gemvDepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 5;
}

const norm_why = "a bf16 output follows the sum of squares as ss^-1/2: a bf16 sum's error is a few output ulps";
const gemv_why = "mirrored integer cancellation terms are exact in fp32 and lose catastrophic precision in bf16";

pub fn spec() c.Spec {
    return .{
        .name = "metal magenta_rt3 mrt3_rmsnorm_bf16 (plain gamma)",
        .accum = .f32,
        .depth = normDepth,
        .ops = 8,
        .out = .bf16,
        .tiles = .{ .{}, .{}, .{ .size = 256 } },
        .served = &.{ .{ .rows = 1, .n = 3072, .k = 3072 }, .{ .rows = 1, .n = 1024, .k = 1024 } },
        .sums = .{ .bf16 = 0, .why = norm_why },
    };
}

pub fn gemvSpec(control: bool) c.Spec {
    return .{
        .name = if (control) "control magenta_rt3 mrt3_gemv_bf16 (bf16 accum)" else "metal magenta_rt3 mrt3_gemv_bf16 (1 col/sg)",
        .accum = .f32,
        .depth = gemvDepth,
        .ops = 2,
        .out = .bf16,
        .tiles = .{ .{}, .{ .size = 4 }, .{ .size = 256 } },
        .served = &.{
            .{ .rows = 1, .n = 3072, .k = 3072 },
            .{ .rows = 1, .n = 12288, .k = 3072 },
            .{ .rows = 1, .n = 3072, .k = 12288 },
            .{ .rows = 1, .n = 1024, .k = 1024 },
            .{ .rows = 1, .n = 4096, .k = 1024 },
            .{ .rows = 1, .n = 1024, .k = 4096 },
            .{ .rows = 1, .n = 12321, .k = 1024 },
        },
        .sums = .{ .bf16 = 0, .why = gemv_why },
    };
}

const RmsArgs = extern struct { D: u32, eps: f32 };
const GemvArgs = extern struct { K: u32, N: u32, row_off: u32, flags: u32 };

pub const Norm = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    r: ?rows.Rows = null,
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) !Norm {
        const src = try source(a, "magenta_rt3 dense mrt3_rmsnorm_bf16");
        defer a.free(src);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try rig_.pipeline(device, src, "mrt3_rmsnorm_bf16") };
    }

    pub fn deinit(self: *Norm) void {
        if (self.r) |r| r.deinit();
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Norm) g.Kernel {
        return .{ .spec = spec(), .ctx = self, .vt = &vt };
    }

    const vt = g.hooks(Norm);

    pub fn prepare(self: *Norm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != shape.k) return false;
        if (self.r) |r| r.deinit();
        self.r = null;
        self.rig.reset();
        const r = try rows.Rows.init(self.a, .rms, shape);
        self.r = r;
        r.fill(fill, seed);
        self.x = try self.rig.input(std.mem.sliceAsBytes(r.x));
        self.w = try self.rig.input(std.mem.sliceAsBytes(r.w));
        self.out = try self.rig.output(r.outputs() * c.size(spec().out));
        return true;
    }

    pub fn run(self: *Norm) !void {
        const r = self.r.?;
        const k: u32 = @intCast(r.shape.k);
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        e.setBuffer(self.x.buf, self.x.off, 0);
        e.setBuffer(self.w.buf, self.w.off, 1);
        e.setBuffer(self.out.buf, self.out.off, 2);
        e.setValue(RmsArgs{ .D = k, .eps = r.eps }, 3);
        e.dispatchGroups(mtl.Size.of(r.shape.rows, 1, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(p);
    }

    pub fn count(self: *Norm) usize {
        return self.r.?.outputs();
    }

    pub fn reference(self: *Norm, want: []f64, mag: []f64) !void {
        return self.r.?.reference(want, mag);
    }

    pub fn simulate(self: *Norm, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(acc, order, out);
    }
};

pub const Gemv = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    control: bool = false,
    d: ?dense.Dense = null,
    w_bf16: ?[]u16 = null,
    w_ref: rig_.Ref = undefined,
    x_ref: rig_.Ref = undefined,
    b_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: bool) !Gemv {
        const base = try source(a, "magenta_rt3 dense mrt3_gemv_bf16");
        defer a.free(base);
        const src = if (control)
            try std.mem.replaceOwned(u8, a, base, "acc = fma(w0.x, x0.x, acc);", "acc = rb(fma(w0.x, x0.x, acc));")
        else
            try a.dupe(u8, base);
        defer a.free(src);
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .pipe = try rig_.pipeline(device, src, "mrt3_gemv_bf16"),
            .control = control,
        };
    }

    pub fn deinit(self: *Gemv) void {
        if (self.d) |d| d.deinit();
        if (self.w_bf16) |w| self.a.free(w);
        self.rig.deinit();
        self.pipe.deinit();
    }

    pub fn kernel(self: *Gemv) g.Kernel {
        return .{
            .spec = gemvSpec(self.control),
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .sums else null,
        };
    }

    const vt = g.hooks(Gemv);

    pub fn prepare(self: *Gemv, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k == 0 or (shape.k % 8) != 0) return false;
        if (self.d) |d| d.deinit();
        if (self.w_bf16) |w| self.a.free(w);
        self.d = null;
        self.w_bf16 = null;
        self.rig.reset();

        const d = try dense.Dense.init(self.a, shape, 1);
        errdefer d.deinit();
        d.fillX(fill, seed, 2.0);
        const w_bits = try self.a.alloc(u16, shape.n * shape.k);
        errdefer self.a.free(w_bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x51a7c0de);
        const rng = prng.random();
        for (0..shape.n) |j| {
            for (0..shape.k) |i| {
                const vf: f32 = if (fill == .stress) blk: {
                    const half = shape.k / 2;
                    const idx = if (i < half) i else i - half;
                    const mag: f32 = @floatFromInt(1 + (idx * 7 + j) % 6);
                    break :blk if (i < half) mag else -mag;
                } else (rng.float(f32) * 2.0 - 1.0);
                const bits = c.toBf16(vf);
                w_bits[j * shape.k + i] = bits;
                d.w[j * shape.k + i] = c.fromBf16(bits);
            }
        }
        self.d = d;
        self.w_bf16 = w_bits;
        self.w_ref = try self.rig.input(std.mem.sliceAsBytes(w_bits));
        self.x_ref = try self.rig.input(std.mem.sliceAsBytes(d.x));
        const dummy_b = [_]u16{0};
        self.b_ref = try self.rig.input(std.mem.sliceAsBytes(&dummy_b));
        self.out_ref = try self.rig.output(d.outputs() * c.size(.bf16));
        return true;
    }

    pub fn run(self: *Gemv) !void {
        const d = self.d.?;
        const k = d.shape.k;
        const n = d.shape.n;
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        e.setBuffer(self.w_ref.buf, self.w_ref.off, 0);
        e.setBuffer(self.b_ref.buf, self.b_ref.off, 2);
        e.setValue(GemvArgs{ .K = @intCast(k), .N = @intCast(n), .row_off = 0, .flags = 0 }, 4);
        const groups = (n + 3) / 4;
        for (0..d.shape.rows) |r| {
            e.setBuffer(self.x_ref.buf, self.x_ref.off + r * k * 2, 1);
            e.setBuffer(self.out_ref.buf, self.out_ref.off + r * n * 2, 3);
            e.dispatchGroups(mtl.Size.of(groups, 1, 1), mtl.Size.of(128, 1, 1));
        }
        try self.rig.finish(p);
    }

    pub fn count(self: *Gemv) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *Gemv, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *Gemv, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    norm: ?Norm = null,
    gemv: ?Gemv = null,
    gemv_ctrl: ?Gemv = null,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (only == null or std.mem.indexOf(u8, spec().name, only.?) != null) {
            s.norm = try Norm.init(a, device, queue);
            try out.append(a, s.norm.?.kernel());
        }
        if (only == null or std.mem.indexOf(u8, gemvSpec(false).name, only.?) != null) {
            s.gemv = try Gemv.init(a, device, queue, false);
            try out.append(a, s.gemv.?.kernel());
        }
        if (only == null or std.mem.indexOf(u8, gemvSpec(true).name, only.?) != null) {
            s.gemv_ctrl = try Gemv.init(a, device, queue, true);
            try out.append(a, s.gemv_ctrl.?.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.gemv_ctrl) |*m| m.deinit();
        if (s.gemv) |*m| m.deinit();
        if (s.norm) |*n| n.deinit();
        s.a.destroy(s);
    }
};
