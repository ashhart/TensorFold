//! Contract suite for Inkling 2 Small Metal 4 NAX Q8 dense, dequant+bf16_dyn, and DSpark Q8 logits kernels.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const bf = contract.bf16_round.bf16;
const rig_ = @import("rig.zig");
const controls = @import("metal_inkling2_small_nax_controls.zig");
const exl3_src = @import("inkling2_exl3_metal");
const tf = @import("tensorfold");
const ink_host = tf.inkling2_metal_host;

const RANK: usize = 256;

const QuantArgs = extern struct { groups: u32 };
const DenseArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
const DsparkQ8Args = extern struct { count: u32, phi_stride: u32, base_stride: u32, streams: u32 };
const DsparkStat = extern struct { m: f32, l: f32, best_v: f32, best_id: u32 };

pub const Kind = enum {
    q8_dense_1,
    q8_dense_8,
    q8_dense_16,
    q8_logits_1,
    q8_deq_bf16_dyn,
    dspark_logits_q8,
};

fn depthOf(s: c.Shape) usize {
    return s.k + 64;
}

fn roundSlice(vals: []f32) void {
    for (vals) |*v| v.* = c.fromBf16(c.toBf16(v.*));
}

pub const Probe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    kind: Kind,
    ctl: ?controls.Q8Control,
    pipe: mtl.Pipeline,
    aux_pipe: ?mtl.Pipeline = null,
    aux_pipe2: ?mtl.Pipeline = null,
    shape: c.Shape = undefined,
    served: [3]c.Shape = undefined,
    served_len: usize = 0,
    f: [3][]f32 = @splat(&.{}),
    phi_q8: []i8 = &.{},
    phi_s: []f32 = &.{},
    refs: [5]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    aux_out: rig_.Ref = undefined,

    fn setServed(self: *Probe, list: []const c.Shape) void {
        @memcpy(self.served[0..list.len], list);
        self.served_len = list.len;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, ctl: ?controls.Q8Control) !Probe {
        const q8_src = if (ctl) |qc|
            try controls.q8Source(a, ink_host.small_q8_dense.q8_metal_source, qc)
        else
            try a.dupe(u8, ink_host.small_q8_dense.q8_metal_source);
        defer a.free(q8_src);
        const text = try std.mem.concat(a, u8, &.{ exl3_src.dense_units, q8_src });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const sym: [:0]const u8 = switch (kind) {
            .q8_dense_1 => "tf_ink2_small_q8_dense_1",
            .q8_dense_8 => "tf_ink2_small_q8_dense_8",
            .q8_dense_16 => "tf_ink2_small_q8_dense_16",
            .q8_logits_1 => "tf_ink2_small_q8_logits_1",
            .q8_deq_bf16_dyn => "tf_ink2_small_bf16_dyn",
            .dspark_logits_q8 => "tf_ink2_small_dspark_logits_q8",
        };
        const pipe = try mtl.Pipeline.init(device, lib, sym, false);
        errdefer pipe.deinit();
        const aux1: ?mtl.Pipeline = if (kind != .dspark_logits_q8) try mtl.Pipeline.init(device, lib, "tf_ink2_small_quant_q8", false) else null;
        errdefer if (aux1) |p| p.deinit();
        const aux2: ?mtl.Pipeline = if (kind == .q8_deq_bf16_dyn) try mtl.Pipeline.init(device, lib, "tf_ink2_small_q8_deq_bf16", false) else null;
        var self: Probe = .{ .a = a, .arena = .init(a), .rig = .{ .a = a, .device = device, .queue = queue }, .kind = kind, .ctl = ctl, .pipe = pipe, .aux_pipe = aux1, .aux_pipe2 = aux2 };
        switch (kind) {
            .q8_dense_1 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 1, .n = 90, .k = 512 } }),
            .q8_dense_8 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 5, .n = 90, .k = 512 }, .{ .rows = 8, .n = 64, .k = 1024 } }),
            .q8_dense_16 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 13, .n = 90, .k = 512 }, .{ .rows = 17, .n = 64, .k = 512 } }),
            .q8_logits_1 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = 512 }, .{ .rows = 1, .n = 90, .k = 512 } }),
            .q8_deq_bf16_dyn => self.setServed(&.{ .{ .rows = 17, .n = 64, .k = 512 }, .{ .rows = 65, .n = 160, .k = 512 } }),
            .dspark_logits_q8 => self.setServed(&.{ .{ .rows = 1, .n = 64, .k = RANK }, .{ .rows = 3, .n = 300, .k = RANK } }),
        }
        return self;
    }

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        self.arena.deinit();
        if (self.aux_pipe2) |p| p.deinit();
        if (self.aux_pipe) |p| p.deinit();
        self.pipe.deinit();
    }

    const vt_checked = g.hooks(Probe);
    const vt_plain = blk: {
        var vt = g.hooks(Probe);
        vt.check = null;
        break :blk vt;
    };

    pub fn label(kind: Kind) []const u8 {
        return switch (kind) {
            .q8_dense_1 => "metal inkling2 small_nax tf_ink2_small_q8_dense_1",
            .q8_dense_8 => "metal inkling2 small_nax tf_ink2_small_q8_dense_8",
            .q8_dense_16 => "metal inkling2 small_nax tf_ink2_small_q8_dense_16",
            .q8_logits_1 => "metal inkling2 small_nax tf_ink2_small_q8_logits_1",
            .q8_deq_bf16_dyn => "metal inkling2 small_nax tf_ink2_small_bf16_dyn",
            .dspark_logits_q8 => "metal inkling2 small_nax tf_ink2_small_dspark_logits_q8",
        };
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .ctx = self,
            .vt = if (self.kind == .dspark_logits_q8) &vt_checked else &vt_plain,
            .control = if (self.ctl != null) .shapes else null,
            .spec = .{
                .name = if (self.ctl) |qc| controls.q8Name(qc) else label(self.kind),
                .accum = .f32,
                .depth = depthOf,
                .ops = 16,
                .mids = if (self.kind == .q8_logits_1 or self.kind == .dspark_logits_q8) 2 else 1,
                .out = if (self.kind == .q8_logits_1) .f32 else .bf16,
                .served = self.served[0..self.served_len],
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Q8/64 dequantized weights and BF16/tanh nodes checked directly against FP64" },
            },
        };
    }

    pub fn count(self: *Probe) usize {
        return self.shape.rows * self.shape.n;
    }

    fn floats(self: *Probe, n: usize, rng: std.Random, scale: f32) ![]f32 {
        const out = try self.arena.allocator().alloc(f32, n);
        for (out) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
        return out;
    }

    fn inBuf(self: *Probe, vals: []const f32) !rig_.Ref {
        const bits = try self.arena.allocator().alloc(u16, vals.len);
        for (bits, vals) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    pub fn prepare(self: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 80) return false;
        var ok = false;
        for (self.served[0..self.served_len]) |s| if (s.n == shape.n and s.k == shape.k) {
            ok = true;
            break;
        };
        if (!ok) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = @splat(&.{});
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const r = shape.rows;
        const n = shape.n;
        const k = shape.k;
        const nf = fill == .nonfinite;
        if (self.kind == .dspark_logits_q8) {
            const groups = (n + 255) / 256;
            self.f[0] = try self.floats(r * n, rng, 40.0);
            self.f[1] = try self.floats(n, rng, 0.5);
            self.f[2] = try self.floats(r * RANK, rng, 0.5);
            for (self.f[0..3]) |vals| roundSlice(vals);
            if (nf) self.f[0][0] = std.math.nan(f32);
            self.phi_q8 = try self.arena.allocator().alloc(i8, n * RANK);
            self.phi_s = try self.arena.allocator().alloc(f32, n * (RANK / 64));
            for (self.phi_q8) |*q| q.* = @intCast(rng.intRangeAtMost(i16, -127, 127));
            for (self.phi_s) |*s| s.* = 0.005 + rng.float(f32) * 0.015;
            self.refs[0] = try self.inBuf(self.f[0]);
            self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(self.phi_q8));
            self.refs[2] = try self.rig.input(std.mem.sliceAsBytes(self.phi_s));
            self.refs[3] = try self.inBuf(self.f[1]);
            self.refs[4] = try self.inBuf(self.f[2]);
            self.out = try self.rig.output(r * n * 2);
            self.aux_out = try self.rig.scratch(r * groups * @sizeOf(DsparkStat));
            return true;
        }
        self.f[0] = try self.floats(r * k, rng, 0.5);
        self.f[1] = try self.arena.allocator().alloc(f32, n * k);
        // Exact dyadic scales sc = 2^-shift and integer q in [-127, 127] make quant_q8 tie-free and exact in BF16.
        for (0..(n * k) / 64) |gi| {
            const scale: f32 = switch (gi % 4) {
                0 => 0x1p-8,
                1 => 0x1p-9,
                2 => 0x1p-7,
                else => 0x1p-10,
            };
            self.f[1][gi * 64] = 127.0 * scale;
            for (1..64) |i| {
                const q: f32 = @floatFromInt(rng.intRangeAtMost(i16, -127, 127));
                self.f[1][gi * 64 + i] = q * scale;
            }
        }
        roundSlice(self.f[0]);
        roundSlice(self.f[1]);
        if (nf) self.f[0][0] = std.math.nan(f32);
        self.refs[0] = try self.inBuf(self.f[0]);
        self.refs[1] = try self.inBuf(self.f[1]);
        self.refs[2] = try self.rig.scratch(n * k);
        self.refs[3] = try self.rig.scratch(n * (k / 64) * 4);
        if (self.kind == .q8_deq_bf16_dyn) self.refs[4] = try self.rig.scratch(n * k * 2);
        self.out = try self.rig.output(r * n * (if (self.kind == .q8_logits_1) @as(usize, 4) else 2));
        return true;
    }

    pub fn run(self: *Probe) !void {
        const pass = self.rig.begin();
        const e = pass.e;
        const r: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        if (self.kind == .dspark_logits_q8) {
            e.setPipeline(self.pipe);
            for (0..5) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
            e.setBuffer(self.out.buf, self.out.off, 5);
            e.setBuffer(self.aux_out.buf, self.aux_out.off, 6);
            e.setValue(DsparkQ8Args{ .count = n, .phi_stride = RANK, .base_stride = n, .streams = r }, 7);
            e.dispatchGroups(mtl.Size.of((n + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            try self.rig.finish(pass);
            return;
        }
        const groups: u32 = (n * k) / 64;
        e.setPipeline(self.aux_pipe.?);
        e.setBuffer(self.refs[1].buf, self.refs[1].off, 0);
        e.setBuffer(self.refs[2].buf, self.refs[2].off, 1);
        e.setBuffer(self.refs[3].buf, self.refs[3].off, 2);
        e.setValue(QuantArgs{ .groups = groups }, 3);
        e.dispatchGroups(mtl.Size.of((groups + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        if (self.kind == .q8_deq_bf16_dyn) {
            e.setPipeline(self.aux_pipe2.?);
            e.setBuffer(self.refs[2].buf, self.refs[2].off, 0);
            e.setBuffer(self.refs[3].buf, self.refs[3].off, 1);
            e.setBuffer(self.refs[4].buf, self.refs[4].off, 2);
            e.setValue(DenseArgs{ .rows = 0, .n = n, .k = k, .ldy = n }, 3);
            e.dispatchGroups(mtl.Size.of(((k / 64) + 63) / 64, n, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(self.pipe);
            e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
            e.setBuffer(self.refs[4].buf, self.refs[4].off, 1);
            e.setBuffer(self.out.buf, self.out.off, 2);
            e.setValue(DenseArgs{ .rows = r, .n = n, .k = k, .ldy = n }, 3);
            e.dispatchGroups(mtl.Size.of((n + 127) / 128, (r + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        } else {
            e.setPipeline(self.pipe);
            e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
            e.setBuffer(self.refs[2].buf, self.refs[2].off, 1);
            e.setBuffer(self.refs[3].buf, self.refs[3].off, 2);
            e.setBuffer(self.out.buf, self.out.off, 3);
            e.setValue(DenseArgs{ .rows = r, .n = n, .k = k, .ldy = n }, 4);
            const br: u32 = switch (self.kind) {
                .q8_dense_1, .q8_logits_1 => 1,
                .q8_dense_8 => 8,
                else => 16,
            };
            e.dispatchGroups(mtl.Size.of((n + 31) / 32, (r + br - 1) / br, 1), mtl.Size.of(256, 1, 1));
        }
        try self.rig.finish(pass);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const r = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        if (self.kind == .dspark_logits_q8) {
            for (0..r) |s| for (0..n) |v| {
                var sum: f64 = 0;
                var mg: f64 = @abs(@as(f64, self.f[1][v])) + @abs(@as(f64, self.f[0][s * n + v]));
                for (0..4) |gi| {
                    const sc: f64 = self.phi_s[v * 4 + gi];
                    for (0..64) |j| {
                        const d = gi * 64 + j;
                        const term = @as(f64, @floatFromInt(self.phi_q8[v * RANK + d])) * sc * @as(f64, self.f[2][s * RANK + d]);
                        sum += term;
                        mg += @abs(term);
                    }
                }
                const bias = bf(@as(f64, self.f[1][v]) + sum);
                const logit = bf(@as(f64, self.f[0][s * n + v]) + bias);
                want[s * n + v] = bf(30.0 * std.math.tanh(logit / 30.0));
                mag[s * n + v] = mg;
            };
            return;
        }
        const w_deq = try self.a.alloc(f64, n * k);
        defer self.a.free(w_deq);
        for (0..(n * k) / 64) |gi| {
            const base = gi * 64;
            var amax: f32 = 0;
            for (0..64) |i| amax = @max(amax, @abs(self.f[1][base + i]));
            const sc: f32 = if (amax > 0) amax / 127.0 else 0;
            const inv: f32 = if (amax > 0) 127.0 / amax else 0;
            for (0..64) |i| {
                const scaled: f64 = @as(f64, self.f[1][base + i]) * @as(f64, inv);
                const fl = @floor(scaled);
                const d = scaled - fl;
                const rint_v = if (d > 0.5 or (d == 0.5 and @mod(fl, 2.0) != 0)) fl + 1.0 else fl;
                const q: f32 = @floatCast(std.math.clamp(rint_v, -127.0, 127.0));
                w_deq[base + i] = bf(@as(f64, q * sc));
            }
        }
        for (0..r) |row| for (0..n) |col| {
            var sum: f64 = 0;
            var mg: f64 = 0;
            for (0..k) |d| {
                const term = @as(f64, self.f[0][row * k + d]) * w_deq[col * k + d];
                sum += term;
                mg += @abs(term);
            }
            const idx = row * n + col;
            want[idx] = if (self.kind == .q8_logits_1) 30.0 * std.math.tanh(bf(sum) / 30.0) else bf(sum);
            mag[idx] = mg;
        };
    }

    pub fn simulate(self: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try self.a.alloc(f64, out.len);
        defer self.a.free(mag);
        return self.reference(out, mag);
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        const r = self.shape.rows;
        const n = self.shape.n;
        const groups = (n + 255) / 256;
        const want = try self.a.alloc(f64, r * n);
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, r * n);
        defer self.a.free(mag);
        try self.reference(want, mag);
        const out_b = try self.rig.outputBytes();
        for (want, mag, 0..) |w, mg, i| {
            const got = c.read(.bf16, out_b, i);
            if (c.classOf(got) != c.classOf(w)) return "dspark_logits_q8 class differs";
            if (gate == .shapes and std.math.isFinite(w) and @abs(got - w) > 5e-2 * @max(1.0, mg)) return "dspark_logits_q8 value differs";
        }
        if (gate == .shapes) {
            const stats = std.mem.bytesAsSlice(DsparkStat, self.rig.bytes(self.aux_out, r * groups * @sizeOf(DsparkStat)));
            for (0..r) |s| for (0..groups) |gi| {
                const st_g = stats[s * groups + gi];
                const lo = gi * 256;
                const hi = @min(lo + 256, n);
                var best_v: f64 = -std.math.inf(f64);
                var best_id: u32 = 0xffffffff;
                for (lo..hi) |v| {
                    const got = c.read(.bf16, out_b, s * n + v);
                    if (got > best_v) {
                        best_v = got;
                        best_id = @intCast(v);
                    }
                }
                if (st_g.best_id != best_id or @abs(st_g.best_v - best_v) > 1e-3 or st_g.l <= 0) return "dspark_logits_q8 group stats differ";
            };
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,

    fn add(s: *Suite, kind: Kind, ctl: ?controls.Q8Control, only: ?[]const u8) !void {
        const name = if (ctl) |qc| controls.q8Name(qc) else Probe.label(kind);
        if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) return;
        const p = try s.a.create(Probe);
        errdefer s.a.destroy(p);
        p.* = try Probe.init(s.a, s.device, s.queue, kind, ctl);
        errdefer p.deinit();
        try s.probes.append(s.a, p);
        try s.kernels.append(s.a, p.kernel());
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        if (!s.device.tensorUnits()) return;
        for (std.enums.values(Kind)) |kind| try s.add(kind, null, only);
        try s.add(.q8_dense_8, .q8_dense_drop_scale, only);
        try s.add(.q8_deq_bf16_dyn, .q8_deq_drop_scale, only);
        try s.add(.dspark_logits_q8, .dspark_logits_cap, only);
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
