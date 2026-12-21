//! Contract suite for Inkling 2 Small Metal 4 NAX grouped EXL3 and fused dynamic conv kernels.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const controls = @import("metal_inkling2_small_nax_controls.zig");
const exl3_src = @import("inkling2_exl3_metal");
const small_plan = @import("inkling2_small_ops_plan");
const tf = @import("tensorfold");
const ex = tf.exl3_projection;
const fmt = ex.format;
const ink_host = tf.inkling2_metal_host;

const H: usize = 4608;
const EX_EXPERTS: usize = 8;

const ConvDynArgs = extern struct { rows: u32, channels: u32 };
const GroupCompactArgs = extern struct { pairs: u32, experts: u32, cap: u32, w13_tiles: u32, w2_tiles: u32, band_rows: u32 };
const SortArgs = extern struct { pairs: u32, experts: u32, w13_tiles: u32, w2_tiles: u32, sw_tiles: u32, band_rows: u32 };

pub const Kind = enum {
    conv_dynamic_fused,
    exl3_sm_m1,
    exl3_sm_m8,
    exl3_prefill,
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
    ctl: ?controls.Exl3Control,
    pipe: mtl.Pipeline,
    aux_pipe: ?mtl.Pipeline = null,
    lut: ?mtl.Buffer = null,
    shape: c.Shape = undefined,
    served: [2]c.Shape = undefined,
    f: [5][]f32 = @splat(&.{}),
    wq: [EX_EXPERTS][]f16 = @splat(&.{}),
    x_f16: []f16 = &.{},
    ids: []u32 = &.{},
    trellis_bufs: [EX_EXPERTS]mtl.Buffer = undefined,
    trellis_made: usize = 0,
    refs: [6]rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    aux_out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind, ctl: ?controls.Exl3Control) !Probe {
        const suffix_raw = try std.mem.concat(a, u8, &.{
            ink_host.small_exl3_kernels.exl3_small_suffix,
            ink_host.small_exl3_prefill.exl3_prefill_suffix,
        });
        const suffix = if (ctl) |ec| blk: {
            defer a.free(suffix_raw);
            break :blk try controls.exl3Source(a, suffix_raw, ec);
        } else suffix_raw;
        defer a.free(suffix);
        const text = try std.mem.concat(a, u8, &.{
            ink_host.small_exl3_kernels.exl3_prefix,
            exl3_src.experts_exl3_units,
            suffix,
        });
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const sym: [:0]const u8 = switch (kind) {
            .conv_dynamic_fused => "tf_ink2_small_conv_dynamic_fused",
            .exl3_sm_m1 => "tf_ink2_small_exl3_sm_m1",
            .exl3_sm_m8 => "tf_ink2_small_exl3_sm_m8",
            .exl3_prefill => "tf_ink2_small_exl3_prefill",
        };
        const pipe = try mtl.Pipeline.init(device, lib, sym, false);
        errdefer pipe.deinit();
        const aux: ?mtl.Pipeline = switch (kind) {
            .conv_dynamic_fused => null,
            .exl3_sm_m1, .exl3_sm_m8 => try mtl.Pipeline.init(device, lib, "tf_ink2_small_exl3_group_compact", false),
            .exl3_prefill => try mtl.Pipeline.init(device, lib, "tf_ink2_small_exl3_group_sorted", false),
        };
        errdefer if (aux) |p| p.deinit();
        var lut: ?mtl.Buffer = null;
        if (kind != .conv_dynamic_fused) {
            lut = try device.buffer(65536 * 2, mtl.ResourceOptions.shared);
            const slice = lut.?.slice(f16, 65536);
            for (slice, 0..) |*v, i| v.* = fmt.codebookValue(.mul1, @intCast(i));
        }
        return .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .kind = kind,
            .ctl = ctl,
            .pipe = pipe,
            .aux_pipe = aux,
            .lut = lut,
            .served = switch (kind) {
                .conv_dynamic_fused => .{ .{ .rows = 1, .n = 128, .k = 4 }, .{ .rows = 5, .n = 512, .k = 4 } },
                .exl3_sm_m1 => .{ .{ .rows = 4, .n = 128, .k = 256 }, .{ .rows = 4, .n = 256, .k = 512 } },
                .exl3_sm_m8 => .{ .{ .rows = 12, .n = 128, .k = 256 }, .{ .rows = 20, .n = 256, .k = 512 } },
                .exl3_prefill => .{ .{ .rows = 16, .n = 128, .k = 256 }, .{ .rows = 70, .n = 256, .k = 512 } },
            },
        };
    }

    fn freeTrellis(self: *Probe) void {
        for (self.trellis_bufs[0..self.trellis_made]) |b| b.deinit();
        self.trellis_made = 0;
    }

    pub fn deinit(self: *Probe) void {
        self.freeTrellis();
        if (self.lut) |l| l.deinit();
        self.rig.deinit();
        self.arena.deinit();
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
            .conv_dynamic_fused => "metal inkling2 small_nax tf_ink2_small_conv_dynamic_fused",
            .exl3_sm_m1 => "metal inkling2 small_nax tf_ink2_small_exl3_sm_m1",
            .exl3_sm_m8 => "metal inkling2 small_nax tf_ink2_small_exl3_sm_m8",
            .exl3_prefill => "metal inkling2 small_nax tf_ink2_small_exl3_prefill",
        };
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .ctx = self,
            .vt = if (self.kind == .conv_dynamic_fused) &vt_checked else &vt_plain,
            .control = if (self.ctl != null) .shapes else null,
            .spec = .{
                .name = if (self.ctl) |ec| controls.exl3Name(ec) else label(self.kind),
                .accum = .f32,
                .depth = depthOf,
                .ops = 16,
                .mids = if (self.kind == .conv_dynamic_fused) 2 else 1,
                .out = if (self.kind == .conv_dynamic_fused) .bf16 else .f32,
                .served = &self.served,
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "EXL3 decoded weights and BF16 nodes checked directly against FP64" },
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
        if (self.kind == .exl3_sm_m1 and shape.rows > EX_EXPERTS) return false;
        if ((shape.n != self.served[0].n or shape.k != self.served[0].k) and
            (shape.n != self.served[1].n or shape.k != self.served[1].k)) return false;
        self.freeTrellis();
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
        if (self.kind == .conv_dynamic_fused) {
            self.f[0] = try self.floats(3 * n, rng, 0.5);
            self.f[1] = try self.floats(r * n, rng, 0.5);
            self.f[2] = try self.floats(r * H, rng, 0.25);
            self.f[3] = try self.floats(4 * n, rng, 0.5);
            self.f[4] = try self.floats(32 * H, rng, 0.125);
            for (self.f[0..5]) |vals| roundSlice(vals);
            if (nf) self.f[2][0] = std.math.nan(f32);
            for (0..5) |i| self.refs[i] = try self.inBuf(self.f[i]);
            self.out = try self.rig.output(r * n * 2);
            self.aux_out = try self.rig.scratch((r + 3) * n * 2);
            return true;
        }
        const halves_list = [EX_EXPERTS]u16{ 4, 6, 8, 4, 6, 8, 4, 6 };
        var descs: [EX_EXPERTS]ex.ExpertDescriptor = undefined;
        const dummy_s = try self.rig.input(std.mem.sliceAsBytes(try self.arena.allocator().alloc(u16, @max(k, n))));
        for (0..EX_EXPERTS) |ei| {
            const w = fmt.Width{ .halves = halves_list[ei] };
            const words = (k / 16) * (n / 16) * w.tileWords();
            const trel = try self.arena.allocator().alloc(i16, words);
            rng.bytes(std.mem.sliceAsBytes(trel));
            const wq = try self.arena.allocator().alloc(f16, k * n);
            fmt.unpack(w, .mul1, trel, k / 16, n / 16, wq);
            self.wq[ei] = wq;
            const tbuf = try self.rig.device.buffer(trel.len * 2, mtl.ResourceOptions.shared);
            @memcpy(tbuf.contents()[0 .. trel.len * 2], std.mem.sliceAsBytes(trel));
            self.trellis_bufs[ei] = tbuf;
            self.trellis_made = ei + 1;
            descs[ei] = try ex.descriptor(.{
                .trellis = .{ .buffer = tbuf, .offset = 0 },
                .suh = .{ .buffer = dummy_s.buf, .offset = dummy_s.off },
                .svh = .{ .buffer = dummy_s.buf, .offset = dummy_s.off },
                .k = k,
                .n = n,
                .width = w,
                .codebook = .mul1,
            });
        }
        self.ids = try self.arena.allocator().alloc(u32, r);
        if (self.kind == .exl3_prefill) {
            const split: usize = if (r > 64) 66 else r / 2;
            for (0..r) |i| self.ids[i] = if (i < split) 0 else 1;
        } else {
            for (0..r) |i| self.ids[i] = @intCast(i % EX_EXPERTS);
        }
        self.x_f16 = try self.arena.allocator().alloc(f16, r * k);
        for (self.x_f16) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.25);
        if (nf) self.x_f16[0] = std.math.nan(f16);
        self.refs[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f16));
        self.refs[1] = try self.rig.input(std.mem.sliceAsBytes(&descs));
        self.refs[2] = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        self.refs[3] = try self.rig.scratch(EX_EXPERTS * 4);
        self.refs[4] = try self.rig.scratch(@max(EX_EXPERTS * r, r * 2) * 4);
        self.refs[5] = try self.rig.scratch(4608 * 4);
        self.out = try self.rig.output(r * n * 4);
        return true;
    }

    pub fn run(self: *Probe) !void {
        const pass = self.rig.begin();
        const e = pass.e;
        const r: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        if (self.kind == .conv_dynamic_fused) {
            e.setPipeline(self.pipe);
            for (0..5) |i| e.setBuffer(self.refs[i].buf, self.refs[i].off, i);
            e.setBuffer(self.out.buf, self.out.off, 5);
            e.setBuffer(self.aux_out.buf, self.aux_out.off, 6);
            e.setValue(ConvDynArgs{ .rows = r, .channels = n }, 7);
            e.dispatchGroups(mtl.Size.of(r, 1, 1), mtl.Size.of(256, 1, 1));
            try self.rig.finish(pass);
            return;
        }
        for (self.trellis_bufs[0..self.trellis_made]) |tb| e.useResource(tb, mtl.ResourceUsage.read);
        e.setPipeline(self.aux_pipe.?);
        if (self.kind == .exl3_prefill) {
            e.setBuffer(self.refs[2].buf, self.refs[2].off, 0);
            e.setBuffer(self.refs[3].buf, self.refs[3].off, 1);
            e.setBuffer(self.refs[4].buf, self.refs[4].off, 2);
            e.setBuffer(self.refs[4].buf, self.refs[4].off + r * 4, 3);
            e.setBuffer(self.refs[5].buf, self.refs[5].off, 4);
            e.setValue(SortArgs{ .pairs = r, .experts = EX_EXPERTS, .w13_tiles = (n + 127) / 128, .w2_tiles = 1, .sw_tiles = 1, .band_rows = 64 }, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(self.pipe);
            e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
            e.setBuffer(self.lut.?, 0, 1);
            e.setBuffer(self.refs[1].buf, self.refs[1].off, 2);
            e.setBuffer(self.refs[5].buf, self.refs[5].off + 512 * 4, 3);
            e.setBuffer(self.out.buf, self.out.off, 4);
            e.setValue(ex.UnitsArgs{ .k = k, .n = n, .cap = r, .experts = EX_EXPERTS }, 5);
        } else {
            e.setBuffer(self.refs[2].buf, self.refs[2].off, 0);
            e.setBuffer(self.refs[3].buf, self.refs[3].off, 1);
            e.setBuffer(self.refs[4].buf, self.refs[4].off, 2);
            e.setBuffer(self.refs[5].buf, self.refs[5].off, 3);
            e.setValue(GroupCompactArgs{ .pairs = r, .experts = EX_EXPERTS, .cap = r, .w13_tiles = (n + 31) / 32, .w2_tiles = 1, .band_rows = 0 }, 4);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(self.pipe);
            e.setBuffer(self.refs[0].buf, self.refs[0].off, 0);
            e.setBuffer(self.lut.?, 0, 1);
            e.setBuffer(self.refs[1].buf, self.refs[1].off, 2);
            e.setBuffer(self.refs[3].buf, self.refs[3].off, 3);
            e.setBuffer(self.refs[4].buf, self.refs[4].off, 4);
            e.setBuffer(self.refs[5].buf, self.refs[5].off + 8 * 4, 5);
            e.setBuffer(self.out.buf, self.out.off, 6);
            e.setValue(ex.UnitsArgs{ .k = k, .n = n, .cap = r, .experts = EX_EXPERTS }, 7);
        }
        e.dispatchIndirect(self.refs[5].buf, self.refs[5].off, mtl.Size.of(256, 1, 1));
        try self.rig.finish(pass);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        const r = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        if (self.kind == .conv_dynamic_fused) {
            const taps = try self.a.alloc(f32, (r + 3) * n);
            defer self.a.free(taps);
            @memcpy(taps[0 .. 3 * n], self.f[0]);
            @memcpy(taps[3 * n ..], self.f[1]);
            small_plan.convDynamicRef(taps, self.f[2], self.f[3], self.f[4], r, n, want);
            for (mag, want) |*m, w| m.* = 10 * @abs(w) + 1e-4;
            return;
        }
        for (0..r) |row| {
            const ei = self.ids[row];
            for (0..n) |col| {
                var sum: f64 = 0;
                var mg: f64 = 0;
                for (0..k) |d| {
                    const term = @as(f64, @floatCast(self.x_f16[row * k + d])) * @as(f64, @floatCast(self.wq[ei][d * n + col]));
                    sum += term;
                    mg += @abs(term);
                }
                want[row * n + col] = sum;
                mag[row * n + col] = mg;
            }
        }
    }

    pub fn simulate(self: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try self.a.alloc(f64, out.len);
        defer self.a.free(mag);
        return self.reference(out, mag);
    }

    pub fn check(self: *Probe, gate: g.Gate) !?[]const u8 {
        const r = self.shape.rows;
        const n = self.shape.n;
        const want = try self.a.alloc(f64, r * n);
        defer self.a.free(want);
        const mag = try self.a.alloc(f64, r * n);
        defer self.a.free(mag);
        try self.reference(want, mag);
        const out_b = try self.rig.outputBytes();
        for (want, mag, 0..) |w, mg, i| {
            const got = c.read(.bf16, out_b, i);
            if (c.classOf(got) != c.classOf(w)) return "conv_dynamic_fused class differs";
            if (gate == .shapes and std.math.isFinite(w) and @abs(got - w) > 5e-2 * @max(1.0, mg)) return "conv_dynamic_fused value differs";
        }
        const staged = std.mem.bytesAsSlice(u16, self.rig.bytes(self.aux_out, (r + 3) * n * 2));
        for (0..3 * n) |i| if (staged[i] != c.toBf16(self.f[0][i])) return "dynamic staged history mismatch";
        for (0..r * n) |i| if (staged[3 * n + i] != c.toBf16(self.f[1][i])) return "dynamic staged fresh mismatch";
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,

    fn add(s: *Suite, kind: Kind, ctl: ?controls.Exl3Control, only: ?[]const u8) !void {
        const name = if (ctl) |ec| controls.exl3Name(ec) else Probe.label(kind);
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
        try s.add(.conv_dynamic_fused, .conv_dynamic_div, only);
        try s.add(.exl3_sm_m8, .exl3_sm_drop, only);
        try s.add(.exl3_prefill, .exl3_prefill_drop, only);
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
