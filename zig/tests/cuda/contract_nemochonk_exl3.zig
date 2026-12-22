//! Contract gates 1-4 and planted controls for NemoChonk EXL3 dense and dead-neuron-pruned MoE CUDA kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_nemochonk_exl3_ref.zig");
const ops = @import("contract_nemochonk_exl3_ops.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const fmt = core.exl3_format;

const Entry = ref.Entry;
const entries = ref.entries;
const specOf = ref.specOf;

fn randSignF16(rng: std.Random, out: []f16) void {
    for (out) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
}

const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    fns: *const ops.Fns,
    cublas: *const ?ops.Cublas,
    shape: c.Shape = undefined,
    x_bf16: []u16 = &.{},
    x_f16: []f16 = &.{},
    x_f32: []f32 = &.{},
    suh: []f16 = &.{},
    svh: []f16 = &.{},
    w_bf16: []u16 = &.{},
    trellis: []i16 = &.{},
    moe_tids: []u32 = &.{},
    moe_tw: []f32 = &.{},
    moe_w1_tr: [ref.moe_e][]i16 = @splat(&.{}),
    moe_w2_tr: [ref.moe_e][]i16 = @splat(&.{}),
    moe_w1_svh: [ref.moe_e][]f16 = @splat(&.{}),
    moe_w2_suh: [ref.moe_e][]f16 = @splat(&.{}),
    moe_w2_svh: [ref.moe_e][]f16 = @splat(&.{}),
    moe_bf_mag: []f64 = &.{},
    d_in: [6]u64 = @splat(0),
    d_scr: [10]u64 = @splat(0),
    d_out: u64 = 0,
    splits: u32 = 1,

    fn deinit(self: *Case) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *Case) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x_bf16);
        a.free(self.x_f16);
        a.free(self.x_f32);
        a.free(self.suh);
        a.free(self.svh);
        a.free(self.w_bf16);
        a.free(self.trellis);
        a.free(self.moe_tids);
        a.free(self.moe_tw);
        a.free(self.moe_bf_mag);
        for (0..ref.moe_e) |i| {
            a.free(self.moe_w1_tr[i]);
            a.free(self.moe_w2_tr[i]);
            a.free(self.moe_w1_svh[i]);
            a.free(self.moe_w2_suh[i]);
            a.free(self.moe_w2_svh[i]);
            self.moe_w1_tr[i] = &.{};
            self.moe_w2_tr[i] = &.{};
            self.moe_w1_svh[i] = &.{};
            self.moe_w2_suh[i] = &.{};
            self.moe_w2_svh[i] = &.{};
        }
        self.x_bf16 = &.{};
        self.x_f16 = &.{};
        self.x_f32 = &.{};
        self.suh = &.{};
        self.svh = &.{};
        self.w_bf16 = &.{};
        self.trellis = &.{};
        self.moe_tids = &.{};
        self.moe_tw = &.{};
        self.moe_bf_mag = &.{};
        self.rig.reset();
    }

    const vt = g.hooks(Case);
    const vt_deq = blk: {
        var v = g.hooks(Case);
        v.check = checkDeq;
        break :blk v;
    };

    fn checkDeq(ctx: *anyopaque, at: g.Gate) !?[]const u8 {
        const self: *Case = @ptrCast(@alignCast(ctx));
        const n = self.shape.n;
        const k = self.shape.k;
        const wq = try self.rig.gpu.gpa.alloc(f16, k * n);
        defer self.rig.gpu.gpa.free(wq);
        fmt.unpack(ref.widthOf(self.entry.bits), .mcg, self.trellis, k / 16, n / 16, wq);
        const out = try self.rig.outputBytes();
        for (0..n) |ni| for (0..k) |ki| {
            const got = c.read(.f16, out, ni * k + ki);
            const want: f64 = @floatCast(wq[ki * n + ni]);
            if (!std.math.isFinite(got) or got != want) return if (at == .nonfinite) "nonfinite or mismatched codebook value" else "decoded value differs from scalar mcg codebook";
        };
        return null;
    }

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = specOf(self.entry),
            .ctx = self,
            .vt = if (self.entry.kind == .deq) &vt_deq else &vt,
            .control = if (self.entry.ctl != .none) .shapes else null,
        };
    }

    pub fn count(self: *Case) usize {
        return switch (self.entry.kind) {
            .rot_in, .moe_dec, .moe_pre => self.shape.rows * self.shape.k,
            .rot_out, .relu2_rot, .dense_pre, .dense_dispatch, .rms_norm => self.shape.rows * self.shape.n,
            .small => self.splits * self.shape.rows * self.shape.n,
            .deq => self.shape.n * self.shape.k,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        switch (self.entry.kind) {
            .rot_in => if (shape.rows == 0 or shape.k == 0 or shape.k % 128 != 0) return false,
            .rot_out, .relu2_rot => if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0) return false,
            .deq => if (shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .small => if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .dense_pre, .dense_dispatch => if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .moe_dec => if (shape.rows == 0 or shape.rows > 16 or shape.k == 0 or shape.k % 128 != 0) return false,
            .moe_pre => if (shape.rows == 0 or shape.rows > 128 or shape.k == 0 or shape.k % 128 != 0) return false,
            .rms_norm => if (shape.rows == 0 or shape.k == 0 or shape.n == 0 or shape.n > shape.k or shape.k % 128 != 0) return false,
        }
        self.drop();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x5EED_1210);
        const rng = prng.random();
        const tile_i16: usize = if (self.entry.bits == 3) 48 else 64;

        switch (self.entry.kind) {
            .rot_in => {
                self.x_bf16 = try a.alloc(u16, shape.rows * shape.k);
                self.suh = try a.alloc(f16, shape.k);
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * (if (fill == .stress) @as(f32, 64.0) else 1.0));
                randSignF16(rng, self.suh);
                if (fill == .nonfinite) {
                    self.x_bf16[0] = 0x7FC0;
                    if (shape.rows > 1) self.x_bf16[shape.k + 3] = 0x7F80;
                    if (shape.rows > 2) self.x_bf16[2 * shape.k + 7] = 0xFF80;
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_bf16));
                if (self.entry.ctl == .flip_suh) {
                    const bad = try a.dupe(f16, self.suh);
                    defer a.free(bad);
                    bad[0] = -bad[0];
                    self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(bad));
                } else {
                    self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                }
                self.d_out = try self.rig.output(shape.rows * shape.k * 2);
            },
            .rot_out, .relu2_rot => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_f32 = try a.alloc(f32, self.splits * shape.rows * shape.n);
                self.svh = try a.alloc(f16, shape.n);
                self.suh = try a.alloc(f16, shape.n);
                const slice_len = shape.rows * shape.n;
                for (0..slice_len) |i| {
                    const base = rng.float(f32) * 2 - 1;
                    const base_q: f32 = @floor(rng.float(f32) * 16.0 - 8.0) * 0.25;
                    self.x_f32[i] = if (fill == .stress and self.splits >= 2) 65536.0 + base_q else base;
                    for (1..self.splits) |sp| {
                        self.x_f32[sp * slice_len + i] = if (fill == .stress and sp == 1) -65536.0 else if (fill == .stress) 0.0 else rng.float(f32) * 2 - 1;
                    }
                }
                for (self.svh) |*v| v.* = if (fill == .stress) 1.0 else @floatCast(0.5 + rng.float(f32));
                randSignF16(rng, self.suh);
                if (fill == .nonfinite) {
                    if (self.entry.kind == .relu2_rot) {
                        self.x_f32[0] = std.math.nan(f32);
                        self.suh[0] = std.math.nan(f16);
                    } else {
                        self.x_f32[0] = std.math.nan(f32);
                        if (shape.rows > 1) self.x_f32[shape.n + 5] = std.math.inf(f32);
                        if (shape.rows > 2 and self.splits > 1) self.x_f32[(1 * shape.rows + 2) * shape.n + 7] = -std.math.inf(f32);
                        if (shape.rows > 3 and self.splits > 3) self.x_f32[(3 * shape.rows + 3) * shape.n + 9] = std.math.nan(f32);
                    }
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f32));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.svh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_out = try self.rig.output(slice_len * 2);
            },
            .deq => {
                self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * tile_i16);
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
                self.d_out = try self.rig.output(shape.n * shape.k * 2);
            },
            .small => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_f16 = try a.alloc(f16, shape.rows * shape.k);
                self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * tile_i16);
                for (self.x_f16, 0..) |*v, idx| {
                    if (fill == .stress) {
                        const sgn: f32 = if (rng.boolean()) 1.0 else -1.0;
                        v.* = @floatCast(if (idx % 16 == 0) sgn * 8192.0 else sgn * 4.0);
                    } else {
                        v.* = @floatCast(rng.float(f32) * 2 - 1);
                    }
                }
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                if (fill == .nonfinite) {
                    self.x_f16[0] = std.math.nan(f16);
                    if (shape.rows > 1 and self.splits > 1) {
                        const k_split1 = ((shape.k / 16) / self.splits) * 16;
                        self.x_f16[shape.k + k_split1] = std.math.nan(f16);
                    }
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
                self.d_out = try self.rig.output(self.splits * shape.rows * shape.n * 4);
            },
            .dense_pre, .dense_dispatch => {
                self.splits = ref.chooseSplits(shape.n, shape.k);
                self.x_bf16 = try a.alloc(u16, shape.rows * shape.k);
                self.suh = try a.alloc(f16, shape.k);
                self.svh = try a.alloc(f16, shape.n);
                self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * tile_i16);
                const scale: f32 = if (fill == .stress) 8192.0 else 1.0;
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
                randSignF16(rng, self.suh);
                for (self.svh) |*v| v.* = @floatCast(0.5 + rng.float(f32));
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                if (fill == .nonfinite) {
                    self.x_bf16[0] = 0x7FC0;
                    if (shape.rows > 1) self.x_bf16[shape.k + 3] = 0x7F80;
                    if (shape.rows > 2) self.x_bf16[2 * shape.k + 7] = 0xFF80;
                }
                const r_pad = (shape.rows + 7) & ~@as(usize, 7);
                const strip_pad = @min(r_pad, @as(usize, ops.prefill_f32_strip));
                const sums_rows = @max(strip_pad, @as(usize, 16) * self.splits);
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_bf16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.svh));
                self.d_in[3] = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
                self.d_scr[0] = try self.rig.scratch(r_pad * shape.k * 2);
                self.d_scr[1] = try self.rig.scratch(shape.n * shape.k * 2);
                self.d_scr[2] = try self.rig.scratch(sums_rows * shape.n * 4);
                self.d_out = try self.rig.output(shape.rows * shape.n * 2);
            },
            .moe_dec, .moe_pre => {
                const L = shape.k;
                const pairs = shape.rows * ref.moe_topk;
                self.x_bf16 = try a.alloc(u16, shape.rows * L);
                self.suh = try a.alloc(f16, L);
                self.moe_tids = try a.alloc(u32, pairs);
                self.moe_tw = try a.alloc(f32, pairs);
                self.moe_bf_mag = try a.alloc(f64, shape.rows * L);
                @memset(self.moe_bf_mag, 0);
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 1.5 - 0.75) * (if (fill == .stress) @as(f32, 2048.0) else 1.0));
                randSignF16(rng, self.suh);
                // Slot 0 targets expert 5 across all rows to hit b.count=1..65 (m4/m8/m16, p64, bmax=64 split).
                for (0..shape.rows) |r| {
                    self.moe_tids[r * ref.moe_topk + 0] = ref.moe_e - 1;
                    self.moe_tids[r * ref.moe_topk + 1] = @intCast(r % (ref.moe_e - 1));
                    self.moe_tw[r * ref.moe_topk + 0] = 0.6;
                    self.moe_tw[r * ref.moe_topk + 1] = 0.4;
                }
                if (fill == .nonfinite) {
                    self.moe_tw[0] = std.math.nan(f32);
                    if (shape.rows > 1) {
                        self.moe_tw[1 * ref.moe_topk + 0] = std.math.inf(f32);
                        self.moe_tw[1 * ref.moe_topk + 1] = 0.0;
                    }
                    if (shape.rows > 2) {
                        self.moe_tw[2 * ref.moe_topk + 0] = -std.math.inf(f32);
                        self.moe_tw[2 * ref.moe_topk + 1] = 0.0;
                    }
                }
                const tile_b = tile_i16 * 2;
                var descs: [ref.moe_e]ops.MoeExpert = undefined;
                for (0..ref.moe_e) |ei| {
                    const pad: usize = ref.moe_pad[ei];
                    self.moe_w1_tr[ei] = try a.alloc(i16, (L / 16) * (pad / 16) * tile_i16);
                    self.moe_w2_tr[ei] = try a.alloc(i16, (pad / 16) * (L / 16) * tile_i16);
                    self.moe_w1_svh[ei] = try a.alloc(f16, pad);
                    self.moe_w2_suh[ei] = try a.alloc(f16, pad);
                    self.moe_w2_svh[ei] = try a.alloc(f16, L);
                    rng.bytes(std.mem.sliceAsBytes(self.moe_w1_tr[ei]));
                    rng.bytes(std.mem.sliceAsBytes(self.moe_w2_tr[ei]));
                    for (self.moe_w1_svh[ei]) |*v| v.* = @floatCast(0.5 + rng.float(f32));
                    randSignF16(rng, self.moe_w2_suh[ei]);
                    for (self.moe_w2_svh[ei]) |*v| v.* = @floatCast(0.5 + rng.float(f32));
                    const rep1 = try ref.repackPairs(a, std.mem.sliceAsBytes(self.moe_w1_tr[ei]), L / 16, pad / 16, tile_b);
                    defer a.free(rep1);
                    const rep2 = try ref.repackPairs(a, std.mem.sliceAsBytes(self.moe_w2_tr[ei]), pad / 16, L / 16, tile_b);
                    defer a.free(rep2);
                    descs[ei] = .{
                        .w1_tr = try self.rig.input(rep1),
                        .w2_tr = try self.rig.input(rep2),
                        .w1_svh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w1_svh[ei])),
                        .w2_suh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w2_suh[ei])),
                        .w2_svh = try self.rig.input(std.mem.sliceAsBytes(self.moe_w2_svh[ei])),
                        .active_i = if (self.entry.ctl == .moe_no_mask) @intCast(pad) else ref.moe_act[ei],
                        .padded_i = @intCast(pad),
                        .w1_ns = (L / 16) * tile_b * 2,
                        .w2_ns = (pad / 16) * tile_b * 2,
                    };
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_bf16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.moe_tids));
                self.d_in[3] = try self.rig.input(std.mem.sliceAsBytes(self.moe_tw));
                self.d_in[4] = try self.rig.input(std.mem.sliceAsBytes(&descs));
                self.d_scr[0] = try self.rig.scratch(shape.rows * L * 2);
                self.d_scr[1] = try self.rig.scratch(pairs * L * 2);
                self.d_scr[2] = try self.rig.scratch(@max(pairs * ref.moe_max_pad, pairs * L) * 4);
                self.d_scr[3] = try self.rig.scratch(pairs * ref.moe_max_pad * 2);
                self.d_scr[4] = try self.rig.scratch(pairs * L * 2);
                self.d_scr[5] = try self.rig.scratch((ref.moe_e + pairs / 8 + 64) * 16);
                self.d_scr[6] = try self.rig.scratch(pairs * 4);
                self.d_scr[7] = try self.rig.scratch(pairs * 4);
                self.d_scr[8] = try self.rig.scratch(64);
                self.d_out = try self.rig.output(shape.rows * L * 4);
            },
            .rms_norm => {
                self.x_f32 = try a.alloc(f32, shape.rows * shape.k);
                self.w_bf16 = try a.alloc(u16, shape.k);
                for (self.x_f32) |*v| v.* = if (fill == .stress) 512.0 + rng.float(f32) * 64.0 else rng.float(f32) * 2 - 1;
                for (self.w_bf16) |*v| v.* = c.toBf16(0.5 + rng.float(f32));
                if (fill == .nonfinite) self.x_f32[0] = std.math.nan(f32);
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f32));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.w_bf16));
                self.d_out = try self.rig.output(shape.rows * shape.n * 2);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const sh = self.shape;
        const f = self.fns;
        switch (self.entry.kind) {
            .rot_in => try ops.launchRotIn(f, s, self.d_in[0], self.d_in[1], self.d_out, @intCast(sh.rows), @intCast(sh.k)),
            .rot_out => try ops.launchRotOut(f, s, self.d_in[0], self.d_in[1], self.d_out, @intCast(sh.rows), @intCast(sh.n), self.splits),
            .relu2_rot => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_in[2], self.d_out }) |p| a.add(p);
                a.add(ops.Relu2RotArgs{ .rows = @intCast(sh.rows), .n = @intCast(sh.n), .splits = self.splits, .clamp_scale = 16.0 });
                try cuda.launch.launch(f.relu2_rot, .{ .grid = .{ .x = @intCast(((sh.n >> 7) + 3) / 4), .y = @intCast(sh.rows) }, .block = .{ .x = 128 } }, s, &a);
            },
            .deq => try ops.launchDeq(f, s, self.entry.bits, self.d_in[0], self.d_out, @intCast(sh.n), @intCast(sh.k)),
            .small => {
                const gz: u32 = if (self.entry.ctl == .drop_splits) 1 else self.splits;
                try ops.launchSmall(f, s, self.entry.bits, self.d_in[0], self.d_in[1], self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k), self.splits, gz);
            },
            .dense_pre => {
                const cb = if (self.cublas.*) |*h| h else return error.CublasUnavailable;
                try ops.launchDenseCublas(f, cb, s, self.entry.bits, self.d_in, self.d_scr, self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k), self.entry.ctl == .drop_prefill_tail);
            },
            .dense_dispatch => {
                const cb = if (self.cublas.*) |*h| h else return error.CublasUnavailable;
                try ops.launchDenseDispatch(f, cb, s, self.entry.bits, self.d_in, self.d_scr, self.d_out, @intCast(sh.rows), @intCast(sh.n), @intCast(sh.k));
            },
            .moe_dec, .moe_pre => try ops.launchMoe(f, s, self.entry.bits, self.entry.kind == .moe_pre, self.d_in, self.d_scr, self.d_out, @intCast(sh.rows), @intCast(sh.k)),
            .rms_norm => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_out }) |p| a.add(p);
                for ([_]u32{ @intCast(sh.rows), @intCast(sh.k), ref.rmsOutOff(sh.k, sh.n), @intCast(sh.n) }) |v| a.add(v);
                a.add(@as(f32, 1e-5));
                try cuda.launch.launch(f.rms_norm, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = 256 } }, s, &a);
            },
        }
        try s.synchronize();
    }

    const MoeSlices = struct {
        w1t: [ref.moe_e][]const i16,
        w2t: [ref.moe_e][]const i16,
        w1s: [ref.moe_e][]const f16,
        w2u: [ref.moe_e][]const f16,
        w2s: [ref.moe_e][]const f16,
    };

    fn moeSlices(self: *Case) MoeSlices {
        var r: MoeSlices = undefined;
        for (0..ref.moe_e) |i| {
            r.w1t[i] = self.moe_w1_tr[i];
            r.w2t[i] = self.moe_w2_tr[i];
            r.w1s[i] = self.moe_w1_svh[i];
            r.w2u[i] = self.moe_w2_suh[i];
            r.w2s[i] = self.moe_w2_svh[i];
        }
        return r;
    }

    pub fn reference(self: *Case, out: []f64, cond: []f64) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        switch (self.entry.kind) {
            .rot_in => ref.refRotIn(self.x_bf16, self.suh, sh.rows, sh.k, out, cond),
            .rot_out => ref.refRotOut(self.x_f32, self.svh, self.suh, sh.rows, sh.n, self.splits, false, out, cond),
            .relu2_rot => ref.refRotOut(self.x_f32, self.svh, self.suh, sh.rows, sh.n, self.splits, true, out, cond),
            .deq => unreachable,
            .small => try ref.refSmall(a, self.entry.bits, self.x_f16, self.trellis, sh.rows, sh.n, sh.k, self.splits, out, cond),
            .dense_pre, .dense_dispatch => try ref.refDense(a, self.entry.bits, self.x_bf16, self.suh, self.svh, self.trellis, sh.rows, sh.n, sh.k, out, cond),
            .moe_dec, .moe_pre => {
                const m = self.moeSlices();
                try ref.refMoe(a, self.entry.bits, self.x_bf16, self.suh, self.moe_tids, self.moe_tw, m.w1t, m.w2t, m.w1s, m.w2u, m.w2s, sh.rows, sh.k, out, cond, self.moe_bf_mag);
            },
            .rms_norm => ref.refRmsNorm(self.x_f32, self.w_bf16, sh.rows, sh.k, sh.n, out, cond),
        }
    }

    pub fn bounds(self: *Case, _: []const f64, mag: []const f64, allow: []f64) !void {
        switch (self.entry.kind) {
            // Pre-FWHT128 BF16 rounding of clamped_relu2(x) adds up to 2^-9 * mag on cancelled outputs.
            .relu2_rot => for (allow, mag) |*l, m| {
                if (std.math.isFinite(m)) l.* += 0x1p-9 * m;
            },
            // Each routed expert passes through BF16 act_rot_in (pre-w2) and BF16 xp_out (pre-combine).
            .moe_dec, .moe_pre => for (allow, mag, self.moe_bf_mag) |*l, m, bm| {
                if (std.math.isFinite(m)) l.* += 0x1p-12 * m;
                if (std.math.isFinite(bm)) l.* += 0x1p-7 * bm;
            },
            else => {},
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const sh = self.shape;
        switch (self.entry.kind) {
            .rot_in => ref.simRotIn(self.x_bf16, self.suh, sh.rows, sh.k, acc, order, out),
            .rot_out => ref.simRotOut(self.x_f32, self.svh, self.suh, sh.rows, sh.n, self.splits, false, acc, order, out),
            .relu2_rot => ref.simRotOut(self.x_f32, self.svh, self.suh, sh.rows, sh.n, self.splits, true, acc, order, out),
            .deq => return error.NoSums,
            .small => try ref.simSmall(a, self.entry.bits, self.x_f16, self.trellis, sh.rows, sh.n, sh.k, self.splits, acc, order, out),
            .dense_pre, .dense_dispatch => try ref.simDense(a, self.entry.bits, self.x_bf16, self.suh, self.svh, self.trellis, sh.rows, sh.n, sh.k, acc, order, out),
            .moe_dec, .moe_pre => {
                const m = self.moeSlices();
                try ref.simMoe(a, self.entry.bits, self.x_bf16, self.suh, self.moe_tids, self.moe_tw, m.w1t, m.w2t, m.w1s, m.w2u, m.w2s, sh.rows, sh.k, acc, order, out);
            },
            .rms_norm => try ref.simRmsNorm(a, self.x_f32, self.w_bf16, sh.rows, sh.k, sh.n, acc, order, out),
        }
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    mods: [3]cuda.Module,
    fns: ops.Fns,
    cublas: ?ops.Cublas,
    cases: [entries.len]Case,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(self);
        const lim = @import("contract_limits.zig");
        var loaded: usize = 0;
        errdefer for (self.mods[0..loaded]) |*m| m.unload();
        for ([_][]const u8{ "nc_exl3_dense", "nc_exl3_moe_dec", "nc_exl3_moe_prefill" }, 0..) |name, i| {
            self.mods[i] = try cuda.Module.load(gpu.d, try lim.image(name));
            loaded += 1;
        }
        self.gpa = gpu.gpa;
        self.fns = try ops.Fns.load(self.mods[0], self.mods[1], self.mods[2]);
        self.cublas = ops.Cublas.open();
        for (&self.cases, entries) |*cs, e| cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .fns = &self.fns, .cublas = &self.cublas };
        for (&self.cases) |*cs| try list.append(a, cs.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.cases) |*cs| cs.deinit();
        if (self.cublas) |*cb| cb.close();
        for (&self.mods) |*m| m.unload();
        self.gpa.destroy(self);
    }
};
