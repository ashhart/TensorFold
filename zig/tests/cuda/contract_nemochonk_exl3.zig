//! Contract gates 1-4 and planted controls for NemoChonk EXL3 dense and dead-neuron-pruned MoE CUDA kernels.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_nemochonk_exl3_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const RotInArgs = extern struct { rows: u32, k: u32, x_stride: u32, pad: u32 = 0 };
const RotOutArgs = extern struct { rows: u32, n: u32, y_stride: u32, splits: u32 };
const Relu2RotArgs = extern struct { rows: u32, n: u32, splits: u32, pad: u32 = 0, clamp_scale: f32 };
const DenseArgs = extern struct { rows: u32, n: u32, k: u32, splits: u32, ks: u64, ns: u64 };
const MoeExpert = extern struct {
    w1_tr: u64,
    w2_tr: u64,
    w1_svh: u64,
    w2_suh: u64,
    w2_svh: u64,
    active_i: u32,
    padded_i: u32,
    w1_ns: u64,
    w2_ns: u64,
};
const MoeArgs = extern struct {
    rows: u32,
    latent: u32,
    max_inter: u32,
    experts: u32,
    topk: u32,
    e_lo: u32,
    e_count: u32,
    clamp_scale: f32,
};

const Entry = ref.Entry;
const entries = ref.entries;
const specOf = ref.specOf;

const Fns = struct {
    rot_in: cuda.Function,
    rot_out: cuda.Function,
    relu2_rot: cuda.Function,
    k4_deq: cuda.Function,
    k3_deq: cuda.Function,
    k4_m4: cuda.Function,
    k4_m8: cuda.Function,
    k4_m16: cuda.Function,
    k3_m4: cuda.Function,
    k3_m8: cuda.Function,
    k3_m16: cuda.Function,
    bucket: cuda.Function,
    gather_x: cuda.Function,
    act_rot_in: cuda.Function,
    combine: cuda.Function,
    w2_comb: cuda.Function,
    w1_m4: cuda.Function,
    w1_m8: cuda.Function,
    w1_m16: cuda.Function,
    w2_m4: cuda.Function,
    w2_m8: cuda.Function,
    w2_m16: cuda.Function,
    k3_w1_m4: cuda.Function,
    k3_w1_m8: cuda.Function,
    k3_w1_m16: cuda.Function,
    k3_w2_m4: cuda.Function,
    k3_w2_m8: cuda.Function,
    k3_w2_m16: cuda.Function,
    w1_p64: cuda.Function,
    w2_p64: cuda.Function,
    k3_w1_p64: cuda.Function,
    k3_w2_p64: cuda.Function,
    rms_norm: cuda.Function,
};

fn randSignF16(rng: std.Random, out: []f16) void {
    for (out) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
}

const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    fns: *const Fns,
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
    moe_w1_tr: [ref.moe_e][]i16 = .{ &.{}, &.{}, &.{}, &.{} },
    moe_w2_tr: [ref.moe_e][]i16 = .{ &.{}, &.{}, &.{}, &.{} },
    moe_w1_svh: [ref.moe_e][]f16 = .{ &.{}, &.{}, &.{}, &.{} },
    moe_w2_suh: [ref.moe_e][]f16 = .{ &.{}, &.{}, &.{}, &.{} },
    moe_w2_svh: [ref.moe_e][]f16 = .{ &.{}, &.{}, &.{}, &.{} },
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
        const n = self.count();
        const want = try self.rig.gpu.gpa.alloc(f64, n);
        defer self.rig.gpu.gpa.free(want);
        const cond = try self.rig.gpu.gpa.alloc(f64, n);
        defer self.rig.gpu.gpa.free(cond);
        try self.reference(want, cond);
        const out = try self.rig.outputBytes();
        for (want, 0..) |w, i| {
            const got = c.read(.f16, out, i);
            if (!std.math.isFinite(got) or got != w) return if (at == .nonfinite) "nonfinite or mismatched codebook value" else "decoded value differs from scalar mcg codebook";
        }
        return null;
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = specOf(self.entry), .ctx = self, .vt = if (self.entry.kind == .deq) &vt_deq else &vt, .control = if (self.entry.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return switch (self.entry.kind) {
            .rot_in, .moe_dec, .moe_pre => self.shape.rows * self.shape.k,
            .rot_out, .relu2_rot, .small, .rms_norm => self.shape.rows * self.shape.n,
            .deq => self.shape.n * self.shape.k,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        switch (self.entry.kind) {
            .rot_in => if (shape.rows == 0 or shape.k == 0 or shape.k % 128 != 0) return false,
            .rot_out, .relu2_rot => if (shape.rows == 0 or shape.n == 0 or shape.n % 128 != 0) return false,
            .deq => if (shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .small => if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false,
            .moe_dec => if (shape.rows == 0 or shape.rows > 16 or shape.k == 0 or shape.k % 128 != 0) return false,
            .moe_pre => if (shape.rows == 0 or shape.rows > 64 or shape.k == 0 or shape.k % 128 != 0) return false,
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
                if (self.entry.control) {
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
                self.splits = 2;
                self.x_f32 = try a.alloc(f32, self.splits * shape.rows * shape.n);
                self.svh = try a.alloc(f16, shape.n);
                self.suh = try a.alloc(f16, shape.n);
                for (0..shape.rows * shape.n) |i| {
                    const base = rng.float(f32) * 2 - 1;
                    self.x_f32[i] = if (fill == .stress) 60000.0 + base * 4.0 else base;
                    self.x_f32[shape.rows * shape.n + i] = if (fill == .stress) -60000.0 else rng.float(f32) * 2 - 1;
                }
                for (self.svh) |*v| v.* = @floatCast(0.5 + rng.float(f32));
                randSignF16(rng, self.suh);
                if (fill == .nonfinite) {
                    if (self.entry.kind == .relu2_rot) {
                        self.x_f32[0] = std.math.nan(f32);
                        self.suh[0] = std.math.nan(f16);
                    } else {
                        self.x_f32[0] = std.math.nan(f32);
                        if (shape.rows > 1) self.x_f32[shape.n + 5] = std.math.inf(f32);
                    }
                }
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f32));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.svh));
                self.d_in[2] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
                self.d_out = try self.rig.output(shape.rows * shape.n * 2);
            },
            .deq => {
                self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * tile_i16);
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
                self.d_out = try self.rig.output(shape.n * shape.k * 2);
            },
            .small => {
                self.splits = 1;
                self.x_f16 = try a.alloc(f16, shape.rows * shape.k);
                self.trellis = try a.alloc(i16, (shape.k / 16) * (shape.n / 16) * tile_i16);
                for (self.x_f16) |*v| v.* = @floatCast((rng.float(f32) * 2 - 1) * (if (fill == .stress) @as(f32, 1024.0) else 1.0));
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                if (fill == .nonfinite) self.x_f16[0] = std.math.nan(f16);
                self.d_in[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_f16));
                self.d_in[1] = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
                self.d_out = try self.rig.output(shape.rows * shape.n * 4);
            },
            .moe_dec, .moe_pre => {
                const L = shape.k;
                const pairs = shape.rows * ref.moe_topk;
                self.x_bf16 = try a.alloc(u16, shape.rows * L);
                self.suh = try a.alloc(f16, L);
                self.moe_tids = try a.alloc(u32, pairs);
                self.moe_tw = try a.alloc(f32, pairs);
                for (self.x_bf16) |*v| v.* = c.toBf16((rng.float(f32) * 1.5 - 0.75) * (if (fill == .stress) @as(f32, 24.0) else 1.0));
                randSignF16(rng, self.suh);
                for (0..shape.rows) |r| {
                    self.moe_tids[r * ref.moe_topk + 0] = @intCast(r % ref.moe_e);
                    self.moe_tids[r * ref.moe_topk + 1] = @intCast((r + 1) % ref.moe_e);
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
                var descs: [ref.moe_e]MoeExpert = undefined;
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
                        .active_i = if (self.entry.control) @intCast(pad) else ref.moe_act[ei],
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
                self.d_scr[5] = try self.rig.scratch((ref.moe_e + pairs / 8 + 16) * 16);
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
        const tile_b: u64 = if (self.entry.bits == 3) 96 else 128;
        switch (self.entry.kind) {
            .rot_in => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_out }) |p| a.add(p);
                a.add(RotInArgs{ .rows = @intCast(sh.rows), .k = @intCast(sh.k), .x_stride = @intCast(sh.k) });
                try cuda.launch.launch(f.rot_in, .{ .grid = .{ .x = @intCast(((sh.k >> 7) + 3) / 4), .y = @intCast(sh.rows) }, .block = .{ .x = 128 } }, s, &a);
            },
            .rot_out => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_out }) |p| a.add(p);
                a.add(RotOutArgs{ .rows = @intCast(sh.rows), .n = @intCast(sh.n), .y_stride = @intCast(sh.n), .splits = self.splits });
                try cuda.launch.launch(f.rot_out, .{ .grid = .{ .x = @intCast(((sh.n >> 7) + 3) / 4), .y = @intCast(sh.rows) }, .block = .{ .x = 128 } }, s, &a);
            },
            .relu2_rot => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_in[2], self.d_out }) |p| a.add(p);
                a.add(Relu2RotArgs{ .rows = @intCast(sh.rows), .n = @intCast(sh.n), .splits = self.splits, .clamp_scale = 16.0 });
                try cuda.launch.launch(f.relu2_rot, .{ .grid = .{ .x = @intCast(((sh.n >> 7) + 3) / 4), .y = @intCast(sh.rows) }, .block = .{ .x = 128 } }, s, &a);
            },
            .deq => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_out }) |p| a.add(p);
                a.add(DenseArgs{ .rows = 0, .n = @intCast(sh.n), .k = @intCast(sh.k), .splits = 1, .ks = (sh.n / 16) * tile_b, .ns = tile_b });
                try cuda.launch.launch(if (self.entry.bits == 3) f.k3_deq else f.k4_deq, .{ .grid = .{ .x = @intCast(sh.n >> 4), .y = @intCast(((sh.k >> 4) + 3) / 4) }, .block = .{ .x = 128 } }, s, &a);
            },
            .small => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_out }) |p| a.add(p);
                a.add(DenseArgs{ .rows = @intCast(sh.rows), .n = @intCast(sh.n), .k = @intCast(sh.k), .splits = 1, .ks = (sh.n / 16) * tile_b, .ns = tile_b });
                const fk = if (self.entry.bits == 3) (if (sh.rows <= 4) f.k3_m4 else if (sh.rows <= 8) f.k3_m8 else f.k3_m16) else (if (sh.rows <= 4) f.k4_m4 else if (sh.rows <= 8) f.k4_m8 else f.k4_m16);
                try cuda.launch.launch(fk, .{ .grid = .{ .x = @intCast(sh.n >> 5), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, s, &a);
            },
            .moe_dec, .moe_pre => {
                const rows: u32 = @intCast(sh.rows);
                const L: u32 = @intCast(sh.k);
                const pairs: u32 = rows * @as(u32, ref.moe_topk);
                const ma = MoeArgs{ .rows = rows, .latent = L, .max_inter = ref.moe_max_pad, .experts = ref.moe_e, .topk = ref.moe_topk, .e_lo = 0, .e_count = ref.moe_e, .clamp_scale = 16.0 };
                var ra: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_scr[0] }) |p| ra.add(p);
                ra.add(RotInArgs{ .rows = rows, .k = L, .x_stride = L });
                try cuda.launch.launch(f.rot_in, .{ .grid = .{ .x = ((L >> 7) + 3) / 4, .y = rows }, .block = .{ .x = 128 } }, s, &ra);
                var ba: cuda.Args = .{};
                for ([_]u64{ self.d_in[2], self.d_scr[5], self.d_scr[6], self.d_scr[7], self.d_scr[8] }) |p| ba.add(p);
                ba.add(ma);
                try cuda.launch.launch(f.bucket, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &ba);
                const is_k3 = self.entry.bits == 3;
                if (self.entry.kind == .moe_pre) {
                    var ga: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[0], self.d_scr[6], self.d_scr[8], self.d_scr[1] }) |p| ga.add(p);
                    ga.add(ma);
                    try cuda.launch.launch(f.gather_x, .{ .grid = .{ .x = (pairs + 3) / 4 }, .block = .{ .x = 128 } }, s, &ga);
                    const max_bkt: u32 = @min(ref.moe_e + pairs / 64 + 16, pairs);
                    var w1a: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[1], self.d_in[4], self.d_scr[5], self.d_scr[8], self.d_scr[3] }) |p| w1a.add(p);
                    w1a.add(ma);
                    try cuda.launch.launch(if (is_k3) f.k3_w1_p64 else f.w1_p64, .{ .grid = .{ .x = (ref.moe_max_pad + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
                    var w2a: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[3], self.d_in[4], self.d_scr[5], self.d_scr[8], self.d_scr[4] }) |p| w2a.add(p);
                    w2a.add(ma);
                    try cuda.launch.launch(if (is_k3) f.k3_w2_p64 else f.w2_p64, .{ .grid = .{ .x = (L + 127) >> 7, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
                    var ca: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[4], self.d_scr[7], self.d_in[3], self.d_out }) |p| ca.add(p);
                    ca.add(rows);
                    ca.add(L);
                    ca.add(@as(u32, ref.moe_topk));
                    try cuda.launch.launch(f.combine, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &ca);
                } else {
                    const max_bkt: u32 = @min(ref.moe_e, pairs);
                    var w1a: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[0], self.d_in[4], self.d_scr[5], self.d_scr[6], self.d_scr[8], self.d_scr[2] }) |p| w1a.add(p);
                    w1a.add(ma);
                    const fw1 = if (is_k3) (if (rows <= 4) f.k3_w1_m4 else if (rows <= 8) f.k3_w1_m8 else f.k3_w1_m16) else (if (rows <= 4) f.w1_m4 else if (rows <= 8) f.w1_m8 else f.w1_m16);
                    try cuda.launch.launch(fw1, .{ .grid = .{ .x = ref.moe_max_pad >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w1a);
                    var aa: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[2], self.d_in[4], self.d_in[2], self.d_scr[6], self.d_scr[8], self.d_scr[3] }) |p| aa.add(p);
                    aa.add(ma);
                    try cuda.launch.launch(f.act_rot_in, .{ .grid = .{ .x = ((ref.moe_max_pad >> 7) + 3) / 4, .y = pairs }, .block = .{ .x = 128 } }, s, &aa);
                    var w2a: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[3], self.d_in[4], self.d_scr[5], self.d_scr[8], self.d_scr[2] }) |p| w2a.add(p);
                    w2a.add(ma);
                    const fw2 = if (is_k3) (if (rows <= 4) f.k3_w2_m4 else if (rows <= 8) f.k3_w2_m8 else f.k3_w2_m16) else (if (rows <= 4) f.w2_m4 else if (rows <= 8) f.w2_m8 else f.w2_m16);
                    try cuda.launch.launch(fw2, .{ .grid = .{ .x = L >> 5, .y = max_bkt }, .block = .{ .x = 256 } }, s, &w2a);
                    var ca: cuda.Args = .{};
                    for ([_]u64{ self.d_scr[2], self.d_in[4], self.d_in[2], self.d_scr[7], self.d_in[3], self.d_out }) |p| ca.add(p);
                    ca.add(ma);
                    try cuda.launch.launch(f.w2_comb, .{ .grid = .{ .x = rows, .y = L >> 7 }, .block = .{ .x = 32 } }, s, &ca);
                }
            },
            .rms_norm => {
                var a: cuda.Args = .{};
                for ([_]u64{ self.d_in[0], self.d_in[1], self.d_out }) |p| a.add(p);
                for ([_]u32{ @intCast(sh.rows), @intCast(sh.k), 0, @intCast(sh.n) }) |v| a.add(v);
                a.add(@as(f32, 1e-5));
                try cuda.launch.launch(f.rms_norm, .{ .grid = .{ .x = @intCast(sh.rows) }, .block = .{ .x = 256 } }, s, &a);
            },
        }
        try s.synchronize();
    }

    const MoeSlices = struct { w1t: [ref.moe_e][]const i16, w2t: [ref.moe_e][]const i16, w1s: [ref.moe_e][]const f16, w2u: [ref.moe_e][]const f16, w2s: [ref.moe_e][]const f16 };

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
            .deq => try ref.refDeq(a, self.entry.bits, self.trellis, sh.n, sh.k, out, cond),
            .small => try ref.refSmall(a, self.entry.bits, self.x_f16, self.trellis, sh.rows, sh.n, sh.k, out, cond),
            .moe_dec, .moe_pre => {
                const m = self.moeSlices();
                try ref.refMoe(a, self.entry.bits, self.x_bf16, self.suh, self.moe_tids, self.moe_tw, m.w1t, m.w2t, m.w1s, m.w2u, m.w2s, sh.rows, sh.k, out, cond);
            },
            .rms_norm => ref.refRmsNorm(self.x_f32, self.w_bf16, sh.rows, sh.k, sh.n, out, cond),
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
            .small => try ref.simSmall(a, self.entry.bits, self.x_f16, self.trellis, sh.rows, sh.n, sh.k, acc, order, out),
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
    fns: Fns,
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
        const m0 = self.mods[0];
        const m1 = self.mods[1];
        const m2 = self.mods[2];
        self.gpa = gpu.gpa;
        self.fns = .{
            .rot_in = try m0.function("nc_exl3_rot_in"),
            .rot_out = try m0.function("nc_exl3_rot_out"),
            .relu2_rot = try m0.function("nc_exl3_rot_out_relu2_rot_in"),
            .k4_deq = try m0.function("nc_exl3_k4_deq_f16"),
            .k3_deq = try m0.function("nc_exl3_k3_deq_f16"),
            .k4_m4 = try m0.function("nc_exl3_k4_small_m4"),
            .k4_m8 = try m0.function("nc_exl3_k4_small_m8"),
            .k4_m16 = try m0.function("nc_exl3_k4_small"),
            .k3_m4 = try m0.function("nc_exl3_k3_small_m4"),
            .k3_m8 = try m0.function("nc_exl3_k3_small_m8"),
            .k3_m16 = try m0.function("nc_exl3_k3_small"),
            .bucket = try m1.function("nc_xp_exl3_bucket"),
            .gather_x = try m1.function("nc_xp_exl3_gather_x"),
            .act_rot_in = try m1.function("nc_xp_exl3_act_rot_in"),
            .combine = try m1.function("nc_xp_exl3_combine_local"),
            .w2_comb = try m1.function("nc_xp_exl3_w2_out_combine"),
            .w1_m4 = try m1.function("nc_xp_exl3_w1_m4"),
            .w1_m8 = try m1.function("nc_xp_exl3_w1_m8"),
            .w1_m16 = try m1.function("nc_xp_exl3_w1_m16"),
            .w2_m4 = try m1.function("nc_xp_exl3_w2_m4"),
            .w2_m8 = try m1.function("nc_xp_exl3_w2_m8"),
            .w2_m16 = try m1.function("nc_xp_exl3_w2_m16"),
            .k3_w1_m4 = try m1.function("nc_xp_exl3_k3_w1_m4"),
            .k3_w1_m8 = try m1.function("nc_xp_exl3_k3_w1_m8"),
            .k3_w1_m16 = try m1.function("nc_xp_exl3_k3_w1_m16"),
            .k3_w2_m4 = try m1.function("nc_xp_exl3_k3_w2_m4"),
            .k3_w2_m8 = try m1.function("nc_xp_exl3_k3_w2_m8"),
            .k3_w2_m16 = try m1.function("nc_xp_exl3_k3_w2_m16"),
            .w1_p64 = try m2.function("nc_xp_exl3_w1_p64"),
            .w2_p64 = try m2.function("nc_xp_exl3_w2_p64"),
            .k3_w1_p64 = try m2.function("nc_xp_exl3_k3_w1_p64"),
            .k3_w2_p64 = try m2.function("nc_xp_exl3_k3_w2_p64"),
            .rms_norm = try m1.function("nc_rms_norm_f32_to_bf16"),
        };
        for (&self.cases, entries) |*cs, e| cs.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .fns = &self.fns };
        for (&self.cases) |*cs| try list.append(a, cs.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.cases) |*cs| cs.deinit();
        for (&self.mods) |*m| m.unload();
        self.gpa.destroy(self);
    }
};
