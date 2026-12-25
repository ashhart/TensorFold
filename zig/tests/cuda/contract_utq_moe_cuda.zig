//! UTQ CUDA MoE CPU-reference and slabbed multi-row invariance cases under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const base = @import("contract_utq_cuda.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const utq = core.utq;
const uc = cuda.utq.Backend(utq);

const moe_ref_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 512, .k = 2048 },
    .{ .rows = 4, .n = 512, .k = 2048 },
};
const fast_moe_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 8, .n = 128, .k = 256 },
    .{ .rows = 9, .n = 128, .k = 256 },
    .{ .rows = 16, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 64, .n = 128, .k = 256 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Float64 CPU-ref for utq_moe_gu_cb0_r4_b1 + splitk_reduce_swiglu + utq_moe_down_cb0_r4_b1 (512x2048).
pub const FastMoeCpuRefCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    want_f64: []f64 = &.{},
    mag_f64: []f64 = &.{},
    gw_ptr: u64 = 0,
    gs_ptr: u64 = 0,
    uw_ptr: u64 = 0,
    us_ptr: u64 = 0,
    dw_ptr: u64 = 0,
    ds_ptr: u64 = 0,
    bad_ds_ptr: u64 = 0,
    signs_in_ptr: u64 = 0,
    signs_mid_ptr: u64 = 0,
    eids_ptr: u64 = 0,
    x_ptr: u64 = 0,
    gp_ptr: u64 = 0,
    up_ptr: u64 = 0,
    inter_ptr: u64 = 0,
    out_ptr: u64 = 0,

    const num_experts: usize = 4;
    const top_k: usize = 8;

    pub fn deinit(self: *FastMoeCpuRefCase) void {
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.deinit();
    }

    const vt = g.hooks(FastMoeCpuRefCase);

    pub fn kernel(self: *FastMoeCpuRefCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depthOf,
                .out = .f32,
                .nan = .propagate,
                .served = &moe_ref_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *FastMoeCpuRefCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8 or shape.n != 512 or shape.k != 2048) return false;
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.reset();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545160);
        const r = prng.random();
        const gu_words = try a.alloc(u32, num_experts * (shape.n / 32) * (shape.k / 8) * 16);
        defer a.free(gu_words);
        const up_words = try a.alloc(u32, gu_words.len);
        defer a.free(up_words);
        const dn_words = try a.alloc(u32, num_experts * (shape.k / 32) * (shape.n / 8) * 16);
        defer a.free(dn_words);
        const gu_scales = try a.alloc(f32, num_experts * shape.n);
        defer a.free(gu_scales);
        const up_scales = try a.alloc(f32, num_experts * shape.n);
        defer a.free(up_scales);
        const dn_scales = try a.alloc(f32, num_experts * shape.k);
        defer a.free(dn_scales);
        const bad_ds = try a.alloc(f32, num_experts * shape.k);
        defer a.free(bad_ds);
        const signs_in = try a.alloc(u32, shape.k / 32);
        defer a.free(signs_in);
        const signs_mid = try a.alloc(u32, shape.n / 32);
        defer a.free(signs_mid);
        const slots = shape.rows * top_k;
        const eids = try a.alloc(u32, slots);
        defer a.free(eids);
        for (eids, 0..) |*e, idx| e.* = @intCast((idx * 3 + 1) % num_experts);
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        if (fill == .nonfinite) {
            @memset(gu_words, 0xFFFF_FFFF);
            @memset(up_words, 0xFFFF_FFFF);
            @memset(dn_words, 0xFFFF_FFFF);
            @memset(gu_scales, 0.03);
            @memset(up_scales, 0.03);
            @memset(dn_scales, 0.03);
            @memset(signs_in, 0);
            @memset(signs_mid, 0);
            for (0..shape.rows) |row| {
                const dst = x[row * shape.k ..][0..shape.k];
                for (dst) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 0.5);
                if (row >= 1 and row <= 3) dst[0] = 0x7fc1;
            }
        } else {
            for (gu_words) |*v| v.* = r.int(u32);
            for (up_words) |*v| v.* = r.int(u32);
            for (dn_words) |*v| v.* = r.int(u32);
            for (gu_scales) |*v| v.* = 0.02 + r.float(f32) * 0.03;
            for (up_scales) |*v| v.* = 0.02 + r.float(f32) * 0.03;
            for (dn_scales) |*v| v.* = 0.02 + r.float(f32) * 0.03;
            for (signs_in) |*v| v.* = r.int(u32);
            for (signs_mid) |*v| v.* = r.int(u32);
            for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 1.0);
        }
        for (bad_ds, dn_scales) |*b, s| b.* = s * 1.25;
        const lut = utq.luts.canonical_blob[utq.CodebookId.gauss128_i8.offset()..][0..128];
        const wg_f64 = try a.alloc(f64, num_experts * shape.n * shape.k);
        defer a.free(wg_f64);
        const wu_f64 = try a.alloc(f64, num_experts * shape.n * shape.k);
        defer a.free(wu_f64);
        const wd_f64 = try a.alloc(f64, num_experts * shape.k * shape.n);
        defer a.free(wd_f64);
        for (0..num_experts) |e| {
            for (0..shape.n / 32) |rt| {
                for (0..shape.k / 8) |cb| {
                    const gtile = gu_words[((e * (shape.n / 32) + rt) * (shape.k / 8) + cb) * 16 ..][0..16];
                    const utile = up_words[((e * (shape.n / 32) + rt) * (shape.k / 8) + cb) * 16 ..][0..16];
                    for (0..32) |lane| {
                        const row = rt * 32 + lane;
                        base.decodeCb0R4Tile(gtile, lane, lut, @floatCast(gu_scales[e * shape.n + row]), wg_f64[(e * shape.n + row) * shape.k + cb * 8 ..][0..8]);
                        base.decodeCb0R4Tile(utile, lane, lut, @floatCast(up_scales[e * shape.n + row]), wu_f64[(e * shape.n + row) * shape.k + cb * 8 ..][0..8]);
                    }
                }
            }
            for (0..shape.k / 32) |rt| {
                for (0..shape.n / 8) |cb| {
                    const dtile = dn_words[((e * (shape.k / 32) + rt) * (shape.n / 8) + cb) * 16 ..][0..16];
                    for (0..32) |lane| {
                        const row = rt * 32 + lane;
                        base.decodeCb0R4Tile(dtile, lane, lut, @floatCast(dn_scales[e * shape.k + row]), wd_f64[(e * shape.k + row) * shape.n + cb * 8 ..][0..8]);
                    }
                }
            }
        }
        self.want_f64 = try a.alloc(f64, slots * shape.k);
        self.mag_f64 = try a.alloc(f64, slots * shape.k);
        const xr = try a.alloc(f64, shape.k);
        defer a.free(xr);
        const inter_bf = try a.alloc(u16, shape.n);
        defer a.free(inter_bf);
        const inter_rot = try a.alloc(f64, shape.n);
        defer a.free(inter_rot);
        for (0..shape.rows) |row| {
            try base.rotateRowF64(x[row * shape.k ..][0..shape.k], signs_in, xr);
            for (0..top_k) |tk| {
                const slot = row * top_k + tk;
                const e = eids[slot];
                for (0..shape.n) |j| {
                    var sg: f64 = 0;
                    var su: f64 = 0;
                    const g_row = wg_f64[(e * shape.n + j) * shape.k ..][0..shape.k];
                    const u_row = wu_f64[(e * shape.n + j) * shape.k ..][0..shape.k];
                    for (xr, g_row, u_row) |xv, gv, uv| {
                        sg += xv * gv;
                        su += xv * uv;
                    }
                    inter_bf[j] = c.toBf16(@floatCast(siluF64(sg) * su));
                }
                try base.rotateRowF64(inter_bf, signs_mid, inter_rot);
                for (0..shape.k) |o| {
                    const d_row = wd_f64[(e * shape.k + o) * shape.n ..][0..shape.n];
                    var s: f64 = 0;
                    var m: f64 = 0;
                    for (inter_rot, d_row) |iv, dv| {
                        const p = iv * dv;
                        s += p;
                        m += @abs(p);
                    }
                    self.want_f64[slot * shape.k + o] = s;
                    self.mag_f64[slot * shape.k + o] = m;
                }
            }
        }
        self.gw_ptr = try self.rig.input(std.mem.sliceAsBytes(gu_words));
        self.gs_ptr = try self.rig.input(std.mem.sliceAsBytes(gu_scales));
        self.uw_ptr = try self.rig.input(std.mem.sliceAsBytes(up_words));
        self.us_ptr = try self.rig.input(std.mem.sliceAsBytes(up_scales));
        self.dw_ptr = try self.rig.input(std.mem.sliceAsBytes(dn_words));
        self.ds_ptr = try self.rig.input(std.mem.sliceAsBytes(dn_scales));
        self.bad_ds_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_ds));
        self.signs_in_ptr = try self.rig.input(std.mem.sliceAsBytes(signs_in));
        self.signs_mid_ptr = try self.rig.input(std.mem.sliceAsBytes(signs_mid));
        self.eids_ptr = try self.rig.input(std.mem.sliceAsBytes(eids));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        const sk = @TypeOf(self.kernels.fast).pickMoeGuSplitK(@intCast(shape.k));
        self.gp_ptr = try self.rig.scratch(sk * slots * shape.n * @sizeOf(f32));
        self.up_ptr = try self.rig.scratch(sk * slots * shape.n * @sizeOf(f32));
        self.inter_ptr = try self.rig.scratch(slots * shape.n * 2);
        self.out_ptr = try self.rig.output(slots * shape.k * @sizeOf(f32));
        return true;
    }

    fn moeWeight(self: *const FastMoeCpuRefCase, words: u64, scales: u64, signs: u64, n: usize, k: usize) uc.MoeWeight {
        return .{
            .words = words,
            .scales = scales,
            .signs = signs,
            .lut_i8 = self.lut_ptr + utq.CodebookId.gauss128_i8.offset(),
            .n = @intCast(n),
            .k = @intCast(k),
            .eff_n = @intCast(n),
            .eff_k = @intCast(k),
            .bpw_x2 = 4,
            .codebook = .gauss128_i8,
            .num_experts = num_experts,
            .signs_shared = true,
        };
    }

    pub fn run(self: *FastMoeCpuRefCase) !void {
        const wg = self.moeWeight(self.gw_ptr, self.gs_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wu = self.moeWeight(self.uw_ptr, self.us_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wd = self.moeWeight(self.dw_ptr, if (self.control) self.bad_ds_ptr else self.ds_ptr, self.signs_mid_ptr, self.shape.k, self.shape.n);
        const sk = @TypeOf(self.kernels.fast).pickMoeGuSplitK(wg.k);
        const slots: u32 = @intCast(self.shape.rows * top_k);
        try self.kernels.fast.launchMoeGuSwigluM1(self.kernels.splitk_reduce_swiglu, self.rig.s, wg, wu, self.x_ptr, self.eids_ptr, self.gp_ptr, self.up_ptr, self.inter_ptr, slots, top_k, sk);
        try self.kernels.fast.launchMoeDownRotM1(self.rig.s, wd, self.inter_ptr, self.eids_ptr, self.out_ptr, slots);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *FastMoeCpuRefCase) usize {
        return self.want_f64.len;
    }

    pub fn reference(self: *FastMoeCpuRefCase, want: []f64, mag: []f64) !void {
        @memcpy(want, self.want_f64);
        @memcpy(mag, self.mag_f64);
    }

    pub fn bounds(_: *FastMoeCpuRefCase, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| {
            l.* = 0x1p-6 * m + 0x1p-7 * @abs(w) + 1e-4;
        }
    }
};

pub const FastMoeRowInvCase = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    kernels: *const uc.Kernels,
    lut_ptr: u64,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    gw_ptr: u64 = 0,
    gs_ptr: u64 = 0,
    uw_ptr: u64 = 0,
    us_ptr: u64 = 0,
    dw_ptr: u64 = 0,
    ds_ptr: u64 = 0,
    signs_in_ptr: u64 = 0,
    signs_mid_ptr: u64 = 0,
    eids_ptr: u64 = 0,
    x_ptr: u64 = 0,
    x_bad_ptr: u64 = 0,
    gp_ptr: u64 = 0,
    up_ptr: u64 = 0,
    inter_ptr: u64 = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    const num_experts: usize = 16;
    const top_k: usize = 8;

    pub fn deinit(self: *FastMoeRowInvCase) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(FastMoeRowInvCase);

    pub fn kernel(self: *FastMoeRowInvCase) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = "multi-row M=1..16 and slabbed verify M=17..64 fused MoE match per-row M=1 byte for byte" },
                .replaces = "row-by-row utq_moe_gu_cb0_r4_b1 + utq_moe_down_cb0_r4_b1 at M=1",
                .served = &fast_moe_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *FastMoeRowInvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n % 128 != 0 or shape.k % 128 != 0 or shape.k > 2048 or shape.n > 512) return false;
        const inter_n = shape.n;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545149);
        const r = prng.random();
        const gu_words = try a.alloc(u32, num_experts * (inter_n / 32) * (shape.k / 8) * 16);
        defer a.free(gu_words);
        for (gu_words) |*v| v.* = r.int(u32);
        const up_words = try a.alloc(u32, gu_words.len);
        defer a.free(up_words);
        for (up_words) |*v| v.* = r.int(u32);
        const dn_words = try a.alloc(u32, num_experts * (shape.k / 32) * (inter_n / 8) * 16);
        defer a.free(dn_words);
        for (dn_words) |*v| v.* = r.int(u32);
        const gu_scales = try a.alloc(f32, num_experts * inter_n);
        defer a.free(gu_scales);
        for (gu_scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const up_scales = try a.alloc(f32, num_experts * inter_n);
        defer a.free(up_scales);
        for (up_scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const dn_scales = try a.alloc(f32, num_experts * shape.k);
        defer a.free(dn_scales);
        for (dn_scales) |*v| v.* = 0.02 + r.float(f32) * 0.04;
        const signs_in = try a.alloc(u32, shape.k / 32);
        defer a.free(signs_in);
        for (signs_in) |*v| v.* = r.int(u32);
        const signs_mid = try a.alloc(u32, inter_n / 32);
        defer a.free(signs_mid);
        for (signs_mid) |*v| v.* = r.int(u32);
        const slots = shape.rows * top_k;
        const eids = try a.alloc(u32, slots);
        defer a.free(eids);
        for (eids, 0..) |*e, idx| e.* = @intCast((idx * 5 + 3) % num_experts);
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        if (fill == .nonfinite) x[shape.k * (shape.rows - 1) + 5] = 0x7fc1;
        const x_bad = try a.dupe(u16, x);
        defer a.free(x_bad);
        if (shape.rows > 1) @memcpy(x_bad[0..shape.k], x[shape.k .. 2 * shape.k]);
        self.gw_ptr = try self.rig.input(std.mem.sliceAsBytes(gu_words));
        self.gs_ptr = try self.rig.input(std.mem.sliceAsBytes(gu_scales));
        self.uw_ptr = try self.rig.input(std.mem.sliceAsBytes(up_words));
        self.us_ptr = try self.rig.input(std.mem.sliceAsBytes(up_scales));
        self.dw_ptr = try self.rig.input(std.mem.sliceAsBytes(dn_words));
        self.ds_ptr = try self.rig.input(std.mem.sliceAsBytes(dn_scales));
        self.signs_in_ptr = try self.rig.input(std.mem.sliceAsBytes(signs_in));
        self.signs_mid_ptr = try self.rig.input(std.mem.sliceAsBytes(signs_mid));
        self.eids_ptr = try self.rig.input(std.mem.sliceAsBytes(eids));
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.x_bad_ptr = try self.rig.input(std.mem.sliceAsBytes(x_bad));
        const sk = @TypeOf(self.kernels.fast).pickMoeGuSplitK(@intCast(shape.k));
        const slab_slots = @min(shape.rows, 16) * top_k;
        const pbytes = @max(sk * slab_slots * inter_n * @sizeOf(f32), 64);
        self.gp_ptr = try self.rig.scratch(pbytes);
        self.up_ptr = try self.rig.scratch(pbytes);
        self.inter_ptr = try self.rig.scratch(slab_slots * inter_n * 2);
        self.out_len = slots * shape.k * @sizeOf(f32);
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    fn moeWeight(self: *const FastMoeRowInvCase, words: u64, scales: u64, signs: u64, n: usize, k: usize) uc.MoeWeight {
        return .{
            .words = words,
            .scales = scales,
            .signs = signs,
            .lut_i8 = self.lut_ptr + utq.CodebookId.gauss128_i8.offset(),
            .n = @intCast(n),
            .k = @intCast(k),
            .eff_n = @intCast(n),
            .eff_k = @intCast(k),
            .bpw_x2 = 4,
            .codebook = .gauss128_i8,
            .num_experts = num_experts,
            .signs_shared = true,
        };
    }

    pub fn run(self: *FastMoeRowInvCase) !void {
        const wg = self.moeWeight(self.gw_ptr, self.gs_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wu = self.moeWeight(self.uw_ptr, self.us_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wd = self.moeWeight(self.dw_ptr, self.ds_ptr, self.signs_mid_ptr, self.shape.k, self.shape.n);
        const sk = @TypeOf(self.kernels.fast).pickMoeGuSplitK(wg.k);
        const x_in = if (self.control and self.shape.rows > 1) self.x_bad_ptr else self.x_ptr;
        var from: usize = 0;
        while (from < self.shape.rows) : (from += 16) {
            const slab = @min(@as(usize, 16), self.shape.rows - from);
            const slots: u32 = @intCast(slab * top_k);
            const eids_s = self.eids_ptr + from * top_k * @sizeOf(u32);
            const out_s = self.out_ptr + from * top_k * self.shape.k * @sizeOf(f32);
            try self.kernels.fast.launchMoeGuSwigluM1(self.kernels.splitk_reduce_swiglu, self.rig.s, wg, wu, x_in + from * self.shape.k * 2, eids_s, self.gp_ptr, self.up_ptr, self.inter_ptr, slots, top_k, sk);
            try self.kernels.fast.launchMoeDownRotM1(self.rig.s, wd, self.inter_ptr, eids_s, out_s, slots);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *FastMoeRowInvCase) ![]const u8 {
        const wg = self.moeWeight(self.gw_ptr, self.gs_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wu = self.moeWeight(self.uw_ptr, self.us_ptr, self.signs_in_ptr, self.shape.n, self.shape.k);
        const wd = self.moeWeight(self.dw_ptr, self.ds_ptr, self.signs_mid_ptr, self.shape.k, self.shape.n);
        const sk = @TypeOf(self.kernels.fast).pickMoeGuSplitK(wg.k);
        for (0..self.shape.rows) |row| {
            const eids_row = self.eids_ptr + row * top_k * @sizeOf(u32);
            const out_row = self.base_ptr + row * top_k * self.shape.k * @sizeOf(f32);
            try self.kernels.fast.launchMoeGuSwigluM1(self.kernels.splitk_reduce_swiglu, self.rig.s, wg, wu, self.x_ptr + row * self.shape.k * 2, eids_row, self.gp_ptr, self.up_ptr, self.inter_ptr, top_k, top_k, sk);
            try self.kernels.fast.launchMoeDownRotM1(self.rig.s, wd, self.inter_ptr, eids_row, out_row, top_k);
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn check(self: *FastMoeRowInvCase, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.replaced();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "fast moe batch output differs from M=1 at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *FastMoeRowInvCase) usize {
        return self.out_len;
    }

    pub fn reference(_: *FastMoeRowInvCase, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};
