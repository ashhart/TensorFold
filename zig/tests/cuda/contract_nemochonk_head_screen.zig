//! CUDA kernel contract for NemoChonk 0-ULP Certified 4-bit Shadow Proxy LM Head (Gates 1-5 + 5-SM cubin limits).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const blk_rows: u32 = 32;
const cap_blocks: u32 = 512;
const fallback_parts: u32 = 1024;
const rescore_grid: u32 = 256;
const scan_grid_cap: u32 = 2048;

const hs_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 63, .k = 256 },
    .{ .rows = 1, .n = 257, .k = 512 },
    .{ .rows = 1, .n = 2048, .k = 3072 },
    .{ .rows = 2, .n = 513, .k = 512 },
    .{ .rows = 4, .n = 1024, .k = 3072 },
    .{ .rows = 8, .n = 2048, .k = 3072 },
    .{ .rows = 16, .n = 1024, .k = 512 },
    .{ .rows = 16, .n = 511, .k = 256 },
};

pub fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

/// Exact warp-level reduction oracle matching nc_hs_rescore_bf16 / nc_bf16_lmhead_argmax_r1 bit-for-bit.
pub fn exactDotRow(x: []const u16, w: []const u16, K: usize) f32 {
    if (K <= 768) {
        const blocks = K >> 3;
        var lane_acc: [8]f32 = @splat(0.0);
        for (0..8) |sl| {
            var acc: f32 = 0.0;
            var b: usize = sl;
            while (b < blocks) : (b += 8) {
                const base = b * 8;
                inline for (0..8) |e| {
                    acc = @mulAdd(f32, bf16ToF32(x[base + e]), bf16ToF32(w[base + e]), acc);
                }
            }
            lane_acc[sl] = acc;
        }
        for ([_]usize{ 1, 2, 4 }) |off| {
            var next: [8]f32 = undefined;
            for (0..8) |i| next[i] = lane_acc[i] + lane_acc[i ^ off];
            lane_acc = next;
        }
        return lane_acc[0];
    }
    const G = K >> 8;
    var lane_acc: [32]f32 = @splat(0.0);
    for (0..32) |lane| {
        var acc: f32 = 0.0;
        for (0..G) |gi| {
            const base = gi * 256 + lane * 8;
            inline for (0..8) |e| {
                acc = @mulAdd(f32, bf16ToF32(x[base + e]), bf16ToF32(w[base + e]), acc);
            }
        }
        lane_acc[lane] = acc;
    }
    var step: usize = 16;
    while (step > 0) : (step >>= 1) {
        for (0..step) |i| lane_acc[i] += lane_acc[i + step];
    }
    return lane_acc[0];
}

pub fn launch1d(f: cuda.Function, s: cuda.Stream, gx: u32, bx: u32, values: anytype) !void {
    var a: cuda.Args = .{};
    inline for (values) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = gx }, .block = .{ .x = bx } }, s, &a);
}

const Ctl = enum { none, weakened_bound, skip_rescore };

const HeadScreen = struct {
    f_pack: cuda.Function,
    f_xnorm: cuda.Function,
    f_scan_r1: cuda.Function,
    f_scan_mr: cuda.Function,
    f_scan_r8: cuda.Function,
    f_seed: cuda.Function,
    f_filter: cuda.Function,
    f_rescore: cuda.Function,
    f_fallback: cuda.Function,
    f_finalize: cuda.Function,
    ctl: Ctl = .none,

    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    lo_n: u32 = 0,
    x: []u16 = &.{},
    w: []u16 = &.{},
    d_x: u64 = 0,
    d_w_lo: u64 = 0,
    d_w_hi: u64 = 0,
    d_q4: u64 = 0,
    d_sb: u64 = 0,
    d_en: u64 = 0,
    d_scr: u64 = 0,
    d_parts: u64 = 0,
    out: u64 = 0,

    off_xnorm: usize = 0,
    off_b_proxy: usize = 0,
    off_b_seed: usize = 0,
    off_b_ub: usize = 0,
    off_seed_val: usize = 0,
    off_lo_scaled: usize = 0,
    off_best_u64: usize = 0,
    off_row_fb: usize = 0,
    off_fb_any: usize = 0,
    off_ucount: usize = 0,
    off_uni: usize = 0,
    off_umask: usize = 0,

    pub fn spec(self: *const HeadScreen) c.Spec {
        const name = switch (self.ctl) {
            .none => "cuda nemochonk_head_screen nc_head_screen (0-ULP certified 4-bit shadow LM head)",
            .weakened_bound => "control: cuda nemochonk_head_screen loosens Cauchy-Schwarz bound (bound_scale=0)",
            .skip_rescore => "control: cuda nemochonk_head_screen skips exact suspect rescore stage",
        };
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "non-finite inputs fail closed to full exact fallback; ties pick lowest vocab ID" },
            .tiles = .{ .{}, .{}, .{ .size = 32, .step = 1, .min = 1 } },
            .served = &hs_shapes,
        };
    }

    pub fn control(self: *const HeadScreen) ?g.Gate {
        return switch (self.ctl) {
            .none => null,
            .weakened_bound => .shapes,
            .skip_rescore => .shapes,
        };
    }

    pub fn free(self: *HeadScreen, a: std.mem.Allocator) void {
        a.free(self.x);
        a.free(self.w);
        self.x = &.{};
        self.w = &.{};
    }

    pub fn prepare(self: *HeadScreen, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or shape.k == 0 or shape.k % 256 != 0) return false;
        self.free(a);
        self.shape = shape;
        const rows = shape.rows;
        const V = shape.n;
        const K = shape.k;
        self.lo_n = @intCast(@max(@as(usize, 1), V / 2));

        self.x = try a.alloc(u16, rows * K);
        self.w = try a.alloc(u16, V * K);
        for (self.x) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.8);
        for (self.w) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.25);

        if (fill == .nonfinite) {
            self.x[7] = 0x7FC0;
        } else {
            const r_win: usize = @min(@as(usize, 5), V - 1);
            const r_run: usize = @min(@as(usize, 45), V - 1);
            if (r_win != r_run) {
                for (0..K / 64) |gg| {
                    self.x[gg * 64 + 0] = bf16(0.0);
                    self.x[gg * 64 + 1] = bf16(0.0);
                    self.w[r_win * K + gg * 64 + 0] = bf16(0.0);
                    self.w[r_win * K + gg * 64 + 1] = bf16(15.0);
                    self.w[r_run * K + gg * 64 + 0] = bf16(0.25);
                    self.w[r_run * K + gg * 64 + 1] = bf16(0.25);
                    for (2..64) |i| {
                        self.x[gg * 64 + i] = bf16(0.5);
                        self.w[r_win * K + gg * 64 + i] = bf16(0.45);
                        self.w[r_run * K + gg * 64 + i] = bf16(0.25);
                    }
                }
            }
            if (rows >= 2 and V >= 64 and self.lo_n + 3 < V) {
                @memcpy(self.w[(self.lo_n + 3) * K ..][0..K], self.w[3 * K ..][0..K]);
            }
        }

        const lo_n: usize = self.lo_n;
        const hi_n: usize = V - lo_n;
        self.d_x = try ref.input(rig, self.x);
        self.d_w_lo = try ref.input(rig, self.w[0 .. lo_n * K]);
        self.d_w_hi = if (hi_n > 0) try ref.input(rig, self.w[lo_n * K ..]) else self.d_w_lo;

        const q4_b = V * (K / 2);
        const sb_b = V * (K / 64) * 4;
        const en_b = V * 4;
        self.d_q4 = try rig.scratch(q4_b);
        self.d_sb = try rig.scratch(sb_b);
        self.d_en = try rig.scratch(en_b);

        const nb: usize = (V + blk_rows - 1) / blk_rows;
        var off: usize = 0;
        self.off_xnorm = off;
        off = align256(off + rows * 4);
        self.off_b_proxy = off;
        off = align256(off + rows * nb * 4);
        self.off_b_seed = off;
        off = align256(off + rows * nb * 4);
        self.off_b_ub = off;
        off = align256(off + rows * nb * 4);
        self.off_seed_val = off;
        off = align256(off + rows * 4);
        self.off_lo_scaled = off;
        off = align256(off + rows * 4);
        self.off_best_u64 = off;
        off = align256(off + rows * 8);
        self.off_row_fb = off;
        off = align256(off + rows * 4);
        self.off_fb_any = off;
        off = align256(off + 16);
        self.off_ucount = off;
        off = align256(off + 16);
        self.off_uni = off;
        off = align256(off + @as(usize, cap_blocks) * 4);
        self.off_umask = off;
        off = align256(off + @as(usize, cap_blocks) * 4);

        self.d_scr = try rig.scratch(off);
        self.d_parts = try rig.scratch(rows * fallback_parts * 8);
        self.out = try rig.output(rows * 8);
        return true;
    }

    pub fn run(self: *HeadScreen, rig: *rig_.Rig) !void {
        const rows: u32 = @intCast(self.shape.rows);
        const V: u32 = @intCast(self.shape.n);
        const K: u32 = @intCast(self.shape.k);
        const lo_n: u32 = self.lo_n;
        const hi_n: u32 = V - lo_n;
        const nb: u32 = (V + blk_rows - 1) / blk_rows;
        const scan_grid: u32 = @min(nb, scan_grid_cap);
        const bscale: f32 = if (self.ctl == .weakened_bound) 0.0 else 1.0;

        try launch1d(self.f_pack, rig.s, (lo_n + 3) / 4, 128, .{ self.d_w_lo, lo_n, K, @as(u32, 0), bscale, self.d_q4, self.d_sb, self.d_en });
        if (hi_n > 0) {
            try launch1d(self.f_pack, rig.s, (hi_n + 3) / 4, 128, .{ self.d_w_hi, hi_n, K, lo_n, bscale, self.d_q4, self.d_sb, self.d_en });
        }

        try launch1d(self.f_xnorm, rig.s, rows, 256, .{
            self.d_x,                       K,                            K,                            rows,
            self.d_scr + self.off_xnorm,    self.d_scr + self.off_row_fb, self.d_scr + self.off_fb_any, self.d_scr + self.off_ucount,
            self.d_scr + self.off_best_u64, @as(u64, 0),
        });
        if (rows == 1) {
            try launch1d(self.f_scan_r1, rig.s, scan_grid, 128, .{
                self.d_x,                      self.d_q4,                    self.d_sb,                  self.d_en, self.d_scr + self.off_xnorm, V, K,
                self.d_scr + self.off_b_proxy, self.d_scr + self.off_b_seed, self.d_scr + self.off_b_ub,
            });
        } else {
            try launch1d(if (rows <= 4) self.f_scan_mr else self.f_scan_r8, rig.s, scan_grid, 128, .{
                self.d_x,                      self.d_q4,                    self.d_sb,                  self.d_en, self.d_scr + self.off_xnorm, V, K, K, rows,
                self.d_scr + self.off_b_proxy, self.d_scr + self.off_b_seed, self.d_scr + self.off_b_ub,
            });
        }
        try launch1d(self.f_seed, rig.s, rows, 256, .{
            self.d_x,                      self.d_w_lo,                  lo_n,                           self.d_w_hi,
            self.d_scr + self.off_b_proxy, self.d_scr + self.off_b_seed, nb,                             K,
            K,                             rows,                         self.d_scr + self.off_seed_val, self.d_scr + self.off_best_u64,
            self.d_scr + self.off_row_fb,  self.d_scr + self.off_fb_any,
        });
        try launch1d(self.f_filter, rig.s, 1, 1024, .{
            self.d_scr + self.off_b_ub,   self.d_scr + self.off_seed_val, @as(u64, 0),                     @as(u64, 0),
            nb,                           rows,                           cap_blocks,                      @as(f32, 24.0),
            self.d_scr + self.off_row_fb, self.d_scr + self.off_fb_any,   self.d_scr + self.off_lo_scaled, self.d_scr + self.off_uni,
            self.d_scr + self.off_umask,  self.d_scr + self.off_ucount,
        });
        if (self.ctl != .skip_rescore) {
            try launch1d(self.f_rescore, rig.s, rescore_grid, 128, .{
                self.d_x,                        self.d_w_lo,                 lo_n,                           self.d_w_hi,
                self.d_scr + self.off_uni,       self.d_scr + self.off_umask, self.d_scr + self.off_ucount,   @as(u64, 0),
                self.d_scr + self.off_lo_scaled, V,                           K,                              K,
                @as(u32, 0),                     @as(u32, 0),                 self.d_scr + self.off_best_u64, @as(u64, 0),
                @as(u64, 0),                     @as(u64, 0),                 self.d_scr + self.off_row_fb,   self.d_scr + self.off_fb_any,
            });
        }
        try launch1d(self.f_fallback, rig.s, fallback_parts, 128, .{
            self.d_x,                     self.d_w_lo,                  lo_n,         self.d_w_hi,
            self.d_scr + self.off_fb_any, self.d_scr + self.off_row_fb, V,            K,
            K,                            rows,                         self.d_parts,
        });
        try launch1d(self.f_finalize, rig.s, rows, 256, .{
            self.d_scr + self.off_best_u64, self.d_scr + self.off_row_fb,  self.d_parts, fallback_parts, rows,
            self.out,                       self.out + @as(u64, rows) * 4,
        });
    }

    pub fn count(self: *const HeadScreen) usize {
        return self.shape.rows * 8;
    }

    pub fn check(self: *const HeadScreen, _: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const rows = self.shape.rows;
        const V = self.shape.n;
        const K = self.shape.k;
        for (0..rows) |r| {
            var bv: f32 = -std.math.inf(f32);
            var bi: u32 = 0xFFFFFFFF;
            const xr = self.x[r * K ..][0..K];
            for (0..V) |n| {
                const v = exactDotRow(xr, self.w[n * K ..][0..K], K);
                const nu: u32 = @intCast(n);
                if (v > bv or (v == bv and nu < bi)) {
                    bv = v;
                    bi = nu;
                }
            }
            const want_id: u32 = if (bi == 0xFFFFFFFF) 0 else bi;
            const got_id = std.mem.readInt(u32, got[r * 4 ..][0..4], .little);
            const got_bits = std.mem.readInt(u32, got[(rows + r) * 4 ..][0..4], .little);
            const want_bits: u32 = @bitCast(bv);
            if (got_id != want_id or (std.math.isFinite(bv) and got_bits != want_bits)) {
                return try std.fmt.bufPrint(msg, "row {d} (V={d},K={d}): got=({d},0x{x}) want=({d},0x{x})", .{
                    r, V, K, got_id, got_bits, want_id, want_bits,
                });
            }
        }
        return null;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    items: [3]ref.Checked(HeadScreen) = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const image = try @import("contract_limits.zig").image("nc_head_screen");
        var mod = try cuda.Module.load(gpu.d, image);
        errdefer mod.unload();
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .mod = mod };
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const base = HeadScreen{
            .f_pack = try mod.function("nc_hs_pack_bf16"),
            .f_xnorm = try mod.function("nc_hs_xnorm"),
            .f_scan_r1 = try mod.function("nc_hs_scan_r1"),
            .f_scan_mr = try mod.function("nc_hs_scan_mr"),
            .f_scan_r8 = try mod.function("nc_hs_scan_r8"),
            .f_seed = try mod.function("nc_hs_seed_bf16"),
            .f_filter = try mod.function("nc_hs_filter_compact"),
            .f_rescore = try mod.function("nc_hs_rescore_bf16"),
            .f_fallback = try mod.function("nc_hs_fallback_bf16"),
            .f_finalize = try mod.function("nc_hs_finalize"),
        };
        var c1 = base;
        c1.ctl = .weakened_bound;
        var c2 = base;
        c2.ctl = .skip_rescore;
        set.items = .{
            .{ .rig = rig, .k = base },
            .{ .rig = rig, .k = c1 },
            .{ .rig = rig, .k = c2 },
        };
        for (&set.items) |*it| try list.append(a, it.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*it| it.deinit();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};

fn checkFatbinLimits(a: std.mem.Allocator, fatbin_bytes: []const u8) !usize {
    const contract = core.contract;
    const limits = contract.limits;
    const registry = contract.registry;
    const imgs = try contract.cubin.images(a, fatbin_bytes);
    defer contract.cubin.freeImages(a, imgs);
    var problems: usize = 0;
    var checked: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_head_screen")) continue;
        checked += 1;
        for (limits.sms, 0..) |t, i| {
            const img = for (imgs) |im| {
                if (im.sm == t.sm) break im;
            } else {
                std.debug.print("FAIL limits {s}: fatbin holds no sm_{d} image\n", .{ r.launch.name, t.sm });
                problems += 1;
                continue;
            };
            const ks = try contract.cubin.kernels(a, img.elf, t.sm);
            defer a.free(ks);
            const k = for (ks) |item| {
                if (std.mem.eql(u8, item.name, r.launch.symbol)) break item;
            } else {
                std.debug.print("FAIL limits {s}: sm_{d} image missing {s}\n", .{ r.launch.name, t.sm, r.launch.symbol });
                problems += 1;
                continue;
            };
            if (k.usage.regs > r.usage[i].regs or k.usage.static > r.usage[i].static) {
                std.debug.print("FAIL limits {s} sm_{d}: live (regs={d}, static={d}) exceeds record (regs={d}, static={d})\n", .{
                    r.launch.name, t.sm, k.usage.regs, k.usage.static, r.usage[i].regs, r.usage[i].static,
                });
                problems += 1;
            }
        }
    }
    if (checked != 14) {
        std.debug.print("FAIL limits nc_head_screen: checked {d} records, want 14\n", .{checked});
        problems += 1;
    }
    return problems;
}

pub fn run(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    const a = gpu.gpa;
    const cl = @import("contract_limits.zig");
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6e636873, &t);
    try @import("contract_nemochonk_head_screen_edges.zig").checkEdgeCases(gpu, s, a, &set.items[0].k);
    const only = [_][]const u8{"nemochonk_head_screen"};
    var cov: @import("contract_shard.zig").Coverage = .{};
    const live_bad = try cl.live(gpu, &only, .{}, &cov);
    const fatbin_owned: ?[]u8 = if (rest.len > 0)
        try std.Io.Dir.cwd().readFileAlloc(gpu.io, rest[0], a, .limited(1 << 28))
    else
        null;
    defer if (fatbin_owned) |b| a.free(b);
    const fatbin_bytes = fatbin_owned orelse try cl.image("nc_head_screen");
    const cubin_bad = try checkFatbinLimits(a, fatbin_bytes);
    std.debug.print(
        "SUMMARY nemochonk_head_screen: {d} kernels, {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed; limits live {d} problems, multi-SM cubin {d} problems\n",
        .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed, live_bad, cubin_bad },
    );
    try check.expect(t.problems() == 0 and live_bad == 0 and cubin_bad == 0, "nemochonk-head-screen-contract: {d} gate failures, {d} controls missed, {d} live / {d} cubin limit problems", .{ t.failed, t.missed, live_bad, cubin_bad });
}
