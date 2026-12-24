//! NemoChonk CUDA chunk-parallel DSA Top-K contract fixture, planted controls, and Gate 5 limits check.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_minimax_glue_ref.zig");
const ops = @import("contract_nemochonk_tp_ops.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Function = cuda.Function;
const launch3d = ops.launch3d;
const read = ops.read;

const par_chunks: u32 = 64;
const par_row_bytes: usize = 9216;
const topk_k: usize = 2048;

const DsaRow = extern struct { slot: u32, pos: u32, anc_mask: u32 = 0, base_pos: u32 = 0 };
const DsaArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32 = topk_k,
    use_sparse: u32 = 1,
    splits: u32 = 1,
    qkv_stride: u32 = 4736,
    has_ix: u32 = 1,
    row_base: u32 = 0,
    n_heads: u32 = 16,
};

const topk_shapes = [_]c.Shape{
    .{ .rows = 1, .n = topk_k, .k = 1024 },
    .{ .rows = 1, .n = topk_k, .k = 2049 },
    .{ .rows = 4, .n = topk_k, .k = 8192 },
    .{ .rows = 4, .n = topk_k, .k = 8193 },
    .{ .rows = 2, .n = topk_k, .k = 16385 },
    .{ .rows = 4, .n = topk_k, .k = 32769 },
    .{ .rows = 1, .n = topk_k, .k = 65537 },
};

pub const Ctl = enum { none, drop_pass2, bad_tie, oob };

fn f32Ord(v: f32) u32 {
    const fb: u32 = @bitCast(v);
    return if ((fb & 0x8000_0000) != 0) ~fb else (fb ^ 0x8000_0000);
}

/// Bit-exact host oracle matching nc_dsa_ix_topk and nc_dsa_ix_topk_fast byte for byte.
fn oracleRow(a: std.mem.Allocator, sr: []const f32, topk: usize, out: []u32) !void {
    const c_end = sr.len;
    if (c_end <= topk) {
        for (0..c_end) |j| out[j] = @intCast(j);
        for (c_end..topk) |j| out[j] = 0xFFFF_FFFF;
        return;
    }
    const keys = try a.alloc(u32, c_end);
    defer a.free(keys);
    for (sr, keys) |v, *kk| kk.* = f32Ord(v);
    const sorted = try a.dupe(u32, keys);
    defer a.free(sorted);
    std.mem.sort(u32, sorted, {}, std.sort.desc(u32));
    const kth = sorted[topk - 1];
    var greater: usize = 0;
    for (keys) |kk| greater += @intFromBool(kk > kth);
    var quota = topk - greater;
    var n: usize = 0;
    for (keys, 0..) |kk, j| {
        if (kk > kth or (kk == kth and quota > 0)) {
            if (kk == kth) quota -= 1;
            out[n] = @intCast(j);
            n += 1;
        }
    }
}

/// Chunk-parallel 0-ULP exact DSA Top-K pipeline (init + 3-pass hist + count + scatter).
pub const DsaTopkPar = struct {
    f_init: Function,
    f_hist: Function,
    f_count: Function,
    f_scatter: Function,
    f_ctl: ?Function = null,
    ctl: Ctl = .none,
    shape: c.Shape = undefined,
    stride: u32 = 0,
    row_base: u32 = 0,
    scores: []f32 = &.{},
    mrows: []DsaRow = &.{},
    c_ends: []u32 = &.{},
    d_scores: u64 = 0,
    d_mrows: u64 = 0,
    d_scr: u64 = 0,
    out: u64 = 0,

    pub fn spec(self: *const DsaTopkPar) c.Spec {
        const name = switch (self.ctl) {
            .none => "cuda nemochonk_dsa_topk nc_dsa_ix_topk_par (chunk-parallel exact top-2048)",
            .drop_pass2 => "control: cuda nemochonk_dsa_topk drops final 10-bit radix pass",
            .bad_tie => "control: cuda nemochonk_dsa_topk corrupts tie emission at topk-1",
            .oob => "control: cuda nemochonk_dsa_topk writes past output buffer end",
        };
        return .{
            .name = name,
            .accum = .none,
            .depth = ref.noSums,
            .out = .raw,
            .nan = .{ .stated = "IEEE bit-order (fb&sign ? ~fb : fb^sign); ascending index ties match nc_dsa_ix_topk" },
            .tiles = .{ .{}, .{}, .{ .size = 128, .step = 1, .min = 1 } },
            .served = &topk_shapes,
        };
    }

    pub fn control(self: *const DsaTopkPar) ?g.Gate {
        return switch (self.ctl) {
            .none => null,
            .drop_pass2 => .shapes,
            .bad_tie => .shapes,
            .oob => .repeat,
        };
    }

    pub fn free(self: *DsaTopkPar, a: std.mem.Allocator) void {
        a.free(self.scores);
        a.free(self.mrows);
        a.free(self.c_ends);
        self.scores = &.{};
        self.mrows = &.{};
        self.c_ends = &.{};
    }

    pub fn prepare(self: *DsaTopkPar, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.free(a);
        self.shape = shape;
        const rows = shape.rows;
        const topk = shape.n;
        const k = shape.k;
        // Exercise unaligned row strides on odd k and row_base > 0 on multi-row shapes.
        const unaligned: usize = if ((k & 1) == 1) 1 else 0;
        const stride: usize = k + unaligned;
        self.stride = @intCast(stride);
        self.row_base = if (rows >= 2 and k >= 8192) 2 else 0;
        self.scores = try a.alloc(f32, rows * stride);
        self.mrows = try a.alloc(DsaRow, self.row_base + rows);
        self.c_ends = try a.alloc(u32, rows);
        for (0..self.row_base) |rb| self.mrows[rb] = .{ .slot = 0, .pos = 0 };

        for (0..rows) |r| {
            const ce: u32 = if (r == 0) @intCast(k) else @intCast(@max(@as(usize, 1), k - @min(k - 1, r * 137)));
            self.c_ends[r] = ce;
            self.mrows[self.row_base + r] = .{ .slot = 0, .pos = ce - 1 };
            const dst = self.scores[r * stride ..][0..stride];
            @memset(dst, -1234.5);
            if (fill == .nonfinite) {
                for (0..ce) |j| {
                    dst[j] = switch (j % 11) {
                        0 => ref.nan,
                        1 => @bitCast(@as(u32, 0xFFC0_0001)),
                        2 => ref.inf,
                        3 => -ref.inf,
                        4 => 0.0,
                        5 => -0.0,
                        6 => @bitCast(@as(u32, 0x0000_0001)),
                        7 => @bitCast(@as(u32, 0x8000_0001)),
                        else => -4.0 + rng.float(f32) * 8.0,
                    };
                }
            } else if (r % 4 == 1) {
                // Heavy ties in a single 22-bit bucket: forces pass 2 (low 10 mantissa bits) to decide.
                const base_bits: u32 = @bitCast(@as(f32, 1.0));
                for (0..ce) |j| dst[j] = @bitCast(base_bits | @as(u32, @intCast((j * 37) & 0x3FF)));
            } else if (r % 4 == 2) {
                // Exact 3-level ties to stress partial tie quota emission across chunk boundaries.
                for (0..ce) |j| dst[j] = @as(f32, @floatFromInt(j % 3)) * 0.5 - 0.5;
            } else if (r % 4 == 3) {
                // All identical values (maximum possible tie quota).
                for (0..ce) |j| dst[j] = 0.25;
            } else {
                // Smooth floats plus a cluster of 10-bit ties near the top-k cutoff on large rows.
                const base_bits: u32 = @bitCast(@as(f32, 2.0));
                for (0..ce) |j| {
                    dst[j] = if (j < 2 * topk and k > topk)
                        @bitCast(base_bits | @as(u32, @intCast((j * 13) & 0x3FF)))
                    else
                        -10.0 + rng.float(f32) * 11.5;
                }
            }
        }
        self.d_scores = try ref.input(rig, self.scores);
        self.d_mrows = try ref.input(rig, self.mrows);
        self.d_scr = try rig.scratch(rows * par_row_bytes);
        self.out = try rig.output((self.row_base + rows) * topk * 4);
        return true;
    }

    pub fn run(self: *DsaTopkPar, rig: *rig_.Rig) !void {
        const rows: u32 = @intCast(self.shape.rows);
        const da = DsaArgs{
            .rows = rows,
            .slot_keys = self.stride,
            .topk = @intCast(self.shape.n),
            .row_base = self.row_base,
        };
        try launch3d(self.f_init, rig.s, rows, 1, 1, 256, .{ self.d_scores, self.d_mrows, self.out, self.d_scr, da });
        for ([_]u32{ 0, 1, 2 }) |pass| {
            const hf = if (self.ctl == .drop_pass2 and pass == 2) self.f_ctl.? else self.f_hist;
            try launch3d(hf, rig.s, par_chunks, rows, 1, 256, .{ self.d_scores, self.d_mrows, self.d_scr, da, pass });
        }
        try launch3d(self.f_count, rig.s, par_chunks, rows, 1, 256, .{ self.d_scores, self.d_mrows, self.d_scr, da });
        try launch3d(self.f_scatter, rig.s, par_chunks, rows, 1, 256, .{ self.d_scores, self.d_mrows, self.out, self.d_scr, da });
        if (self.ctl == .bad_tie or self.ctl == .oob) {
            try launch3d(self.f_ctl.?, rig.s, par_chunks, rows, 1, 256, .{ self.d_scores, self.d_mrows, self.out, self.d_scr, da });
        }
    }

    pub fn count(self: *const DsaTopkPar) usize {
        return (self.row_base + self.shape.rows) * self.shape.n * 4;
    }

    pub fn check(self: *const DsaTopkPar, a: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const topk = self.shape.n;
        const want = try a.alloc(u32, topk);
        defer a.free(want);
        // Leading rows before row_base must stay untouched (0xFFFFFFFF from rig.output poison).
        for (0..self.row_base * topk) |idx| {
            const hv = read(u32, got, idx);
            if (hv != 0xFFFF_FFFF) {
                return try std.fmt.bufPrint(msg, "row_base guard index {d}: got {x}, want FFFFFFFF", .{ idx, hv });
            }
        }
        for (0..self.shape.rows) |r| {
            const ce = self.c_ends[r];
            try oracleRow(a, self.scores[r * self.stride ..][0..ce], topk, want);
            const base = (self.row_base + r) * topk;
            for (0..topk) |j| {
                const hv = read(u32, got, base + j);
                if (hv != want[j]) {
                    return try std.fmt.bufPrint(msg, "row {d} (c_end={d}) pos {d}: got {d}, want {d}", .{ r, ce, j, hv, want[j] });
                }
            }
        }
        return null;
    }
};

/// Production nc_dsa_topk_par.cu registration plus 3 planted controls on the heap for Gates 1-4.
pub const Set = struct {
    gpa: std.mem.Allocator,
    mod: cuda.Module,
    topk: [4]ref.Checked(DsaTopkPar) = undefined,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const image = try @import("contract_limits.zig").image("nc_dsa_topk_par");
        var mod = try cuda.Module.load(gpu.d, image);
        errdefer mod.unload();
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .mod = mod };
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        const f_init = try mod.function("nc_dsa_ix_topk_par_init");
        const f_hist = try mod.function("nc_dsa_ix_topk_par_hist");
        const f_count = try mod.function("nc_dsa_ix_topk_par_count");
        const f_scatter = try mod.function("nc_dsa_ix_topk_par_scatter");
        set.topk = .{
            .{ .rig = rig, .k = .{ .f_init = f_init, .f_hist = f_hist, .f_count = f_count, .f_scatter = f_scatter } },
            .{ .rig = rig, .k = .{ .f_init = f_init, .f_hist = f_hist, .f_count = f_count, .f_scatter = f_scatter, .f_ctl = try controls.function("nc_ctl_dsa_ix_topk_par_drop_pass2"), .ctl = .drop_pass2 } },
            .{ .rig = rig, .k = .{ .f_init = f_init, .f_hist = f_hist, .f_count = f_count, .f_scatter = f_scatter, .f_ctl = try controls.function("nc_ctl_dsa_ix_topk_par_bad_tie"), .ctl = .bad_tie } },
            .{ .rig = rig, .k = .{ .f_init = f_init, .f_hist = f_hist, .f_count = f_count, .f_scatter = f_scatter, .f_ctl = try controls.function("nc_ctl_dsa_ix_topk_par_oob"), .ctl = .oob } },
        };
        for (&set.topk) |*item| try list.append(a, item.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.topk) |*item| item.deinit();
        set.mod.unload();
        set.gpa.destroy(set);
    }
};

/// Verify all 4 nc_dsa_topk_par.cu launch records against every compiled SM ELF image in `fatbin_bytes`.
fn checkFatbinLimits(a: std.mem.Allocator, fatbin_bytes: []const u8) !usize {
    const contract = core.contract;
    const limits = contract.limits;
    const registry = contract.registry;
    const imgs = try contract.cubin.images(a, fatbin_bytes);
    defer contract.cubin.freeImages(a, imgs);
    var problems: usize = 0;
    var checked: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.eql(u8, r.launch.image, "nc_dsa_topk_par")) continue;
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
            const k = for (ks) |kv| {
                if (std.mem.eql(u8, kv.name, r.launch.symbol)) break kv;
            } else return error.SymbolNotInImage;
            const rel = try contract.cubin.release(a, img.elf);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            const lim_bad = try limits.cuda(r.launch, k.usage, t, &out, a);
            const want = registry.usageFor(r, rel)[i];
            const current = std.meta.eql(k.usage, want);
            if (!current) problems += 1;
            problems += lim_bad;
            std.debug.print("{s} limits sm_{d} {s}: {d} regs, {d} static, bound {d} (record {s}){s}", .{
                if (lim_bad == 0 and current) "PASS" else "FAIL",
                t.sm,
                r.launch.name,
                k.usage.regs,
                k.usage.static,
                k.usage.bound,
                if (current) "current" else "stale",
                if (out.items.len > 0) ": " else "\n",
            });
            if (out.items.len > 0) std.debug.print("{s}", .{out.items});
        }
    }
    if (checked != 4) problems += 1;
    return problems;
}

/// Run nc_dsa_topk_par.cu + 3 planted controls through Gates 1-4, live Gate 5, and multi-SM cubin checks.
pub fn run(gpu: check.Gpu, rest: []const [:0]const u8) !void {
    const a = gpu.gpa;
    const cl = @import("contract_limits.zig");
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var ctrl = try cuda.Module.load(gpu.d, try cl.image("contract_controls"));
    defer ctrl.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, ctrl, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6e63746b, &t);
    const only = [_][]const u8{"nemochonk_dsa_topk"};
    var cov: @import("contract_shard.zig").Coverage = .{};
    const live_bad = try cl.live(gpu, &only, .{}, &cov);
    const fatbin_owned: ?[]u8 = if (rest.len > 0)
        try std.Io.Dir.cwd().readFileAlloc(gpu.io, rest[0], a, .limited(1 << 28))
    else
        null;
    defer if (fatbin_owned) |b| a.free(b);
    const fatbin_bytes = fatbin_owned orelse try cl.image("nc_dsa_topk_par");
    const cubin_bad = try checkFatbinLimits(a, fatbin_bytes);
    std.debug.print(
        "SUMMARY nemochonk_dsa_topk: {d} kernels, {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed; limits live {d} problems, multi-SM cubin {d} problems\n",
        .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed, live_bad, cubin_bad },
    );
    try check.expect(t.problems() == 0 and live_bad == 0 and cubin_bad == 0, "nemochonk-dsa-topk-contract: {d} gate failures, {d} controls missed, {d} live / {d} cubin limit problems", .{ t.failed, t.missed, live_bad, cubin_bad });
}
