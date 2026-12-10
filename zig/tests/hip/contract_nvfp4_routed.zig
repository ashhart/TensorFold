//! Routed ModelOpt NVFP4 experts under the contract: col1 decode and 64x64 tiled prefill against float64.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const quant = core.quant;

pub const Mode = enum {
    col1_split,
    col1_single,
    block_split,
    block_single,
    ctl_col1_swap,
    ctl_block_swap,

    fn isControl(m: Mode) bool {
        return m == .ctl_col1_swap or m == .ctl_block_swap;
    }

    fn splitGlobals(m: Mode) bool {
        return m == .col1_split or m == .block_split or m == .ctl_col1_swap or m == .ctl_block_swap;
    }

    fn forcedCol1(m: Mode) bool {
        return m == .col1_split or m == .col1_single or m == .ctl_col1_swap;
    }

    fn checksBlockParity(m: Mode) bool {
        return m == .col1_split or m == .col1_single;
    }

    fn name(m: Mode) []const u8 {
        return switch (m) {
            .col1_split => "hip ModelOpt NVFP4 routed decode (col1, split globals)",
            .col1_single => "hip ModelOpt NVFP4 routed decode (col1, single global)",
            .block_split => "hip ModelOpt NVFP4 routed block (split globals)",
            .block_single => "hip ModelOpt NVFP4 routed block (single global)",
            .ctl_col1_swap => "control: tf_nvfp4_routed_col1 swaps gate/up global scales",
            .ctl_block_swap => "control: tf_nvfp4_routed_block swaps gate/up global scales",
        };
    }
};

/// Longest rounding chain: 16 inner group FMAs, K/16 outer group-scale FMAs, and 1 global multiply.
fn depthNv(s: c.Shape) usize {
    return quant.nvfp4.group + s.k / quant.nvfp4.group + 1;
}

const served_col1_split = [_]c.Shape{
    .{ .rows = 1, .n = 1024, .k = 2048 },
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 1, .n = 130, .k = 256 },
};

const served_col1_single = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 1, .n = 2048, .k = 2048 },
    .{ .rows = 1, .n = 129, .k = 192 },
};

const served_block_split = [_]c.Shape{
    .{ .rows = 1, .n = 1024, .k = 2048 },
    .{ .rows = 4, .n = 1024, .k = 2048 },
    .{ .rows = 17, .n = 1024, .k = 2048 },
    .{ .rows = 64, .n = 128, .k = 128 },
    .{ .rows = 65, .n = 130, .k = 256 },
};

const served_block_single = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 9, .n = 2048, .k = 512 },
    .{ .rows = 33, .n = 256, .k = 96 },
    .{ .rows = 65, .n = 256, .k = 96 },
    .{ .rows = 1, .n = 2048, .k = 2048 },
};

pub fn spec(m: Mode) c.Spec {
    return .{
        .name = m.name(),
        .accum = .f32,
        .depth = depthNv,
        .out = .f32,
        .replaces = if (m.checksBlockParity()) "tf_nvfp4_routed_block" else null,
        .served = switch (m) {
            .col1_split, .ctl_col1_swap => &served_col1_split,
            .col1_single => &served_col1_single,
            .block_split, .ctl_block_swap => &served_block_split,
            .block_single => &served_block_single,
        },
        .tiles = .{ .{ .size = 64, .min = 1 }, .{}, .{} },
    };
}

const num_experts: usize = 6;
const slots_per_tok: usize = 2;

fn roundAcc(acc: c.Accum, v: f64) f64 {
    return switch (acc) {
        .f32 => @as(f64, @as(f32, @floatCast(v))),
        .bf16 => core.bf16_round.bf16(v),
        .f16 => @as(f64, @as(f16, @floatCast(v))),
        .f64 => v,
        .none => unreachable,
    };
}

fn foldOrder(acc: c.Accum, order: g.Order, vals: []f64) f64 {
    if (vals.len == 0) return 0;
    switch (order) {
        .sequential => {
            var s: f64 = 0;
            for (vals) |v| s = roundAcc(acc, s + v);
            return s;
        },
        .strided => {
            var lanes = [_]f64{ 0, 0, 0, 0 };
            for (vals, 0..) |v, i| lanes[i & 3] = roundAcc(acc, lanes[i & 3] + v);
            var s: f64 = 0;
            for (lanes) |lv| s = roundAcc(acc, s + lv);
            return s;
        },
        .pairwise => {
            var len = vals.len;
            while (len > 1) {
                const half = len / 2;
                for (0..half) |i| vals[i] = roundAcc(acc, vals[2 * i] + vals[2 * i + 1]);
                if (len & 1 == 1) {
                    vals[half] = vals[len - 1];
                    len = half + 1;
                } else len = half;
            }
            return roundAcc(acc, vals[0]);
        },
    }
}

pub const Routed = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    mode: Mode,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    pairs: usize = 0,
    x_div: usize = 1,
    item_count: usize = 0,
    max_item_rows: usize = 1,
    x: []u16 = &.{},
    codes: []u8 = &.{},
    table: []u16 = &.{},
    globals: []f32 = &.{},
    items: []i32 = &.{},
    members: []i32 = &.{},
    dx: u64 = 0,
    dc: u64 = 0,
    dt: u64 = 0,
    dg: u64 = 0,
    di: u64 = 0,
    dm: u64 = 0,
    out: u64 = 0,
    out_ref: u64 = 0,

    pub fn init(a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, m: Mode) Routed {
        return .{ .rig = .{ .a = a, .r = r, .s = s }, .l = l, .mode = m, .arena = .init(a) };
    }

    pub fn deinit(t: *Routed) void {
        t.arena.deinit();
        t.rig.deinit();
    }

    const vt = g.hooks(Routed);

    pub fn kernel(t: *Routed) g.Kernel {
        return .{ .spec = spec(t.mode), .ctx = t, .vt = &vt, .control = if (t.mode.isControl()) .shapes else null };
    }

    pub fn prepare(t: *Routed, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or s.k % 32 != 0) return false;
        if (t.mode.splitGlobals() and s.n % 2 != 0) return false;
        if (t.mode.forcedCol1() and s.k % 64 != 0) return false;
        t.rig.reset();
        _ = t.arena.reset(.retain_capacity);
        const a = t.arena.allocator();
        t.shape = s;
        t.x_div = if (t.mode.splitGlobals()) slots_per_tok else 1;
        t.pairs = s.rows * t.x_div;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x_rows = if (t.mode.splitGlobals()) s.rows else t.pairs;
        t.x = try a.alloc(u16, x_rows * s.k);
        if (fill == .stress) {
            // Two-stage exact FP32 witness (768 + 15*0.125 per group): exact in FP32, rounds in FP16/BF16.
            for (0..x_rows) |r| for (0..s.k) |kk| {
                t.x[r * s.k + kk] = c.toBf16(if (kk % quant.nvfp4.group == 0) 128.0 else 0.25);
            };
        } else {
            for (t.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
            if (fill == .nonfinite and x_rows >= 3) {
                t.x[0 * s.k] = c.toBf16(std.math.inf(f32));
                t.x[1 * s.k] = c.toBf16(-std.math.inf(f32));
                t.x[2 * s.k] = c.toBf16(std.math.nan(f32));
            } else if (fill == .nonfinite and t.x.len > 0) {
                t.x[0] = c.toBf16(std.math.inf(f32));
            }
        }
        t.dx = try t.rig.input(std.mem.sliceAsBytes(t.x));

        const bytes_row = s.k / 2;
        t.codes = try a.alloc(u8, num_experts * s.n * bytes_row);
        if (fill == .stress) {
            for (0..num_experts * s.n) |row| for (0..bytes_row) |bi| {
                // Group byte 0: nibbles (+6.0, +0.5); bytes 1..7: (+0.5, +0.5).
                t.codes[row * bytes_row + bi] = if (bi % (quant.nvfp4.group / 2) == 0) 0x17 else 0x11;
            };
        } else {
            for (t.codes) |*b| b.* = @intCast(rng.uintLessThan(u16, 256));
        }
        t.table = try a.alloc(u16, num_experts * s.n * (s.k / quant.nvfp4.group));
        for (t.table) |*v| {
            // Stress scale 0x30 (0.5): keeps 128-group sum 49,272 < FP16 max while losing precision in FP16 and BF16.
            const byte: u8 = if (fill == .stress) 0x30 else @intCast(0x30 + rng.uintLessThan(u8, 0x10));
            const scale: f32 = @floatCast(quant.fp8.e4m3(byte));
            v.* = @truncate(@as(u32, @bitCast(scale)) >> 16);
        }
        const g_len = if (t.mode.splitGlobals()) num_experts * 2 else num_experts;
        t.globals = try a.alloc(f32, g_len);
        for (t.globals, 0..) |*gv, i| {
            gv.* = if (fill == .stress)
                (if (i % 2 == 0) 0.5 else 0.25)
            else
                0.2 + 0.15 * @as(f32, @floatFromInt((i % 5) + 1));
        }

        // Route pairs to experts: force 65/128-member items on multi-strip shapes so strip r0=64 runs.
        var counts: [num_experts]usize = @splat(0);
        const pick = try a.alloc(usize, t.pairs);
        for (0..t.pairs) |p| {
            const e: usize = if (!t.mode.forcedCol1() and t.pairs == 128)
                0
            else if (!t.mode.forcedCol1() and t.pairs >= 65)
                (if (p < 65) 0 else 1 + (p - 65) % (num_experts - 1))
            else if (t.mode.forcedCol1())
                p % num_experts
            else
                (p * 3 + (p / t.x_div)) % num_experts;
            pick[p] = e;
            counts[e] += 1;
        }
        var active: usize = 0;
        for (counts) |cnt| if (cnt > 0) {
            active += 1;
        };
        // +2 isolated no-work sentinels: (e=-1, nrows=1) tests e<0; (e=num_experts, nrows=0) tests nrows<=0.
        t.item_count = active + 2;
        t.items = try a.alloc(i32, t.item_count * 3);
        t.members = try a.alloc(i32, t.pairs + 1);
        var cursor: usize = 0;
        var it: usize = 0;
        t.max_item_rows = 1;
        for (0..num_experts) |e| {
            if (counts[e] == 0) continue;
            const first = cursor;
            for (0..t.pairs) |p| if (pick[p] == e) {
                t.members[cursor] = @intCast(p);
                cursor += 1;
            };
            const cnt = cursor - first;
            t.max_item_rows = @max(t.max_item_rows, cnt);
            t.items[it * 3] = @intCast(e);
            t.items[it * 3 + 1] = @intCast(first);
            t.items[it * 3 + 2] = @intCast(cnt);
            it += 1;
        }
        t.members[t.pairs] = 0;
        t.items[it * 3] = -1;
        t.items[it * 3 + 1] = @intCast(t.pairs);
        t.items[it * 3 + 2] = 1;
        it += 1;
        t.items[it * 3] = @intCast(num_experts);
        t.items[it * 3 + 1] = 0;
        t.items[it * 3 + 2] = 0;

        t.dc = try t.rig.input(t.codes);
        t.dt = try t.rig.input(std.mem.sliceAsBytes(t.table));
        if (t.mode.isControl()) {
            const bad_g = try a.dupe(f32, t.globals);
            for (0..num_experts) |e| std.mem.swap(f32, &bad_g[e * 2], &bad_g[e * 2 + 1]);
            t.dg = try t.rig.input(std.mem.sliceAsBytes(bad_g));
        } else {
            t.dg = try t.rig.input(std.mem.sliceAsBytes(t.globals));
        }
        t.di = try t.rig.input(std.mem.sliceAsBytes(t.items));
        t.dm = try t.rig.input(std.mem.sliceAsBytes(t.members));
        t.out = try t.rig.output(t.pairs * s.n * 4);
        t.out_ref = if (t.mode.checksBlockParity()) try t.rig.scratch(t.pairs * s.n * 4) else 0;
        return true;
    }

    fn launch(t: *Routed, dispatch_m: c_int, dst: u64) !void {
        const s = t.shape;
        const arg: hip.nvfp4.Routed = .{
            .x = t.dx,
            .words = t.dc,
            .scale = .{ .p = t.dt, .kind = @backingInt(quant.Tables.bf16) },
            .globals = t.dg,
            .out = dst,
            .items = t.di,
            .members = t.dm,
            .x_div = @intCast(t.x_div),
            .m = dispatch_m,
            .n = @intCast(s.n),
            .k = @intCast(s.k),
            .split_globals = @intFromBool(t.mode.splitGlobals()),
            .experts = @intCast(num_experts),
        };
        try hip.nvfp4.Kernels.routedGo(&t.l.nvfp4, t.l.r, arg, @intCast(t.item_count), t.rig.s.handle);
        try t.rig.s.synchronize();
    }

    pub fn run(t: *Routed) !void {
        const dispatch_m: c_int = if (t.mode.forcedCol1()) 1 else @intCast(@max(t.max_item_rows, 2));
        try t.launch(dispatch_m, t.out);
    }

    pub fn replaced(t: *Routed) ![]const u8 {
        try t.launch(@intCast(@max(t.max_item_rows, 2)), t.out_ref);
        return t.rig.bytes(t.out_ref, t.pairs * t.shape.n * 4);
    }

    pub fn count(t: *Routed) usize {
        return t.pairs * t.shape.n;
    }

    pub fn reference(t: *Routed, want: []f64, mag: []f64) !void {
        const s = t.shape;
        const groups = s.k / quant.nvfp4.group;
        const half_n = s.n / 2;
        for (0..t.item_count) |it| {
            const e_i = t.items[it * 3];
            const first: usize = @intCast(t.items[it * 3 + 1]);
            const cnt: usize = @intCast(t.items[it * 3 + 2]);
            if (e_i < 0 or cnt == 0) continue;
            const e: usize = @intCast(e_i);
            for (0..cnt) |ri| {
                const pair: usize = @intCast(t.members[first + ri]);
                const xr = pair / t.x_div;
                for (0..s.n) |col| {
                    var sum: f64 = 0;
                    var abs_sum: f64 = 0;
                    const w_row = (e * s.n + col) * (s.k / 2);
                    const s_row = (e * s.n + col) * groups;
                    const gscale: f64 = if (t.mode.splitGlobals())
                        t.globals[e * 2 + @intFromBool(col >= half_n)]
                    else
                        t.globals[e];
                    for (0..groups) |gr| {
                        const sc: f64 = @as(f32, @bitCast(@as(u32, t.table[s_row + gr]) << 16));
                        var gsum: f64 = 0;
                        var gabs: f64 = 0;
                        for (0..quant.nvfp4.group) |j| {
                            const kk = gr * quant.nvfp4.group + j;
                            const byte = t.codes[w_row + kk / 2];
                            const nib: u8 = if (kk & 1 == 0) byte & 0xf else byte >> 4;
                            const wv = quant.nvfp4.e2m1(nib);
                            const xv: f64 = @as(f32, @bitCast(@as(u32, t.x[xr * s.k + kk]) << 16));
                            const p = wv * xv;
                            gsum += p;
                            gabs += @abs(p);
                        }
                        sum += gsum * sc;
                        abs_sum += gabs * @abs(sc);
                    }
                    want[pair * s.n + col] = sum * gscale;
                    mag[pair * s.n + col] = abs_sum * @abs(gscale);
                }
            }
        }
    }

    /// Two-stage group-16 accumulator model honoring `order` and rounding into `acc` at both inner and outer stages.
    pub fn simulate(t: *Routed, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = t.shape;
        const groups = s.k / quant.nvfp4.group;
        const half_n = s.n / 2;
        const gterms = try t.arena.allocator().alloc(f64, groups);
        for (0..t.item_count) |it| {
            const e_i = t.items[it * 3];
            const first: usize = @intCast(t.items[it * 3 + 1]);
            const cnt: usize = @intCast(t.items[it * 3 + 2]);
            if (e_i < 0 or cnt == 0) continue;
            const e: usize = @intCast(e_i);
            for (0..cnt) |ri| {
                const pair: usize = @intCast(t.members[first + ri]);
                const xr = pair / t.x_div;
                for (0..s.n) |col| {
                    const w_row = (e * s.n + col) * (s.k / 2);
                    const s_row = (e * s.n + col) * groups;
                    const gscale: f64 = if (t.mode.splitGlobals())
                        t.globals[e * 2 + @intFromBool(col >= half_n)]
                    else
                        t.globals[e];
                    for (0..groups) |gr| {
                        var inner: [quant.nvfp4.group]f64 = undefined;
                        for (0..quant.nvfp4.group) |j| {
                            const kk = gr * quant.nvfp4.group + j;
                            const byte = t.codes[w_row + kk / 2];
                            const nib: u8 = if (kk & 1 == 0) byte & 0xf else byte >> 4;
                            inner[j] = roundAcc(acc, quant.nvfp4.e2m1(nib) * c.fromBf16(t.x[xr * s.k + kk]));
                        }
                        const q = foldOrder(acc, order, &inner);
                        const sc: f64 = @as(f32, @bitCast(@as(u32, t.table[s_row + gr]) << 16));
                        gterms[gr] = roundAcc(acc, q * sc);
                    }
                    const outer = foldOrder(acc, order, gterms);
                    out[pair * s.n + col] = @as(f64, @as(f32, @floatCast(outer * gscale)));
                }
            }
        }
    }
};
