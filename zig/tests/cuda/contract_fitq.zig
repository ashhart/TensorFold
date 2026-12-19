//! `fitq-contract`: FITQ decode rows, producers, fused producers and routed experts through gates 1-4.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("fitq_ref.zig");
const par = @import("fitq_par.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const fuse = @import("contract_fitq_fuse.zig");
const experts = @import("contract_fitq_moe.zig");
const fq = cuda.fitq;

/// dec: 1..16-row; rot: producer; dec4: _4v/_8v; wn: 1..8-row warp-N; once: _8p; pre8/pre1c: 66 KiB prefill.
pub const Kind = enum { dec, rot, dec4, wn, once, pre8, pre1c };
/// Planted faults: block skipped, sums left, NaN amax finite, half block, late phases, row value sum off by one.
pub const Fault = enum { none, tail, stale, finite, half, phase, vsum };
/// `narrow`: narrow driver (fitq_narrow.cuh); `spread`: producer with spread scratch (fitq_plan.rotSpread).
pub const Entry = struct { kind: Kind, code: fq.Code = .t4, fault: Fault = .none, narrow: bool = false, spread: bool = false };
pub const entries = [_]Entry{
    .{ .kind = .dec, .code = .t2 },      .{ .kind = .dec, .code = .t2, .fault = .phase },
    .{ .kind = .dec, .code = .t2p5 },    .{ .kind = .dec, .code = .t2p5, .fault = .phase },
    .{ .kind = .dec, .code = .t3 },      .{ .kind = .dec, .code = .t3, .fault = .phase },
    .{ .kind = .dec, .code = .t3p5 },    .{ .kind = .dec, .code = .t3p5, .fault = .phase },
    .{ .kind = .dec, .code = .t4 },      .{ .kind = .dec, .code = .t4, .fault = .phase },
    .{ .kind = .dec, .code = .t5 },      .{ .kind = .dec, .code = .t5, .fault = .phase },
    .{ .kind = .dec, .code = .t6 },      .{ .kind = .dec, .code = .t6, .fault = .phase },
    .{ .kind = .dec, .code = .plain8 },  .{ .kind = .rot },
    .{ .kind = .rot, .spread = true },   .{ .kind = .rot, .fault = .half },
    .{ .kind = .dec, .fault = .tail },   .{ .kind = .dec, .fault = .stale },
    .{ .kind = .dec, .fault = .finite }, .{ .kind = .dec4, .code = .t3p5 },
    .{ .kind = .dec4, .code = .t4 },     .{ .kind = .dec4, .code = .t5 },
    .{ .kind = .dec4, .code = .t6 },     .{ .kind = .dec4, .code = .t4, .fault = .vsum },
} ++ wn_entries ++ narrow_entries ++ once_entries ++ pre8_entries ++ pre1c_entries;

/// Warp-partitioned-N 1..8-row decode (fitq_dec_wn.cuh) for t4/t5/t6, each with a planted late-phase control.
const wn_entries = [_]Entry{
    .{ .kind = .wn, .code = .t4 }, .{ .kind = .wn, .code = .t4, .fault = .phase },
    .{ .kind = .wn, .code = .t5 }, .{ .kind = .wn, .code = .t5, .fault = .phase },
    .{ .kind = .wn, .code = .t6 }, .{ .kind = .wn, .code = .t6, .fault = .phase },
};

/// Narrow driver across all 8 FITQ codes, plus one stale split-K control.
const narrow_entries = blk: {
    var es: [std.enums.values(fq.Code).len + 1]Entry = undefined;
    for (std.enums.values(fq.Code), 0..) |code, i| es[i] = .{ .kind = .dec, .code = code, .narrow = true };
    es[es.len - 1] = .{ .kind = .dec, .narrow = true, .fault = .stale };
    break :blk es;
};

/// Once-read 33..64-row _8p instance across all 8 FITQ codes, plus one stale split-K control.
const once_entries = blk: {
    var es: [std.enums.values(fq.Code).len + 1]Entry = undefined;
    for (std.enums.values(fq.Code), 0..) |code, i| es[i] = .{ .kind = .once, .code = code };
    es[es.len - 1] = .{ .kind = .once, .fault = .stale };
    break :blk es;
};

/// Compact 66 KiB 128-row prefill across all 8 FITQ codes, plus one planted tail control.
const pre8_entries = blk: {
    var es: [std.enums.values(fq.Code).len + 1]Entry = undefined;
    for (std.enums.values(fq.Code), 0..) |code, i| es[i] = .{ .kind = .pre8, .code = code };
    es[es.len - 1] = .{ .kind = .pre8, .fault = .tail };
    break :blk es;
};

/// Compact 66 KiB decode-once 128-row prefill (PreOnce128) across all 8 codes, plus one planted tail control.
const pre1c_entries = blk: {
    var es: [std.enums.values(fq.Code).len + 1]Entry = undefined;
    for (std.enums.values(fq.Code), 0..) |code, i| es[i] = .{ .kind = .pre1c, .code = code };
    es[es.len - 1] = .{ .kind = .pre1c, .fault = .tail };
    break :blk es;
};

fn noDepth(_: c.Shape) usize {
    return 0;
}

const dec_served = [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 2048 }, .{ .rows = 16, .n = 6144, .k = 2048 }, .{ .rows = 8, .n = 2048, .k = 6144 }, .{ .rows = 8, .n = 7168, .k = 7168 }, .{ .rows = 16, .n = 7168, .k = 7168 } };
const dec4_served = [_]c.Shape{ .{ .rows = 4, .n = 2048, .k = 2048 }, .{ .rows = 4, .n = 6144, .k = 2048 }, .{ .rows = 8, .n = 2048, .k = 6144 }, .{ .rows = 3, .n = 512, .k = 2048 } };
const wn_served = [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 2048 }, .{ .rows = 8, .n = 6144, .k = 2048 }, .{ .rows = 4, .n = 2048, .k = 6144 }, .{ .rows = 8, .n = 7168, .k = 7168 }, .{ .rows = 3, .n = 512, .k = 2048 } };
const once_served = [_]c.Shape{ .{ .rows = 64, .n = 2048, .k = 2560 }, .{ .rows = 40, .n = 1024, .k = 4096 }, .{ .rows = 48, .n = 640, .k = 2560 }, .{ .rows = 33, .n = 2048, .k = 512 } };
const pre8_served = [_]c.Shape{ .{ .rows = 128, .n = 2048, .k = 2048 }, .{ .rows = 192, .n = 2304, .k = 1152 }, .{ .rows = 65, .n = 640, .k = 192 }, .{ .rows = 257, .n = 2304, .k = 2304 } };
const pre1c_served = [_]c.Shape{ .{ .rows = 128, .n = 1024, .k = 64 }, .{ .rows = 192, .n = 1024, .k = 128 }, .{ .rows = 65, .n = 640, .k = 192 }, .{ .rows = 257, .n = 2304, .k = 2304 } };
const rot_served = [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 1 }, .{ .rows = 16, .n = 6144, .k = 1 }, .{ .rows = 136, .n = 2048, .k = 1 }, .{ .rows = 4, .n = 4096, .k = 1 } };
const spread_served = [_]c.Shape{ .{ .rows = 1, .n = 6144, .k = 1 }, .{ .rows = 16, .n = 6144, .k = 1 }, .{ .rows = 8, .n = 8192, .k = 1 } };

pub fn spec(e: Entry) c.Spec {
    if (e.kind == .rot) return .{
        .name = if (e.fault == .half) "control: FITQ producer at half its input block" else if (e.spread) "cuda fitq_rot tf_fitq_rot_spread" else "cuda fitq_rot tf_fitq_rot",
        .accum = .none,
        .depth = noDepth,
        .out = .raw,
        .nan = .{ .stated = "a row holding NaN or an infinity gives int8 zeros, sum 0 and absmax NaN; other rows = CPU mirror" },
        .tiles = .{ .{ .size = 8 }, .{ .size = 256, .step = 16, .min = 16 }, .{} },
        .served = if (e.spread) &spread_served else &rot_served,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "fp32 butterflies replayed op for op by the CPU mirror; the int8 sum is exact" },
    };
    return .{
        .name = switch (e.fault) {
            .tail => if (e.kind == .pre8 or e.kind == .pre1c) "control: FITQ compact prefill skips a partial row block" else "control: FITQ decode rows skip a partial row block",
            .stale => if (e.narrow) "control: FITQ narrow decode sums left in the split-K scratch" else if (e.kind == .once) "control: FITQ once-read decode sums left in the split-K scratch" else "control: FITQ decode sums left in the split-K scratch",
            .finite => "control: FITQ decode with a non-finite absmax made finite",
            .phase => switch (e.code) {
                inline else => |code| if (e.kind == .wn)
                    "control: FITQ " ++ @tagName(code) ++ " wn decode rows against its phases one step late"
                else
                    "control: FITQ " ++ @tagName(code) ++ " decode rows against its phases one step late",
            },
            .vsum => switch (e.code) {
                inline else => |code| "control: FITQ " ++ @tagName(code) ++ " 4-row decode with one row value sum off by one",
            },
            else => switch (e.code) {
                inline else => |code| if (e.kind == .pre1c)
                    "cuda fitq_pre tf_fitq_pre1c_" ++ @tagName(code)
                else if (e.kind == .pre8)
                    "cuda fitq_pre tf_fitq_pre8_" ++ @tagName(code)
                else if (e.kind == .dec4)
                    "cuda fitq_dec tf_fitq_dec_" ++ @tagName(code) ++ "_4v"
                else if (e.kind == .wn)
                    "cuda fitq_dec tf_fitq_dec_narrow_wn_" ++ @tagName(code) ++ "_1"
                else if (e.kind == .once)
                    "cuda fitq_dec tf_fitq_dec_" ++ @tagName(code) ++ "_8p"
                else if (e.narrow)
                    "cuda fitq_dec tf_fitq_dec_narrow_" ++ @tagName(code)
                else
                    "cuda fitq_dec tf_fitq_dec_" ++ @tagName(code),
            },
        },
        .accum = .none,
        .depth = noDepth,
        .out = .bf16,
        .tiles = .{ .{ .size = 8 }, .{ .size = 128, .step = 16, .min = 16 }, .{ .size = 64, .step = 16, .min = 16 } },
        .served = if (e.kind == .pre1c) &pre1c_served else if (e.kind == .pre8) &pre8_served else if (e.kind == .dec4) &dec4_served else if (e.kind == .wn) &wn_served else if (e.kind == .once) &once_served else &dec_served,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "int32 sums of int8 activations and u8 codes: exact in any order and split" },
    };
}

/// The decode rows' or the producer's buffers for one prepared call.
pub const Case = struct {
    rig: Rig,
    k: *const fq.Kernels,
    entry: Entry,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    code: fq.Code = .t4,
    q: []const u8 = &.{},
    xq: []i8 = &.{},
    amax: []f32 = &.{},
    xsum: []i32 = &.{},
    srow: []u16 = &.{},
    osign: []u32 = &.{},
    bo: usize = 1,
    g: f32 = 0,
    seg: [1]fq.Seg = undefined,
    alt: [1]fq.Seg = undefined,
    seg_dev: u64 = 0,
    alt_dev: u64 = 0,
    once_tab: u64 = 0,
    vs: [1]u64 = .{0},
    want: []u8 = &.{},
    in: u64 = 0,
    signs: u64 = 0,
    rot_in: u32 = 1,
    rows_out: fq.Rows = undefined,
    spread: u64 = 0,

    pub fn deinit(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn finishGates(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.arena = null;
    }

    const vt = blk: {
        var v = g.hooks(Case);
        v.bounds = boundsHook;
        v.check = null;
        break :blk v;
    };
    const rot_vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = if (self.entry.kind == .rot) &rot_vt else &vt, .control = switch (self.entry.fault) {
            .none => null,
            .tail, .half, .phase, .vsum => .shapes,
            .stale => .repeat,
            .finite => .nonfinite,
        } };
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.n % 16 != 0 or s.n > fq.host.max_k) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        self.shape = s;
        if (self.entry.kind == .rot) return self.prepareRot(s, fill, seed);
        const most: usize = if (self.entry.kind == .pre8 or self.entry.kind == .pre1c) 512 else if (self.entry.kind == .once) fq.verify_rows else fq.decode_rows;
        if (s.rows > most or s.k % 16 != 0 or s.k > fq.host.max_k) return false;
        if ((self.entry.kind == .dec4 or self.entry.kind == .wn) and s.rows > 8) return false;
        return self.prepareDec(s, fill, seed);
    }

    fn prepareDec(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const a = self.arena.?.allocator();
        const n: u32 = @intCast(s.n);
        const k: u32 = @intCast(s.k);
        self.code = self.entry.code;
        const words = try a.alloc(u32, fq.fileBytes(self.code, n, k) / 4);
        for (words, 0..) |*w, i| w.* = ref.rndWord(seed, i);
        self.q = try ref.qplaneLate(a, self.code, std.mem.sliceAsBytes(words), n, k, @intFromBool(self.entry.fault == .phase));
        const lay = try fq.layout(self.code, n, k);
        const w = try self.rig.input(try a.alloc(u8, lay));
        var src = try cuda.DeviceBuffer.fromHost(self.rig.gpu.d, std.mem.sliceAsBytes(words));
        defer src.free();
        try self.k.repack(self.rig.s, self.code, src.ptr, n, k, w);
        try self.rig.s.synchronize();
        const ldx = fq.rowPitch(k);
        self.xq = try a.alloc(i8, s.rows * ldx);
        self.xsum = try a.alloc(i32, s.rows);
        self.amax = try a.alloc(f32, s.rows);
        for (0..s.rows) |r| {
            var sum: i32 = 0;
            for (self.xq[r * ldx ..][0..ldx], 0..) |*v, i| {
                v.* = if (i < k) @intCast(@as(i32, @intCast(ref.rndWord(seed + 1, r * ldx + i) % 255)) - 127) else 0;
                sum += v.*;
            }
            self.xsum[r] = sum;
            self.amax[r] = 0.5 + @as(f32, @floatFromInt(ref.rndWord(seed + 2, r) % 1000)) / 256.0;
        }
        self.srow = try a.alloc(u16, n);
        for (self.srow, 0..) |*v, i| {
            const u = ref.rndWord(seed + 3, i);
            v.* = @truncate((u & 0x8000) | ((11 + (u >> 16) % 5) << 10) | (u & 0x3FF));
        }
        self.bo = @min(128, n & (~n + 1));
        self.osign = try a.alloc(u32, (n + 31) / 32);
        for (self.osign, 0..) |*v, i| v.* = ref.rndWord(seed + 4, i);
        if (n % 32 != 0) self.osign[self.osign.len - 1] &= (@as(u32, 1) << @intCast(n % 32)) - 1;
        if (self.bo == 1) @memset(self.osign, 0);
        self.g = 0.0003 + @as(f32, @floatFromInt(ref.rndWord(seed + 5, 0) % 64)) * 0x1p-16;
        if (fill == .nonfinite) {
            self.amax[1] = std.math.nan(f32);
            self.amax[2] = std.math.inf(f32);
            self.srow[@min(5, n - 1)] = 0x7C00;
        }
        const finite = try a.dupe(f32, self.amax);
        for (finite) |*v| if (!std.math.isFinite(v.*)) {
            v.* = 1;
        };
        const x: fq.Rows = .{
            .xq = try self.rig.input(std.mem.sliceAsBytes(self.xq)),
            .ldx = ldx,
            .amax = try self.rig.input(std.mem.sliceAsBytes(self.amax)),
            .sum = try self.rig.input(std.mem.sliceAsBytes(self.xsum)),
        };
        var alt_rows = x;
        alt_rows.amax = try self.rig.input(std.mem.sliceAsBytes(finite));
        const nb = fq.host.rows128(n) / 128;
        const wn_f = if (self.entry.kind == .wn) fq.host.wnSplits((k + 63) / 64, nb, self.k.sms) else 1;
        const acc_bytes = if (self.entry.kind == .wn)
            fq.narrowAccBytes(n, wn_f)
        else if (self.entry.narrow)
            fq.narrowAccBytes(n, fq.host.narrowSplitsMost((k + 63) / 64, nb, self.k.sms))
        else
            fq.accBytes(n);
        const acc = if ((self.entry.narrow or self.entry.kind == .wn) and self.entry.fault != .stale)
            try self.rig.scratch(acc_bytes)
        else
            try self.rig.input(try zeros(a, acc_bytes));
        const out: fq.Out = .{ .y = try self.rig.output(s.rows * s.n * 2), .ldo = n, .acc = acc, .cnt = try self.rig.input(try zeros(a, fq.countBytes(n))) };
        const m: fq.Matrix = .{
            .code = self.code,
            .w = w,
            .n = n,
            .k = k,
            .srow = try self.rig.input(std.mem.sliceAsBytes(self.srow)),
            .osign = if (self.bo > 1) try self.rig.input(std.mem.sliceAsBytes(self.osign)) else 0,
            .rot_in = 1,
            .rot_out = @intCast(self.bo),
            .unit = 1,
        };
        var t = [_]fq.Seg{try fq.segment(m, x, out)};
        t[0].g = self.g;
        const force: u32 = if (self.entry.fault == .stale) 4 else 0;
        if (self.entry.kind == .wn)
            _ = fq.host.planWn(&t, wn_f)
        else if (self.entry.narrow)
            _ = self.k.planNarrow(&t, self.code)
        else
            _ = fq.plan(&t, self.k.sms, force);
        var alt = t;
        alt[0].xamax = alt_rows.amax;
        if (self.entry.fault == .tail) {
            alt[0].n128 = @intCast(n / 128 * 128);
            alt[0].n = @max(alt[0].n128, 16);
            alt[0].bo = @min(alt[0].bo, alt[0].n);
            if (alt[0].n128 > 0) _ = fq.plan(&alt, self.k.sms, 0) else {
                alt[0].units = 0;
                alt[0].nks = 1;
            }
        }
        self.seg = t;
        if (self.entry.kind == .dec4) {
            const vsum = try a.alloc(i32, fq.host.rows128(n));
            @memset(vsum, 0);
            for (0..n) |r| for (self.q[r * k ..][0..k]) |v| {
                vsum[r] += v;
            };
            if (self.entry.fault == .vsum) vsum[@min(5, n - 1)] += 1;
            self.vs = .{try self.rig.input(std.mem.sliceAsBytes(vsum))};
        }
        self.alt = alt;
        if (self.entry.kind == .pre8 or self.entry.kind == .pre1c) {
            self.seg_dev = try self.rig.input(std.mem.sliceAsBytes(&self.seg));
            self.alt_dev = try self.rig.input(std.mem.sliceAsBytes(&self.alt));
            if (self.entry.kind == .pre1c) self.once_tab = try self.rig.scratch(fq.host.onceBytes(nb, k));
        }
        return true;
    }

    fn zeros(a: std.mem.Allocator, n: usize) ![]u8 {
        const z = try a.alloc(u8, n);
        @memset(z, 0);
        return z;
    }

    fn prepareRot(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        const a = self.arena.?.allocator();
        const d: u32 = @intCast(s.n);
        self.rot_in = @min(2048, d & (~d + 1));
        if (self.entry.fault == .half and self.rot_in < 2) return false;
        const bf = try a.alloc(u16, s.rows * d);
        for (bf, 0..) |*v, i| v.* = ref.inVal(seed, i / d, i % d);
        if (fill == .nonfinite) for ([_]u16{ 0x7FC0, 0x7F80, 0xFF80 }, 1..) |v, r| {
            if (r < s.rows) bf[r * d + (r * 7) % d] = v;
        };
        const sg = try a.alloc(u32, (d + 31) / 32);
        for (sg, 0..) |*v, i| v.* = ref.rndWord(seed + 9, i);
        if (d % 32 != 0) sg[sg.len - 1] &= (@as(u32, 1) << @intCast(d % 32)) - 1;
        const ldq = fq.rowPitch(d);
        const xq = try a.alloc(i8, s.rows * ldq);
        @memset(xq, 0);
        const am = try a.alloc(f32, s.rows);
        const sums = try a.alloc(i32, s.rows);
        const work = try a.alloc(f32, d);
        for (0..s.rows) |r| {
            const act = ref.rotA8(work, bf[r * d ..][0..d], self.rot_in, if (self.rot_in > 1) sg else null, xq[r * ldq ..][0..d]);
            am[r] = act.amax;
            sums[r] = act.sum;
        }
        self.want = try std.mem.concat(a, u8, &.{ std.mem.sliceAsBytes(xq), std.mem.sliceAsBytes(am), std.mem.sliceAsBytes(sums) });
        self.in = try self.rig.input(std.mem.sliceAsBytes(bf));
        self.signs = if (self.rot_in > 1) try self.rig.input(std.mem.sliceAsBytes(sg)) else 0;
        self.rows_out = .{ .xq = try self.rig.output(s.rows * ldq), .ldx = ldq, .amax = try self.rig.output(s.rows * 4), .sum = try self.rig.output(s.rows * 4) };
        self.spread = if (self.entry.spread) try self.rig.input(try zeros(a, fq.host.rot_spread_bytes)) else 0;
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        const rows: u32 = @intCast(s.rows);
        if (self.entry.kind == .rot) {
            const rot = if (self.entry.fault == .half) self.rot_in / 2 else self.rot_in;
            try self.k.produce(self.rig.s, self.in, @intCast(s.n), @intCast(s.n), rot, if (rot > 1) self.signs else 0, 0, 0, self.rows_out, rows, self.spread);
        } else if (self.entry.kind == .pre8 or self.entry.kind == .pre1c) {
            const dev = if (self.entry.fault == .tail) self.alt_dev else self.seg_dev;
            const n128: u32 = @intCast((if (self.entry.fault == .tail) self.alt[0] else self.seg[0]).n128);
            if (n128 > 0) {
                if (self.entry.kind == .pre1c) try self.k.promptOnceCompact(self.rig.s, self.code, dev, 1, @divExact(n128, 128), rows, self.once_tab, @intCast(s.k)) else try self.k.promptCompact(self.rig.s, self.code, dev, 1, @divExact(n128, 128), rows);
            }
        } else if (self.entry.narrow) switch (self.entry.fault) {
            .stale => try self.k.decodeNarrowSums(self.rig.s, self.code, self.seg[0], rows),
            else => try self.k.decodeNarrow(self.rig.s, self.code, self.seg[0], rows),
        } else switch (self.entry.fault) {
            .stale => if (self.entry.kind == .once) try self.k.decodeRoute(self.rig.s, self.code, &self.seg, rows, .once, true) else try self.k.decodeSums(self.rig.s, self.code, &self.seg, rows),
            .tail, .finite => try self.k.decode(self.rig.s, self.code, &self.alt, rows),
            else => switch (self.entry.kind) {
                .dec4 => try self.k.decode4(self.rig.s, self.code, &self.seg, rows, &self.vs),
                .wn => try self.k.decodeNarrowWn(self.rig.s, self.code, &self.seg, rows),
                .once => try self.k.decodeRoute(self.rig.s, self.code, &self.seg, rows, .once, false),
                else => try self.k.decode(self.rig.s, self.code, &self.seg, rows),
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return if (self.entry.kind == .rot) self.want.len else self.shape.rows * self.shape.n;
    }

    /// float64 of y = sigma had_bo((float(acc) - fl32(c xsum)) amax g s_row); mag = the bo-block's sum of |z|.
    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        if (self.entry.kind == .rot) {
            @memset(out, 0);
            @memset(mag, 0);
            return;
        }
        const s = self.shape;
        const n = s.n;
        const k = s.k;
        const ldx = fq.rowPitch(@intCast(k));
        const cc = self.code.centre();
        const z = try self.arena.?.allocator().alloc(f64, 2 * n);
        const Outs = struct {
            q: []const u8,
            x: []const i8,
            k: usize,
            n: usize,
            cx: f64,
            amax: f64,
            g: f64,
            srow: []const u16,
            z: []f64,
            fn body(o: @This(), lo: usize, hi: usize) void {
                for (lo..hi) |r| {
                    var acc: i64 = 0;
                    for (o.q[r * o.k ..][0..o.k], o.x) |qv, xv| acc += @as(i64, qv) * xv;
                    const d = @as(f64, @as(f32, @floatFromInt(acc))) - o.cx;
                    o.z[r] = d * o.amax * o.g * ref.h2f(o.srow[r]);
                    o.z[o.n + r] = @abs(o.z[r]);
                }
            }
        };
        for (0..s.rows) |t| {
            const cx: f64 = cc * @as(f32, @floatFromInt(self.xsum[t]));
            par.ranges(n, Outs{ .q = self.q, .x = self.xq[t * ldx ..][0..k], .k = k, .n = n, .cx = @as(f64, @as(f32, @floatCast(cx))), .amax = @as(f64, self.amax[t]), .g = @as(f64, self.g), .srow = self.srow, .z = z }, Outs.body);
            var h: usize = 1;
            while (h < self.bo) : (h <<= 1) for (0..n) |i| {
                if (i & h != 0) continue;
                const p = z[i];
                const q = z[i + h];
                z[i] = p + q;
                z[i + h] = p - q;
            };
            for (0..n) |r| {
                const sign: f64 = if (self.bo > 1 and (self.osign[r >> 5] >> @intCast(r & 31)) & 1 != 0) -1 else 1;
                out[t * n + r] = sign * z[r];
                var m: f64 = 0;
                const b0 = r / self.bo * self.bo;
                for (z[n + b0 ..][0..self.bo]) |v| m += v;
                mag[t * n + r] = m;
            }
        }
    }

    fn boundsHook(ctx: *anyopaque, want: []const f64, mag: []const f64, allow: []f64) anyerror!void {
        const self: *Case = @ptrCast(@alignCast(ctx));
        const depth: f64 = @floatFromInt(3 + std.math.log2_int(usize, self.bo));
        for (allow, want, mag) |*l, w, m| {
            if (!std.math.isFinite(w) or !std.math.isFinite(m)) {
                l.* = 0;
                continue;
            }
            const work = c.gamma(depth, 0x1p-24) * m;
            l.* = work + 0x1p-8 * (@abs(w) + work) + 0x1p-133;
        }
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        if (self.entry.kind != .rot) return null;
        const got = try self.rig.outputBytes();
        return if (std.mem.eql(u8, got, self.want)) null else "int8 rows, absmax or sums differ from the CPU mirror";
    }
};

test "FITQ contract: all 8 codes, dec4, wn, narrow, once, pre8, pre1c, producer and controls" {
    var controls: usize = 0;
    for (entries) |e| controls += @intFromBool(e.fault != .none);
    try std.testing.expectEqual(@as(usize, 19), controls);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_narrow_wn_t4_1", spec(.{ .kind = .wn, .code = .t4 }).name);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_narrow_wn_t5_1", spec(.{ .kind = .wn, .code = .t5 }).name);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_narrow_wn_t6_1", spec(.{ .kind = .wn, .code = .t6 }).name);
    try std.testing.expectEqualStrings("cuda fitq_pre tf_fitq_pre1c_t4", spec(.{ .kind = .pre1c, .code = .t4 }).name);
    try std.testing.expectEqualStrings("cuda fitq_pre tf_fitq_pre8_t4", spec(.{ .kind = .pre8, .code = .t4 }).name);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_t4_8p", spec(.{ .kind = .once, .code = .t4 }).name);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_narrow_plain8", spec(.{ .kind = .dec, .code = .plain8, .narrow = true }).name);
    try std.testing.expectEqualStrings("cuda fitq_dec tf_fitq_dec_t4_4v", spec(.{ .kind = .dec4, .code = .t4 }).name);
    try std.testing.expectEqualStrings("cuda fitq_rot tf_fitq_rot_spread", spec(.{ .kind = .rot, .spread = true }).name);
    var words: [16 * 16]u32 = undefined;
    for (&words, 0..) |*w, i| w.* = ref.rndWord(7, i);
    for (entries) |e| if (e.fault == .phase) {
        const bytes = std.mem.sliceAsBytes(words[0 .. e.code.words() * 4]);
        const right = try ref.qplane(std.testing.allocator, e.code, bytes, 32, 32);
        defer std.testing.allocator.free(right);
        const late = try ref.qplaneLate(std.testing.allocator, e.code, bytes, 32, 32, 1);
        defer std.testing.allocator.free(late);
        try std.testing.expect(!std.mem.eql(u8, right, late));
    };
}

test {
    _ = fuse;
    _ = experts;
}
