//! Shared FITQ routed-expert device descriptors, layer geometry, and call structs.
const std = @import("std");
const Stream = @import("stream.zig").Stream;
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const Kernels = @import("fitq.zig").Kernels;

const Matrix = host.Matrix;
const Code = host.Code;
const Error = host.Error;
const mix_max = rules.mix_max;
const gx_vitems = rules.gx_vitems;
const tile = rules.tile;
const quarter_tile = rules.quarter_tile;
const prompt_tile = rules.prompt_tile;
const item_tile = rules.item_tile;
const prompt_rows = rules.prompt_rows;
const item_rows = rules.item_rows;
const promptPairs = rules.promptPairs;
const quarterPairs = rules.quarterPairs;

/// fitq_moe.cu's MoeW: one expert's matrix descriptors for the device kernels.
pub const W = extern struct { w: u64, srow: u64, osign: u64, g: f32, c: f32, bo: i32, pad: i32 = 0 };

/// fitq_moe.cu's MoeSide: one side (gate_up or down) of a routed layer.
pub const Side = extern struct { w: u64, n: i32, kt: i32, n128: i32, xq: u64, ldx: i32, xamax: u64, xsum: u64, out: u64, ldo: i32, acc: u64, cnt: u64, segs: u64 };

/// fitq_moe.cu's MoePlan: router plan items and optional picks for plan-inside gate_up.
pub const PlanArgs = extern struct { items: u64, counts: u64, members: u64, nitems: i32, slots: i32, experts: i32, tok: u64, sidx: u64, picks: u64 = 0, npairs: i32 = 0 };

/// fitq_grouped.cuh's GxFeed.
pub const Feed = extern struct { x: u64, ldx: i32, d: i32, rows: i32, isign: u64, sstride: i32 };

/// fitq_mix.cu's MoeMix: per-group code ids (0..7) and per-expert group map on device.
pub const MixArgs = extern struct { of: u64, n: i32, code: [mix_max]u8 };

comptime {
    std.debug.assert(@sizeOf(W) == 40 and @sizeOf(Side) == 96 and @sizeOf(PlanArgs) == 72);
    std.debug.assert(@offsetOf(Side, "xq") == 24 and @offsetOf(Side, "ldo") == 64 and @offsetOf(PlanArgs, "tok") == 40 and @offsetOf(PlanArgs, "picks") == 56);
}

/// Convert a validated matrix descriptor into its device MoeW entry.
pub fn weight(m: Matrix) Error!W {
    const x: host.Rows = .{ .xq = 0, .ldx = host.rowPitch(m.k), .amax = 0, .sum = 0 };
    const s = try host.segment(m, x, .{ .y = 0, .ldo = m.n, .acc = 0, .cnt = 0 });
    return .{ .w = m.w, .srow = m.srow, .osign = m.osign, .g = s.g, .c = s.c, .bo = s.bo };
}

/// One matrix kind (gate_up or down) of a routed layer.
pub const Kind = struct {
    code: Code,
    n: u32,
    k: u32,
    rot_in: u32,
    signs: u64 = 0,
    sstride: u32 = 0,
    w: u64 = 0,

    pub fn exec(kd: Kind, k: *const Kernels, s: Stream, segs: u64, nseg: u32, t: usize) !void {
        if (t == tile) return k.decodeTable(s, kd.code, segs, nseg);
        const units = nseg * (host.rows128(kd.n) / 128);
        if (t == item_tile) return k.promptItems(s, kd.code, segs, nseg, units);
        if (t == quarter_tile) return k.promptQuarter(s, kd.code, segs, nseg, units);
        if (rules.preOptOn() and k.promptCompactFits()) return k.promptCompactTable(s, kd.code, segs, nseg, units);
        return k.promptTable(s, kd.code, segs, nseg, units);
    }
};

/// Uniform-code kind geometry check.
pub fn kindOf(ms: []const Matrix, signs: []const u64, shared: bool) Error!Kind {
    const kd = try kindShape(ms, signs, shared);
    for (ms) |m| if (m.code != kd.code) return error.FitqShape;
    return kd;
}

/// Shape and sign geometry check allowing per-expert mixed codes.
pub fn kindShape(ms: []const Matrix, signs: []const u64, shared: bool) Error!Kind {
    if (ms.len == 0 or signs.len != ms.len) return error.FitqShape;
    const f = ms[0];
    for (ms, signs) |m, sg| {
        if (m.n != f.n or m.k != f.k or m.rot_in != f.rot_in) return error.FitqShape;
        if ((m.rot_in > 1) != (sg != 0) or sg % 4 != 0) return error.FitqShape;
        if (shared and sg != signs[0]) return error.FitqShape;
        _ = try weight(m);
    }
    return .{ .code = f.code, .n = f.n, .k = f.k, .rot_in = f.rot_in };
}

/// Per-side mixed code groups and device expert-to-group maps.
pub const Mix = struct {
    gu: [mix_max]Code,
    ngu: u8,
    dn: [mix_max]Code,
    ndn: u8,
    gu_of: u64,
    dn_of: u64,
};

/// One layer's routed experts (uniform or mixed code per side).
pub const Layer = struct {
    experts: u32,
    gu: Kind,
    dn: Kind,
    width: u32,
    dims: u32,
    mix: ?Mix = null,
    prompt_pairs: u32 = 0,
    item_from: u32 = item_rows,
    verify_upto: u32 = rules.verify_rows,
    quarter_from: u32 = 0,
    quarter_upto: u32 = 0,
    ranks: u32 = 1,
};

/// Router plan tile selection for `rows` token rows of `slots` pairs on layer `l`.
pub fn tileFor(l: Layer, rows: usize, slots: usize) usize {
    const w3_q = l.mix != null;
    if (l.prompt_pairs == 0) {
        if (rows >= item_rows) return if (w3_q) quarter_tile else item_tile;
        return if (rows >= prompt_rows) (if (w3_q) quarter_tile else prompt_tile) else tile;
    }
    if (rows >= l.item_from) return if (w3_q) quarter_tile else item_tile;
    const pairs = rows * slots / l.ranks;
    const q_upto = if (rules.preOptOn()) @min(l.quarter_upto, rules.compact_quarter_upto) else l.quarter_upto;
    if (l.quarter_from != 0 and pairs >= @as(usize, l.quarter_from) * l.experts and pairs < @as(usize, q_upto) * l.experts) return quarter_tile;
    return if (pairs >= @as(usize, l.prompt_pairs) * l.experts) (if (w3_q) quarter_tile else prompt_tile) else tile;
}

/// Owned device tables for a routed FITQ layer.
pub const Owned = @import("fitq_moe_work.zig").Owned;

pub const Work = @import("fitq_moe_work.zig").Work;

/// Custom activation hook between gate_up and down (null selects Flash-Next fused SiLU).
pub const Act = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, s: Stream, gu: u64, out: u64, rows: u32, width: u32) anyerror!void,
};

/// Custom fused activation + rot_in producer hook writing directly into `xdn`.
pub const ActRot = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, s: Stream, gu: u64, isign: u64, sidx: u64, sstride: u32, xdn: host.Rows, rows: u32, width: u32) anyerror!void,
};

/// One routed-expert layer invocation.
pub const Call = struct { x: u64, ldx: u32, rows: u32, topk: u32, picks: u64, plan: grouped.Plan, y: u64, ldy: u32, tile: u32 = 0, act: ?Act = null, act_rot: ?ActRot = null, verify: ?bool = null, xin_ready: bool = false, softcap: ?[2]f32 = null };

pub fn verifyCall(l: Layer, rows: u32, nseg: u32) bool {
    return verifyFits(l, rows, nseg) and rows <= l.verify_upto and rules.verifyCode(l.gu.code, rows, l.dims, l.width) and rules.verifyCode(l.dn.code, rows, l.dims, l.width);
}

pub fn verifyFits(l: Layer, rows: u32, nseg: u32) bool {
    return rows > host.decode_rows and rows <= rules.verify_cap and nseg <= gx_vitems and l.experts < 2048;
}

pub fn verifyFitsAt(l: Layer, rows: usize, nseg: u32) bool {
    return rows <= rules.verify_cap and verifyFits(l, @intCast(rows), nseg);
}
