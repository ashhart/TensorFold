//! FITQ routed-expert tile selection, verify crossovers, and mixed-code group rules (fitq_moe.zig).
const std = @import("std");
const grouped = @import("grouped.zig");
const host = @import("fitq_plan.zig");

const Code = host.Code;
const Matrix = host.Matrix;
const Error = host.Error;

/// Maximum pairs per decode item (16), 64-pair quarter item, 128-pair prompt item, 256-pair large prompt item.
pub const tile = host.decode_rows;
pub const quarter_tile = 64;
pub const prompt_tile = 128;
pub const item_tile = 256;
pub const prompt_rows = 4096;
pub const item_rows = 8192;

/// Maximum code groups per side in a mixed-code routed layer (fitq_moe.cu / fitq_mix.cu MIX_MAX).
pub const mix_max = 8;

/// Items held in shared memory by decode-size (gx_items) and verify-size (gx_vitems) grouped kernels.
pub const gx_items = 256;
pub const gx_vitems = 1024;
pub const verify_rows = 128;
pub const verify_cap = 512;
pub const plan_pairs = 32;
pub const plan_pairs_wide = 96;

/// Unified mixed-code MoE prefill grids and compact 128-row prefill tile.
pub fn preOptOn() bool {
    return true;
}

/// Per-expert pairs ceiling for 64-row quarter_tile when compact 66 KiB 128-row prefill (occ=2) is active.
pub const compact_quarter_upto: u32 = 96;

/// Downgrade prompt/item tile sizes when the GPU's opt-in shared memory cannot fit them (`sm_80`/`sm_90` unchanged).
pub fn capTileForSmemWith(t: usize, smem_optin: u32, pre_opt: bool) usize {
    const pfits = if (pre_opt) host.promptCompactFits(smem_optin) else host.promptFits(smem_optin);
    if (t == item_tile and !host.itemFits(smem_optin)) {
        return if (pfits) prompt_tile else quarter_tile;
    }
    if (t == prompt_tile and !pfits) return quarter_tile;
    return t;
}

pub fn capTileForSmem(t: usize, smem_optin: u32) usize {
    return capTileForSmemWith(t, smem_optin, preOptOn());
}

/// Parallel prefill mix_tables, plain8 quarter/prompt tile, widened self-plan.
pub fn moeSelfplanOn() bool {
    return true;
}

pub fn planPairs() usize {
    return if (moeSelfplanOn()) plan_pairs_wide else plan_pairs;
}

/// Per-expert pairs threshold where prompt_tile beats tile for code `c` at `dims` x `width`.
pub fn promptPairs(c: Code, dims: u32, width: u32) ?u32 {
    if (dims < 4096) return switch (c) {
        .t3p5, .t4, .t5 => 55,
        .t6, .fq6, .fq5p5 => 60,
        .t3, .fq3 => 83,
        .t2p5, .fq2p5 => 94,
        .t2, .fq2 => 96,
        .plain8 => if (moeSelfplanOn()) 60 else null,
    };
    if (width >= 2048) return switch (c) {
        .t3p5, .t4, .t5, .t6, .fq6, .fq5p5 => 47,
        .t3, .fq3 => 70,
        else => null,
    };
    return switch (c) {
        .t3p5, .t4, .t5, .t6, .fq6, .fq5p5 => 60,
        .t3, .fq3 => 95,
        else => null,
    };
}

/// Row threshold for 256-pair items when a layer has measured prompt crossovers.
pub fn itemRowsAt(dims: u32, width: u32) u32 {
    if (dims < 4096) return 7168;
    return if (width >= 2048) item_rows else 5120;
}

/// Per-expert pairs window [from, upto) where 64-pair XOR-swizzled occ=3 quarter_tile beats table16 and tile128.
pub fn quarterPairs(c: Code, dims: u32, width: u32) ?[2]u32 {
    _ = width;
    if (dims >= 4096) return null;
    return switch (c) {
        .t3p5, .t4 => .{ 25, 156 },
        .t5, .t6, .fq6, .fq5p5 => .{ 23, 156 },
        .t3, .fq3 => .{ 31, 156 },
        .t2p5, .fq2p5 => .{ 34, 156 },
        .t2, .fq2 => .{ 36, 156 },
        .plain8 => if (moeSelfplanOn()) .{ 48, 120 } else null,
    };
}

/// Maximum rows where verify kernels beat table16 for code `c` at `dims`.
pub fn verifyRows(c: Code, dims: u32) u32 {
    if (dims >= 4096) return verify_rows;
    return switch (c) {
        .t3, .t3p5, .t4, .t5, .fq3 => 448,
        .t2, .t2p5, .fq2, .fq2p5 => 512,
        .t6, .fq6, .fq5p5 => 256,
        .plain8 => verify_rows,
    };
}

/// Whether verify kernels beat the table path for code `c` at (`rows`, `dims`, `width`).
pub fn verifyCode(code: Code, rows: u32, dims: u32, width: u32) bool {
    _ = dims;
    return switch (code) {
        .t2, .t2p5, .t3p5, .t4, .t5, .fq2, .fq2p5 => true,
        .t3, .fq3 => width < 2048 or rows <= 24,
        .t6, .fq6, .fq5p5 => width < 2048 or rows <= 17,
        .plain8 => width < 2048,
    };
}

/// Whether plain8 verify calls take the two-k-tiles-in-flight instances (guvp/dnvp).
pub fn verifyPipe(code: Code, rows: u32, dims: u32) bool {
    return code == .plain8 and (dims < 4096 or rows <= 64);
}

/// Mean promptPairs over both sides of a layer (0 if any code is unmeasured at this shape).
pub fn layerPromptPairs(gu: []const Matrix, dn: []const Matrix, dims: u32, width: u32) u32 {
    var sum: u64 = 0;
    for ([2][]const Matrix{ gu, dn }) |ms| for (ms) |m| {
        sum += promptPairs(m.code, dims, width) orelse return 0;
    };
    return @intCast((sum + gu.len + dn.len - 1) / (gu.len + dn.len));
}

/// Mean quarterPairs window over both sides of a layer (0, 0 if any code is unmeasured).
pub fn layerQuarterPairs(gu: []const Matrix, dn: []const Matrix, dims: u32, width: u32) [2]u32 {
    var sum: [2]u64 = .{ 0, 0 };
    for ([2][]const Matrix{ gu, dn }) |ms| for (ms) |m| {
        const q = quarterPairs(m.code, dims, width) orelse return .{ 0, 0 };
        sum[0] += q[0];
        sum[1] += q[1];
    };
    const n = gu.len + dn.len;
    return .{ @intCast((sum[0] + n - 1) / n), @intCast((sum[1] + n - 1) / n) };
}

/// Minimum verifyRows across all experts on both sides of a layer.
pub fn layerVerifyRows(gu: []const Matrix, dn: []const Matrix, dims: u32) u32 {
    var r: u32 = verify_cap;
    for ([2][]const Matrix{ gu, dn }) |ms| for (ms) |m| {
        r = @min(r, verifyRows(m.code, dims));
    };
    return r;
}

/// Distinct codes on a layer side in first-seen order and each expert's group index.
pub fn codeGroups(ms: []const Matrix, codes_out: *[mix_max]Code, of: []u8) Error!u8 {
    var n: u8 = 0;
    for (ms, of) |m, *o| {
        const at = std.mem.indexOfScalar(Code, codes_out[0..n], m.code) orelse blk: {
            if (n == mix_max) return error.FitqShape;
            codes_out[n] = m.code;
            n += 1;
            break :blk n - 1;
        };
        o.* = @intCast(at);
    }
    return n;
}

/// Upper bound on items placed by a router plan of `rows` rows at tile 16.
pub fn items(rows: usize, slots: usize, experts: usize) usize {
    return grouped.maxItems(rows * slots, experts + 1, tile);
}

/// Work mix scratch bytes: both sides' mix_max code groups' items and counts.
pub fn mixBytes(nseg: usize) usize {
    return 2 * mix_max * nseg * 12 + 2 * mix_max * 8;
}

/// Upper bound on total 1D chunks across `ng` groups holding at most `max_units` units.
pub fn mix10Chunks(max_units: usize, ng: usize, chunk: u32) u32 {
    const c: usize = chunk;
    return @intCast(if (c <= 1) max_units else max_units / c + ng);
}

/// Chunk size (1, 2, or 4 units per CTA) for compact 1D mixed decode.
pub fn mix10Chunk(exp_units: usize, wave: usize) u32 {
    if (exp_units <= 2 * wave) return 1;
    if (exp_units <= 8 * wave) return 2;
    return 4;
}

/// Row ceiling where single-launch mixed verify (guvm10/dnvm10) beats split + per-code verify.
pub fn vm10MaxRows(ng: u8, ranks: u32) u32 {
    const r = @max(ranks, 1);
    return (if (ng >= 3) @as(u32, 64) else 32) * r;
}

/// Lean single-unit mixed MoE dispatch + piped 1-row gate_up and down.
pub fn moePipeOn() bool {
    return true;
}

/// 1u decode optimizations (plain8 half-pipe, t5/t6_8v, mix selfplan, route_v2, dflash fusion).
pub fn p5On() bool {
    return true;
}

/// Per-expert average pair ceiling for selecting compact TOK=16 direct-from-sW over TOK=64.
pub const tok16_max_avg_pairs: u32 = 10;

pub fn tok16Fits(rows: u32, topk: u32, experts: u32) bool {
    return rows >= 2 and @as(u64, rows) * topk <= @as(u64, experts) * tok16_max_avg_pairs;
}

pub fn sideHasPlain8(codes_: []const Code) bool {
    for (codes_) |cd| if (cd == .plain8) return true;
    return false;
}

/// Fast O(P+E) 1-CTA SMEM histogram self-plan + TOK=16 table builder eligibility (experts <= 256, non-fed, no plain8).
pub fn tok16SelfPlanFits(rows: usize, slots: usize, experts: u32, has_plain8: bool, rot_in_gu: u32, rot_in_dn: u32) bool {
    if (!preOptOn() or has_plain8 or experts == 0 or experts > 256) return false;
    if (rows < 2 or rows > 320) return false;
    if (rot_in_gu == 512 and rot_in_dn == 128 and rows <= 4) return false;
    return tok16Fits(@intCast(rows), @intCast(slots), experts);
}
