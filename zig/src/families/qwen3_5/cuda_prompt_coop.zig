//! TF_QWEN_PROMPT_SPLITK_ROWS: a chunk of 49 rows to N over an e4m3 cache, each row group's fold shared by P warps.
const std = @import("std");
const cuda = @import("cuda");
const E = @import("cuda_engine.zig");
const Seg = @import("cuda_cache.zig").Seg;
const split = @import("cuda_prompt_split.zig");
const env = @import("sys").environment;

/// prefill_attention_coop.cuh's instantiations; [config][0 a whole window, 1 pages], and the card's SM count.
pub const Fns = struct { f: [mid_cfgs.len][2]cuda.Function, sms: usize };

const sig = "PK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi";
pub const Cfg = struct {
    p: u32, // warps a chain (a 16-row group of one query head)
    ch: u32, // chains a block (one key head, one 64-row block)
    pub fn smem(c: Cfg) u32 { // prefill_attention_coop.cuh's Shape::SMEM
        return (2 * 32 * 32 + c.ch * 16 * 32) * 16 + (c.ch * 8 * 2 * 32 + c.ch * 8 * 16 + c.ch * c.p * 16) * 4;
    }
};
pub const mid_cfgs = [_]Cfg{ .{ .p = 4, .ch = 2 }, .{ .p = 4, .ch = 3 }, .{ .p = 2, .ch = 4 }, .{ .p = 2, .ch = 6 } };
/// A block's time in tile-kernel blocks at 8k, 64k and 245k keys: a launch costs its predicted waves times this.
const mid_cost = [_]f32{ 0.335, 0.422, 0.52, 0.71 };
/// Chains a 64-row block of one key head: four 16-row groups of the group's six query heads.
const chains = 4 * split.group;

fn symbol(comptime c: Cfg, comptime pg: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN25tf_prefill_attention_coop11coop_kernelILi{d}ELi{d}ELb{d}EEEv" ++ sig, .{ c.p, c.ch, pg });
}

pub fn resolve(attention: cuda.Module, sms: usize) !Fns {
    var out: Fns = .{ .f = undefined, .sms = sms };
    inline for (mid_cfgs, 0..) |c, i| inline for (0..2) |pg| {
        out.f[i][pg] = try attention.function(symbol(c, pg));
        try out.f[i][pg].allowDynamicShared(c.smem());
    };
    return out;
}

var rows_cached: ?usize = null;
/// TF_QWEN_PROMPT_SPLITK_ROWS: chunks of mid_min + 1 rows up to this take the cooperative kernel; 0 (the default) off.
pub fn rowsBound() usize {
    if (rows_cached) |v| return v;
    const raw = env.value(u32, "TF_QWEN_PROMPT_SPLITK_ROWS", @import("profile").lookup("TF_QWEN_PROMPT_SPLITK_ROWS"), 0) catch 0;
    const v: usize = raw;
    rows_cached = v;
    if (v > mid_min) std.log.info("TF_QWEN_PROMPT_SPLITK_ROWS={d}: chunks of {d}..{d} rows take the cooperative exact attention", .{ v, mid_min + 1, v });
    return v;
}

var verify_cached: ?bool = null;
/// TF_QWEN_PROMPT_SPLITK_VERIFY=1 beside the rows bound: every cooperative chunk is also run by the tile kernel.
pub fn verifies() bool {
    if (verify_cached) |v| return v;
    const v = env.value(bool, "TF_QWEN_PROMPT_SPLITK_VERIFY", @import("profile").lookup("TF_QWEN_PROMPT_SPLITK_VERIFY"), false) catch false;
    verify_cached = v;
    return v;
}

/// Chunks of up to this many rows keep the tile kernel: the split passes' sequential groups win up to three groups.
pub const mid_min = 48;

/// Whether this chunk takes the cooperative path: the bound, an e4m3 cache, the 27B's heads and a quicker block shape.
pub fn admits(e: *const E.Engine, rows: usize) bool {
    const g = e.g;
    if (!e.kv8 or rows <= mid_min or rows > rowsBound() or g.kv_heads == 0) return false;
    if (g.q_heads != split.group * g.kv_heads or !g.heads) return false;
    return choose(rows, e.prompt_attn.coop.sms, g.kv_heads) != null;
}

/// The block shape with the fewest predicted waves x block time against the tile kernel's; null when it is as quick.
pub fn choose(rows: usize, sms: usize, kv_heads: usize) ?usize {
    const blocks = (rows + 63) / 64;
    const last_groups = (rows + 15) / 16 - 4 * (blocks - 1); // 16-row groups of the last 64-row block
    const tile_waves = (blocks * kv_heads * 3 + sms - 1) / sms;
    var best: ?usize = null;
    var best_t: f32 = 0.97 * @as(f32, @floatFromInt(tile_waves));
    for (mid_cfgs, mid_cost, 0..) |c, cost, i| {
        const per = chains / c.ch;
        const last = (last_groups * split.group + c.ch - 1) / c.ch; // blocks of it that hold a row
        const active = ((blocks - 1) * per + last) * kv_heads;
        const t = @as(f32, @floatFromInt((active + sms - 1) / sms)) * cost;
        if (t < best_t) {
            best_t = t;
            best = i;
        }
    }
    return best;
}

/// The chunk's rows from byte `at` of e.qn into `out`: the tile kernel's ABI, its block shape from `choose`.
pub fn run(e: *E.Engine, sg: Seg, layer: usize, rows: usize, at: u64, out: u64) !void {
    const g = e.g;
    const i = choose(rows, e.prompt_attn.coop.sms, g.kv_heads).?;
    const c = mid_cfgs[i];
    var a = @import("cuda_prompt.zig").argumentsInto(e, sg, layer, rows, at, out);
    const per = chains / c.ch; // blocks a (64-row block, key head)
    const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((rows + 63) / 64 * per), .y = @intCast(g.kv_heads) }, .block = .{ .x = 32 * c.p * c.ch }, .shared = c.smem() };
    try cuda.launch.launch(e.prompt_attn.coop.f[i][@intFromBool(sg.pt != 0)], cfg, e.stream, &a);
}
