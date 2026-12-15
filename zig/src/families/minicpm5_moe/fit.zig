//! MiniCPM5 MoE memory fit: weights as stored, a BF16 key/value cache per token, a float32 working set per row.
const std = @import("std");
const cfg = @import("config.zig");
const ckpt = @import("checkpoint.zig");

pub const gib: u64 = 1 << 30;

/// Keys and values of every layer for one position, BF16, all key/value heads.
pub fn kvPerToken(c: cfg.Config) u64 {
    return @as(u64, c.layers) * 2 * c.kvRows() * 2;
}

/// One decoding row's float32 buffers: logits, residual and norm, q/gate, k and v, attention, the wider MLP twice.
pub fn scratchPerRow(c: cfg.Config) u64 {
    const mlp = @max(@as(u64, c.intermediate), @as(u64, c.top_k) * c.moe_inter + c.sharedInter());
    return 4 * (@as(u64, c.vocab) + 3 * @as(u64, c.hidden) + c.qRows() + 2 * c.kvRows() + c.attnWidth() + 2 * mlp + c.experts);
}

pub const Plan = struct {
    weights: u64,
    kv: u64,
    scratch: u64,
    context: u32,
    rows: u32,

    pub fn total(p: Plan) u64 {
        return p.weights + p.kv + p.scratch;
    }
};

/// The bytes `rows` streams of `context` positions need, or null with `why` when the window refuses the context.
pub fn plan(a: std.mem.Allocator, k: ckpt.Checkpoint, context: ?u32, rows: u32, why: *[]const u8) !?Plan {
    const c = k.config;
    const window = context orelse c.window;
    if (window == 0 or window > c.window) {
        why.* = try std.fmt.allocPrint(a, "--context {d} exceeds this model's {d}-token window", .{ window, c.window });
        return null;
    }
    if (rows == 0) {
        why.* = "a plan needs at least one stream";
        return null;
    }
    const weights = switch (k.layout) {
        .tfq => k.stored_bytes + k.expert_bytes,
        .bf16 => k.stored_bytes,
    };
    return .{ .weights = weights, .kv = kvPerToken(c) * window * rows, .scratch = scratchPerRow(c) * rows, .context = window, .rows = rows };
}

/// Whether `p` fits `budget` bytes; otherwise `why` names the shortfall and the largest context that would fit.
pub fn admit(a: std.mem.Allocator, p: Plan, c: cfg.Config, budget: u64, why: *[]const u8) !bool {
    if (p.total() <= budget) return true;
    const fixed = p.weights + p.scratch;
    const per = kvPerToken(c) * p.rows;
    const room = if (budget > fixed) (budget - fixed) / per else 0;
    why.* = try std.fmt.allocPrint(a, "{s} needs {d} bytes ({d} weights, {d} key/value cache for {d} x {d} positions, {d} scratch) but {d} are available; at most {d} positions fit", .{ cfg.model_type, p.total(), p.weights, p.kv, p.rows, p.context, p.scratch, budget, room });
    return false;
}
