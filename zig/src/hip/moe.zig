//! The routed MoE of MLX affine experts: router, pick rule, plan, gate and up, activation, down, slots summed in order.

const std = @import("std");
const ops = @import("ops/ops.zig");
const kernels = @import("kernels.zig");
const tuning = @import("tuning/tuning.zig");
const tfq6 = @import("launches/tfq6.zig");

const Ops = ops.Ops;
const Tensor = ops.Tensor;
const Kind = ops.Kind;
const Projection = ops.Projection;

/// A shared expert of its own width, run beside the routed stack: gate and up as one (2 NI, K) projection, then down.
pub const Shared = struct { gate_up: Projection, down: Projection };

/// A layer's experts, shared last in the stack, or beside it in `shared` at its own bits and group (`count` is then E).
pub const Experts = struct {
    fused: Projection,
    down: Projection,
    /// E + 1 when the shared expert is the stack's last expert, E when it is `shared`.
    count: usize,
    width: usize,
    dims: usize,
    limit: f32 = 0,
    shared: ?Shared = null,
    /// Present when routed and stacked shared experts live in a TFQ v6 layer (A16 or A8 Hadamard).
    tfq6: ?tfq6.Layer = null,
    /// EXL3 stacks in place of `fused` and `down` (moe_exl3.zig), with the shared expert as a stack of one.
    exl3: ?@import("moe_exl3.zig").Stacks = null,
};

/// The router's rows in fp32 (E + 1, D), the shared expert's gate last, and the experts.
pub const Routed = struct {
    rows32: u64,
    /// The same rows as the bf16 they are held in (the fp32 rows' values widened), which a round reads instead.
    rows16: u64 = 0,
    experts: Experts,
    top_k: usize,
    /// The router's rows, E + 1: the model's expert count, whatever share of the experts this rank holds.
    rows: usize,
    /// A rank's expert ids (int32, E + 1): each id's place among its own, -1 for another rank's; zero on one rank.
    remap: u64 = 0,
    /// Plan the rows' own pairs, not a power-of-two bucket's (no graph replays the launches at other row counts).
    exact: bool = false,

    /// Routed experts, the shared one not counted.
    pub fn count(r: Routed) usize {
        return r.rows - 1;
    }
};

/// experts.py: the decode tile's most rows, the GEMM tile's rows and where it starts, items' pair cap.
const LANE_ROWS = 8;
const BLOCK_ROWS = 128;
const BLOCK_FROM = 64;
const TILE = 16;

/// MoEBuffers' size for `rows` rows: the next power of two from 16.
pub fn bucket(rows: usize) usize {
    const bits = if (rows <= 1) 0 else std.math.log2_int_ceil(usize, rows);
    return @as(usize, 1) << @intCast(@max(4, bits));
}

/// Plan rows for `rows` real rows: exact on explicit exact plans or RDNA3.5 lane verify rounds, else bucket(rows).
pub fn planRows(o: Ops, exact: bool, rows: usize) usize {
    return if (exact or (o.window and o.l.affine.caps.generation == .rdna3_5)) rows else bucket(rows);
}

/// The items a compacted plan of `pairs` over `experts` fills at `tile` rows an item: a launch covers these of `cap`.
pub fn live(pairs: usize, experts: usize, tile: usize, cap: usize) usize {
    return @min(cap, maxItems(pairs, experts, tile));
}

/// max_items(pairs, experts, min(TILE, LANE_ROWS)): an item a used expert plus one a tile of pairs past its first.
pub fn capacity(pairs: usize, experts: usize) usize {
    return maxItems(pairs, experts, @min(TILE, LANE_ROWS));
}

/// The most items a plan of `pairs` over `experts` fills with `tile` rows an item.
fn maxItems(pairs: usize, experts: usize, tile: usize) usize {
    return @min(pairs, experts) + pairs / @max(tile, 1);
}

/// The fewest rows a prompt pass cuts at the GEMM tile on this build's card: its tuning table's, else BLOCK_FROM.
pub const card_prompt_from: usize = tuning.promptBlockFrom(kernels.arch) orelse BLOCK_FROM;

/// tile_for: the decode tile below the GEMM tile's start, the GEMM tile from there; a lane round keeps the decode tile.
pub fn tileFor(o: Ops, rows: usize) usize {
    return tileOf(rows, o.window, o.prefill, card_prompt_from);
}

/// tile_for's rule on its own, for a fixture that plans as serving does: a prompt pass's tile starts at `prompt_from`.
pub fn tileOf(rows: usize, window: bool, prefill: bool, prompt_from: usize) usize {
    // decode and the MTP draft head keep BLOCK_FROM: a card's start is gated on the prompt pass
    const from = if (prefill) prompt_from else BLOCK_FROM;
    return if (rows < from or window) LANE_ROWS else BLOCK_ROWS;
}

/// The stacked shared expert's tile: it holds every row, so a prompt pass never cuts it below the GEMM tile.
pub fn sharedTileFor(o: Ops, rows: usize) usize {
    return sharedTileOf(rows, o.window, o.prefill);
}

/// sharedTileFor's rule on its own, for a fixture that plans as serving does.
pub fn sharedTileOf(rows: usize, window: bool, prefill: bool) usize {
    // decode and lane rounds keep tile_for's: their launches take m as the most rows an item holds
    return if (prefill and !window) BLOCK_ROWS else tileOf(rows, window, prefill, BLOCK_FROM);
}

/// The routed launches' m before the rows cap it: the most rows a plan's item holds, the shared one's where it stacks.
pub fn itemRowsFor(o: Ops, rows: usize, shared: bool) usize {
    return itemRowsOf(rows, o.window, o.prefill, shared, card_prompt_from);
}

/// itemRowsFor's rule on its own, for a fixture that plans as serving does.
pub fn itemRowsOf(rows: usize, window: bool, prefill: bool, shared: bool, prompt_from: usize) usize {
    const tile = tileOf(rows, window, prefill, prompt_from);
    return if (shared) @max(tile, sharedTileOf(rows, window, prefill)) else tile;
}

/// The average rows an expert of `experts` takes of `rows` tokens' `top_k` routed slots, rounded up; 0 without experts.
pub fn expertRows(rows: usize, top_k: usize, experts: usize) u32 {
    if (experts == 0) return 0;
    return @intCast((rows * top_k + experts - 1) / experts);
}

/// Routed experts dropped by opt-in CASE pruning for this call (0 = exact default path).
fn activeDrop(o: Ops, r: Routed) usize {
    if (r.remap != 0 or r.top_k < 2 or r.top_k > 31 or r.count() > 1024 or r.top_k > r.count()) return 0;
    return @min(o.l.moe_prune.dropFor(o.prefill), r.top_k - 1);
}

/// `x` (rows, D) to (rows, D) in its dtype: the top-k experts plus the shared one; a tp rank returns its fp32 share.
pub fn run(o: Ops, kind: Kind, r: Routed, x: Tensor, rows: usize, prefill: bool) ops.Error!Tensor {
    _ = prefill; // the affine experts' arithmetic does not depend on it (the plan's tiles come from `o`)
    const ex = r.experts;
    if (ex.exl3) |stacks| return @import("moe_exl3.zig").run(o, kind, r, stacks, x, rows);
    const drop = activeDrop(o, r);
    const keep_k = r.top_k - drop;
    const slots = keep_k + 1;
    const size = planRows(o, r.exact, rows);
    const pairs = rows * slots;
    const cap = capacity(size * slots, r.rows);
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, size * slots);
    const wts = try o.arena.of(f32, size * slots);
    const items = try o.arena.of(i32, cap * 3);
    const members = try o.arena.of(i32, size * slots);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, ex.dims, r.rows);
    const count: usize = cap;
    var tile: usize = undefined;
    if (r.remap != 0) {
        if (ex.tfq6 != null) return error.BadShape;
        // every rank picks the same pairs, runs the ones it holds (the others group under an id past its experts)
        try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
        if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, r.top_k);
        const local = try o.arena.of(i32, size * slots);
        try o.moeLocalize(pick, r.remap, local, pairs, ex.count);
        tile = tileFor(o, rows);
        // a rank's local ids don't name the shared expert: every expert keeps the routed tile
        try o.moeRoute(local, pairs, r.rows, tile, null, tile, members, items, cap);
        try o.moeForeignItems(items, cap, ex.count);
        const expert_rows = expertRows(rows, r.top_k, r.count());
        const n = live(pairs, r.rows, @min(tile, rows), count);
        const both = try o.projectRouted(x, ex.fused, items, count, members, pairs, slots, @min(tile, rows), expert_rows, n);
        const act = try o.arena.take(pairs * ex.width * kind.size());
        const act_t: Tensor = .{ .ptr = act, .kind = kind };
        try o.moeAct(both, act_t, pairs, ex.width, ex.limit);
        const y = try o.projectRouted(act_t, ex.down, items, count, members, pairs, 1, @min(tile, rows), expert_rows, n);
        // the shared pair's id is another rank's here: its row reads zero, and rank 0 adds its own gate's branch
        const share = try o.arena.of(f32, rows * ex.dims);
        if (ex.shared) |sh| {
            const s = try sharedRun(o, sh, x, rows, kind, ex.limit);
            // another rank's pairs read zero in the combine itself
            try o.moeCombineGate(y, wts, s, .{ .ptr = share, .kind = .f32 }, rows, slots, ex.dims, local, ex.count);
            return .{ .ptr = share, .kind = .f32 };
        }
        try o.moeZeroForeign(y, local, ex.count, pairs, ex.dims);
        try o.moeCombine(y, wts, .{ .ptr = share, .kind = .f32 }, rows, slots, ex.dims);
        return .{ .ptr = share, .kind = .f32 };
    }
    const p = try expertParts(o, kind, r, x, rows, logits, pick, wts, items, members, cap, drop, keep_k);
    const out = try o.arena.take(rows * ex.dims * kind.size());
    if (ex.shared) |sh| {
        const s = try sharedRun(o, sh, x, rows, kind, ex.limit);
        try o.moeCombineGate(p.y, wts, s, .{ .ptr = out, .kind = kind }, rows, slots, ex.dims, 0, 0);
        return .{ .ptr = out, .kind = kind };
    }
    try o.moeCombine(p.y, wts, .{ .ptr = out, .kind = kind }, rows, slots, ex.dims);
    return .{ .ptr = out, .kind = kind };
}

/// down(silu(gate) * up) of `x`'s rows at the shared expert's own widths: (rows, dims) fp32, as the combine reads it.
fn sharedRun(o: Ops, sh: Shared, x: Tensor, rows: usize, kind: Kind, limit: f32) ops.Error!u64 {
    const width = sh.gate_up.n / 2;
    const both = try o.project(x, sh.gate_up, rows, true);
    const act: Tensor = .{ .ptr = try o.arena.take(rows * width * kind.size()), .kind = kind };
    try o.moeAct(both.ptr, act, rows, width, limit);
    return (try o.project(act, sh.down, rows, true)).ptr;
}

/// The routed slots and weights before the sum: one rank, and only where the shared expert stacks in `y`.
pub const Parts = struct { y: u64, wts: u64, slots: usize };

pub fn parts(o: Ops, kind: Kind, r: Routed, x: Tensor, rows: usize) ops.Error!Parts {
    std.debug.assert(r.experts.shared == null);
    if (r.experts.exl3 != null) return error.BadShape; // EXL3 stacks combine in moe_exl3.run alone
    const drop = activeDrop(o, r);
    const keep_k = r.top_k - drop;
    const slots = keep_k + 1;
    const size = planRows(o, r.exact, rows);
    const cap = capacity(size * slots, r.rows);
    const logits = try o.arena.of(f32, rows * r.rows);
    const pick = try o.arena.of(i32, size * slots);
    const wts = try o.arena.of(f32, size * slots);
    const items = try o.arena.of(i32, cap * 3);
    const members = try o.arena.of(i32, size * slots);
    try o.moeRouterRows(x, r.rows32, r.rows16, logits, rows, r.experts.dims, r.rows);
    const p = try expertParts(o, kind, r, x, rows, logits, pick, wts, items, members, cap, drop, keep_k);
    return .{ .y = p.y, .wts = wts, .slots = slots };
}

/// Byte size reserved for TFQ6 MoE intermediate activations (BF16 below wmma_min_rows, fused A8+scales from it).
fn tfq6ActAllocBytes(rows: usize, slots: usize, width: usize, fused: bool) ops.Error!usize {
    const pairs = std.math.mul(usize, rows, slots) catch return error.BadShape;
    if (!fused) {
        const elems = std.math.mul(usize, pairs, width) catch return error.BadShape;
        return std.math.mul(usize, elems, 2) catch return error.BadShape;
    }
    const dn_bytes = tfq6.fusedDownScratchBytes(pairs, width) orelse return error.BadShape;
    // Keep scratch arena usage monotonic for all rows >= 1 by flooring against rows = wmma_min_rows - 1.
    const floor_pairs = std.math.mul(usize, tfq6.wmma_min_rows - 1, slots) catch return error.BadShape;
    const floor_elems = std.math.mul(usize, floor_pairs, width) catch return error.BadShape;
    const bf16_act_floor = std.math.mul(usize, floor_elems, 2) catch return error.BadShape;
    return @max(dn_bytes, bf16_act_floor);
}

/// Select, plan, gate and up, the activation and down: the rows' slots before the combine.
fn expertParts(o: Ops, kind: Kind, r: Routed, x: Tensor, rows: usize, logits: u64, pick: u64, wts: u64, items: u64, members: u64, cap: usize, drop: usize, keep_k: usize) ops.Error!struct { y: u64 } {
    const ex = r.experts;
    const slots = keep_k + 1;
    const pairs = rows * slots;
    var count: usize = cap;
    var tile: usize = undefined;
    // the tile the plan cuts the routed experts at: what bounds the items it fills
    var cut: usize = 1;
    if (rows == 1) {
        if (drop != 0) {
            try o.moeSelectPruned(logits, pick, wts, .{ .items = items, .members = members }, cap, 1, r.count(), r.top_k, keep_k);
        } else {
            try o.moeSelect(logits, pick, wts, .{ .items = items, .members = members }, cap, 1, r.count(), r.top_k);
        }
        if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, keep_k);
        tile = 1;
        count = slots;
    } else {
        tile = tileFor(o, rows);
        cut = tile;
        // the stacked shared expert is the last id; beside the stack its items are zeroed below, so it keeps the tile
        const shared: ?usize = if (ex.shared == null) r.count() else null;
        const sh_tile = sharedTileFor(o, rows);
        if (drop == 0 and o.l.fuse and o.route_tap == null and rows <= 64 and r.count() <= 256 and r.top_k <= 8) {
            try o.l.tf_moe_select_route(
                @ptrFromInt(logits),
                @ptrFromInt(pick),
                @ptrFromInt(wts),
                @ptrFromInt(members),
                @ptrFromInt(items),
                @intCast(cap),
                @intCast(rows),
                @intCast(r.count()),
                @intCast(r.top_k),
                @intCast(tile),
                if (shared) |sh| @intCast(sh) else -1,
                @intCast(sh_tile),
                o.stream,
            );
        } else {
            if (drop != 0) {
                try o.moeSelectPruned(logits, pick, wts, null, 0, rows, r.count(), r.top_k, keep_k);
            } else {
                try o.moeSelect(logits, pick, wts, null, 0, rows, r.count(), r.top_k);
            }
            if (o.route_tap) |tap| try tap.record(tap.ctx, pick, rows, slots, keep_k);
            try o.moeRoute(pick, pairs, r.rows, tile, shared, sh_tile, members, items, cap);
        }
        // the launches' m: the most rows an item holds, the shared expert's whole item in a prompt pass
        tile = itemRowsFor(o, rows, shared != null);
    }
    // beside the stack the shared pair's id is the stack's first id past its experts: zero its item, never read its row
    if (ex.shared != null) try o.moeForeignItems(items, count, ex.count);
    const expert_rows = expertRows(rows, keep_k, r.count());
    // the gate and up's activation is the launch's epilogue when the tile takes the shape
    const n = live(pairs, r.rows, @min(cut, rows), count);
    if (ex.tfq6) |layer| {
        if (kind != .bf16 or x.kind != .bf16 or ex.shared != null) return error.BadShape;
        if (layer.dims != ex.dims or layer.inter != ex.width) return error.BadShape;
        const fused = tfq6.useWmmaFused(o.l.tfq6, layer, rows);
        const act_alloc = try tfq6ActAllocBytes(rows, slots, ex.width, fused);
        if (fused) {
            const dn_base = try o.arena.take(act_alloc);
            const y_elems = std.math.mul(usize, pairs, ex.dims) catch return error.BadShape;
            const y_bytes = std.math.mul(usize, y_elems, @sizeOf(f32)) catch return error.BadShape;
            const y = try o.arena.of(f32, y_elems);
            const gu_sc = tfq6.fusedGuScratch(y, y_bytes, pairs, ex.dims) orelse return error.BadShape;
            const dn_sc = tfq6.fusedDownScratch(dn_base, pairs, ex.width) orelse return error.BadShape;
            try tfq6.moePrepGuA8(o.l.r, o.l.tfq6, layer, x.ptr, items, members, gu_sc, n, @intCast(slots), @intCast(ex.dims), .{ .in_f32 = false }, o.stream);
            try tfq6.moeGuA8WmmaFused(o.l.r, o.l.tfq6, layer, gu_sc, items, dn_sc, n, .swiglu_plain, 0, 0, .{ .out_f32 = false }, o.stream);
            try tfq6.moeDownA8WmmaFused(o.l.r, o.l.tfq6, layer, dn_sc, items, members, y, n, .{ .out_f32 = true }, o.stream);
            return .{ .y = y };
        }
        const act_buf = try o.arena.take(act_alloc);
        const y = try o.arena.of(f32, pairs * ex.dims);
        try tfq6.moeGuWith(o.l.r, tfq6.selectGuFor(o.l.tfq6, layer, rows), layer, x.ptr, items, members, act_buf, n, @intCast(slots), @intCast(ex.dims), .swiglu_plain, 0, 0, .{ .in_f32 = false, .out_f32 = false }, o.stream);
        try tfq6.moeDownWith(o.l.r, tfq6.selectDownFor(o.l.tfq6, layer, rows), layer, act_buf, items, members, y, n, .{ .in_f32 = false, .out_f32 = true }, o.stream);
        return .{ .y = y };
    }
    const act_t: Tensor = if (try o.projectRoutedAct(x, ex.fused, items, count, members, pairs, slots, @min(tile, rows), ex.limit)) |t| t else blk: {
        const both = try o.projectRouted(x, ex.fused, items, count, members, pairs, slots, @min(tile, rows), expert_rows, n);
        const act = try o.arena.take(pairs * ex.width * kind.size());
        const t: Tensor = .{ .ptr = act, .kind = kind };
        try o.moeAct(both, t, pairs, ex.width, ex.limit);
        break :blk t;
    };
    const y = try o.projectRouted(act_t, ex.down, items, count, members, pairs, 1, @min(tile, rows), expert_rows, n);
    return .{ .y = y };
}

test "buffer sizes follow moe.run and max_items" {
    try std.testing.expectEqual(@as(usize, 16), bucket(1));
    try std.testing.expectEqual(@as(usize, 16), bucket(16));
    try std.testing.expectEqual(@as(usize, 32), bucket(17));
    try std.testing.expectEqual(@as(usize, 2048), bucket(2048));
    try std.testing.expectEqual(@as(usize, 129 + 16 * 9 / 8), capacity(16 * 9, 129));
}

test "the routed products take the decode tile below 64 rows and in a lane round, the GEMM tile from 64 rows" {
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = undefined, .arena = undefined };
    var round = o;
    round.window = true;
    try std.testing.expectEqual(@as(usize, LANE_ROWS), tileFor(o, 1));
    try std.testing.expectEqual(@as(usize, LANE_ROWS), tileFor(o, BLOCK_FROM - 1));
    try std.testing.expectEqual(@as(usize, BLOCK_ROWS), tileFor(o, BLOCK_FROM));
    try std.testing.expectEqual(@as(usize, BLOCK_ROWS), tileFor(o, 2048));
    try std.testing.expectEqual(@as(usize, LANE_ROWS), tileFor(round, BLOCK_FROM));
    try std.testing.expectEqual(@as(usize, LANE_ROWS), tileFor(round, 2048));
}

test "planRows keeps RDNA3.5 lane rounds exact while leaving non-RDNA3.5 and non-window launches bucketed" {
    const Caps = @import("caps.zig").Caps;
    const Launcher = @import("launches.zig").Launcher;
    for ([_][]const u8{ "gfx1030", "gfx1100", "gfx1151", "gfx1201" }) |name| {
        var l: Launcher = undefined;
        l.affine.caps = Caps.of(name).?;
        const prefill: Ops = .{ .l = &l, .bf16 = true, .stream = undefined, .arena = undefined, .window = false };
        var window = prefill;
        window.window = true;
        try std.testing.expectEqual(@as(usize, 16), planRows(prefill, false, 3));
        try std.testing.expectEqual(@as(usize, 3), planRows(prefill, true, 3));
        const want: usize = if (l.affine.caps.generation == .rdna3_5) 3 else 16;
        try std.testing.expectEqual(want, planRows(window, false, 3));
        try std.testing.expectEqual(@as(usize, 3), planRows(window, true, 3));
    }
}

test "the shared expert takes the GEMM tile in a prompt pass at any row count, the routed tile in decode and lane rounds" {
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = undefined, .arena = undefined };
    var prompt = o;
    prompt.prefill = true;
    var round = o;
    round.window = true;
    for ([_]usize{ 2, 33, BLOCK_FROM - 1, BLOCK_FROM, 2048 }) |rows| {
        try std.testing.expectEqual(@as(usize, BLOCK_ROWS), sharedTileFor(prompt, rows));
        // on a card that starts the GEMM tile at 64 the routed experts keep tile_for's in the same prompt pass
        try std.testing.expectEqual(tileFor(o, rows), tileOf(rows, false, true, BLOCK_FROM));
        try std.testing.expectEqual(tileFor(o, rows), sharedTileFor(o, rows));
        try std.testing.expectEqual(@as(usize, LANE_ROWS), sharedTileFor(round, rows));
        // the launches' m holds the plan's largest item: the shared one only where it stacks in a prompt pass
        try std.testing.expectEqual(@as(usize, BLOCK_ROWS), itemRowsFor(prompt, rows, true));
        try std.testing.expectEqual(tileFor(prompt, rows), itemRowsFor(prompt, rows, false));
        try std.testing.expectEqual(tileFor(o, rows), itemRowsFor(o, rows, true));
        try std.testing.expectEqual(@as(usize, LANE_ROWS), itemRowsFor(round, rows, true));
        try std.testing.expectEqual(tileOf(rows, false, true, BLOCK_FROM), itemRowsOf(rows, false, true, false, BLOCK_FROM));
    }
}

test "a card's start moves a prompt pass's GEMM tile to 33 rows; decode, lane rounds and the MTP draft head keep 64" {
    // decode and the MTP draft head run with neither switch, a lane round with `window`
    const o: Ops = .{ .l = undefined, .bf16 = true, .stream = undefined, .arena = undefined };
    var round = o;
    round.window = true;
    for ([_]usize{ 2, 9, 32, 33, 40, 56, 63, 64, 65, 128 }) |rows| {
        const gemm_at_33: usize = if (rows >= 33) BLOCK_ROWS else LANE_ROWS;
        const gemm_at_64: usize = if (rows >= BLOCK_FROM) BLOCK_ROWS else LANE_ROWS;
        // a prompt pass on a card that starts at 33, and on one left at 64
        try std.testing.expectEqual(gemm_at_33, tileOf(rows, false, true, 33));
        try std.testing.expectEqual(gemm_at_64, tileOf(rows, false, true, BLOCK_FROM));
        // whatever the card: decode and the draft head at 64, a lane round at the decode tile
        try std.testing.expectEqual(gemm_at_64, tileOf(rows, false, false, 33));
        try std.testing.expectEqual(gemm_at_64, tileFor(o, rows));
        try std.testing.expectEqual(@as(usize, LANE_ROWS), tileOf(rows, true, true, 33));
        try std.testing.expectEqual(@as(usize, LANE_ROWS), tileFor(round, rows));
        // the launches' m follows: the routed tile, or the shared expert's whole item where it stacks in a prompt
        try std.testing.expectEqual(gemm_at_33, itemRowsOf(rows, false, true, false, 33));
        try std.testing.expectEqual(@as(usize, BLOCK_ROWS), itemRowsOf(rows, false, true, true, 33));
        try std.testing.expectEqual(gemm_at_64, itemRowsOf(rows, false, false, true, 33));
        try std.testing.expectEqual(@as(usize, LANE_ROWS), itemRowsOf(rows, true, true, true, 33));
    }
}

test "live covers every item a route of any expert counts can fill" {
    var rng = std.Random.DefaultPrng.init(0x11FE);
    const r = rng.random();
    var counts: [64]usize = undefined;
    for (0..2000) |_| {
        const experts = 1 + r.uintLessThan(usize, counts.len);
        const tile = 1 + r.uintLessThan(usize, 32);
        // a skewed spread: most pairs on a few experts, as a router's are
        var pairs: usize = 0;
        for (counts[0..experts]) |*c| {
            c.* = if (r.boolean()) 0 else r.uintLessThan(usize, 1 + r.uintLessThan(usize, 200));
            pairs += c.*;
        }
        var filled: usize = 0; // tf_moe_route: an item a tile of each used expert's pairs
        for (counts[0..experts]) |c| filled += std.math.divCeil(usize, c, tile) catch unreachable;
        const cap = filled + r.uintLessThan(usize, 8);
        try std.testing.expect(filled <= live(pairs, experts, tile, cap));
        try std.testing.expect(live(pairs, experts, tile, cap) <= cap);
    }
}

test "tfq6ActAllocBytes stays monotonically non-decreasing across rows 1..64" {
    const Case = struct { slots: usize, dims: usize, width: usize };
    for ([_]Case{
        .{ .slots = 9, .dims = 2048, .width = 512 },
        .{ .slots = 9, .dims = 4096, .width = 1024 },
        .{ .slots = 5, .dims = 128, .width = 128 },
        .{ .slots = 17, .dims = 2048, .width = 2048 },
    }) |c| {
        var prev_act: usize = 0;
        var prev_total: usize = 0;
        for (1..65) |rows| {
            const fused = rows >= tfq6.wmma_min_rows;
            const act = try tfq6ActAllocBytes(rows, c.slots, c.width, fused);
            const y_bytes = rows * c.slots * c.dims * @sizeOf(f32);
            const total = act + y_bytes;
            try std.testing.expect(act >= prev_act);
            try std.testing.expect(total >= prev_total);
            if (fused) {
                const need = tfq6.fusedDownScratchBytes(rows * c.slots, c.width).?;
                try std.testing.expect(act >= need);
            }
            prev_act = act;
            prev_total = total;
        }
    }
}

test "activeDrop stays off by default, honors decode-only modes, and guards unsupported shapes" {
    const Launcher = @import("launches.zig").Launcher;
    var l: Launcher = undefined;
    l.moe_prune = .off;
    const base_r: Routed = .{ .rows32 = 0, .experts = undefined, .top_k = 8, .rows = 206 };
    const dec: Ops = .{ .l = &l, .bf16 = true, .stream = undefined, .arena = undefined, .prefill = false };
    const pf: Ops = .{ .l = &l, .bf16 = true, .stream = undefined, .arena = undefined, .prefill = true };
    try std.testing.expectEqual(@as(usize, 0), activeDrop(dec, base_r));
    try std.testing.expectEqual(@as(usize, 0), activeDrop(pf, base_r));
    l.moe_prune = .case3;
    try std.testing.expectEqual(@as(usize, 3), activeDrop(dec, base_r));
    try std.testing.expectEqual(@as(usize, 3), activeDrop(pf, base_r));
    l.moe_prune = .case3_dec;
    try std.testing.expectEqual(@as(usize, 3), activeDrop(dec, base_r));
    try std.testing.expectEqual(@as(usize, 0), activeDrop(pf, base_r));
    var small = base_r;
    small.top_k = 2;
    try std.testing.expectEqual(@as(usize, 1), activeDrop(dec, small));
    var tp = base_r;
    tp.remap = 1;
    try std.testing.expectEqual(@as(usize, 0), activeDrop(dec, tp));
    var big = base_r;
    big.rows = 1026;
    try std.testing.expectEqual(@as(usize, 0), activeDrop(dec, big));
}
