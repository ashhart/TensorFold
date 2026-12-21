//! What each rank must hold under a plan (weights by kind, KV and state, activations, drafter) vs its GPU's limit.
const std = @import("std");
const node = @import("node.zig");
const checkpoint = @import("checkpoint.zig");
const model = @import("model.zig");
const roles = @import("roles.zig");
const plan_mod = @import("plan.zig");
const swa_budget = @import("swa_budget.zig");

const Plan = plan_mod.Plan;
const mib: u64 = 1 << 20;

pub const Category = enum { attention, shared, dense, latent, router, experts, embed, head, norms, vision, draft, other };

pub fn category(r: roles.Role) Category {
    return switch (r) {
        .attn_col, .attn_row, .attn_rep => .attention,
        .shared_col, .shared_row => .shared,
        .dense_col, .dense_row => .dense,
        .latent_in, .latent_out, .latent_norm => .latent,
        .router => .router,
        .expert => .experts,
        .embed => .embed,
        .head => .head,
        .norm, .final_norm => .norms,
        .vision => .vision,
        .draft => .draft,
        .other => .other,
    };
}

pub const Need = struct {
    weights: [@typeInfo(Category).@"enum".field_names.len]u64 = @splat(0),
    kv: u64 = 0,
    state: u64 = 0,
    activations: u64 = 0,
    drafter: u64 = 0,

    pub fn of(n: *const Need, c: Category) u64 {
        return n.weights[@backingInt(c)];
    }

    pub fn weightBytes(n: *const Need) u64 {
        var sum: u64 = 0;
        for (n.weights) |w| sum +|= w;
        return sum;
    }

    pub fn total(n: *const Need) u64 {
        return n.weightBytes() +| n.kv +| n.state +| n.activations +| n.drafter;
    }
};

fn baseNeeds(a: std.mem.Allocator, p: *const Plan, c: checkpoint.Checkpoint, s: *const model.Shape) ![]Need {
    const out = try a.alloc(Need, p.ranks());
    @memset(out, .{});
    for (c.tensors, 0..) |t, i| {
        const mtp = if (t.class.layer) |l| l >= s.layers else false;
        const cat = @backingInt(if (mtp) Category.draft else category(t.class.role));
        for (out, 0..) |*n, r| n.weights[cat] +|= p.bytesOn(t, i, @intCast(r));
    }
    for (out, 0..) |*n, r| n.activations = buffers(p, s, @intCast(r));
    const o = p.opts;
    out[0].drafter = o.drafter_bytes;
    if (o.drafter_bytes > 0 and o.drafter_head) {
        for (c.tensors, 0..) |t, i| if (t.class.role == .head) {
            out[0].drafter +|= t.bytes -| p.bytesOn(t, i, 0);
        };
    }
    return out;
}

/// Every rank's need: weights, caches for `streams` x `context`, and buffers for a round of rows plus a prompt chunk.
pub fn needs(a: std.mem.Allocator, p: *const Plan, c: checkpoint.Checkpoint, s: *const model.Shape) ![]Need {
    const out = try baseNeeds(a, p, c, s);
    for (out, 0..) |*n, r| {
        const held = caches(p, s, @intCast(r));
        n.kv = held.kv;
        n.state = held.state;
    }
    return out;
}

/// Rank `r`'s caches: MLA latent and indexer keys (all streams' by heads, its own by streams), GQA and linear by heads.
pub fn caches(p: *const Plan, s: *const model.Shape, r: u32) struct { kv: u64, state: u64 } {
    const o = p.opts;
    const st = p.stages[p.stageOfRank(r)];
    const mine = st.slices[r - st.first];
    const held: u64 = if (o.mla == .streams)
        std.math.divCeil(u64, o.streams, st.tensor) catch unreachable
    else
        o.streams;
    var kv: u64 = 0;
    var state: u64 = 0;
    for (st.layers.begin..st.layers.end) |l| {
        const layer: u32 = @intCast(l);
        switch (s.kind(layer)) {
            .mla => kv += (s.kvPerToken(layer) + s.indexPerToken(layer)) * o.context * held,
            .gqa => kv += plan_mod.share(s.kvPerToken(layer) * o.context * o.streams, mine, o.slices),
            .linear => state += plan_mod.share(s.statePerStream(layer) * (o.streams + o.rows), mine, o.slices),
        }
    }
    return .{ .kv = kv, .state = state };
}

/// Exact hybrid/SWA/recurrent cache reservation for rank `r` charging SWA layers min(ctx, window + chunk - 1).
pub fn exactCaches(p: *const Plan, s: *const model.Shape, r: u32, swa: swa_budget.SwaConfig) swa_budget.Breakdown {
    const o = p.opts;
    const st = p.stages[p.stageOfRank(r)];
    const mine = st.slices[r - st.first];
    const held: u64 = if (o.mla == .streams)
        std.math.divCeil(u64, o.streams, st.tensor) catch unreachable
    else
        o.streams;
    var out: swa_budget.Breakdown = .{};
    for (st.layers.begin..st.layers.end) |l| {
        const layer: u32 = @intCast(l);
        const spec = swa_budget.specFromShape(s, layer, swa);
        const raw = swa_budget.reserveLayer(spec, o.context, o.chunk, o.streams, held, o.streams +| o.rows);
        switch (spec.kind) {
            .mla => {
                out.mla_kv +|= raw.kv_bytes;
                out.naive_full_kv +|= raw.kv_bytes;
            },
            .full_attn => {
                const share_kv = plan_mod.share(raw.kv_bytes, mine, o.slices);
                out.full_kv +|= share_kv;
                out.naive_full_kv +|= share_kv;
            },
            .sliding_window => {
                const share_kv = plan_mod.share(raw.kv_bytes, mine, o.slices);
                const full_kv = plan_mod.share(spec.kv_bytes_per_tok *| o.context *| o.streams, mine, o.slices);
                out.swa_kv +|= share_kv;
                out.naive_full_kv +|= full_kv;
            },
            .recurrent => {
                out.recurrent_state +|= plan_mod.share(raw.state_bytes, mine, o.slices);
            },
        }
    }
    return out;
}

/// Every rank's memory need using exact SWA and hybrid recurrent KV sizing from `swa`.
pub fn needsExact(
    a: std.mem.Allocator,
    p: *const Plan,
    c: checkpoint.Checkpoint,
    s: *const model.Shape,
    swa: swa_budget.SwaConfig,
) ![]Need {
    const out = try baseNeeds(a, p, c, s);
    for (out, 0..) |*n, r| {
        const exact = exactCaches(p, s, @intCast(r), swa);
        n.kv = exact.totalKv();
        n.state = exact.recurrent_state;
    }
    return out;
}

/// Round buffers for decode rows plus a prompt chunk: activations, expert intermediates, the exchange windows, logits.
pub fn buffers(p: *const Plan, s: *const model.Shape, r: u32) u64 {
    const o = p.opts;
    const st = p.stages[p.stageOfRank(r)];
    const rows: u64 = @as(u64, o.rows) + @as(u64, o.chunk);
    const window = @as(u64, 2) *| @as(u64, st.tensor) *| rows *| s.hidden *| 4;
    const per_row = (s.hidden *| 16) +| (s.latent *| 16) +| (@as(u64, s.top_k) *| s.moe_inter *| 8 / st.tensor);
    var bytes = (rows *| per_row) +| window;
    if (r == 0) bytes +|= @as(u64, o.rows) *| s.vocab *| 4;
    return bytes;
}

pub const Fit = struct {
    rank: u32,
    need: u64,
    limit: u64,
    ok: bool,
    /// The iogpu.wired_limit_mb that would fit this rank, when a raise is needed.
    raise_mb: u64 = 0,
    /// A raise within physical memory less the OS floor can fit it.
    possible: bool = true,
};

pub fn fits(a: std.mem.Allocator, p: *const Plan, ns: []const Need) ![]Fit {
    const out = try a.alloc(Fit, ns.len);
    for (ns, p.nodes, 0..) |n, inv, r| {
        const with_margin = @addWithOverflow(n.total(), p.opts.margin);
        const need = if (with_margin[1] != 0) std.math.maxInt(u64) else with_margin[0];
        const saturated = with_margin[1] != 0 or need == std.math.maxInt(u64);
        out[r] = .{
            .rank = @intCast(r),
            .need = need,
            .limit = inv.gpu_limit,
            .ok = !saturated and need <= inv.gpu_limit,
        };
        if (out[r].ok) continue;
        out[r].raise_mb = std.math.divCeil(u64, need, mib) catch std.math.maxInt(u64);
        const with_os = @addWithOverflow(need, p.opts.os_floor);
        out[r].possible = inv.backend == .metal and inv.unified and
            !saturated and with_os[1] == 0 and with_os[0] <= inv.memory;
    }
    return out;
}

pub fn allFit(fs: []const Fit) bool {
    for (fs) |f| if (!f.ok) return false;
    return true;
}

/// One line per rank that does not fit, naming the wired-limit raise the owner must make, or why none can help.
pub fn refusal(w: *std.Io.Writer, p: *const Plan, fs: []const Fit) !void {
    for (fs) |f| {
        if (f.ok) continue;
        const inv = p.nodes[f.rank];
        try w.print("refused: node {s} (rank {d}) needs {d:.1} GiB but its GPU may hold {d:.1} GiB", .{ inv.name.str(), f.rank, gb(f.need), gb(f.limit) });
        if (inv.wired_limit_mb == 0 and inv.backend == .metal) try w.writeAll(" (iogpu.wired_limit_mb=0, macOS's default)");
        if (f.possible) {
            try w.print(". The owner must raise it: sudo sysctl iogpu.wired_limit_mb={d} on {s} (it resets at reboot).\n", .{ f.raise_mb, inv.name.str() });
        } else {
            try w.print(". No wired-limit raise fits it ({d:.0} GiB physical, {d:.0} GiB kept for the OS): add nodes, or lower context or streams.\n", .{ gb(inv.memory), gb(p.opts.os_floor) });
        }
    }
}

pub fn gb(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(node.gib));
}

test "exactCaches applies min(ctx, window + prefill_chunk - 1) to SWA GQA layers while preserving full layers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: model.Shape = .{
        .family = "hybrid_swa",
        .hidden = 4096,
        .layers = 16,
        .vocab = 32000,
        .heads = 32,
        .kv_heads = 8,
        .head_dim = 128,
        .max_context = 32768,
    };
    @memset(s.kinds[0..16], .gqa);
    const inv = [_]node.Inventory{.{
        .id = 1,
        .name = .of("node-a"),
        .chip = .of("Apple M3 Ultra"),
        .memory = 256 * node.gib,
        .gpu_limit = 200 * node.gib,
        .bandwidth = 800_000_000_000,
    }};
    const c: checkpoint.Checkpoint = .{ .files = &.{}, .tensors = &.{} };
    const p = try plan_mod.plan(a, c, &s, &inv, .{ .context = 32768, .chunk = 512, .streams = 2 });
    const full_only = caches(&p, &s, 0);
    const swa = exactCaches(&p, &s, 0, .{ .window_size = 4096, .full_every = 4 });
    try std.testing.expectEqual(full_only.kv, swa.naive_full_kv);
    try std.testing.expect(swa.totalKv() < full_only.kv / 2);
    const kv_tok = s.kvPerToken(0);
    const want_full = 4 * kv_tok * 32768 * 2;
    const want_swa = 12 * kv_tok * 4607 * 2;
    try std.testing.expectEqual(want_full, swa.full_kv);
    try std.testing.expectEqual(want_swa, swa.swa_kv);
}

test "needsExact avoids legacy caches overflow at maxInt(u64) context in Debug and ReleaseSafe" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: model.Shape = .{
        .family = "gqa_extreme",
        .hidden = 64,
        .layers = 1,
        .vocab = 1024,
        .heads = 8,
        .kv_heads = 1,
        .head_dim = 1,
        .max_context = std.math.maxInt(u64),
    };
    s.kinds[0] = .gqa;
    try std.testing.expectEqual(@as(u64, 4), s.kvPerToken(0));
    const inv = [_]node.Inventory{.{
        .id = 1,
        .name = .of("node-a"),
        .chip = .of("Apple M3 Ultra"),
        .memory = 256 * node.gib,
        .gpu_limit = 200 * node.gib,
        .bandwidth = 800_000_000_000,
    }};
    const c: checkpoint.Checkpoint = .{ .files = &.{}, .tensors = &.{} };
    const p = try plan_mod.plan(a, c, &s, &inv, .{
        .context = std.math.maxInt(u64),
        .chunk = 512,
        .streams = 1,
        .slices = 1,
    });
    const sat = try needsExact(a, &p, c, &s, .{});
    try std.testing.expectEqual(std.math.maxInt(u64), sat[0].kv);
    try std.testing.expectEqual(std.math.maxInt(u64), sat[0].total());

    const bounded = try needsExact(a, &p, c, &s, .{ .window_size = 4096, .full_every = 2 });
    try std.testing.expectEqual(@as(u64, 4 * 4607), bounded[0].kv);
}

test "saturated needsExact refuses admission through Need.total and fits across Debug, ReleaseSafe, and ReleaseFast" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s: model.Shape = .{
        .family = "gqa_extreme_fit",
        .hidden = 64,
        .layers = 1,
        .vocab = 1024,
        .heads = 8,
        .kv_heads = 1,
        .head_dim = 1,
        .max_context = std.math.maxInt(u64),
    };
    s.kinds[0] = .gqa;
    const inv = [_]node.Inventory{.{
        .id = 1,
        .name = .of("node-a"),
        .chip = .of("Apple M3 Ultra"),
        .backend = .metal,
        .unified = true,
        .memory = 192 * node.gib,
        .gpu_limit = 128 * node.gib,
        .bandwidth = 800_000_000_000,
    }};
    const c: checkpoint.Checkpoint = .{ .files = &.{}, .tensors = &.{} };
    const p = try plan_mod.plan(a, c, &s, &inv, .{
        .context = std.math.maxInt(u64),
        .chunk = 512,
        .streams = 1,
        .slices = 1,
        .margin = 4 * node.gib,
        .os_floor = 16 * node.gib,
    });
    const sat = try needsExact(a, &p, c, &s, .{});
    try std.testing.expectEqual(std.math.maxInt(u64), sat[0].kv);
    try std.testing.expectEqual(std.math.maxInt(u64), sat[0].total());

    const fs = try fits(a, &p, sat);
    try std.testing.expectEqual(@as(usize, 1), fs.len);
    try std.testing.expectEqual(std.math.maxInt(u64), fs[0].need);
    try std.testing.expect(!fs[0].ok);
    try std.testing.expect(!fs[0].possible);
    try std.testing.expect(!allFit(fs));

    // Near-max total where os_floor addition overflows must still mark raise impossible.
    const near_max = [_]Need{.{ .kv = std.math.maxInt(u64) - 8 * node.gib }};
    const fs_os = try fits(a, &p, &near_max);
    try std.testing.expect(!fs_os[0].ok);
    try std.testing.expect(!fs_os[0].possible);

    // Refusal formatting consumes the saturated Fit cleanly without panicking.
    var msg: std.Io.Writer.Allocating = .init(a);
    try refusal(&msg.writer, &p, fs);
    try std.testing.expect(std.mem.indexOf(u8, msg.written(), "No wired-limit raise fits it") != null);

    // Bounded SWA on the same plan still admits normally.
    const bounded = try needsExact(a, &p, c, &s, .{ .window_size = 4096, .full_every = 2 });
    const fs_ok = try fits(a, &p, bounded);
    try std.testing.expect(fs_ok[0].ok);
    try std.testing.expect(allFit(fs_ok));
}
