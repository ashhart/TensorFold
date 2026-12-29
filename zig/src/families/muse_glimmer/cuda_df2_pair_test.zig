//! Shared DFlash-2 passes on the host emulator against the stock drafter: bits, stream isolation, replays, room.
const std = @import("std");
const cuda = @import("cuda");
const df2 = @import("cuda_dflash2.zig");
const pair = @import("cuda_df2_pair.zig");
const fake = @import("cuda_df2_pair_fake_test.zig");
const native = @import("cuda_native.zig");
const t = std.testing;

pub const slots = 3;
pub const ring = 64;
const B = pair.block;
pub const D = B - 1;
pub const c: df2.DConfig = .{ .layers = 2, .hidden = 64, .intermediate = 128, .n_heads = 2, .n_kv = 1, .vocab = 512, .sliding_window = 32, .mask_token_id = 500, .ntaps = 1, .quant = .modelopt_nvfp4 };
pub const chunk = 40;
const Drafts = pair.Drafts;

/// The assistant's fixed tables as every rig sees them: the emulator only hashes these addresses.
fn weight(id: u64, n: u32, k: u32) cuda.qmmf.Weight {
    return cuda.nvfp4.weight(id << 20, (id << 20) + 1, @floatFromInt(id), n, k);
}

/// One real Drafter over emulated kernels, with stock scratch sizes and its own KV rings.
pub const Rig = struct {
    g: *fake.Gpu,
    dr: df2.Drafter,
    base_ops: @import("cuda_kernels.zig").Ops,
    nv_ops: @import("cuda_nvfp4.zig").Ops,
    lin: @import("cuda_linear.zig").LinearRunner,
    w: @import("cuda_weights.zig").Weights,
    layers: [c.layers]std.meta.Elem(@FieldType(df2.Drafter, "layers")),
    kc: [c.layers]u64,
    vc: [c.layers]u64,
    starts: [@typeInfo(@FieldType(pair.Pair, "sc")).@"struct".field_names.len]u64,

    pub fn buffer(r: *Rig, bytes: usize) !u64 {
        const b = try cuda.DeviceBuffer.alloc(&r.g.drv, bytes);
        try r.dr.buffers.append(t.allocator, b);
        return b.ptr;
    }

    pub fn open(g: *fake.Gpu, shares: bool) !*Rig {
        const r = try t.allocator.create(Rig);
        r.g = g;
        r.base_ops.rmsnorm = g.function(.norm);
        r.base_ops.swiglu = g.function(.swiglu);
        r.nv_ops.embed_fn = g.function(.embed);
        r.nv_ops.lane = .{ .mod = undefined, .fns = @splat(@splat(g.function(.lane))), .f32_fns = @splat(@splat(g.function(.lane_f32))), .reduce = undefined, .half = undefined, .many = @splat(g.function(.many)), .clusters = true };
        r.lin = .{ .gpa = t.allocator, .lt = &g.cublas.lib, .handle = try cuda.cublaslt.createHandle(&g.cublas.lib), .dtype = .bf16, .workspace = .{ .d = &g.drv, .ptr = 0x1000, .len = 4096, .borrowed = true } };
        r.w = .{ .gpa = t.allocator, .config = undefined, .nvfp4 = .{ .gpa = t.allocator, .embed = .{ .codes = 11 }, .lm_head = .{ .nvfp4 = weight(12, c.vocab, c.hidden) } } };
        const dr = &r.dr;
        dr.gpa = t.allocator;
        dr.d = &g.drv;
        dr.base_ops = &r.base_ops;
        dr.lin = &r.lin;
        dr.mats = .{ .q4_ops = undefined, .lin = &r.lin, .nv_ops = &r.nv_ops };
        dr.c = c;
        dr.slots = slots;
        dr.ring_size = ring;
        dr.max_ctx_rows = chunk;
        dr.out_mult = 1;
        dr.softcap = 0;
        dr.buffers = .empty;
        dr.draft_graphs = .{};
        dr.ctx_graphs = .{};
        dr.pair = null;
        const ops = .{ .{ "qk_norm_rope_kv", .ring }, .{ "conv_prep", .prep }, .{ "conv_finish_add", .finish }, .{ "attn", .attn }, .{ "softcap_topk_p1", .topk1 }, .{ "topk_p2", .topk2 }, .{ "walk", .walk }, .{ "tree_walk", .tree_walk } };
        inline for (ops) |o| @field(dr.df_ops, o[0]) = g.function(o[1]);
        dr.fc = .{ .nv = .{ .nvfp4 = weight(13, c.hidden, c.hidden) } };
        inline for (.{ "hidden_norm", "norm", "sel_proj", "pred_cb", "succ_cb" }, 20..) |f, id| @field(dr, f) = id;
        for (&r.layers, 0..) |*ly, li| {
            const id = 100 * (li + 1);
            inline for (.{ "in_norm", "post_norm", "q_norm", "k_norm", "aconv_proj", "aconv_base", "mconv_proj", "mconv_base" }, 0..) |f, i| @field(ly, f) = id + i;
            const H, const I, const Q, const KV = .{ c.hidden, c.intermediate, c.qDim(), c.kvDim() };
            const mats = .{ .{ "q_proj", Q, H }, .{ "k_proj", KV, H }, .{ "v_proj", KV, H }, .{ "o_proj", H, Q }, .{ "mlp_gate", I, H }, .{ "mlp_up", I, H }, .{ "mlp_down", H, I } };
            inline for (mats, 50..) |m, i| @field(ly, m[0]) = .{ .nv = .{ .nvfp4 = weight(id + i, m[1], m[2]) } };
        }
        dr.layers = &r.layers;
        dr.kc = &r.kc;
        dr.vc = &r.vc;
        for (0..c.layers) |li| for ([_]*u64{ &r.kc[li], &r.vc[li] }) |p| {
            p.* = try r.buffer(slots * ring * c.kvDim() * 2);
        };
        // Drafter.open's own scratch sizes
        const b1: usize = D;
        const sizes = .{
            .{ "taps_buf", chunk * c.hidden * 2 },   .{ "ctx_raw", chunk * c.hidden * 2 },    .{ "ctx", chunk * c.hidden * 2 },
            .{ "x", B * c.hidden * 2 },              .{ "h", B * c.hidden * 2 },              .{ "dyn", B * c.convDynDim() * 2 },
            .{ "c16", B * c.hidden * 2 },            .{ "q", B * c.qDim() * 2 },              .{ "k_tmp", chunk * c.kvDim() * 2 },
            .{ "v_tmp", chunk * c.kvDim() * 2 },     .{ "attn_out", B * c.qDim() * 2 },       .{ "o", B * c.hidden * 2 },
            .{ "mlp_gate", B * c.intermediate * 2 }, .{ "mlp_up", B * c.intermediate * 2 },   .{ "mlp_act", B * c.intermediate * 2 },
            .{ "logits", b1 * c.vocab * 4 },         .{ "sg_h", b1 * c.sel_rank * 2 },        .{ "p1_v", b1 * 64 * 16 * 4 },
            .{ "p1_i", b1 * 64 * 16 * 4 },           .{ "uv", b1 * 16 * 4 },                  .{ "ui", b1 * 16 * 4 },
            .{ "anchor_dev", @as(usize, 256) },      .{ "pos0_dev", @as(usize, 256) },        .{ "out_drafts", @as(usize, 256) },
            .{ "out_parents", @as(usize, 256) },     .{ "tree_params_dev", @as(usize, 256) },
        };
        inline for (sizes) |f| @field(dr, f[0]) = try r.buffer(f[1]);
        const ids = try r.buffer(B * 4);
        @memset(g.span(u32, ids, B), c.mask_token_id);
        dr.block = .{ .d = &g.drv, .ids = ids };
        r.fillRings(1);
        if (shares) {
            dr.pair = try pair.Pair.init(&g.drv, c);
            inline for (@typeInfo(@TypeOf(dr.pair.?.sc)).@"struct".field_names, &r.starts) |f, *at| at.* = @field(dr.pair.?.sc, f);
            g.starts = &r.starts;
        }
        return r;
    }

    pub fn close(r: *Rig) void {
        const dr = &r.dr;
        dr.draft_graphs.deinit();
        dr.ctx_graphs.deinit();
        if (dr.pair) |*p| p.deinit();
        for (dr.buffers.items) |*b| b.free();
        dr.buffers.deinit(t.allocator);
        var it = r.lin.plans.valueIterator();
        while (it.next()) |g| g.deinit();
        r.lin.plans.deinit(t.allocator);
        t.allocator.destroy(r);
    }

    fn ringBytes(r: *Rig, li: usize, value: bool) []u8 {
        return r.g.span(u8, if (value) r.vc[li] else r.kc[li], slots * ring * c.kvDim() * 2);
    }

    pub fn fillRings(r: *Rig, seed: u64) void {
        var rng = std.Random.DefaultPrng.init(seed);
        for (0..c.layers) |li| for ([_]bool{ false, true }) |v| rng.random().bytes(r.ringBytes(li, v));
    }

    /// Every KV byte of every slot, the idle one included.
    pub fn ringDigest(r: *Rig, slot: ?usize) u64 {
        var d: u64 = 0;
        for (0..c.layers) |li| for ([_]bool{ false, true }) |v| {
            const all = r.ringBytes(li, v);
            const each = all.len / slots;
            d = std.hash.Wyhash.hash(d, if (slot) |s| all[s * each ..][0..each] else all);
        };
        return d;
    }

    /// Each side as the stock drafter's own passes draft it.
    pub fn serial(r: *Rig, sides: [2]pair.Side, graph: bool) !Drafts {
        var out: Drafts = @splat(.{});
        for (sides, &out) |s, *o| {
            if (s.tree) |tr| {
                const n: usize = @intCast(tr.max_nodes);
                try r.dr.runDraftTree(r.g.stream(), &r.w, s.slot, s.anchor, s.pos0, tr, graph);
                o.count = try r.dr.readDraftTree(r.g.stream(), o.tokens[0..n], o.parents[0..n]);
                if (o.count > 0) continue;
            }
            try r.dr.runDraft(r.g.stream(), &r.w, s.slot, s.anchor, s.pos0, 0, 0, graph);
            try r.dr.readDrafts(r.g.stream(), &o.tokens);
        }
        return out;
    }

    pub fn shared(r: *Rig, sides: [2]pair.Side, graph: bool) !Drafts {
        return r.dr.pair.?.run(&r.dr, r.g.stream(), &r.w, sides, graph);
    }
};

pub fn side(slot: u32, anchor: u32, pos0: u64) pair.Side {
    return .{ .slot = slot, .anchor = anchor, .pos0 = pos0 };
}

/// Unequal depths, equal depths, position 0, the window's and the ring's edges, every slot order, equal anchors.
pub const cases = [_][2]pair.Side{
    .{ side(0, 7, 5), side(1, 9, 1000) },  .{ side(1, 7, 5), side(0, 9, 1000) },
    .{ side(2, 3, 0), side(0, 3, 0) },     .{ side(0, 3, 0), side(2, 499, 131_000) },
    .{ side(1, 1, 16), side(2, 2, 17) },   .{ side(0, 4, 15), side(1, 4, 31) },
    .{ side(0, 5, 48), side(1, 6, 49) },   .{ side(2, 5, 63), side(1, 6, 64) },
    .{ side(1, 0, 32), side(0, 511, 33) }, .{ side(1, 8, 4081), side(0, 8, 4095) },
};

/// A stock drafter and one that shares passes, on one GPU.
pub fn both(gpu: *?*fake.Gpu) ![2]*Rig {
    gpu.* = try fake.Gpu.init(t.allocator);
    return .{ try Rig.open(gpu.*.?, false), try Rig.open(gpu.*.?, true) };
}

pub fn done(gpu: *fake.Gpu, rigs: [2]*Rig) !void {
    for (rigs) |r| r.close();
    try gpu.close();
}

test "pair: a shared pass gives each stream the stock pass's drafts and KV rows, eagerly and through replays" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    var seed: u64 = 2;
    for ([_]bool{ false, true, true, true }) |graph| for (cases) |sides| {
        // new KV every time, so a replay that kept an old position, anchor or cache row would show
        seed += 1;
        stock.fillRings(seed);
        lab.fillRings(seed);
        try t.expectEqual(try stock.serial(sides, false), try lab.shared(sides, graph));
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
    };
    // one graph an ordered slot pair, however often its anchors and positions changed
    try t.expectEqual(@as(u64, 6), lab.dr.draft_graphs.captures);
    try t.expectEqual(@as(u64, 3 * cases.len - 6), lab.dr.draft_graphs.replays);
    try t.expectEqual(@as(u64, 4 * cases.len), lab.dr.pair.?.passes);
    try done(g.?, .{ stock, lab });
}

test "pair: one call each for the NVFP4 body, head and top-k at both streams' rows; BF16 plans keep the stock rows" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const Tally = struct {
        fn of(log: []const fake.Op, id: fake.Id, rows: u64) usize {
            var n: usize = 0;
            for (log) |op| n += @intFromBool(op.id == id and rows == switch (id) {
                .lane, .lane_f32 => op.a[6],
                .many => op.a[1],
                .gemm => op.a[3],
                .topk1, .prep, .finish, .ring => if (id == .ring) op.a[8] else op.a[4],
                else => unreachable,
            });
            return n;
        }
        fn projections(log: []const fake.Op, rows: u64) usize {
            var n = of(log, .lane, rows);
            for (log) |op| if (op.id == .many and op.a[1] == rows) {
                n += op.a[4];
            };
            return n;
        }
        fn all(log: []const fake.Op, id: fake.Id) usize {
            var n: usize = 0;
            for (log) |op| n += @intFromBool(op.id == id);
            return n;
        }
    };
    const log = &g.?.log;
    log.clearRetainingCapacity();
    try stock.dr.runDraft(g.?.stream(), &stock.w, 0, 1, 2, 0, 0, false);
    const one = try t.allocator.dupe(fake.Op, log.items);
    defer t.allocator.free(one);
    log.clearRetainingCapacity();
    _ = try lab.shared(cases[0], false);
    const two = log.items;
    // each projection once, both streams' rows together: the MLP's gate and up share one call
    try t.expectEqual(Tally.projections(one, 16), Tally.projections(two, 32));
    try t.expectEqual(@as(usize, 7 * c.layers), Tally.projections(two, 32));
    for ([_]fake.Id{ .lane, .many }, [_]usize{ 5, 1 }) |id, each| {
        try t.expectEqual(each * c.layers, Tally.all(two, id));
        try t.expectEqual(each * c.layers, Tally.of(two, id, 32));
    }
    try t.expectEqual(@as(usize, 1), Tally.of(one, .lane_f32, 15));
    try t.expectEqual(@as(usize, 1), Tally.all(two, .lane_f32));
    try t.expectEqual(@as(usize, 1), Tally.of(two, .lane_f32, 30));
    try t.expectEqual(@as(usize, 1), Tally.of(two, .topk1, 30));
    try t.expectEqual(@as(usize, 2 * c.layers), Tally.of(two, .prep, 32));
    try t.expectEqual(@as(usize, 2 * c.layers), Tally.of(two, .finish, 32));
    // per stream: BF16 projections, KV writes, attention, the walk
    try t.expectEqual(2 * Tally.of(one, .gemm, 16), Tally.of(two, .gemm, 16));
    try t.expectEqual(2 * Tally.of(one, .gemm, 15), Tally.of(two, .gemm, 15));
    try t.expectEqual(2 * Tally.all(one, .gemm), Tally.all(two, .gemm));
    for ([_]fake.Id{ .ring, .attn, .walk }) |id| try t.expectEqual(2 * Tally.all(one, id), Tally.all(two, id));
    try done(g.?, .{ stock, lab });
}

test "pair: nothing one stream brings reaches the other's drafts or KV" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const base = [2]pair.Side{ side(0, 7, 70), side(1, 9, 200) };
    lab.fillRings(5);
    const idle = lab.ringDigest(2);
    const want = try lab.shared(base, true);
    const kv = [2]u64{ lab.ringDigest(0), lab.ringDigest(1) };
    try t.expectEqual(idle, lab.ringDigest(2));
    for (0..2) |other| {
        const mine = 1 - other;
        for (0..3) |what| {
            lab.fillRings(5);
            var sides = base;
            switch (what) {
                0 => sides[other].anchor += 1,
                1 => sides[other].pos0 += 1,
                else => {
                    // one byte of the other stream's KV, inside its attention window
                    const each = ring * c.kvDim() * 2;
                    lab.ringBytes(0, true)[other * each + (base[other].pos0 - 1) % ring * c.kvDim() * 2] ^= 1;
                },
            }
            const got = try lab.shared(sides, true);
            try t.expectEqual(want[mine], got[mine]);
            try t.expectEqual(kv[mine], lab.ringDigest(mine));
            try t.expect(!std.meta.eql(want[other], got[other]));
            try t.expect(kv[other] != lab.ringDigest(other));
        }
    }
    try done(g.?, .{ stock, lab });
}

/// Ways the second stream's rows can meet the first's, each planted at addresses only the shared pass uses.
pub fn faults(sc: @FieldType(pair.Pair, "sc")) [16]fake.Fault {
    const inputs = sc.in_dev;
    const a = @offsetOf(pair.Inputs, "anchor");
    return .{
        .conv_across,
        .{ .alias = .{ .from = inputs + 8, .to = inputs } }, // the second position
        .{ .alias = .{ .from = inputs + a + 4, .to = inputs + a } }, // the second anchor
        .{ .alias = .{ .from = sc.q + B * c.qDim() * 2, .to = sc.q } },
        .{ .alias = .{ .from = sc.k + B * c.kvDim() * 2, .to = sc.k } },
        .{ .alias = .{ .from = sc.v + B * c.kvDim() * 2, .to = sc.v } },
        .{ .alias = .{ .from = sc.v, .to = sc.k } },
        .{ .alias = .{ .from = sc.mlp_up, .to = sc.mlp_gate } },
        .{ .alias = .{ .from = sc.attn_out + B * c.qDim() * 2, .to = sc.attn_out } },
        .{ .alias = .{ .from = sc.dyn + B * c.convDynDim() * 2, .to = sc.dyn } },
        .{ .alias = .{ .from = sc.h + D * c.hidden * 2, .to = sc.h } }, // the packed mask rows
        .{ .alias = .{ .from = sc.uv + D * 16 * 4, .to = sc.uv } },
        .{ .alias = .{ .from = sc.sg_h + D * c.sel_rank * 2, .to = sc.sg_h } },
        .{ .alias = .{ .from = sc.out + D * 4, .to = sc.out } },
        .{ .slot = .{ .q = sc.q + B * c.qDim() * 2, .from = 1, .to = 0 } },
        .{ .slot = .{ .q = sc.q + B * c.qDim() * 2, .from = 1, .to = 2 } },
    };
}

test "pair: planted cross-stream faults are caught" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const sides = [2]pair.Side{ side(0, 7, 70), side(1, 9, 200) };
    const sc = lab.dr.pair.?.sc;
    for (faults(sc), 0..) |f, i| {
        stock.fillRings(9);
        lab.fillRings(9);
        g.?.fault = .none;
        const want = try stock.serial(sides, false);
        g.?.fault = f;
        const got = try lab.shared(sides, false);
        g.?.fault = .none;
        if (std.meta.eql(want, got) and stock.ringDigest(null) == lab.ringDigest(null)) {
            std.debug.print("planted fault {d} went unseen\n", .{i});
            return error.FaultUnseen;
        }
    }
    // the emulator's BF16 rows do change with the row count, so widening those calls could not pass either
    const s = g.?.stream();
    try lab.lin.project(s, 32, sc.x, 5, sc.dyn, c.convDynDim(), c.hidden, false);
    const wide = g.?.span(u16, sc.dyn, 1)[0];
    try lab.lin.project(s, 16, sc.x, 5, sc.dyn, c.convDynDim(), c.hidden, false);
    try t.expect(wide != g.?.span(u16, sc.dyn, 1)[0]);
    try done(g.?, .{ stock, lab });
}

fn key(first: u32, second: u32) df2.DraftGraphKey {
    return .{ .slot = first, .beside = second, .verify_ids = 0, .verify_pos = 0, .use_tree = false };
}

test "pair: graphs are kept by ordered slots, bounded, and freed; a refused capture stays eager and right" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const graphs = &lab.dr.draft_graphs;
    // the stock drafter's own graph of the first slot stays apart from the pairs that start with it
    _ = try lab.serial(cases[0], true);
    for ([_]u32{ 1, 2, 1, 2 }) |second| {
        for ([_]*Rig{ stock, lab }) |r| r.fillRings(second);
        const sides = [2]pair.Side{ side(0, 7, 5), side(second, 9, 1000) };
        try t.expectEqual(try stock.serial(sides, false), try lab.shared(sides, true));
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
    }
    try t.expectEqual(.{ @as(u64, 4), @as(u64, 2) }, .{ graphs.captures, graphs.replays });
    // more live keys than entries: only the key changes here, the slots stay real
    for (0..df2.max_draft_graphs) |i| {
        _ = try lab.shared(.{ side(0, 1, 40), side(1, 2, 50) }, true);
        graphs.find(key(0, 1)).?.key = key(100, @intCast(i));
    }
    try t.expectEqual(df2.max_draft_graphs, g.?.live_graphs);
    _ = try lab.shared(cases[0], true);
    try t.expectEqual(df2.max_draft_graphs, g.?.live_graphs);
    // the oldest entry went, the newest synthetic one stayed
    try t.expect(graphs.find(key(100, 0)) == null and graphs.find(key(100, df2.max_draft_graphs - 1)) != null);
    try t.expectError(error.BadWindow, lab.shared(.{ side(1, 1, 1), side(1, 2, 2) }, true));
    try t.expectError(error.BadWindow, lab.shared(.{ side(1, 1, 1), side(slots, 2, 2) }, true));

    // a launch failing inside the capture ends it and leaves nothing behind
    g.?.log.clearRetainingCapacity();
    _ = try lab.shared(cases[2], false);
    const ops = g.?.log.items.len;
    const live = g.?.live_graphs;
    g.?.fail_after = ops + ops / 2;
    try t.expectError(error.NotReady, lab.shared(cases[2], true));
    g.?.fail_after = null;
    try t.expect(g.?.recording == null);
    try t.expectEqual(live, g.?.live_graphs);

    g.?.refuse_graphs = true;
    for (0..2) |_| {
        stock.fillRings(3);
        lab.fillRings(3);
        try t.expectEqual(try stock.serial(cases[3], false), try lab.shared(cases[3], true));
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
        try t.expect(!graphs.enabled);
    }
    try done(g.?, .{ stock, lab });
}

test "pair: only an NVFP4 target and 16-row assistant on a clustered lane, with two streams and room, share" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const d = &g.?.drv;
    const need = comptime pair.scratchBytes(c);
    try t.expectEqual(need, lab.dr.pair.?.buf.len);
    const live = g.?.allocs.items.len;
    const Left = struct {
        fn read(ptr: *anyopaque) ?u64 {
            return @as(*const ?u64, @ptrCast(@alignCast(ptr))).*;
        }
    };
    const Case = struct { c: df2.DConfig = c, clusters: bool = true, nvfp4: bool = true, streams: usize = 2, spare: u64 = need, left: ?u64 = need, shares: bool = false };
    var q4 = c;
    q4.quant = .fractional_q4;
    var bf16 = c;
    bf16.quant = .none;
    var short = c;
    short.block_size = 8;
    for ([_]Case{
        .{ .shares = true },
        .{ .streams = 64, .spare = std.math.maxInt(u64), .shares = true },
        .{ .streams = 1 },
        .{ .spare = need - 1 },
        .{ .spare = 0 },
        .{ .spare = std.math.maxInt(u64), .left = need - 1 }, // the plan counted less than the load took
        .{ .left = null },
        .{ .clusters = false },
        .{ .nvfp4 = false },
        .{ .c = q4 },
        .{ .c = bf16 },
        .{ .c = short },
    }) |x| {
        stock.nv_ops.lane.clusters = x.clusters;
        var left = x.left;
        const room: native.Room = .{ .ctx = &left, .read = Left.read };
        var got = try native.openPair(d, x.c, &stock.nv_ops, x.nvfp4, x.streams, x.spare, room);
        try t.expectEqual(x.shares, got != null);
        try t.expectEqual(live + @intFromBool(x.shares), g.?.allocs.items.len); // refused, it holds nothing
        if (got) |*p| p.deinit();
    }
    try t.expectEqual(null, try native.openPair(d, c, null, true, 2, need, null));
    // no room after all serves without it; any other failure stops the load
    stock.nv_ops.lane.clusters = true;
    const used = cuda.memory.usage(false);
    const old = try cuda.memory.setAllocationLimit(used.device + used.host + need - 1);
    const got = native.openPair(d, c, &stock.nv_ops, true, 2, need, null);
    _ = try cuda.memory.setAllocationLimit(old);
    try t.expectEqual(null, try got);
    g.?.refuse_alloc = true;
    try t.expectError(error.NotReady, native.openPair(d, c, &stock.nv_ops, true, 2, need, null));
    g.?.refuse_alloc = false;
    try done(g.?, .{ stock, lab });
}
