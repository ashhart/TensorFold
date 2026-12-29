//! Muse-Glimmer NVFP4 lone-stream draft trees, from the walk's node budget to committed tokens, on a host GPU.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const q4k = @import("cuda_q4_kernels.zig");
const df2 = @import("cuda_dflash2.zig");
const df2k = @import("cuda_df2_kernels.zig");
const kv_mod = @import("cuda_kv.zig");
const lin_mod = @import("cuda_linear.zig");
const nv = @import("cuda_nvfp4.zig");
const nv_fwd = @import("cuda_nvfp4_forward.zig");
const wts = @import("cuda_weights.zig");
const fwd = @import("cuda_forward.zig");
const be = @import("cuda_backend.zig");
const pair = @import("cuda_df2_pair.zig");
const fake = @import("cuda_nvfp4_tree_fake_test.zig");
const FakeCublas = @import("cuda_fake_lt_test.zig").FakeCublas;
const t = std.testing;

pub const window = 24;
pub const hidden = 64;
pub const vocab = 251;
const image align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
pub const Format = enum { nvfp4, q4, exl3 };
pub const Options = struct { format: Format = .nvfp4, streams: usize = 2, context: usize = 256, chunk: usize = 32, graphs: bool = false, shares: bool = false, chains: bool = false, window: usize = window };

pub fn config(format: Format) cfg_mod.Config {
    var c: cfg_mod.Config = .{
        .layers = 3,
        .hidden = hidden,
        .heads = 2,
        .kv_heads = 1,
        .head_dim = 128,
        .intermediate = 128,
        .vocab = vocab,
        .max_position = 8192,
        .sliding_window = window,
        .rms_norm_eps = 1e-5,
        .post_norm_eps = 1e-8,
        .qk_scale_factor = 3.87,
        .output_multiplier = 0.25,
        .final_logit_softcapping = 20.0,
        .quant = if (format == .nvfp4) .modelopt_nvfp4 else .none,
    };
    c.layer_kind[2] = .full;
    c.layer_theta[0] = 500000.0;
    c.layer_theta[1] = 500000.0;
    return c;
}

/// The real engine, drafter and backend over the host GPU; the drafter's tokens are the GPU's own walk.
pub const Rig = struct {
    gpu: *fake.Gpu,
    lt: *FakeCublas,
    s: cuda.Stream,
    ops: kernels.Ops,
    q4: q4k.Q4Ops,
    nv_ops: nv.Ops,
    w: wts.Weights,
    lin: lin_mod.LinearRunner,
    kv: kv_mod.KvCache,
    engine: fwd.Engine,
    dr: df2.Drafter,
    mg: be.MuseGlimmer,
    buf: cuda.DeviceBuffer,
    layer: [1]@typeInfo(@FieldType(df2.Drafter, "layers")).pointer.child,
    ring_buf: cuda.DeviceBuffer,
    rings: [2]u64, // the assistant's one layer: K, then V

    pub fn init(o: Options) !*Rig {
        const r = try t.allocator.create(Rig);
        r.gpu = try fake.Gpu.init(t.allocator);
        r.lt = try FakeCublas.init(t.allocator);
        const d = &r.gpu.host.drv;
        r.s = try cuda.Stream.init(d, false);
        r.ops = try kernels.Ops.loadImages(d, &image, &image);
        r.q4 = try q4k.Q4Ops.loadImage(d, &r.ops, &image);
        const mod = r.ops.ops_mod;
        const f = try mod.function("tf_qmmf");
        r.nv_ops = .{ .lane = undefined, .prompt = undefined, .pack = undefined, .mod = mod, .embed_fn = try mod.function("tf_mg_embed_nvfp4"), .kv_rows_fn = try mod.function("tf_mg_kv_rows_write") };
        r.nv_ops.lane = .{ .mod = mod, .fns = @splat(@splat(f)), .f32_fns = @splat(@splat(f)), .reduce = @splat(f), .half = @splat(@splat(@splat(f))), .many = @splat(f), .clusters = false };
        r.nv_ops.prompt = .{ .mod = mod, .fp4 = f, .fp8 = f, .fp4_f32 = f, .bf16 = f, .bf16_f32 = f, .lean = f, .lean_f32 = f, .lean_swiglu = f, .capability = 121, .sms = 20 };
        r.w = .{ .gpa = t.allocator, .config = config(o.format) };
        r.w.config.sliding_window = @intCast(o.window);
        r.gpu.cfg = &r.w.config;
        const h = hidden;
        if (o.format == .nvfp4) {
            r.w.nvfp4 = .{ .gpa = t.allocator, .layers = try t.allocator.alloc(nv.Layer, r.w.config.layers), .lm_head = weight(vocab, h) };
            for (r.w.nvfp4.?.layers) |*ly| ly.* = .{ .q_proj = weight(256, h), .k_proj = weight(128, h), .v_proj = weight(128, h), .gate_proj = weight(256, h), .o_proj = weight(h, 256), .mlp_gate_proj = weight(128, h), .mlp_up_proj = weight(128, h), .mlp_down_proj = weight(h, 128) };
        }
        r.lin = try lin_mod.LinearRunner.initWithLibrary(t.allocator, d, &r.lt.lib, .bf16, 4096);
        r.kv = try kv_mod.KvCache.init(t.allocator, d, r.s, &r.w.config, o.context, o.streams, o.chunk);
        r.engine = try fwd.Engine.init(t.allocator, d, r.s, &r.ops, &r.w, &r.kv, &r.lin, o.chunk);
        try r.engine.attachTurbo(&r.q4, o.graphs);
        r.gpu.sc = &r.engine.sc;
        switch (o.format) {
            .nvfp4 => try nv_fwd.attach(&r.engine, &r.nv_ops, null),
            .q4 => r.w.q4 = .{ .gpa = t.allocator },
            .exl3 => r.w.exl3 = .{ .gpa = t.allocator },
        }
        r.buf = try cuda.DeviceBuffer.alloc(d, 1 << 20);
        try r.buf.fill8(0, r.s.handle);
        r.w.lm_head = r.buf.ptr;
        r.dr = undefined;
        r.dr.d = d;
        r.dr.slots = @intCast(o.streams);
        r.dr.base_ops = &r.ops;
        r.dr.q4_ops = &r.q4;
        r.dr.df_ops = try df2k.Df2Ops.loadImage(d, &image);
        r.dr.lin = &r.lin;
        r.dr.mats = .{ .q4_ops = &r.q4, .lin = &r.lin, .nv_ops = &r.nv_ops };
        r.dr.c = .{ .layers = 1, .hidden = h, .vocab = vocab, .sel_rank = 8, .ntaps = 1 };
        r.dr.fc = .{ .nv = weight(h, h) };
        r.dr.max_ctx_rows = @intCast(o.chunk);
        r.dr.ring_size = df2.default_ring_size;
        r.dr.draft_graphs = .{};
        r.dr.ctx_graphs = .{};
        // the drafter's own launches do nothing here, so their scratch is one zeroed block
        const zeros = r.buf.ptr + (1 << 19);
        inline for (.{ "taps_buf", "ctx_raw", "ctx", "x", "h", "logits", "sg_h", "p1_v", "p1_i", "uv", "ui", "hidden_norm", "norm", "sel_proj", "pred_cb", "succ_cb", "splitk_buf" }) |name| @field(r.dr, name) = zeros;
        r.dr.sel_proj = r.buf.ptr;
        r.dr.taps_buf = r.buf.ptr + 3 * (1 << 17);
        r.gpu.taps = .{ .at = r.dr.taps_buf, .rows = o.chunk, .elems = h };
        // whole rings of every slot, which an audited round copies
        const ring = @as(usize, r.dr.ring_size) * o.streams * r.dr.c.kvDim() * 2;
        r.ring_buf = try cuda.DeviceBuffer.alloc(d, 2 * ring);
        try r.ring_buf.fill8(0, r.s.handle);
        r.rings = .{ r.ring_buf.ptr, r.ring_buf.ptr + ring };
        r.dr.kc = r.rings[0..1];
        r.dr.vc = r.rings[1..2];
        inline for (.{ "dyn", "c16", "q", "k_tmp", "v_tmp", "attn_out", "o", "mlp_gate", "mlp_up", "mlp_act" }) |name| @field(r.dr, name) = zeros;
        inline for (@typeInfo(@TypeOf(r.layer[0])).@"struct".field_names) |name| @field(r.layer[0], name) = if (@FieldType(@TypeOf(r.layer[0]), name) == u64) zeros else .{ .nv = weight(h, h) };
        r.dr.layers = &r.layer;
        inline for (.{ "anchor_dev", "pos0_dev", "out_drafts", "out_parents", "tree_params_dev" }, 0..) |name, i| @field(r.dr, name) = r.buf.ptr + (1 << 18) + 256 * i;
        r.dr.block = .{ .d = d, .ids = r.buf.ptr + (1 << 18) + 256 * 5 };
        r.gpu.pos0_dev = r.dr.pos0_dev;
        r.dr.pair = if (o.shares) try pair.Pair.init(d, r.dr.c) else null;
        if (r.dr.pair) |p| {
            r.gpu.pair_in = p.sc.in_dev;
            r.gpu.chains = o.chains;
            @memset(@as([*]u8, @ptrFromInt(p.buf.ptr))[0..p.buf.len], 0); // the assistant's kernels write nothing here
        }
        r.engine.drafter = &r.dr;
        r.mg = try be.MuseGlimmer.init(t.allocator, d, &r.engine);
        return r;
    }

    pub fn deinit(r: *Rig) void {
        r.gpu.uploads.clearRetainingCapacity(); // their host memory goes before the stream's last wait
        r.mg.deinit();
        r.dr.draft_graphs.deinit();
        r.dr.ctx_graphs.deinit();
        if (r.dr.pair) |*p| p.deinit();
        r.dr.df_ops.unload();
        r.buf.free();
        r.ring_buf.free();
        r.engine.deinit();
        r.kv.deinit();
        r.lin.deinit();
        r.w.deinit();
        r.q4.unload();
        r.ops.unload();
        r.s.deinit();
        r.lt.expectClean() catch @panic("cuBLASLt objects leaked");
        r.lt.deinit();
        r.gpu.host.expectClean() catch @panic("host GPU resources leaked");
        r.gpu.deinit();
        t.allocator.destroy(r);
    }

    /// Lane state after a prompt of `len` rows, without running it.
    fn place(r: *Rig, s: *lanes.Stream, len: u64) !void {
        try r.mg.lanes_map.put(t.allocator, s, .{ .slot = 0, .len = len, .last_logits = 0 });
    }

    fn draft(r: *Rig, s: *lanes.Stream, pending: u32, depth: u32) !?lanes.stream.Held {
        const b = r.mg.backend();
        const len = r.mg.lanes_map.getPtr(s).?.len;
        try b.vtable.draft(b.ptr, &.{.{ .stream = s, .follow = &.{pending}, .rows = null, .start = len, .position = len + 1, .depth = depth }});
        return b.vtable.tree.?(b.ptr, s, t.allocator);
    }

    fn lastWalk(r: *const Rig) fake.Walk {
        return r.gpu.walks.items[r.gpu.walks.items.len - 1];
    }
};

fn weight(n: usize, k: usize) cuda.qlinear.Weight {
    return .{ .nvfp4 = cuda.nvfp4.weight(0x1000, 0x2000, 1.0, n, k) };
}

fn freeHeld(held: ?lanes.stream.Held) void {
    const h = held orelse return;
    t.allocator.free(h.tokens.?);
    t.allocator.free(h.parents.?);
}

/// `prompt` and the model's own `more` tokens after it.
pub fn serial(prompt: []const u32, more: usize) ![]u32 {
    return serialIn(window, prompt, more);
}

/// The same with sliding layers of `sliding` tokens.
pub fn serialIn(sliding: usize, prompt: []const u32, more: usize) ![]u32 {
    var c = config(.nvfp4);
    c.sliding_window = sliding;
    const out = try t.allocator.alloc(u32, prompt.len + more);
    @memcpy(out[0..prompt.len], prompt);
    for (prompt.len..out.len) |i| out[i] = fake.nextToken(&c, out[0..i]);
    return out;
}

pub fn promptOf(comptime n: usize, seed: u32) [n]u32 {
    var p: [n]u32 = undefined;
    for (&p, 0..) |*x, i| x.* = @intCast((i * 37 + seed) % vocab);
    return p;
}

pub const Host = struct {
    cfg: lanes.Config,
    clock: lanes.fake.FixedClock = .{},
    e: lanes.Engine = undefined,

    pub fn init(h: *Host, r: *Rig) !void {
        h.* = .{ .cfg = try lanes.Config.init(t.allocator, r.mg.facts(), @intCast(r.mg.windowCap()), 15) };
        h.e = lanes.Engine.init(t.allocator, &h.cfg, r.mg.backend(), h.clock.clock());
    }

    pub fn deinit(h: *Host) void {
        h.e.deinit();
        h.cfg.deinit(t.allocator);
    }
};

test "muse_glimmer nvfp4 tree: lone replies equal the serial tokens past ring wraps, for every walk and token limit" {
    const prompt = promptOf(40, 3);
    const want = try serial(&prompt, 120);
    defer t.allocator.free(want);
    for ([_]bool{ false, true }) |graphs| for (std.enums.values(fake.Shape)) |shape| {
        for ([_]u32{ 1, 2, 3, 5, 9, 90 }) |max_new| {
            const r = try Rig.init(.{ .graphs = graphs });
            defer r.deinit();
            r.gpu.refs[0] = want;
            r.gpu.shape = shape;
            var h: Host = undefined;
            try h.init(r);
            defer h.deinit();
            var s = try lanes.Stream.init(t.allocator, .{ .id = "lone", .prompt = &prompt, .max_new = max_new });
            defer s.deinit(t.allocator);
            try h.e.addStream(&s);
            while (!s.finished) try h.e.step();
            try t.expectEqualSlices(u32, want[prompt.len..][0..max_new], s.emitted());
            try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
            for (r.gpu.walks.items) |w| try t.expectEqual(@as(usize, 15), w.max_nodes);
            if (max_new < 90) continue;
            // the ring holds window + chunk rows, so the reply's trees cross its end at positions 56 and 112
            try t.expect(prompt.len + max_new > 2 * (window + 32));
            const trees = shape == .branches or shape == .mixed;
            try t.expectEqual(trees, r.gpu.ran(.kv_rows) > 0);
            try t.expectEqual(trees, r.gpu.ran(.compact) > 0);
            if (shape != .mixed) try t.expectEqual(shape == .nothing, r.gpu.linear_walks > 0);
        }
    };
}

test "muse_glimmer nvfp4 tree: a stream joins while the lone lane holds a tree, and the last one left grows trees again" {
    const p0 = promptOf(40, 3);
    const p1 = promptOf(70, 11);
    const want0 = try serial(&p0, 100);
    defer t.allocator.free(want0);
    const want1 = try serial(&p1, 100);
    defer t.allocator.free(want1);
    for ([_]bool{ false, true }) |graphs| {
        const r = try Rig.init(.{ .graphs = graphs });
        defer r.deinit();
        r.gpu.refs[0..2].* = .{ want0, want1 };
        var h: Host = undefined;
        try h.init(r);
        defer h.deinit();
        var s0 = try lanes.Stream.init(t.allocator, .{ .id = "first", .prompt = &p0, .max_new = 50 });
        defer s0.deinit(t.allocator);
        var s1 = try lanes.Stream.init(t.allocator, .{ .id = "second", .prompt = &p1, .max_new = 80 });
        defer s1.deinit(t.allocator);
        try h.e.addStream(&s0);
        try h.e.step();
        try t.expect(s0.next.?.parents != null);
        // the joiner's first prompt chunk runs with the tree held; the next lone round verifies it, then drafts a chain
        try t.expect(!try h.e.fillStream(&s1, true));
        const before = r.gpu.ran(.kv_rows);
        try h.e.step();
        try t.expect(r.gpu.ran(.kv_rows) > before);
        try t.expect(s0.next.?.parents == null and s0.next.?.tokens == null);
        while (!try h.e.fillStream(&s1, false)) {}
        const joined = r.gpu.ran(.kv_rows);
        while (!s0.finished) try h.e.step();
        try t.expect(h.e.shared_rounds > 0);
        try t.expectEqual(joined, r.gpu.ran(.kv_rows));
        while (!s1.finished) try h.e.step();
        try t.expect(r.gpu.ran(.kv_rows) > joined); // the second slot's trees
        try t.expectEqualSlices(u32, want0[p0.len..][0..50], s0.emitted());
        try t.expectEqualSlices(u32, want1[p1.len..][0..80], s1.emitted());
        try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
    }
}

test "muse_glimmer nvfp4 tree: a tree held when a stream enters the shared round goes in as its own first chain" {
    const p0 = promptOf(40, 3);
    const p1 = promptOf(20, 11);
    const want0 = try serial(&p0, 60);
    defer t.allocator.free(want0);
    const want1 = try serial(&p1, 60);
    defer t.allocator.free(want1);
    const r = try Rig.init(.{});
    defer r.deinit();
    r.gpu.refs[0..2].* = .{ want0, want1 };
    var h: Host = undefined;
    try h.init(r);
    defer h.deinit();
    var s0 = try lanes.Stream.init(t.allocator, .{ .id = "first", .prompt = &p0, .max_new = 30 });
    defer s0.deinit(t.allocator);
    var s1 = try lanes.Stream.init(t.allocator, .{ .id = "second", .prompt = &p1, .max_new = 30 });
    defer s1.deinit(t.allocator);
    try h.e.addStream(&s0);
    try h.e.step();
    try h.e.addStream(&s1);
    const at: i64 = @intCast(s0.cache_len);
    const first = s0.next.?.tokens.?[0];
    try t.expect(s0.next.?.parents != null);
    const before = r.gpu.ran(.kv_rows);
    try h.e.step();
    try t.expectEqual(@as(u64, 1), h.e.shared_rounds);
    // its window in the shared pass: the pending token, then the tree's first child of it
    const row = std.mem.indexOfScalar(i64, r.engine.host_pos, at).?;
    try t.expectEqual(at + 1, r.engine.host_pos[row + 1]);
    try t.expectEqualSlices(u32, &.{ want0[@intCast(at)], first }, r.engine.host_ids[row..][0..2]);
    try t.expectEqual(before, r.gpu.ran(.kv_rows));
    while (!s0.finished or !s1.finished) try h.e.step();
    try t.expectEqualSlices(u32, want0[p0.len..][0..30], s0.emitted());
    try t.expectEqualSlices(u32, want1[p1.len..][0..30], s1.emitted());
    try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
}

test "muse_glimmer nvfp4 tree: the walk takes 15 nodes at every requested depth" {
    const r = try Rig.init(.{});
    defer r.deinit();
    var s: lanes.Stream = undefined;
    s.sampling = null;
    try r.place(&s, 40);
    for (1..11) |d| {
        const held = try r.draft(&s, 7, @intCast(d));
        defer freeHeld(held);
        try t.expectEqual(@as(usize, 15), r.lastWalk().max_nodes);
        try t.expectEqual(@as(u32, 15), held.?.count);
        try t.expectEqual(@as(usize, 15), held.?.parents.?.len);
    }
    try t.expectEqual(@as(usize, 0), r.gpu.linear_walks);
}

test "muse_glimmer q4 and exl3 trees: one walk of the asked depth, published as a tree only when it branches" {
    for ([_]Format{ .q4, .exl3 }) |format| for ([_]fake.Shape{ .branches, .chain, .short_chain, .nothing }) |shape| {
        const r = try Rig.init(.{ .format = format });
        defer r.deinit();
        const b = r.mg.backend();
        r.gpu.shape = shape;
        var s: lanes.Stream = undefined;
        s.sampling = null;
        try r.place(&s, 40);
        for (1..16) |d| {
            r.gpu.log.clearRetainingCapacity();
            const held = try r.draft(&s, 7, @intCast(d));
            defer freeHeld(held);
            try t.expectEqual(@as(usize, 1), r.gpu.log.items.len);
            try t.expectEqual(fake.Op.tree_walk, r.gpu.log.items[0].op);
            try t.expectEqual(d, r.lastWalk().max_nodes);
            const walked: []const u32 = @as([*]const u32, @ptrFromInt(r.dr.out_drafts))[0..r.lastWalk().got];
            const count: usize = switch (shape) {
                .short_chain => 1,
                .nothing => 0,
                else => d,
            };
            try t.expectEqual(count, walked.len);
            // one node is a chain, so the walk's branches show from two on
            const branched = shape == .branches and d > 1;
            try t.expectEqual(branched, held != null);
            if (held) |x| {
                try t.expectEqualSlices(u32, walked, x.tokens.?);
                try t.expectEqualSlices(i32, @as([*]const i32, @ptrFromInt(r.dr.out_parents))[0..count], x.parents.?);
            }
            var got: [16]u32 = undefined;
            try b.vtable.held.?(b.ptr, &s, got[0..count]);
            try t.expectEqualSlices(u32, walked, got[0..count]);
            try t.expectError(error.NoHeldDrafts, b.vtable.held.?(b.ptr, &s, got[0 .. count + 1]));
        }
    };
}

test "muse_glimmer nvfp4 tree: a short chain keeps its own count; an empty walk or no context left drafts the chain" {
    const r = try Rig.init(.{});
    defer r.deinit();
    const b = r.mg.backend();
    var s: lanes.Stream = undefined;
    s.sampling = null;
    try r.place(&s, 40);
    var got: [15]u32 = undefined;

    r.gpu.shape = .short_chain;
    const short = try r.draft(&s, 7, 6);
    defer freeHeld(short);
    try t.expectEqual(@as(u32, 1), short.?.count);
    try t.expectError(error.NoHeldDrafts, b.vtable.held.?(b.ptr, &s, got[0..6]));

    r.gpu.shape = .nothing;
    try t.expectEqual(null, try r.draft(&s, 7, 6));
    try t.expectEqual(@as(usize, 1), r.gpu.linear_walks);
    try b.vtable.held.?(b.ptr, &s, got[0..6]);

    // position 40 holds the pending token: context 48 leaves seven rows after it, context 46 only five
    r.gpu.shape = .branches;
    r.kv.plan.context = 48;
    const near = try r.draft(&s, 7, 6);
    defer freeHeld(near);
    try t.expectEqual(@as(usize, 7), r.lastWalk().max_nodes);
    r.kv.plan.context = 46;
    const walks = r.gpu.walks.items.len;
    try t.expectEqual(null, try r.draft(&s, 7, 6));
    try t.expectEqual(walks, r.gpu.walks.items.len);
    try b.vtable.held.?(b.ptr, &s, got[0..6]);
    try t.expectError(error.PastContext, r.engine.forwardTree(0, 40, &.{ 1, 2, 3, 4, 5, 6, 7 }, &.{ -1, 0, 0, 1, 2, 3, 4 }));

    // a depth-0 request drops what the lane held
    try t.expectEqual(null, try r.draft(&s, 7, 0));
    try t.expectError(error.NoHeldDrafts, b.vtable.held.?(b.ptr, &s, got[0..1]));

    r.kv.plan.context = 256;
    r.engine.tree_ops = null;
    try t.expectEqual(@as(usize, 0), r.engine.treeNodes(40, 6, 15));
}

test "muse_glimmer nvfp4 tree: nine-row rounds cap the walk, refuse a wider tree and draft a deeper chain" {
    const r = try Rig.init(.{ .chunk = 9 });
    defer r.deinit();
    try t.expectEqual(@as(usize, 8), r.engine.treeNodes(40, 6, 15));
    try t.expectEqual(@as(usize, 0), r.engine.treeNodes(40, 9, 15));
    const tokens: [10]u32 = @splat(1);
    const parents = [_]i32{-1} ++ @as([9]i32, @splat(0));
    try r.engine.forwardTree(0, 40, tokens[0..9], parents[0..9]);
    try t.expectError(error.BadWindow, r.engine.forwardTree(0, 40, &tokens, &parents));
}

test "muse_glimmer nvfp4 tree: every sliding ring an engine can open holds the window beside a whole tree" {
    const c = config(.nvfp4);
    for ([_]usize{ 1, 2, 15, 16, 17, 23, 24, 25, 39, 40, 41, 256 }) |context| for ([_]usize{ 1, 2, 9, 16, 32, 1024 }) |chunk| {
        const plan = try layout.kvPlanForChunk(&c, context, chunk);
        // attach() caps a decode round at both, and Engine.init refuses more rows than the cache's chunk
        const rows: usize = @min(chunk, layout.max_logit_rows, 16);
        for (plan.per_layer[0..c.layers]) |pl| try t.expect(pl.slots == context or rows == 1 or pl.slots >= window + rows);
    };
}

fn expectRope(r: *const Rig, c: fake.Call, li: usize, q: u64, k: u64, heads: i32, kv_heads: i32, scale: f32) !void {
    const sc = &r.engine.sc;
    try t.expectEqual(fake.Op.rope, c.op);
    try t.expectEqualSlices(u64, &.{ q, k, sc.v, r.kv.kPtr(1, li), r.kv.vPtr(1, li), sc.positions }, c.args[0..6]);
    try t.expectEqualSlices(i32, &.{ heads, kv_heads, 128 }, &.{ c.int(6), c.int(7), c.int(8) });
    try t.expectEqual(r.kv.slotsForLayer(li), c.args[9]);
    try t.expectEqual(@as(i32, if (li == 2) 0 else window), c.int(10));
    try t.expectEqual(r.w.config.layer_theta[li], @as(f64, @bitCast(c.args[11])));
    try t.expectEqual(scale, c.float(12));
    try t.expectEqual(@as(f32, 1e-5), c.float(13));
    try t.expectEqual(@as(i32, 0), c.int(14));
}

test "muse_glimmer nvfp4 tree: three launches store a tree's rows, and a chain keeps its one launch and arguments" {
    const r = try Rig.init(.{});
    defer r.deinit();
    const sc = &r.engine.sc;
    const qk: f32 = @floatCast(r.w.config.qk_scale_factor);
    for ([_]bool{ false, true }) |is_tree| {
        r.gpu.log.clearRetainingCapacity();
        if (is_tree) {
            try r.engine.forwardTree(1, 60, &.{ 1, 2, 3, 4 }, &.{ -1, 0, 0, 2 });
        } else try r.engine.forwardChains(&.{.{ .slot = 1, .p0 = 60, .tokens = &.{ 1, 2, 3, 4 } }}, 0, 4);
        const per: usize = if (is_tree) 4 else 2;
        const log = r.gpu.log.items;
        try t.expectEqual(2 + 3 * per, log.len); // the embedding, each layer's launches, the picks
        for (0..3) |li| {
            const at = log[1 + li * per ..][0..per];
            for (at) |c| if (c.op != .attention) try t.expectEqual(@as(usize, 4), c.grid_x);
            if (is_tree) {
                try expectRope(r, at[0], li, sc.q, sc.k, 2, 0, qk);
                try expectRope(r, at[1], li, sc.k, sc.k, 1, 0, 1.0);
                try t.expectEqual(fake.Op.kv_rows, at[2].op);
                try t.expectEqualSlices(u64, &.{ sc.k, sc.v, r.kv.kPtr(1, li), r.kv.vPtr(1, li), sc.tree_base_dev, r.kv.slotsForLayer(li) }, at[2].args[0..6]);
                try t.expectEqualSlices(i32, &.{ if (li == 2) 0 else window, 128 }, &.{ at[2].int(6), at[2].int(7) });
            } else try expectRope(r, at[0], li, sc.q, sc.k, 2, 1, qk);
            const attn = at[per - 1];
            try t.expectEqual(fake.Op.attention, attn.op);
            try t.expectEqualSlices(u64, &.{ sc.positions, if (is_tree) sc.tree_masks else 0, if (is_tree) sc.tree_base_dev else 0 }, attn.args[8..11]);
        }
    }
}

test "muse_glimmer nvfp4 tree: tree and chain captures of one width stay apart in the target and the drafter" {
    const r = try Rig.init(.{ .graphs = true });
    defer r.deinit();
    const tokens = [_]u32{ 1, 2, 3, 4 };
    for (0..3) |_| {
        try r.engine.forwardChains(&.{.{ .slot = 0, .p0 = 0, .tokens = &tokens }}, 0, 4);
        try r.engine.forwardTree(0, 0, &tokens, &.{ -1, 0, 0, 2 });
        try r.dr.runDraft(r.s, &r.w, 0, 1, 4, 0, 0, true);
        try r.dr.runDraftTree(r.s, &r.w, 0, 1, 4, .{}, true);
    }
    try t.expectEqual(@as(u64, 2), r.engine.graphs.captures);
    try t.expectEqual(@as(u64, 4), r.engine.graphs.replays);
    try t.expectEqual(@as(u64, 2), r.dr.draft_graphs.captures);
    try t.expectEqual(@as(u64, 4), r.dr.draft_graphs.replays);
    try t.expectEqual(@as(usize, 9), r.gpu.ran(.kv_rows)); // three rounds of three layers
    try t.expectEqual(@as(usize, 3), r.gpu.linear_walks);
    try t.expectEqual(@as(usize, 3), r.gpu.walks.items.len);
}
