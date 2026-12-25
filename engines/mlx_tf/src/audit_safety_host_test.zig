//! Host-only memory-safety, lifetime, and bounds tests for mlx_tf.
const std = @import("std");
const st = @import("safetensors.zig");
const config = @import("config.zig");
const mtl = @import("metal4.zig");
const tok_tekken = @import("tokenizer_tekken.zig");
const small_chk = @import("weights_small_check.zig");
const moe_chk = @import("weights_moe_check.zig");
const vision = @import("vision.zig");
const vision_fwd = @import("vision_forward.zig");
const convert_out = @import("convert_out.zig");
const c_safety = @import("c_api_safety.zig");
const batch_single = @import("batch_single.zig");
const weights = @import("weights.zig");
const weights_load = @import("weights_load.zig");

const ModelConfig = config.ModelConfig;

fn makeCheckpoint(a: std.mem.Allocator, entries: []const struct { []const u8, st.Tensor }) !st.Checkpoint {
    var ck: st.Checkpoint = .{ .a = a };
    errdefer ck.tensors.deinit(a);
    for (entries) |e| try ck.tensors.put(a, e[0], e[1]);
    return ck;
}

test "audit safety: tekken duplicate special rank OOM does not double-free" {
    const a = std.testing.allocator;
    const raw =
        \\{"config":{"default_num_special_tokens":4,"default_vocab_size":8},
        \\"special_tokens":[{"rank":0,"token_str":"<s>"},{"rank":0,"token_str":"<dup>"}],
        \\"vocab":[]}
    ;
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var tok = try tok_tekken.loadTekkenJson(alloc, raw);
            tok.deinit();
        }
    };
    try std.testing.checkAllAllocationFailures(a, Runner.run, .{});
}

fn testCfg(kind: config.LayerKind) ModelConfig {
    var c: ModelConfig = .{
        .hidden_size = 4,
        .intermediate_size = 8,
        .num_layers = 1,
        .vocab_size = 4,
        .num_heads = 2,
        .num_kv_heads = 1,
        .head_dim = 2,
        .rms_eps = 1e-6,
        .rope_dims = 2,
        .rope_theta = 1e4,
        .has_qk_norm = true,
    };
    c.layer_kinds[0] = kind;
    return c;
}

test "audit safety: checkSmallSources refuses oversized norms, rank-0 short_conv, and oversized biases" {
    const a = std.testing.allocator;
    var raw: [128]u8 = @splat(0);

    {
        const c = testCfg(.full);
        var ck = try makeCheckpoint(a, &.{
            .{ "model.layers.0.input_layernorm.weight", .{ .bytes = raw[0..32], .dtype = .bf16, .shape = .{ 16, 0, 0, 0, 0, 0 }, .rank = 1 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, small_chk.checkSmallSources(&ck, c, "model."));
    }

    {
        const c = testCfg(.full);
        var ck = try makeCheckpoint(a, &.{
            .{ "model.layers.0.self_attn.q_norm.weight", .{ .bytes = raw[0..32], .dtype = .bf16, .shape = .{ 16, 0, 0, 0, 0, 0 }, .rank = 1 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, small_chk.checkSmallSources(&ck, c, "model."));
    }

    {
        var c = testCfg(.short_conv);
        c.conv_l_cache = 3;
        c.conv_bias = true;
        var ck = try makeCheckpoint(a, &.{
            .{ "model.layers.0.conv.conv.weight", .{ .bytes = raw[0..2], .dtype = .bf16, .shape = .{ 0, 0, 0, 0, 0, 0 }, .rank = 0 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, small_chk.checkSmallSources(&ck, c, "model."));
    }

    {
        var c = testCfg(.short_conv);
        c.conv_l_cache = 3;
        c.conv_bias = true;
        var ck = try makeCheckpoint(a, &.{
            .{ "model.layers.0.conv.in_proj.bias", .{ .bytes = raw[0..64], .dtype = .bf16, .shape = .{ 32, 0, 0, 0, 0, 0 }, .rank = 1 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, small_chk.checkSmallSources(&ck, c, "model."));
    }

    {
        var c = testCfg(.full);
        c.use_mla = true;
        c.kv_lora_rank = 4;
        var ck = try makeCheckpoint(a, &.{
            .{ "model.layers.0.self_attn.kv_a_layernorm.weight", .{ .bytes = raw[0..64], .dtype = .bf16, .shape = .{ 32, 0, 0, 0, 0, 0 }, .rank = 1 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, small_chk.checkSmallSources(&ck, c, "model."));
    }
}

test "audit safety: vision acquireVisionPipelines releases every acquired resource on partial failure" {
    const Res = struct { id: usize };
    const FakeCtx = struct {
        fail_at: usize,
        calls: usize = 0,
        live: [8]bool = @splat(false),
        freed: usize = 0,

        fn next(self: *@This()) !Res {
            self.calls += 1;
            if (self.calls == self.fail_at) return error.PipelineFailed;
            self.live[self.calls] = true;
            return .{ .id = self.calls };
        }
        pub fn compileSource(self: *@This(), _: []const u8, _: u8) !Res {
            return self.next();
        }
        pub fn makePipeline(self: *@This(), _: Res, _: []const u8) !Res {
            return self.next();
        }
        pub fn release(self: *@This(), r: Res) void {
            std.debug.assert(self.live[r.id]);
            self.live[r.id] = false;
            self.freed += 1;
        }
    };

    for (1..8) |fail_at| {
        var ctx = FakeCtx{ .fail_at = fail_at };
        try std.testing.expectError(error.PipelineFailed, vision.acquireVisionPipelines(&ctx, Res, Res, "src", @as(u8, 0)));
        try std.testing.expectEqual(fail_at - 1, ctx.freed);
        for (ctx.live) |is_live| try std.testing.expect(!is_live);
    }

    var ok = FakeCtx{ .fail_at = 99 };
    const built = try vision.acquireVisionPipelines(&ok, Res, Res, "src", @as(u8, 0));
    try std.testing.expectEqual(@as(usize, 1), built.lib.id);
    try std.testing.expectEqual(@as(usize, 7), built.pipes[5].id);
    try std.testing.expectEqual(@as(usize, 0), ok.freed);
}

test "audit safety: vision work buffers stay retained while GPU work is pending and SigLIP pooling rejects zero" {
    const FakeCtx = struct {
        pending: bool = false,
        commits: usize = 0,
        freed: usize = 0,
        next_id: usize = 1,
        dummy: [16]u8 = @splat(0),

        pub fn hasPendingWork(self: *const @This()) bool {
            return self.pending;
        }
        pub fn allocBuffer(self: *@This(), len: usize) !mtl.Buffer {
            const id = self.next_id;
            self.next_id += 1;
            return .{ .id = @ptrFromInt(id * 8), .gpu_addr = id, .ptr = &self.dummy, .len = len };
        }
        pub fn freeBuffer(self: *@This(), _: mtl.Buffer) void {
            std.debug.assert(!self.pending);
            self.freed += 1;
        }
        pub fn commitResidency(self: *@This()) void {
            self.commits += 1;
        }
    };

    var ctx = FakeCtx{};
    var slots: [11]?mtl.Buffer = @splat(null);
    _ = try vision_fwd.allocWorkSlot(&ctx, &slots[0], 16);
    _ = try vision_fwd.allocWorkSlot(&ctx, &slots[1], 16);

    ctx.pending = true;
    try std.testing.expect(!vision.releaseRetainedWorkSlots(&ctx, &slots));
    try std.testing.expectEqual(@as(usize, 0), ctx.freed);
    try std.testing.expect(slots[0] != null and slots[1] != null);

    ctx.pending = false;
    try std.testing.expect(vision.releaseRetainedWorkSlots(&ctx, &slots));
    try std.testing.expectEqual(@as(usize, 2), ctx.freed);
    try std.testing.expectEqual(@as(usize, 1), ctx.commits);
    try std.testing.expect(slots[0] == null and slots[1] == null);

    const bad_siglip: vision.VisionConfig = .{
        .kind = .gemma3_siglip,
        .hidden_size = 32,
        .intermediate_size = 64,
        .num_heads = 2,
        .patch_size = 2,
        .image_size = 8,
        .mm_tokens_per_image = 0,
    };
    try std.testing.expectError(error.InvalidVisionGeometry, vision_fwd.checkPatchGeometry(bad_siglip, 12, 16 * 12, 4, 4));
}

test "audit safety: convert_out commitQuantized and commitOwned have zero leaks or double-frees on OOM" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var list: std.ArrayList(convert_out.OutTensor) = .empty;
            defer convert_out.deinitAll(alloc, &list);

            var own_q = true;
            const c = try alloc.alloc(u8, 16);
            errdefer if (own_q) alloc.free(c);
            const s = try alloc.alloc(u8, 8);
            errdefer if (own_q) alloc.free(s);
            const b = try alloc.alloc(u8, 8);
            errdefer if (own_q) alloc.free(b);
            own_q = false;
            try convert_out.commitQuantized(alloc, &list, "m.w", 2, .{ 4, 1, 0, 0, 0, 0 }, .{ 4, 1, 0, 0, 0, 0 }, c, s, b);

            const k = try alloc.dupe(u8, "m.norm.weight");
            var own_k = true;
            errdefer if (own_k) alloc.free(k);
            const d = try alloc.alloc(u8, 8);
            own_k = false;
            try convert_out.commitOwned(alloc, &list, k, "BF16", .{ 4, 0, 0, 0, 0, 0 }, 1, d);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}

test "audit safety: c_api loadEngineWith tears down every acquired child resource on failure" {
    const a = std.testing.allocator;
    const Tracker = struct {
        live: [10]bool = @splat(false),
        order: [16]u8 = @splat(0),
        order_len: usize = 0,
        fail_stage: u8 = 99,
        is_ergo: bool = false,

        fn acquire(self: *@This(), stage: u8) !void {
            if (self.fail_stage == stage) return error.InitFailed;
            self.live[stage] = true;
        }
        fn drop(self: *@This(), stage: u8) void {
            std.debug.assert(self.live[stage]);
            self.live[stage] = false;
            self.order[self.order_len] = stage;
            self.order_len += 1;
        }
    };
    const Handle = struct {
        t: *Tracker,
        stage: u8,
        force_simd: bool = false,
        pub fn deinit(self: *@This()) void {
            self.t.drop(self.stage);
        }
        pub fn deviceName(_: *const @This()) []const u8 {
            return "FakeGPU";
        }
    };
    const FakeEngine = struct {
        a: std.mem.Allocator,
        ctx: Handle,
        tok: Handle,
        model: Handle,
        dflash: ?Handle = null,
        dflash_dec: ?Handle = null,
        ergo_dspark: ?Handle = null,
        ergo_dspark_dec: ?u8 = null,
        cross_model: ?Handle = null,
        cross_dec: ?Handle = null,
        copy_dec: Handle,
        vision: ?u8 = null,
        max_streams: usize,
        device_cstr: [128]u8 = @splat(0),
        arch_cstr: [64]u8 = @splat(0),
    };
    const FakeHooks = struct {
        t: *Tracker,
        pub fn initContext(self: @This(), _: usize) !Handle {
            try self.t.acquire(1);
            return .{ .t = self.t, .stage = 1 };
        }
        pub fn loadTokenizer(self: @This(), _: std.mem.Allocator, _: []const u8) !Handle {
            try self.t.acquire(2);
            return .{ .t = self.t, .stage = 2 };
        }
        pub fn initModel(self: @This(), _: std.mem.Allocator, _: *Handle, _: []const u8, _: u32, _: bool) !Handle {
            try self.t.acquire(3);
            return .{ .t = self.t, .stage = 3 };
        }
        pub fn archName(_: @This(), _: *const Handle) []const u8 {
            return "test";
        }
        pub fn isErgo(self: @This(), _: *const Handle) bool {
            return self.t.is_ergo;
        }
        pub fn initCopyDec(self: @This(), _: std.mem.Allocator, _: usize) !Handle {
            try self.t.acquire(4);
            return .{ .t = self.t, .stage = 4 };
        }
        pub fn initErgoDspark(self: @This(), _: std.mem.Allocator, _: *Handle, _: *Handle, _: []const u8) !Handle {
            try self.t.acquire(5);
            return .{ .t = self.t, .stage = 5 };
        }
        pub fn initErgoDsparkDec(_: @This(), _: std.mem.Allocator, _: *Handle) u8 {
            return 1;
        }
        pub fn initDflash(self: @This(), _: std.mem.Allocator, _: *Handle, _: *Handle, _: []const u8) !Handle {
            try self.t.acquire(6);
            return .{ .t = self.t, .stage = 6 };
        }
        pub fn initDflashDec(self: @This(), _: std.mem.Allocator, _: *Handle, _: u32) !Handle {
            try self.t.acquire(7);
            return .{ .t = self.t, .stage = 7 };
        }
        pub fn initCrossModel(self: @This(), _: std.mem.Allocator, _: *Handle, _: []const u8, _: u32) !Handle {
            try self.t.acquire(8);
            return .{ .t = self.t, .stage = 8 };
        }
        pub fn initCrossDec(self: @This(), _: std.mem.Allocator, _: *Handle, _: *Handle, _: u32) !Handle {
            try self.t.acquire(9);
            return .{ .t = self.t, .stage = 9 };
        }
        pub fn tryInitVision(_: @This(), _: std.mem.Allocator, _: *Handle, _: []const u8) ?u8 {
            return null;
        }
    };

    // Fail at every stage across dflash and cross-draft paths: zero live resources remain.
    for ([_]u8{ 1, 2, 3, 4, 6, 7 }) |stage| {
        var tr = Tracker{ .fail_stage = stage };
        try std.testing.expectError(
            error.InitFailed,
            c_safety.loadEngineWith(FakeEngine, FakeHooks{ .t = &tr }, a, "m", "df", null, 128, 1, false),
        );
        for (tr.live) |is_live| try std.testing.expect(!is_live);
    }
    for ([_]u8{ 8, 9 }) |stage| {
        var tr = Tracker{ .fail_stage = stage };
        try std.testing.expectError(
            error.InitFailed,
            c_safety.loadEngineWith(FakeEngine, FakeHooks{ .t = &tr }, a, "m", null, "cd", 128, 1, false),
        );
        for (tr.live) |is_live| try std.testing.expect(!is_live);
    }
}

test "audit safety: c_api_safety collectImages bounds and repetition_penalty sanitization" {
    const FakeEnc = struct {
        calls: usize = 0,
        toks: u32 = 4,
        hidden: u32 = 3,
        bad_len: bool = false,

        pub fn encodeImage(self: *@This(), a: std.mem.Allocator, _: []const u8) !vision.EncodedImage {
            self.calls += 1;
            const n: usize = @as(usize, self.toks) * @as(usize, self.hidden);
            const embs = try a.alloc(u16, if (self.bad_len and n > 0) n - 1 else n);
            @memset(embs, 0x3F80);
            return .{ .embs = embs, .num_tokens = self.toks, .hidden_size = self.hidden, .grid_h = 2, .grid_w = 2 };
        }
    };

    const a = std.testing.allocator;
    const p2 = [_]?[*:0]const u8{ "a.png", "b.png" };
    var enc = FakeEnc{};
    try std.testing.expectError(error.TooManyImages, c_safety.collectImages(a, &enc, &p2, 64, 1, 1024));
    try std.testing.expectError(error.InvalidImagePath, c_safety.collectImages(a, &enc, &.{null}, 64, 4, 1024));
    try std.testing.expectError(error.InvalidImagePath, c_safety.collectImages(a, &enc, &.{""}, 64, 4, 1024));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);

    var enc_ctx = FakeEnc{ .toks = 5, .hidden = 2 };
    try std.testing.expectError(error.ContextLengthExceeded, c_safety.collectImages(a, &enc_ctx, &p2, 10, 4, 4096));
    var enc_b = FakeEnc{ .toks = 4, .hidden = 4 };
    try std.testing.expectError(error.EmbeddingBudgetExceeded, c_safety.collectImages(a, &enc_b, &p2, 64, 4, 20 * 2));
    var enc_bad = FakeEnc{ .bad_len = true };
    try std.testing.expectError(error.InvalidImageEmbedding, c_safety.collectImages(a, &enc_bad, &p2, 64, 4, 1024));

    const OomRun = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var e = FakeEnc{ .toks = 4, .hidden = 3 };
            var batch = try c_safety.collectImages(alloc, &e, &p2, 64, 4, 4096);
            batch.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, OomRun.run, .{});

    try std.testing.expectEqual(@as(f32, 1.0), c_safety.sanitizeRepetitionPenalty(std.math.inf(f32)));
    try std.testing.expectEqual(@as(f32, 1.0), c_safety.sanitizeRepetitionPenalty(std.math.nan(f32)));
    try std.testing.expectEqual(@as(f32, 1.0), c_safety.sanitizeRepetitionPenalty(-1.5));
    try std.testing.expectEqual(@as(f32, 1.25), c_safety.sanitizeRepetitionPenalty(1.25));
    try std.testing.expect(!c_safety.hasActivePenalties(std.math.inf(f32), 0.0, 0.0));
}

test "audit safety: batch_single selects prefill GDN scratch sized for max_rows" {
    const FakeModel = struct {
        gdn_verify_buf: usize = 128,
        gdn_vl: usize = 128,
        gdn_prefill_buf: usize = 512,
        gdn_pf_vl: usize = 512,
    };
    const m = FakeModel{};
    const s = batch_single.selectSingleStreamGdnScratch(&m);
    try std.testing.expectEqual(@as(usize, 512), s.buf);
    try std.testing.expectEqual(@as(usize, 512), s.lay);
}

test "audit safety: weights_load openStoresWith frees tfq3 on tfq5/ckpt failure and allocTracked frees on OOM" {
    const a = std.testing.allocator;
    const Store = struct {
        freed: *usize,
        pub fn deinit(self: *@This()) void {
            self.freed.* += 1;
        }
    };
    const Hooks = struct {
        fail_step: u8,
        t3_freed: *usize,
        t5_freed: *usize,
        pub fn openTfq3(self: @This(), _: std.mem.Allocator, _: u8, _: []const u8) !?Store {
            return .{ .freed = self.t3_freed };
        }
        pub fn openTfq5(self: @This(), _: std.mem.Allocator, _: u8, _: []const u8) !?Store {
            if (self.fail_step == 2) return error.Tfq5Failed;
            return .{ .freed = self.t5_freed };
        }
        pub fn openCkpt(self: @This(), _: std.mem.Allocator, _: []const u8) !u8 {
            if (self.fail_step == 3) return error.CkptFailed;
            return 1;
        }
    };

    var t3_f: usize = 0;
    var t5_f: usize = 0;
    try std.testing.expectError(
        error.Tfq5Failed,
        weights_load.openStoresWith(Store, Store, u8, Hooks{ .fail_step = 2, .t3_freed = &t3_f, .t5_freed = &t5_f }, a, @as(u8, 0), "d"),
    );
    try std.testing.expectEqual(@as(usize, 1), t3_f);
    try std.testing.expectEqual(@as(usize, 0), t5_f);

    try std.testing.expectError(
        error.CkptFailed,
        weights_load.openStoresWith(Store, Store, u8, Hooks{ .fail_step = 3, .t3_freed = &t3_f, .t5_freed = &t5_f }, a, @as(u8, 0), "d"),
    );
    try std.testing.expectEqual(@as(usize, 2), t3_f);
    try std.testing.expectEqual(@as(usize, 1), t5_f);

    const FakeGpu = struct {
        allocs: usize = 0,
        frees: usize = 0,
        dummy: [8]u8 = @splat(0),
        pub fn allocBuffer(self: *@This(), len: usize) !mtl.Buffer {
            self.allocs += 1;
            return .{ .id = @ptrFromInt(8), .gpu_addr = 8, .ptr = &self.dummy, .len = len };
        }
        pub fn freeBuffer(self: *@This(), _: mtl.Buffer) void {
            self.frees += 1;
        }
    };
    const FakeWeights = struct {
        a: std.mem.Allocator,
        buffers: std.ArrayList(mtl.Buffer) = .empty,
        total_bytes: usize = 0,
    };
    var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var fw = FakeWeights{ .a = fa.allocator() };
    var fg = FakeGpu{};
    try std.testing.expectError(error.OutOfMemory, weights.allocTracked(&fw, &fg, 64));
    try std.testing.expectEqual(@as(usize, 1), fg.allocs);
    try std.testing.expectEqual(@as(usize, 1), fg.frees);
}

test "audit safety: checkRoutedSources validates quantized Layout A and Layout C against rank-0/div0/missing scales" {
    const a = std.testing.allocator;
    var raw: [512]u8 = @splat(0);

    // Quantized Layout A with rank-0 scales must return InvalidCheckpoint, not underflow shape[rank - 1].
    {
        var ck = try makeCheckpoint(a, &.{
            .{ "m.layers.0.mlp.switch_mlp.gate_proj.weight", .{ .bytes = raw[0..32], .dtype = .u32, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.up_proj.weight", .{ .bytes = raw[0..32], .dtype = .u32, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.down_proj.weight", .{ .bytes = raw[0..64], .dtype = .u32, .shape = .{ 2, 8, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.gate_proj.scales", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 0, 0, 0, 0, 0, 0 }, .rank = 0 } },
            .{ "m.layers.0.mlp.switch_mlp.gate_proj.biases", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.up_proj.scales", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.up_proj.biases", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.down_proj.scales", .{ .bytes = raw[0..32], .dtype = .bf16, .shape = .{ 2, 8, 1, 0, 0, 0 }, .rank = 3 } },
            .{ "m.layers.0.mlp.switch_mlp.down_proj.biases", .{ .bytes = raw[0..32], .dtype = .bf16, .shape = .{ 2, 8, 1, 0, 0, 0 }, .rank = 3 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.InvalidCheckpoint, moe_chk.checkRoutedSources(&ck, "m.", 0, "mlp.", 2, 4, 8));

        // Fix gate_proj.scales to valid rank-3 [2,4,1] -> must pass!
        try ck.tensors.put(a, "m.layers.0.mlp.switch_mlp.gate_proj.scales", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 2, 4, 1, 0, 0, 0 }, .rank = 3 });
        try moe_chk.checkRoutedSources(&ck, "m.", 0, "mlp.", 2, 4, 8);

        // Corrupt up_proj.weight length -> must fail!
        try ck.tensors.put(a, "m.layers.0.mlp.switch_mlp.up_proj.weight", .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 2, 2, 1, 0, 0, 0 }, .rank = 3 });
        try std.testing.expectError(error.InvalidCheckpoint, moe_chk.checkRoutedSources(&ck, "m.", 0, "mlp.", 2, 4, 8));
    }

    // Quantized Layout C missing expert 1 scales must return MissingTensor instead of silently passing.
    {
        var ck = try makeCheckpoint(a, &.{
            .{ "m.layers.0.mlp.experts.0.gate_proj.weight", .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.gate_proj.scales", .{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.gate_proj.biases", .{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.up_proj.weight", .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.up_proj.scales", .{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.up_proj.biases", .{ .bytes = raw[0..8], .dtype = .bf16, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.down_proj.weight", .{ .bytes = raw[0..32], .dtype = .u32, .shape = .{ 8, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.down_proj.scales", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 8, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.0.down_proj.biases", .{ .bytes = raw[0..16], .dtype = .bf16, .shape = .{ 8, 1, 0, 0, 0, 0 }, .rank = 2 } },
            .{ "m.layers.0.mlp.experts.1.gate_proj.weight", .{ .bytes = raw[0..16], .dtype = .u32, .shape = .{ 4, 1, 0, 0, 0, 0 }, .rank = 2 } },
        });
        defer ck.tensors.deinit(a);
        try std.testing.expectError(error.MissingTensor, moe_chk.checkRoutedSources(&ck, "m.", 0, "mlp.", 2, 4, 8));
    }
}

test "audit safety: checkedSmallBytesNemotron and checkedSmallBytesStandard refuse overflowing configs" {
    const base: ModelConfig = .{
        .hidden_size = 64,
        .intermediate_size = 128,
        .num_layers = 1,
        .vocab_size = 32,
        .num_heads = 2,
        .num_kv_heads = 1,
        .head_dim = 32,
        .rms_eps = 1e-6,
        .rope_dims = 32,
        .rope_theta = 1e4,
    };
    var mamba_cfg = base;
    mamba_cfg.layer_kinds[0] = .mamba;
    try std.testing.expectError(error.IntegerOverflow, small_chk.checkedSmallBytesNemotron(mamba_cfg, std.math.maxInt(usize) - 10));
    var big_h = mamba_cfg;
    big_h.hidden_size = std.math.maxInt(usize) / 2 + 1;
    try std.testing.expectError(error.IntegerOverflow, small_chk.checkedSmallBytesNemotron(big_h, 128));
    try std.testing.expectError(error.IntegerOverflow, small_chk.checkedSmallBytesStandard(big_h, 64));
    var big_moe = mamba_cfg;
    big_moe.layer_kinds[0] = .moe;
    big_moe.n_routed_experts = std.math.maxInt(usize) / 32;
    try std.testing.expectError(error.IntegerOverflow, small_chk.checkedSmallBytesNemotron(big_moe, 128));
    try std.testing.expectEqual(@as(usize, 256), try small_chk.checkedSmallBytesNemotron(mamba_cfg, 128));
    var full_cfg = base;
    full_cfg.layer_kinds[0] = .full;
    try std.testing.expectEqual(@as(usize, 512), try small_chk.checkedSmallBytesStandard(full_cfg, 64));
}

test {
    _ = c_safety;
    _ = @import("c_api_rules.zig");
}
