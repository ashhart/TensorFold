//! Qwen3.8-27B-class witness tests: paths, load builds and pipeline selections, DFlash2 files/options and mutations.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const q = @import("tensorfold").qwen27;
const witness = @import("qwen27_witness.zig");
const t = std.testing;

const Checkpoint = struct {
    tmp: t.TmpDir,
    dir: []const u8,

    fn init(a: std.mem.Allocator, size: usize) !Checkpoint {
        return initConfig(a, "{\"model_type\":\"qwen3_5\"}", size);
    }

    fn initConfig(a: std.mem.Allocator, config: []const u8, size: usize) !Checkpoint {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
        var c: Checkpoint = .{ .tmp = tmp, .dir = try tmp.dir.realPathFileAlloc(t.io, ".", a) };
        try c.shard(a, "model.safetensors", size, 0, null);
        return c;
    }

    fn shard(c: *Checkpoint, a: std.mem.Allocator, name: []const u8, size: usize, at: usize, byte: ?u8) !void {
        const header = try std.fmt.allocPrint(a, "{{\"w\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ size, size });
        const bytes = try a.alloc(u8, 8 + header.len + size);
        std.mem.writeInt(u64, bytes[0..8], header.len, .little);
        @memcpy(bytes[8..][0..header.len], header);
        @memset(bytes[8 + header.len ..], 0x11);
        if (byte) |b| bytes[8 + header.len + at] = b;
        try rewriteBytes(c.tmp.dir, name, bytes);
    }

    fn rewriteFile(c: *Checkpoint, name: []const u8, data: []const u8) !void {
        try rewriteBytes(c.tmp.dir, name, data);
    }
};

fn rewriteBytes(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    const before = dir.statFile(t.io, name, .{}) catch null;
    try dir.writeFile(t.io, .{ .sub_path = name, .data = data });
    if (before) |s| {
        const f = try dir.openFile(t.io, name, .{ .mode = .read_write });
        defer f.close(t.io);
        try f.setTimestamps(t.io, .{ .modify_timestamp = .{ .new = s.mtime.addDuration(.fromSeconds(1)) } });
    }
}

const row: api.profile.Entry = .{ .id = .TF_QWEN_KV_PAGES_ALL, .families = &.{"qwen3_5"}, .backend = "metal", .class = .arithmetic, .syntax = .one, .effect = "test arithmetic", .evidence = "test fixture" };
const Env = struct {
    var value: ?[:0]const u8 = null;
    fn read(_: [:0]const u8) ?[:0]const u8 {
        return value;
    }
};

const Mac = struct {
    path: []const u8 = "qwen3_5-27b/metal/tp1/mlx-q4g64/text",
    kernels: [32]u8 = @splat(0x4b),
    device: []const u8 = "Apple M5 Max",
    tensor_units: bool = true,
    words: [11]u64 = .{ 32768, 4, 512, 16, 0, 0, 1, 0, 0, 0, 0 },
};

fn baseDraftFacts() witness.DraftFacts {
    return .{
        .config = .{},
        .mode = .prepared_q4_reference,
        .quantization_verified = true,
        .default_proposal_parity = false,
        .preparation_sha256 = @splat(0x5a),
        .prepared_kind = 2,
        .prepared_count = 47,
        .head_n = q.dflash.runtime_head.width,
        .head_k = 5120,
        .head_bits = 4,
        .head_group = 64,
        .head_tile = 32,
        .head_raw = true,
        .head_remapped = true,
        .head_spans = q.dflash.runtime_head.spans,
        .tree_block = 16,
        .absorb_batch = false,
        .nodes = 15,
        .draft_slots = 8,
        .adaptive_block = false,
        .slot_resume = true,
        .serial_copy_match = 5,
        .copy_rows = 48,
    };
}

fn opened(dir: []const u8, extra_dir: ?[]const u8, mac: Mac, draft: ?witness.DraftFacts) !*witness.Witness {
    const w = try witness.Witness.openWithExtra(t.allocator, t.io, dir, extra_dir, .{});
    if (draft) |d| witness.setDrafted(w, mac.path, mac.kernels, mac.device, mac.tensor_units, mac.words, d) else witness.set(w, mac.path, mac.kernels, mac.device, mac.tensor_units, mac.words);
    w.backend.profile = .{ .family = "qwen3_5", .backend = "metal", .entries = &.{row}, .environment = Env.read };
    return w;
}

fn settle(w: *witness.Witness) api.execution_witness.Facts {
    w.wait();
    return w.source().facts();
}

fn dense27() q.config.Config {
    return .{ .hidden = 5120, .intermediate = 17408, .layers = 64, .vocab = 248320, .heads = 24, .kv_heads = 4, .head_dim = 256, .k_heads = 16, .v_heads = 48, .dk = 128, .dv = 128, .conv_kernel = 4, .eps = 1e-6, .rope_dims = 64, .rope_theta = 1e7 };
}

fn moe122() q.config.Config {
    return .{ .hidden = 3072, .intermediate = 1024, .layers = 48, .vocab = 248320, .heads = 32, .kv_heads = 2, .head_dim = 256, .k_heads = 16, .v_heads = 64, .dk = 128, .dv = 128, .conv_kernel = 4, .eps = 1e-6, .rope_dims = 64, .rope_theta = 1e7, .experts = 256, .top_k = 8, .moe_intermediate = 1024, .renorm = true };
}

fn steering() api.glp.Glp {
    return .{ .alpha = 1, .vector = .{
        .alpha = 1,
        .hook_point = "",
        .derived_at = "",
        .base_model = "",
        .base_revision = "",
        .method = "",
        .contrast = "",
        .width = 0,
        .layers = &.{},
        .sha256 = @splat(0),
        .claims_digest = false,
        .file_sha256 = @splat(0),
        .transferred = false,
    } };
}

const FakeMap = struct {
    n: usize = 0,
    pub fn count(m: FakeMap) usize {
        return m.n;
    }
};

const FakeDraftModel = struct {
    graph: struct { config: q.dflash.config.Config = .{} } = .{},
    preparation: q.dflash.operators.Preparation = .{ .mode = .prepared_q4_reference, .quantization_verified = true, .source_sha256 = @splat(0x3c) },
    tree_block: u32 = 16,
    absorb_batch: bool = false,
    backend: struct {
        prepared: FakeMap = .{},
        tiled: FakeMap = .{ .n = 47 },
        head: struct {
            linear: q.projection.Linear = .{ .words = .{ .buffer = undefined }, .pairs = .{ .buffer = undefined }, .n = q.dflash.runtime_head.width, .k = 5120, .tile = 32, .slices = 1, .raw = null },
            ids: ?u8 = 1,
        } = .{},
    } = .{},
    pub fn dflash(m: *FakeDraftModel) ?*FakeDraftModel {
        return m;
    }
};

const FakeDraft = struct { model: *FakeDraftModel };

const BindHost = struct {
    model: struct {
        ane: ?u8 = null,
        idle_release: ?u8 = null,
        steer: ?u8 = null,
        config: q.config.Config = dense27(),
        widths_tag: u64 = 0,
        device: Device = .{},
    } = .{},
    draft: ?FakeDraft = null,
    mtp: ?u8 = null,
    sn_mtp: ?u8 = null,
    vision: ?u8 = null,
    host: struct {
        info_: struct { context_window: u64 = 32768 } = .{},
        lone: ?u8 = null,
    } = .{},
    runner: struct { slots: u64 = 4, kv_step: ?u64 = null } = .{},
    back: struct {
        chunk: u64 = 512,
        window: u64 = 16,
        copies: bool = false,
        nodes: u32 = 15,
        draft_slots: u32 = 8,
        draft_block: struct { enabled: bool = false } = .{},
        slot_resume: bool = true,
        serial_copy_match: i64 = 5,
        copy_rows: u32 = 48,
    } = .{},

    const Device = struct {
        pub fn name(_: *const @This()) [*:0]const u8 {
            return "host device";
        }

        pub fn tensorUnits(_: *const @This()) bool {
            return true;
        }
    };
};

test "execution witness: Qwen3.8-27B-class wants the flag, one Mac, text with optional drafter, and no SenseNova" {
    const on: api.Open = .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true };
    try t.expect(witness.wanted(on));
    try t.expect(witness.wanted(.{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .drafter = "d" }));
    try t.expect(witness.wanted(.{ .dir = "m", .model_type = "qwen3_5_moe", .execution_witness = true }));
    try t.expect(!witness.wanted(.{ .dir = "m", .model_type = "qwen3_5" }));
    try t.expect(!witness.wanted(.{ .dir = "m", .model_type = "sensenova_loop", .execution_witness = true }));
    const variants = [_]api.Open{
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .tp = 2 },
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .vision = .{} },
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .mtp_drafts = 2 },
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .learn = "x" },
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .glp = steering() },
        .{ .dir = "m", .model_type = "qwen3_5", .execution_witness = true, .drafter = "d", .glp = steering() },
    };
    for (variants) |o| try t.expect(!witness.wanted(o));
}

test "execution witness: 9B, 27B, 122B MoE, and drafted 27B take their paths; 35B MoE, mixed, EXL3, tied and v1 do not" {
    var c = dense27();
    try t.expectEqualStrings("qwen3_5-27b/metal/tp1/mlx-q4g64/text", witness.pathOf(c, 0).?);
    try t.expectEqualStrings(witness.drafted_27b_path, witness.draftedPathOf(c, 0, .{}).?);
    try t.expect(witness.draftedPathOf(c, 0, .{ .variant = .v1 }) == null);
    try t.expect(witness.draftedPathOf(c, 0, .{ .block = 16 }) == null);
    try t.expect(witness.draftedPathOf(c, 0x1235, .{}) == null);
    try t.expect(witness.pathOf(c, 0x1235) == null);
    inline for (.{ .{ "tied_head", true }, .{ "exl3", true }, .{ "looped", true }, .{ "ranks", 2 } }) |bad| {
        var x = dense27();
        @field(x, bad[0]) = bad[1];
        try t.expect(witness.pathOf(x, 0) == null);
        try t.expect(witness.draftedPathOf(x, 0, .{}) == null);
    }
    c.hidden = 4096;
    c.layers = 32;
    try t.expectEqualStrings("qwen3_5-9b/metal/tp1/mlx-q4g64/text", witness.pathOf(c, 0).?);
    try t.expect(witness.draftedPathOf(c, 0, .{}) == null);
    c.layers = 64;
    try t.expect(witness.pathOf(c, 0) == null);
    c = moe122();
    try t.expectEqualStrings(witness.moe_122b_path, witness.pathOf(c, 0).?);
    try t.expect(witness.draftedPathOf(c, 0, .{}) == null);
    try t.expect(witness.pathOf(c, 0x1235) == null);
    inline for (.{ .{ "experts", 128 }, .{ "top_k", 4 }, .{ "moe_intermediate", 512 }, .{ "intermediate", 512 }, .{ "hidden", 2048 }, .{ "layers", 40 }, .{ "heads", 16 }, .{ "kv_heads", 4 }, .{ "k_heads", 8 }, .{ "v_heads", 32 }, .{ "vocab", 248321 }, .{ "exl3", true }, .{ "looped", true }, .{ "tied_head", true }, .{ "ranks", 2 } }) |bad| {
        var x = moe122();
        @field(x, bad[0]) = bad[1];
        try t.expect(witness.pathOf(x, 0) == null);
    }
    const a3b: q.config.Config = .{ .hidden = 2048, .intermediate = 512, .layers = 40, .vocab = 248320, .heads = 16, .kv_heads = 2, .head_dim = 256, .k_heads = 16, .v_heads = 32, .dk = 128, .dv = 128, .conv_kernel = 4, .eps = 1e-6, .rope_dims = 64, .rope_theta = 1e7, .experts = 256, .top_k = 8, .moe_intermediate = 512, .renorm = true };
    try t.expect(witness.pathOf(a3b, 0) == null);
}

test "execution witness: drafted bind requires matching drafter stamps, valid prep/head, and excludes MTP" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var target = try Checkpoint.init(arena.allocator(), 4096);
    defer target.tmp.cleanup();
    var drafter = try Checkpoint.init(arena.allocator(), 4096);
    defer drafter.tmp.cleanup();
    var dm: FakeDraftModel = .{};
    var h: BindHost = .{ .draft = .{ .model = &dm } };
    const plain_w = try witness.Witness.open(t.allocator, t.io, target.dir, .{});
    defer plain_w.close();
    try t.expect(!witness.bind(plain_w, &h)); // unstamped drafter cannot bind
    const w = try witness.Witness.openWithExtra(t.allocator, t.io, target.dir, drafter.dir, .{});
    defer w.close();
    try t.expect(witness.bind(w, &h));
    try t.expectEqualStrings(witness.drafted_27b_path, w.path.?);
    try t.expect(w.source().drafter);
    try t.expectEqual(@as(u8, 2), w.backend.draft.?.prepared_kind);
    dm.backend.tiled.n = 0;
    dm.backend.prepared.n = 47;
    try t.expect(witness.bind(w, &h));
    try t.expectEqual(@as(u8, 1), w.backend.draft.?.prepared_kind);
    dm.preparation = .{ .mode = .bf16_reference };
    dm.backend.prepared.n = 0;
    try t.expect(witness.bind(w, &h));
    try t.expectEqual(@as(u8, 0), w.backend.draft.?.prepared_kind);
    dm.backend.tiled.n = 1;
    try t.expect(!witness.bind(w, &h)); // bf16 mode with tiled matrices fails check
    dm.backend.tiled.n = 0;
    dm.preparation = .{ .mode = .python_q4g64, .quantization_verified = true, .default_proposal_parity = true, .source_sha256 = @splat(1) };
    try t.expect(!witness.bind(w, &h));
    dm.preparation = .{ .mode = .bf16_reference };
    h.mtp = 1;
    try t.expect(!witness.bind(w, &h));
    h.mtp = null;
    h.draft = null;
    try t.expect(!witness.bind(w, &h)); // stamped drafter but no bound draft model
}

test "execution witness: the load's library builds and pipelines are watched from begin until bind or release" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try Checkpoint.init(arena.allocator(), 4096);
    defer c.tmp.cleanup();
    try t.expect(try witness.begin(t.allocator, t.io, .{ .dir = c.dir, .model_type = "qwen3_5" }) == null);
    const w = (try witness.begin(t.allocator, t.io, .{ .dir = c.dir, .model_type = "qwen3_5", .execution_witness = true })).?;
    mtl.built.report("kernel source", .{ 0, 0, 0 });
    mtl.built.reportPipeline("tf_pipe_a", false);
    try t.expectEqual(@as(usize, 2), w.backend.built.?.digests.items.len);
    witness.release(w);
    mtl.built.report("after the release", .{ 0, 0, 0 });
    mtl.built.reportPipeline("after_release", true);
    const next = (try witness.begin(t.allocator, t.io, .{ .dir = c.dir, .model_type = "qwen3_5", .execution_witness = true })).?;
    defer witness.release(next);
    try t.expect(!next.backend.built.?.missed);
}

test "execution witness: GLP steering is refused before stamping and after the model loads" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try Checkpoint.init(arena.allocator(), 4096);
    defer c.tmp.cleanup();
    const steered: api.Open = .{ .dir = c.dir, .model_type = "qwen3_5", .execution_witness = true, .glp = steering() };
    if (try witness.begin(t.allocator, t.io, steered)) |w| {
        witness.release(w);
        try t.expect(false);
    }
    const w = try opened(c.dir, null, .{}, null);
    defer w.close();
    var h: BindHost = .{};
    try t.expect(witness.bind(w, &h));
    h.model.steer = 1;
    try t.expect(!witness.bind(w, &h));
}

test "execution witness: a nested load's witness on the same thread is refused the watch, and both leave the path" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try Checkpoint.init(arena.allocator(), 4096);
    defer c.tmp.cleanup();
    const on: api.Open = .{ .dir = c.dir, .model_type = "qwen3_5", .execution_witness = true };
    const first = (try witness.begin(t.allocator, t.io, on)).?;
    defer witness.release(first);
    const second = (try witness.begin(t.allocator, t.io, on)).?;
    try t.expect(second.backend.built.?.missed);
    mtl.built.report("the nested load's build", .{ 0, 0, 0 });
    witness.release(second);
    try t.expect(first.backend.built.?.missed);
}

test "execution witness: a shard rewrite, the builds, the GPU, the shape and the profile change the 27B-class digest" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try Checkpoint.init(a, 1 << 20);
    defer c.tmp.cleanup();
    Env.value = null;
    const first = try opened(c.dir, null, .{}, null);
    defer first.close();
    const base = try first.digest();
    try t.expectEqualSlices(u8, &base, &try first.digest());
    const variants = [_]Mac{
        .{ .path = "qwen3_5-9b/metal/tp1/mlx-q4g64/text" },
        .{ .path = witness.moe_122b_path },
        .{ .kernels = @splat(0x4c) },
        .{ .device = "Apple M4 Max" },
        .{ .tensor_units = false },
        .{ .words = .{ 32768, 8, 512, 16, 0, 0, 1, 0, 0, 0, 0 } },
        .{ .words = .{ 32768, 4, 512, 16, 1, 0, 1, 0, 0, 0, 0 } },
        .{ .words = .{ 32768, 4, 512, 16, 0, 0, 1, 1, 0, 0, 0 } },
        .{ .words = .{ 32768, 4, 512, 16, 0, 0, 1, 0, 256, 0, 0 } },
        .{ .words = .{ 32768, 4, 512, 16, 0, 0, 1, 0, 0, 8, 0 } },
        .{ .words = .{ 32768, 4, 512, 16, 0, 0, 1, 0, 0, 0, 1024 } },
    };
    for (variants) |mac| {
        const other = try opened(c.dir, null, mac, null);
        defer other.close();
        try t.expect(!std.mem.eql(u8, &base, &try other.digest()));
    }
    Env.value = "1";
    try t.expect(!std.mem.eql(u8, &base, &try first.digest()));
    Env.value = null;
    try c.shard(a, "model.safetensors", 1 << 20, 700_000, 0x12);
    try t.expectError(error.FilesChanged, first.digest());
}

test "execution witness: drafted 27B detects auxiliary file, option, and pipeline mutations" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var target = try Checkpoint.init(a, 4096);
    defer target.tmp.cleanup();
    var drafter = try Checkpoint.initConfig(a, "{\"model_type\":\"qwen3\"}", 65536);
    defer drafter.tmp.cleanup();
    Env.value = null;
    const mac: Mac = .{ .path = witness.drafted_27b_path };
    const w = try opened(target.dir, drafter.dir, mac, baseDraftFacts());
    defer w.close();
    const base = try w.digest();
    const undrafted = try opened(target.dir, null, .{}, null);
    defer undrafted.close();
    try t.expect(!std.mem.eql(u8, &base, &try undrafted.digest()));
    const mutated = try mutateDraftVariants(a);
    for (mutated) |df| {
        const other = try opened(target.dir, drafter.dir, mac, df);
        defer other.close();
        try t.expect(!std.mem.eql(u8, &base, &try other.digest()));
    }
    var alt = try Checkpoint.initConfig(a, "{\"model_type\":\"qwen3\",\"block_size\":16}", 65536);
    defer alt.tmp.cleanup();
    const diff_cfg = try opened(target.dir, alt.dir, mac, baseDraftFacts());
    defer diff_cfg.close();
    try t.expect(!std.mem.eql(u8, &base, &try diff_cfg.digest()));
    try alt.rewriteFile("config.json", "{\"model_type\":\"qwen3\"}");
    try t.expectError(error.FilesChanged, diff_cfg.digest());
    try drafter.shard(a, "model.safetensors", 65536, 12345, 0x22);
    try t.expectError(error.FilesChanged, w.digest());
}

fn mutateDraftVariants(a: std.mem.Allocator) ![]witness.DraftFacts {
    var list: std.ArrayList(witness.DraftFacts) = .empty;
    const base = baseDraftFacts();
    const append = struct {
        fn add(l: *std.ArrayList(witness.DraftFacts), alloc: std.mem.Allocator, x: witness.DraftFacts) !void {
            try l.append(alloc, x);
        }
    }.add;
    inline for (.{ "quantization_verified", "default_proposal_parity", "head_raw", "head_remapped", "absorb_batch", "adaptive_block", "slot_resume" }) |field_name| {
        var d = base;
        @field(d, field_name) = !@field(base, field_name);
        try append(&list, a, d);
    }
    var m1 = base;
    m1.mode = .bf16_reference;
    try append(&list, a, m1);
    var m2 = base;
    m2.preparation_sha256[0] ^= 1;
    try append(&list, a, m2);
    var m3 = base;
    m3.prepared_kind = 1;
    try append(&list, a, m3);
    var m4 = base;
    m4.prepared_count = 46;
    try append(&list, a, m4);
    var m5 = base;
    m5.head_bits = 8;
    try append(&list, a, m5);
    var m6 = base;
    m6.head_spans[0][1] = 32;
    try append(&list, a, m6);
    var m7 = base;
    m7.tree_block = 8;
    try append(&list, a, m7);
    var m8 = base;
    m8.nodes = 7;
    try append(&list, a, m8);
    var m9 = base;
    m9.draft_slots = 2;
    try append(&list, a, m9);
    var m10 = base;
    m10.serial_copy_match = 3;
    try append(&list, a, m10);
    var m11 = base;
    m11.copy_rows = 16;
    try append(&list, a, m11);
    var m12 = base;
    m12.config.taps[0] = 6;
    try append(&list, a, m12);
    var m13 = base;
    m13.config.window = 4096;
    try append(&list, a, m13);
    return try list.toOwnedSlice(a);
}

test "execution witness: indexed extra shards hash all shards and reject unindexed extra shards" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var target = try Checkpoint.init(a, 4096);
    defer target.tmp.cleanup();
    var indexed: Checkpoint = .{ .tmp = t.tmpDir(.{}), .dir = undefined };
    defer indexed.tmp.cleanup();
    indexed.dir = try indexed.tmp.dir.realPathFileAlloc(t.io, ".", a);
    try indexed.rewriteFile("config.json", "{\"model_type\":\"qwen3\"}");
    try indexed.rewriteFile("model.safetensors.index.json", "{\"weight_map\":{\"a\":\"shard-a.safetensors\",\"b\":\"shard-b.safetensors\"}}");
    try indexed.shard(a, "shard-a.safetensors", 4096, 0, null);
    try indexed.shard(a, "shard-b.safetensors", 4096, 0, null);
    const mac: Mac = .{ .path = witness.drafted_27b_path };
    const w = try opened(target.dir, indexed.dir, mac, baseDraftFacts());
    defer w.close();
    _ = try w.digest();
    try indexed.shard(a, "shard-b.safetensors", 4096, 1024, 0x33);
    try t.expectError(error.FilesChanged, w.digest());
    var unindexed = try Checkpoint.init(a, 4096);
    defer unindexed.tmp.cleanup();
    try unindexed.shard(a, "model-00001-of-00002.safetensors", 4096, 0, null);
    try t.expectError(error.UnindexedExtraShards, witness.Witness.openWithExtra(t.allocator, t.io, target.dir, unindexed.dir, .{}));
    const failed = try witness.Witness.openOrFailedWithExtra(t.allocator, t.io, target.dir, unindexed.dir, .{});
    defer failed.close();
    try t.expect(failed.source().drafter);
    try t.expect(failed.source().facts().unknown == .hash_failed);
}

test "execution witness: drafted and undrafted engines read known once begun and reload identical" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var c = try Checkpoint.init(arena.allocator(), 4096);
    defer c.tmp.cleanup();
    var d = try Checkpoint.init(arena.allocator(), 4096);
    defer d.tmp.cleanup();
    const startup = try opened(c.dir, null, .{}, null);
    defer startup.close();
    try t.expect(startup.source().facts() == .pending);
    startup.source().start();
    const first = settle(startup).known;
    try t.expectEqualStrings("qwen3_5-27b/metal/tp1/mlx-q4g64/text", first.path);
    try t.expect(!startup.source().drafter);
    const mac: Mac = .{ .path = witness.drafted_27b_path };
    const drafted = try opened(c.dir, d.dir, mac, baseDraftFacts());
    defer drafted.close();
    try t.expect(drafted.source().facts() == .pending);
    try t.expect(drafted.source().drafter);
    drafted.source().start();
    const d1 = settle(drafted).known;
    try t.expectEqualStrings(witness.drafted_27b_path, d1.path);
    const reloaded = try opened(c.dir, d.dir, mac, baseDraftFacts());
    defer reloaded.close();
    reloaded.source().start();
    try t.expectEqualSlices(u8, &d1.digest, &settle(reloaded).known.digest);
}

test "execution witness: the serial loop's copy capacity is the resolved value the drafted witness records" {
    const lanes_text = @embedFile("qwen27_lanes.zig");
    const slots_text = @embedFile("qwen27_slots.zig");
    const read = "environment.read(u32, \"TF_Q27_COPY_ROWS\", 48)";
    // one resolution, at Metal.init; the serial loop and the witness both take that field
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, lanes_text, ".copy_rows = try platform." ++ read));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, slots_text, "environment.read(u32, \"TF_Q27_COPY_ROWS\""));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, slots_text, "const cap = b.copy_rows;"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, @embedFile("qwen27_witness.zig"), ".copy_rows = h.back.copy_rows,"));
    var facts = baseDraftFacts();
    var a: [32]u8 = undefined;
    var b: [32]u8 = undefined;
    for ([_]u64{ 48, 0 }, [_]*[32]u8{ &a, &b }) |rows, out| {
        facts.copy_rows = rows;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        const backend: witness.Qwen27 = .{ .draft = facts };
        try backend.keep(&h, t.allocator, t.io);
        h.final(out);
    }
    try t.expect(!std.mem.eql(u8, &a, &b));
}

test "execution witness: 122B MoE binds routing words, excludes drafting, and perturbs engine digest" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var target = try Checkpoint.initConfig(arena.allocator(), "{\"model_type\":\"qwen3_5_moe\"}", 4096);
    defer target.tmp.cleanup();
    var drafter = try Checkpoint.init(arena.allocator(), 4096);
    defer drafter.tmp.cleanup();
    const started = (try witness.begin(t.allocator, t.io, .{ .dir = target.dir, .model_type = "qwen3_5_moe", .execution_witness = true })).?;
    defer witness.release(started);
    try t.expectEqualStrings("qwen3_5_moe", started.backend.profile.family);
    var h: BindHost = .{ .model = .{ .config = moe122() } };
    const plain = try witness.Witness.open(t.allocator, t.io, target.dir, .{});
    defer plain.close();
    try t.expect(witness.bind(plain, &h));
    try t.expectEqualStrings(witness.moe_122b_path, plain.path.?);
    try t.expectEqualSlices(u64, &.{ 256, 8, 1024 }, plain.backend.words[8..11]);
    h.model.widths_tag = 0x1235;
    try t.expect(!witness.bind(plain, &h));
    h.model.widths_tag = 0;
    h.mtp = 1;
    try t.expect(!witness.bind(plain, &h));
    h.mtp = null;
    var dm: FakeDraftModel = .{};
    const drafted = try witness.Witness.openWithExtra(t.allocator, t.io, target.dir, drafter.dir, .{});
    defer drafted.close();
    try t.expect(!witness.bind(drafted, &h));
    h.draft = .{ .model = &dm };
    try t.expect(!witness.bind(drafted, &h));
    const base_mac: Mac = .{ .path = witness.moe_122b_path, .words = .{ 32768, 4, 512, 16, 0, 0, 1, 0, 256, 8, 1024 } };
    const w0 = try opened(target.dir, null, base_mac, null);
    defer w0.close();
    w0.source().start();
    const k0 = settle(w0).known;
    try t.expectEqualStrings(witness.moe_122b_path, k0.path);
    const w1 = try opened(target.dir, null, base_mac, null);
    defer w1.close();
    w1.source().start();
    try t.expectEqualSlices(u8, &k0.digest, &settle(w1).known.digest);
    for ([_][3]u64{ .{ 128, 8, 1024 }, .{ 256, 4, 1024 }, .{ 256, 8, 512 } }) |m| {
        var mac = base_mac;
        mac.words[8..11].* = m;
        const other = try opened(target.dir, null, mac, null);
        defer other.close();
        try t.expect(!std.mem.eql(u8, &k0.digest, &try other.digest()));
    }
}
