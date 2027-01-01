//! Ling-3.1-flash on the native CUDA server, one GPU or TP=2 over hosts (rank 0 serves, rank 1 follows).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const config = @import("config.zig");
const engine = @import("engine.zig");
const ling_lanes = @import("lanes.zig");
const tp = @import("tp.zig");
const weights = @import("weights.zig");
const vision_mod = @import("cuda_vision.zig");

pub const model_type = "bailing_hybrid";
pub const cuda_also_model_types: []const []const u8 = &.{ "bailing_moe_v3_vl", "llada3_moe", "llada3_moe_vl" };
pub const formats: []const []const u8 = &.{ "bf16", "fp8-block128", "exl3", "fitq" };
pub const takes_drafter = true;
pub const default_context: i64 = 8192;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.prompt_rows;

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    room: ?Room = null,
    drafter: ?[]const u8 = null,
    mtp_confidence: ?f64 = null,
    vision: ?vision_mod.Limits = null,
};

/// Server reading of this rank's room after load (stream admission budget); null if unreadable.
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
/// The smallest room among the other ranks and whose it is.
pub const Peer = struct { bytes: u64, rank: usize };

pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 1,
    learn_bytes: usize = 0,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    lone: ?LoneRun = null,
    target: *engine.Engine, // the prompt cache keeps this engine's states (snap_*)
    peer_room: ?Peer = null, // rank 0: the server admits streams by this when it is smaller than its own
    draft_kind: ?[]const u8 = null,
    vision: ?*vision_mod.Images = null,
};

/// Positions a sequence holds: `context` plus a verify window, a multiple of 64.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + engine.window_rows, 64);
}

/// What a rank owns: the engine, rank 0's lanes, and at TP=2 the group and the steps' link.
const Owned = struct { gpa: std.mem.Allocator, e: *engine.Engine, lanes: ling_lanes.Lanes = undefined, group: ?cuda.tp_group.Group = null, link: ?tp.Link = null };

/// `explain` words this family's open refusals too (where to set the rank, the world and the id).
pub const explains_open = true;

/// Bytes this rank's weights take on GPU for server admission: weights.load buffers from headers.
pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, drafts: bool, rank: u32, world: u32) u64 {
    _ = drafts; // drafts come from the prompt's text: the MTP layer is never loaded
    _ = rank; // the established TF_LING_RANK / TF_LING_WORLD placement also drives open
    _ = world;
    const p = tp.place(tp.env) catch return total;
    if (p.world == 1) return total;
    return weights.size.rankBytesAt(a, io, dir, p.rank, p.world) catch total; // each buffer the loader keeps
}

/// Device bytes the vision tower takes on this rank (rank 0 only), 0 without a vision_config.
pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
    _ = world;
    const p = tp.place(tp.env) catch return vision_mod.Images.weightBytes(a, io, dir, rank);
    return vision_mod.Images.weightBytes(a, io, dir, p.rank);
}

/// Device bytes the DSpark drafter takes on this rank (0 when drafting is off or no --drafter dir).
pub fn drafterWeightBytes(a: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    if (!o.drafts) return 0;
    const ddir = o.drafter orelse return 0;
    const p = tp.place(tp.env) catch tp.Place{ .rank = 0, .world = 1 };
    const cfg_path = try std.fs.path.join(a, &.{ o.dir, "config.json" });
    defer a.free(cfg_path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20));
    defer a.free(json);
    var why: @import("config.zig").Why = .{};
    const tc = try @import("config.zig").parse(a, json, &why);
    return @import("cuda_dspark_weights.zig").rankBytes(a, io, ddir, &tc, p.world);
}

/// What this build serves: contexts within the native window (no YaRN, no split latent cache past it).
pub fn admit(o: Options) !void {
    if (o.context > engine.native_window) return error.LingContext;
}

/// Admit `o` against the global ceiling and the checkpoint's max_position_embeddings before load.
pub fn admitDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !void {
    try admit(o);
    var why: config.Why = .{};
    const c = weights.readConfig(gpa, io, dir, &why) catch |err| {
        std.log.err("{s}: {s}", .{ dir, why.text() });
        return err;
    };
    if (o.context > c.max_position_embeddings) return error.LingContext;
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    _ = kernels; // our own kernels: a captured set is not used
    try admit(o);
    const p = try tp.place(tp.env);
    if (p.world > 1 and std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
    try admitDir(gpa, io, dir, o);
    if (p.world == 1) return openRank(gpa, io, ctx, dir, o, p);
    try cuda.tp_watch.start(io, p.rank, p.world); // each rank's TCP line to rank 0 at NCCL_COMM_ID's port + 1
    return openRank(gpa, io, ctx, dir, o, p) catch |err| {
        cuda.tp_watch.fail(@errorName(err)); // the other ranks stop with this one
        return err;
    };
}

/// GLM's two-rank start: NCCL from rank 0's id, this rank's share loaded; rank 1 follows and exits, rank 0 serves.
fn openRank(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, o: Options, p: tp.Place) !Loaded {
    var load_cache = core.checkpoint.cache.Load.begin(io, p.world > 1); // page-cache advice waits for the ranks' word
    defer load_cache.deinit();
    // at TP=2 hash every shard byte while loading so ranks agree on the weights themselves
    var hashing: ?*core.checkpoint_identity.Content = if (p.world > 1) try core.checkpoint_identity.Content.start(gpa, io, dir, false) else null;
    errdefer if (hashing) |c| c.abandon();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = undefined };
    if (p.world > 1) own.group = try tp.group(io, p);
    errdefer if (own.group) |*g| g.close();
    own.e = try engine.Engine.init(gpa, io, ctx.d, ctx, dir, .{
        .capacity = capacity(o.context),
        .context = o.context,
        .group = if (own.group) |*g| g else null,
        .drafter = if (o.drafts) o.drafter else null,
        .vision = o.vision,
    });
    errdefer own.e.deinit();
    var peer: ?Peer = null;
    if (own.group) |*g| {
        try tp.roce(g, gpa, io, ctx.d, own.e.stream);
        own.link = try tp.Link.init(gpa, ctx.d, &g.lib, g.comm, own.e.stream, capacity(o.context));
        errdefer own.link.?.deinit();
        own.e.link = &own.link.?;
        own.e.lead = p.rank == 0;
        const content = hashing.?;
        hashing = null; // finish frees it, failing or not
        const bytes = try content.finish();
        try load_cache.finishAfter(.{ io, try digest(gpa, io, dir, o, bytes) }, cuda.tp_watch.ready); // the ranks agree
        peer = try peerRoom(gpa, ctx.d, g, own.e.stream, o.room); // rank 0 admits streams by the smallest room
        if (p.rank != 0) { // a follower never serves: rank 0's steps, then it leaves the process
            tp.follow(own.e, io) catch |err| {
                std.log.err("rank {d}: following rank 0 stopped ({s})", .{ p.rank, @errorName(err) });
                cuda.tp_watch.fail(@errorName(err));
                std.c._exit(1); // the stream may hold kernels waiting on a gone rank: a normal exit would join them
            };
            std.log.info("rank {d}: rank 0 ended; leaving", .{p.rank});
            release(own);
            std.process.exit(0);
        }
        own.e.asleep = cuda.tp_watch.open(); // the other ranks begin asleep: the first step wakes them
    }
    own.lanes = .{ .e = own.e, .mtp_confidence = o.mtp_confidence };
    return .{
        .backend = own.lanes.backend(),
        .facts = own.lanes.facts(),
        .rows = ling_lanes.max_rows,
        .stream_bytes = own.e.seqBytes(),
        .ctx = own,
        .deinit = close,
        .target = own.e,
        .peer_room = peer,
        .draft_kind = if (own.e.dspark != null) "DSpark" else null,
        .vision = own.e.images,
    };
}

/// What the ranks must agree on: config.json, context, vision flag, drafter content identity, checkpoint bytes.
fn digest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options, bytes: [32]u8) ![32]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(text);
    const has_drafter = o.drafts and o.drafter != null;
    h.update(std.mem.asBytes(&[_]u64{ o.context, @intFromBool(o.vision != null), @intFromBool(has_drafter) }));
    if (has_drafter) {
        const ddir = o.drafter.?;
        const dp = try std.fs.path.join(gpa, &.{ ddir, "config.json" });
        defer gpa.free(dp);
        const dt = try std.Io.Dir.cwd().readFileAlloc(io, dp, gpa, .limited(8 << 20));
        defer gpa.free(dt);
        h.update(dt);
        h.update(&try drafterIdentity(gpa, io, ddir));
    }
    h.update(&try core.checkpoint_identity.identity(gpa, io, dir)); // the index, each shard's name, size and header
    h.update(&bytes);
    return h.finalResult();
}

/// Complete checkpoint content identity for the exact DSpark shard(s) `cuda_dspark_weights` opens.
fn drafterIdentity(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![32]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const draft_path = try std.fs.path.join(a, &.{ dir, "draft_model.safetensors" });
    if (std.Io.Dir.cwd().openFile(io, draft_path, .{})) |file| {
        file.close(io);
        return hashDraftShards(gpa, io, a, dir, &.{"draft_model.safetensors"}, null);
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    // Exact shard list `Checkpoint.openModel` maps (via `checkpoint_plan.Plan.read`).
    const full_paths = try core.checkpoint.shardFiles(gpa, io, dir);
    defer core.checkpoint.freeShardFiles(gpa, full_paths);
    const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    const idx_text: ?[]const u8 = std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(1 << 26)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    const names = try a.alloc([]const u8, full_paths.len);
    const pfx_len = dir.len + 1;
    for (full_paths, names) |p, *dst| {
        std.debug.assert(p.len > pfx_len and p[dir.len] == '/');
        dst.* = p[pfx_len..];
    }
    return hashDraftShards(gpa, io, a, dir, names, idx_text);
}

/// Hash config.json, optional index text, every opened shard's header, and every shard's full bytes.
fn hashDraftShards(gpa: std.mem.Allocator, io: std.Io, a: std.mem.Allocator, dir: []const u8, names: []const []const u8, index_text: ?[]const u8) ![32]u8 {
    var meta = std.crypto.hash.sha2.Sha256.init(.{});
    const cfg = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(1 << 26));
    try core.checkpoint_identity.hashJsonValue(&meta, try std.json.parseFromSliceLeaky(std.json.Value, a, cfg, .{}), false);
    if (index_text) |t| meta.update(t);

    const root = try core.digest_cache.environmentRoot(gpa);
    defer if (root) |p| gpa.free(p);
    const want = try core.checkpoint_identity.blobHashes(a, io, dir, names);
    var files_hash = std.crypto.hash.sha2.Sha256.init(.{});
    const Reader = struct {
        io: std.Io,
        pub fn read(self: @This(), f: std.Io.File, n: u64) !core.digest_cache.Value {
            var buf: [256 * 1024]u8 = undefined;
            var sh = std.crypto.hash.sha2.Sha256.init(.{});
            var at: u64 = 0;
            while (at < n) {
                const got = try f.readPositionalAll(self.io, buf[0..@intCast(@min(buf.len, n - at))], at);
                if (got == 0) return error.FileShrank;
                sh.update(buf[0..got]);
                at += got;
            }
            return .{ .sha256 = sh.finalResult() };
        }
    };
    const cache: core.digest_cache.Cache = .{ .root = root };
    for (names, want) |name, w| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = try file.length(io);
        var head_len: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &head_len, 0) != 8) return error.BadHeader;
        const hlen = core.safetensors.headerSize(std.mem.readInt(u64, &head_len, .little), size) catch return error.BadHeader;
        const hdr = try a.alloc(u8, hlen);
        if (try file.readPositionalAll(io, hdr, 8) != hdr.len) return error.BadHeader;
        core.checkpoint_identity.hashShard(&meta, name, size, hdr);

        const cached = try cache.get(gpa, io, path, false, Reader{ .io = io });
        if (!cached.key.equal(try core.digest_cache.Key.of(file, io))) return error.DigestFileChanged;
        if (w) |expected| if (!std.mem.eql(u8, &cached.value.sha256, &expected)) return error.ShardBytesDiffer;
        files_hash.update(name);
        files_hash.update(&cached.value.sha256);
    }
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TensorFold draft checkpoint v2");
    const meta_digest = meta.finalResult();
    const content_digest = files_hash.finalResult();
    h.update(&meta_digest);
    h.update(&content_digest);
    return h.finalResult();
}

/// The smallest room of the other ranks after their loads, gathered on every rank (no reading: no bound here).
fn peerRoom(gpa: std.mem.Allocator, d: *const cuda.Driver, g: *const cuda.tp_group.Group, s: cuda.Stream, room: ?Room) !?Peer {
    const mine: u64 = if (room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
    var buf = try cuda.DeviceBuffer.alloc(d, 8 * g.world);
    defer buf.free();
    errdefer cuda.completion.drain(d, s, "the Ling ranks' room gather did not drain"); // before the buffer is freed
    try buf.upload(g.rank * 8, std.mem.asBytes(&mine));
    try g.lib.check(g.lib.api.ncclAllGather(buf.ptr + g.rank * 8, buf.ptr, 8, .u8, g.comm, s.handle), "ncclAllGather");
    try s.synchronize();
    const all = try gpa.alloc(u64, g.world);
    defer gpa.free(all);
    try buf.download(0, std.mem.sliceAsBytes(all));
    return smallest(all);
}

/// The smallest room among ranks 1 and up, and whose it is.
fn smallest(all: []const u64) ?Peer {
    var peer: ?Peer = null;
    for (all[1..], 1..) |r, q| if (peer == null or r < peer.?.bytes) {
        peer = .{ .bytes = r, .rank = q };
    };
    return peer;
}

fn close(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    cuda.tp_watch.ended(); // the other ranks leave on the end step, so their lines close on purpose from here
    own.e.end() catch {};
    own.lanes.deinit();
    release(own);
}

/// What a rank owns, freed by rank 0's close and by a follower before it leaves.
fn release(own: *Owned) void {
    own.e.deinit();
    if (own.link) |*l| l.deinit();
    if (own.group) |*g| g.close();
    own.gpa.destroy(own);
}

/// Bytes a state kept at `at` takes: its MLA rows below `at`, the rest of the sequence's arena whole.
pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    return e.stateBytes(at);
}

/// The prompt pass stands at `at` (a mark): copy the state there under a new id.
pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    _ = owner;
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    if (e.pos() != at) return error.NotAtMark;
    const k = try e.gpa.create(engine.Kept);
    errdefer e.gpa.destroy(k);
    k.* = .{ .id = try e.keepState(), .at = at };
    return k;
}

/// The lane backend restores inside its own prompt pass (Lanes.opening), never from the store's `begin`.
pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    _ = ptr;
    _ = owner;
    _ = saved;
    return error.BackendRestores;
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    const e: *engine.Engine = @ptrCast(@alignCast(ptr));
    const k: *engine.Kept = @ptrCast(@alignCast(saved));
    e.dropState(k.id);
    e.gpa.destroy(k);
}

/// The server's words for this family's refusals.
pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Quant => "Ling on CUDA reads bf16, FP8 block-128, EXL3 and FITQ 2.0 packs: the log names what config.json has",
        error.LingFormat => "Ling on CUDA reads bf16, FP8 block-128, EXL3 and FITQ 2.0 packs: NVFP4 checkpoints are not loaded yet",
        error.BadFitqShape, error.UnknownFitqCode, error.MissingFitq => "Ling on CUDA FITQ 2.0 checkpoint has an unsupported code, rotation, or shape",
        error.LingContext => "Ling on CUDA serves up to the checkpoint's max_position_embeddings (up to 1,048,576): lower --context",
        error.NoDraftHead => "Ling on CUDA has no draft head loaded: pass --drafter <dspark-dir> or draft from prompt copies",
        error.BadDSparkConfig, error.UnsupportedDSpark => "Ling on CUDA --drafter takes a BF16 LingV3ForCausalLMDSparkMLA checkpoint",
        error.DraftForAnotherTarget => "Ling on CUDA --drafter targets a different model geometry than this checkpoint",
        error.NoVision => "this Ling checkpoint has no vision tower or was opened without --vision",
        error.UnsupportedQwenVision => "Ling on CUDA --vision takes a Qwen3-VL ViT checkpoint matching this model's hidden_size",
        error.InfiniteBiasPair => "a MoE layer's expert_bias puts +inf and -inf in one routing group (it scores NaN): the log names it",
        error.QuantizedRouter => "Ling's routing kernels read a bf16 router (mlp.gate): this checkpoint quantized it",
        error.PromptTooLong => "the prompt and its reply exceed the window: raise --context",
        error.NoRank => "Ling at TP over hosts: set TF_LING_RANK and TF_LING_WORLD (1, 2, 4 or 8) on every host, or neither for one GPU",
        error.TpWorld => "Ling on CUDA runs on 1, 2, 4 or 8 ranks: set TF_LING_WORLD to 1, 2, 4 or 8",
        error.NoCommId => "Ling's ranks meet over NCCL: with TF_LING_WORLD > 1, set NCCL_COMM_ID to rank 0's address:port on every host",
        error.TpFormat => "TP over hosts reads bf16, FP8 block-128, EXL3 or FITQ 2.0 packs: serve NVFP4 on one GPU",
        error.TpShape => "this checkpoint's heads, widths or expert counts do not split over the requested TP world (the log names which)",
        error.RopeScaling => "config.json sets rope_scaling: Ling on CUDA runs the plain rope within the native window",
        else => null,
    };
}

test "capacity keeps a verify window past the context and a multiple of 64" {
    try std.testing.expectEqual(@as(usize, 8256), capacity(8192));
    try std.testing.expect(capacity(1000) % 64 == 0 and capacity(1000) >= 1016);
}

test "admission: contexts up to the native 1,048,576 positions; one past it is refused by name" {
    try admit(.{ .context = engine.native_window, .drafts = true });
    try std.testing.expectError(error.LingContext, admit(.{ .context = engine.native_window + 1, .drafts = false }));
    try std.testing.expect(explain(null, error.LingContext) != null and explain(null, error.LingFormat) != null);
}

test "admission: requested context past checkpoint max_position_embeddings fails before CUDA load" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const base_json = try @import("synth.zig").configJson(a, .bf16, 2);
    const edited = try std.mem.replaceOwned(u8, a, base_json, "\"max_position_embeddings\": 262144", "\"max_position_embeddings\": 32");
    try std.testing.expect(!std.mem.eql(u8, edited, base_json));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = edited });
    var why: config.Why = .{};
    try std.testing.expectEqual(@as(u32, 32), (try weights.readConfig(a, io, dir, &why)).max_position_embeddings);
    const fake = @import("fake_driver.zig");
    const d = fake.driver();
    const ctx = fake.context(&d);
    // Fail on the first CUDA driver call so any module/weight/buffer load would mask error.LingContext.
    fake.reset(1, 2);
    // Even with no safetensors shards on disk, requested context > max_position_embeddings fails immediately.
    try std.testing.expectError(error.LingContext, open(a, io, &ctx, dir, null, .{ .context = 64, .drafts = false }));
    try std.testing.expectError(error.LingContext, engine.Engine.init(a, io, &d, &ctx, dir, .{ .capacity = capacity(64), .context = 64 }));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
    // Boundary context=32 passes Engine.init's context gate (even though capacity(32) == 64 > 32) into shard open.
    try std.testing.expectEqual(@as(usize, 64), capacity(32));
    try admitDir(a, io, dir, .{ .context = 32, .drafts = false });
    if (engine.Engine.init(a, io, &d, &ctx, dir, .{ .capacity = capacity(32), .context = 32 })) |e| {
        e.deinit();
        return error.TestExpectedError;
    } else |err| {
        try std.testing.expect(err != error.LingContext);
    }
    const head = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.len, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });
    try std.testing.expectError(error.LingContext, open(a, io, &ctx, dir, null, .{ .context = 64, .drafts = false }));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
    try std.testing.expectEqual(@as(usize, 0), fake.live());
    try std.testing.expectError(error.LingContext, open(a, io, &ctx, dir, null, .{ .context = 33, .drafts = false }));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
    try std.testing.expectError(error.LingContext, engine.Engine.init(a, io, &d, &ctx, dir, .{ .capacity = capacity(64), .context = 64 }));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
    try std.testing.expectError(error.LingContext, open(a, io, &ctx, "/nonexistent-ling-dir", null, .{ .context = engine.native_window + 1, .drafts = false }));
    try std.testing.expectEqual(@as(u64, 0), fake.count());
}

test "rank 0 admits streams by the smallest room among the other ranks, and names that rank" {
    try std.testing.expectEqual(@as(?Peer, .{ .bytes = 3, .rank = 1 }), smallest(&.{ 9, 3 }));
    try std.testing.expectEqual(@as(?Peer, .{ .bytes = 2, .rank = 2 }), smallest(&.{ 1, 5, 2, 4 }));
    try std.testing.expectEqual(@as(?Peer, null), smallest(&.{9}));
}

test "the ranks' digest covers the weights: one config.json with two different payloads disagrees" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try @import("synth.zig").configJson(a, .bf16, 2) });
    const head = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.len, .little);
    var got: [3][32]u8 = undefined;
    for ([_][]const u8{ "\x00\x00\x00\x00", "\x00\x00\x80\x3f", "\x00\x00\x00\x00" }, &got) |payload, *d| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try std.mem.concat(a, u8, &.{ &len, head, payload }) });
        const c = try core.checkpoint_identity.Content.start(std.testing.allocator, io, dir, false);
        d.* = try digest(std.testing.allocator, io, dir, .{ .context = 8192, .drafts = false }, try c.finish());
    }
    try std.testing.expect(!std.mem.eql(u8, &got[0], &got[1]));
    try std.testing.expectEqualSlices(u8, &got[0], &got[2]);
}

test "the ranks' digest covers DSpark drafter weights for both model.safetensors and draft_model.safetensors" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try tmp.dir.realPathFileAlloc(io, ".", a);

    const head = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.len, .little);
    const target_dir = try std.fs.path.join(a, &.{ root_dir, "target" });
    try tmp.dir.createDirPath(io, "target");
    try tmp.dir.writeFile(io, .{ .sub_path = "target/config.json", .data = try @import("synth.zig").configJson(a, .bf16, 2) });
    try tmp.dir.writeFile(io, .{ .sub_path = "target/model.safetensors", .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });
    const tc = try core.checkpoint_identity.Content.start(std.testing.allocator, io, target_dir, false);
    const target_bytes = try tc.finish();
    const draft_cfg = "{\"architectures\":[\"LingV3ForCausalLMDSparkMLA\"],\"num_hidden_layers\":1}";

    for ([_][]const u8{ "model.safetensors", "draft_model.safetensors" }) |shard_name| {
        const sub_a = try std.fmt.allocPrint(a, "draft_a_{s}", .{shard_name});
        const sub_b = try std.fmt.allocPrint(a, "draft_b_{s}", .{shard_name});
        const sub_c = try std.fmt.allocPrint(a, "draft_c_{s}", .{shard_name});
        try tmp.dir.createDirPath(io, sub_a);
        try tmp.dir.createDirPath(io, sub_b);
        try tmp.dir.createDirPath(io, sub_c);
        const dir_a = try std.fs.path.join(a, &.{ root_dir, sub_a });
        const dir_b = try std.fs.path.join(a, &.{ root_dir, sub_b });
        const dir_c = try std.fs.path.join(a, &.{ root_dir, sub_c });

        for ([_][]const u8{ sub_a, sub_b, sub_c }) |sub| {
            try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "config.json" }), .data = draft_cfg });
        }
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub_a, shard_name }), .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub_b, shard_name }), .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x80\x3f" }) });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub_c, shard_name }), .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });

        const da = try digest(std.testing.allocator, io, target_dir, .{ .context = 8192, .drafts = true, .drafter = dir_a }, target_bytes);
        const db = try digest(std.testing.allocator, io, target_dir, .{ .context = 8192, .drafts = true, .drafter = dir_b }, target_bytes);
        const dc = try digest(std.testing.allocator, io, target_dir, .{ .context = 8192, .drafts = true, .drafter = dir_c }, target_bytes);
        const no_draft = try digest(std.testing.allocator, io, target_dir, .{ .context = 8192, .drafts = false, .drafter = dir_a }, target_bytes);
        try std.testing.expect(!std.mem.eql(u8, &da, &db));
        try std.testing.expectEqualSlices(u8, &da, &dc);
        try std.testing.expect(!std.mem.eql(u8, &da, &no_draft));
    }

    // Fallback multi-shard unindexed dir: identical model.safetensors, differing secondary model*.safetensors.
    const head_b = "{\"y\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var len_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_b, head_b.len, .little);
    const multi_subs = [_][]const u8{ "multi_a", "multi_b", "multi_c" };
    const multi_vals = [_][]const u8{ "\x00\x00\x00\x00", "\x00\x00\x80\x3f", "\x00\x00\x00\x00" };
    var multi_dirs: [3][]const u8 = undefined;
    var multi_digests: [3][32]u8 = undefined;
    for (multi_subs, multi_vals, &multi_dirs, &multi_digests) |sub, val, *mdir, *md| {
        try tmp.dir.createDirPath(io, sub);
        mdir.* = try std.fs.path.join(a, &.{ root_dir, sub });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "config.json" }), .data = draft_cfg });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "model.safetensors" }), .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ sub, "model-extra.safetensors" }), .data = try std.mem.concat(a, u8, &.{ &len_b, head_b, val }) });
        md.* = try digest(std.testing.allocator, io, target_dir, .{ .context = 8192, .drafts = true, .drafter = mdir.* }, target_bytes);
    }
    var ck_a = try core.Checkpoint.openModel(std.testing.allocator, io, multi_dirs[0]);
    defer ck_a.close();
    var ck_b = try core.Checkpoint.openModel(std.testing.allocator, io, multi_dirs[1]);
    defer ck_b.close();
    try std.testing.expect(!std.mem.eql(u8, (try ck_a.get("y")).bytes, (try ck_b.get("y")).bytes));
    try std.testing.expect(!std.mem.eql(u8, &multi_digests[0], &multi_digests[1]));
    try std.testing.expectEqualSlices(u8, &multi_digests[0], &multi_digests[2]);
}
