//! Ling-3.1-flash and Ling-3.2-flash on the native CUDA server: one GPU, or TP=2 where rank 1 follows rank 0.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const engine = @import("engine.zig");
const ling_lanes = @import("lanes.zig");
const tp = @import("tp.zig");
const weights = @import("weights.zig");

pub const model_type = "bailing_hybrid";
/// Ling-3.2-flash: the same text model inside a vision wrapper (config.parse reads its text_config).
pub const cuda_also_model_types: []const []const u8 = &.{"bailing_moe_v3_vl"};
pub const formats: []const []const u8 = &.{ "bf16", "exl3" };
pub const default_context: i64 = 8192;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.prompt_rows;

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    room: ?Room = null,
    mtp_drafts: ?u32 = null, // --mtp-drafts: the MTP layer's drafts a round (null: mtp_default)
    rope_yarn: ?f64 = null, // --rope-yarn: YaRN at this factor past the native window (Ling-3.2's card: 4, to 1M)
    vision: ?pictures.Limits = null, // --vision: pictures and video through the tower (pictures.zig)
    mtp_window: ?u32 = null, // --mtp-window: the newest keys the MTP layer attends to (null: mtp_window_default; 0: all)
};

const pictures = @import("pictures.zig");
/// The tower's device bytes on rank 0 beside the text weights.
pub const visionBytes = pictures.visionBytes;
/// The largest request's pixels on rank 0, which the shared memory holds beside the tower.
pub const visionRequestBytes = pictures.requestBytes;

const mtp_default = @import("mtp.zig").default_drafts;
/// The MTP layer's attention window by default: its newest 8,192 keys.
pub const mtp_window_default = 8192;

/// The server's reading of this rank's room after its load (the budget streams are admitted by); null if unreadable.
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
    vision: ?*pictures.Vision = null, // --vision: what the server's image and video requests reach
};

/// Positions a sequence holds: `context` plus a verify window, a multiple of 64.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + engine.window_rows, 64);
}

/// What a rank owns: the engine, rank 0's lanes, and at TP=2 the group and the steps' link.
const Owned = struct {
    gpa: std.mem.Allocator,
    e: *engine.Engine,
    lanes: ling_lanes.Lanes = undefined,
    group: ?cuda.tp_group.Group = null,
    link: ?tp.Link = null,
    vision: ?*pictures.Vision = null,
};

/// `explain` words this family's open refusals too (where to set the rank, the world and the id).
pub const explains_open = true;

/// Bytes this rank's weights take on its GPU, for the server's admission: weights.load's buffers, from the headers.
pub fn weightShare(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, drafts: bool, rank: u32, world: u32) u64 {
    _ = drafts; // a TFQ6 rank's half of every file counts the MTP layer either way
    _ = rank; // the established TF_LING_RANK / TF_LING_WORLD placement also drives open
    _ = world;
    const p = tp.place(tp.env) catch return total;
    if (p.world == 1) return total;
    if (weights.tfq.detect(io, dir)) return total / p.world; // every TFQ6 tensor but the embedding is cut in half
    return weights.size.rankBytesAt(a, io, dir, p.rank, p.world) catch total; // each buffer the loader keeps
}

/// What this build serves: contexts within the native window (no YaRN, no split latent cache past it).
pub fn admit(o: Options) !void {
    if (o.context > engine.native_window and o.rope_yarn == null) return error.YarnOff;
    if (o.context > 4 * engine.native_window) return error.LingContext;
}

/// The server's --context ceiling: the native window, or its --rope-yarn multiple up to 4x (the card's 1M).
pub fn contextCeiling(a: std.mem.Allocator, io: std.Io, dir: []const u8, rope_yarn: ?f64) !i64 {
    _ = .{ a, io, dir };
    const f = rope_yarn orelse return engine.native_window;
    if (!(f >= 1 and f <= 4)) return error.RopeYarnFactor;
    return @intFromFloat(@floor(@as(f64, engine.native_window) * f));
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, opts: Options) !Loaded {
    var o = opts;
    o.mtp_drafts = o.mtp_drafts orelse mtp_default;
    if (o.mtp_drafts.? > engine.max_drafts) return error.BadMtpDrafts;
    _ = kernels; // our own kernels: a captured set is not used
    try admit(o);
    const p = try tp.place(tp.env);
    if (p.world == 1) return openRank(gpa, io, ctx, dir, o, p);
    if (std.c.getenv("NCCL_COMM_ID") == null) return error.NoCommId;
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
    // at TP=2 every shard byte is hashed while this rank loads its share, so the ranks agree on the weights themselves
    var hashing: ?*core.checkpoint_identity.Content = if (p.world > 1) try core.checkpoint_identity.Content.start(gpa, io, dir, false) else null;
    errdefer if (hashing) |c| c.abandon();
    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .e = undefined };
    if (p.world > 1) own.group = try tp.group(io, p);
    errdefer if (own.group) |*g| g.close();
    own.e = try engine.Engine.init(gpa, io, ctx.d, ctx, dir, .{
        .capacity = capacity(o.context),
        .group = if (own.group) |*g| g else null,
        .mtp = o.drafts and o.mtp_drafts.? > 0,
        .mtp_window = o.mtp_window orelse mtp_window_default,
        .rope_yarn = o.rope_yarn,
        .context = o.context,
    });
    errdefer own.e.deinit();
    if (o.vision) |lim| own.vision = try pictures.Vision.load(gpa, io, ctx.d, own.e.stream, dir, lim, p.rank);
    errdefer if (own.vision) |v| v.deinit();
    own.e.vision = own.vision;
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
    own.lanes = .{ .e = own.e, .drafts = if (own.e.mtp != null) o.mtp_drafts.? else 0 };
    return .{
        .backend = own.lanes.backend(),
        .facts = own.lanes.facts(),
        .rows = ling_lanes.max_rows,
        .stream_bytes = own.e.seqBytes() +
            if (o.vision) |l| pictures.seqBytes(l, own.e.c.hidden, capacity(o.context)) else 0,
        .ctx = own,
        .deinit = close,
        .target = own.e,
        .peer_room = peer,
        .vision = own.vision,
    };
}

/// What the ranks must agree on: config.json's bytes, the context, the checkpoint's identity and every shard byte.
fn digest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options, bytes: [32]u8) ![32]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(text);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(text);
    const f: f64 = o.rope_yarn orelse 0;
    h.update(std.mem.asBytes(&[_]u64{ o.context, o.mtp_window orelse mtp_window_default, @bitCast(f) })); // ranks alike
    const mtp = o.drafts and (o.mtp_drafts orelse 1) > 0; // the MTP layer loaded
    h.update(&[_]u8{@intFromBool(mtp)});
    h.update(&try core.checkpoint_identity.identity(gpa, io, dir)); // the index, each shard's name, size and header
    h.update(&bytes);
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
    if (own.vision) |v| v.deinit();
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
        error.Quant => "Ling-3.1 on CUDA reads EXL3 packs (and bf16 for checks): the log names what config.json has",
        error.LingFormat => "Ling-3.1 on CUDA reads EXL3 packs (and bf16 for checks): FP8 and NVFP4 checkpoints are not loaded yet",
        error.LingContext => "Ling on CUDA serves its native 262,144 positions, or 4x that with --rope-yarn 4 (the card's 1M)",
        error.YarnOff => "past 262,144 positions Ling needs YaRN: serve with --rope-yarn (4 reaches 1M)",
        error.RopeYarnFactor => "--rope-yarn: a factor from 1 to 4, equal to config.json's own yarn factor when it has one",
        error.NoDraftHead => "this Ling checkpoint has no MTP layer, or it is not loaded: drafts come from the context",
        error.BadMtpDrafts => "--mtp-drafts: the MTP layer's drafts a round, 0 to 6",
        error.InfiniteBiasPair => "a MoE layer's expert_bias puts +inf and -inf in one routing group (it scores NaN): the log names it",
        error.QuantizedRouter => "Ling-3.1's routing kernels read a bf16 router (mlp.gate): this checkpoint quantized it",
        error.PromptTooLong => "the prompt and its reply exceed the window: raise --context",
        error.NoRank => "Ling at TP over hosts: set TF_LING_RANK and TF_LING_WORLD (1 or 2) on every host, or neither for one GPU",
        error.TpWorld => "Ling on CUDA runs on one GPU or two ranks: set TF_LING_WORLD to 1 or 2",
        error.NoCommId => "Ling's ranks meet over NCCL: with TF_LING_WORLD 2, set NCCL_COMM_ID to rank 0's address:port on every host",
        error.TpFormat => "TP=2 reads EXL3 packs (their 128-wide blocks are the cuts): serve another format on one GPU",
        error.TpShape => "this checkpoint's heads or widths do not split into two shares of whole 128-wide blocks (the log names which)",
        error.RopeScaling => "config.json's rope_parameters or rope_scaling: Ling on CUDA runs the plain rope or yarn (the log says why)",
        else => null,
    };
}

test "capacity keeps a verify window past the context and a multiple of 64" {
    try std.testing.expectEqual(@as(usize, 8256), capacity(8192));
    try std.testing.expect(capacity(1000) % 64 == 0 and capacity(1000) >= 1016);
}

test "admission: the native 262,144 positions, up to 1M with --rope-yarn; past them refused by name" {
    try admit(.{ .context = engine.native_window, .drafts = true });
    try admit(.{ .context = 1 << 20, .drafts = false, .rope_yarn = 4 });
    try std.testing.expectError(error.YarnOff, admit(.{ .context = engine.native_window + 1, .drafts = false }));
    try std.testing.expectError(error.LingContext, admit(.{ .context = (1 << 20) + 1, .drafts = false, .rope_yarn = 4 }));
    try std.testing.expect(explain(null, error.LingContext) != null and explain(null, error.YarnOff) != null);
    try std.testing.expectEqual(@as(i64, engine.native_window), try contextCeiling(std.testing.allocator, undefined, "", null));
    try std.testing.expectEqual(@as(i64, 1 << 20), try contextCeiling(std.testing.allocator, undefined, "", 4));
    try std.testing.expectError(error.RopeYarnFactor, contextCeiling(std.testing.allocator, undefined, "", 8));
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
