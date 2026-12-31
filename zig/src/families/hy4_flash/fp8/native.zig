//! Hy4-flash (`hy_v4_flash`) native CUDA family entry (`TP` 1, 2, 4 on `sm_121` at `--precision full`).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const api = @import("engine_api");
const kv = core.kv_pool;
const config = @import("config.zig");
const engram_pack = @import("engram_pack.zig");
const memory = @import("memory.zig");
const fitq2 = @import("fitq2.zig");
const fwd = @import("model.zig");
const knobs = @import("knobs.zig");
const be = @import("backend.zig");
const snap = @import("snap.zig");
const cuda_tp = @import("tp.zig");
const cuda_pages = @import("pages.zig");
const cvis = @import("vision.zig");
const kp = core.kv_prompts;

pub const model_type = "hy_v4_flash";
pub const formats: []const []const u8 = &.{ "bf16", "fp8-block128", "modelopt-nvfp4", "exl3", "fitq2" };
pub const default_context: i64 = 32768;
pub const default_image_tokens: u32 = 4224;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = be.prompt_rows;
pub const snap_grid: u32 = be.prompt_rows;
pub const snap_lookahead: u32 = 0;
pub const share_grid: u32 = cuda_pages.page_tokens;
pub const warm_quiet: u64 = 150 * std.time.ns_per_ms;
pub const warm_usable = true;
pub const kept_view = @import("disk.zig");
pub const window_rows: u32 = be.max_window;
pub const takes_drafter = false;
pub const drafter_refusal = "--drafter: Hy4-flash on CUDA loads no external drafter; serve without --drafter";
pub const explains_open = true;
pub fn requestedLanes(count: u32, fixed: bool) error{Hy4TooManyStreams}!u32 {
    if (fixed and count > fwd.max_slots) return error.Hy4TooManyStreams;
    return @min(count, fwd.max_slots);
}
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    tp: usize = 1,
    rank: usize = 0,
    master: ?[]const u8 = null,
    master_port: u16 = 29550,
    precision: ?enum { full } = null,
    room: ?Room = null,
    vision: ?cvis.Limits = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 0,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    target: *be.Backend,
    layout: ?kv.Layout = null,
    engine_paged: bool = false,
    per_request: ?kv.PerRequest = null,
    peer_room: ?cuda_tp.PeerRoom = null,
    follow: ?*const fn (*anyopaque) anyerror!void = null,
    vision: ?*cvis.Vision = null,
};

const Owned = struct {
    gpa: std.mem.Allocator,
    tp_sess: ?*cuda_tp.Session = null,
    vis: ?*cvis.Vision = null,
    k: fwd.AllKernels,
    s: cuda.Stream,
    m: *fwd.Model,
    b: be.Backend,
};

pub fn admit(sm: u32, world: usize, rank: usize) !void {
    if (sm != 121) return error.Hy4RequiresSm121;
    if (world != 1 and world != 2 and world != 4) return error.Hy4UnsupportedWorld;
    if (rank >= world) return error.BadRank;
}

pub fn fitqCodeHalves(code: []const u8) ?usize {
    if (std.mem.eql(u8, code, "plain8")) return 16;
    const c = core.fitq.v2.codes.Code.parse(code) orelse return null;
    return (@as(usize, c.spec().quarter_bits) + 1) / 2;
}

fn fitqRecordHalves(r: core.fitq.Record) ?usize {
    return switch (r.kind) {
        .@"packed" => if (r.code2) |c| (@as(usize, c.spec().quarter_bits) + 1) / 2 else null,
        .plain8 => 16,
        else => null,
    };
}

fn maxFitqHalvesFromRecords(records: []const core.fitq.Record) ?usize {
    var expert_max: ?usize = null;
    var all_max: ?usize = null;
    for (records) |r| {
        const halves = fitqRecordHalves(r) orelse continue;
        all_max = if (all_max) |m| @max(m, halves) else halves;
        if (std.mem.indexOf(u8, r.name, "experts") != null) {
            expert_max = if (expert_max) |m| @max(m, halves) else halves;
        }
    }
    return expert_max orelse all_max;
}

/// Worst-case routed-expert bit-width (in half-bits) from a FITQ 2.0 manifest; counts `plain8` as 16 halves.
pub fn manifestExpertHalves(gpa: std.mem.Allocator, bytes: []const u8) ?usize {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const tv = parsed.value.object.get("tensors") orelse return null;
    if (tv != .object) return null;
    var expert_max: ?usize = null;
    var all_max: ?usize = null;
    var it = tv.object.iterator();
    while (it.next()) |entry| {
        const val = entry.value_ptr.*;
        if (val != .object) continue;
        const kind_v = val.object.get("kind") orelse continue;
        if (kind_v != .string) continue;
        const halves: usize = if (std.mem.eql(u8, kind_v.string, "plain8"))
            16
        else if (std.mem.eql(u8, kind_v.string, "packed")) blk: {
            const code_v = val.object.get("code") orelse continue;
            if (code_v != .string) continue;
            break :blk fitqCodeHalves(code_v.string) orelse continue;
        } else continue;
        all_max = if (all_max) |m| @max(m, halves) else halves;
        if (std.mem.indexOf(u8, entry.key_ptr.*, "experts") != null) {
            expert_max = if (expert_max) |m| @max(m, halves) else halves;
        }
    }
    return expert_max orelse all_max;
}

fn readConfigHalves(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ?usize {
    const cfg_path = std.fs.path.join(gpa, &.{ dir, "config.json" }) catch return null;
    defer gpa.free(cfg_path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 20)) catch return null;
    defer gpa.free(text);
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const top = parsed.value.object;
    const tv = top.get("text_config");
    const qv = (if (tv) |v| (if (v == .object) v.object.get("quantization_config") else null) else null) orelse top.get("quantization_config");
    if (qv == null or qv.? != .object) return null;
    const bv = qv.?.object.get("bits") orelse return null;
    const b: f64 = switch (bv) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    const h = @round(b * 2.0);
    if (h < 2.0 or h > 16.0) return null;
    return @intFromFloat(h);
}

pub fn readExpertHalves(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, stored: memory.Stored) usize {
    if (stored != .exl3 and stored != .fitq2) return 6;
    if (stored == .fitq2) {
        if (core.fitq.v2.readHeader(gpa, io, dir, null)) |hdr_val| {
            var hdr = hdr_val;
            defer hdr.deinit();
            if (maxFitqHalvesFromRecords(hdr.head.records)) |h| return h;
        } else |_| {}
        const mpath = std.fs.path.join(gpa, &.{ dir, core.fitq.v2.manifest_filename }) catch null;
        if (mpath) |p| {
            defer gpa.free(p);
            if (std.Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(64 << 20))) |bytes| {
                defer gpa.free(bytes);
                if (manifestExpertHalves(gpa, bytes)) |h| return h;
            } else |_| {}
        }
    }
    if (readConfigHalves(gpa, io, dir)) |h| return h;
    return 6;
}

/// Rank-sliced GPU weight bytes (W8A16: `74.80 GiB` @ TP=2, `38.40 GiB` @ TP=4; resident Engram adds `15.37 GiB`).
pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, _: bool) !u64 {
    if (world != 1 and world != 2 and world != 4) return error.Hy4UnsupportedWorld;
    if (rank >= world) return error.BadRank;
    var c = config.Config.read(gpa, io, dir) catch return 0;
    c.layers = knobs.parseLayersLimit(c.layers) catch c.layers;
    const stored = memory.Stored.read(gpa, io, dir) catch return 0;
    const w_bytes: u64 = blk: {
        if (stored == .fitq2) {
            if (core.fitq.v2.readHeader(gpa, io, dir, null)) |hdr_val| {
                var hdr = hdr_val;
                defer hdr.deinit();
                if (fitq2.localRoutedBytes(hdr.index(), c.dense[0..c.layers], c.experts, c.expert_width, c.latent, rank, world)) |routed| {
                    break :blk memory.weightBytesRouted(c, rank, world, .packed_, stored, routed) catch return 0;
                } else |_| {}
                const halves = maxFitqHalvesFromRecords(hdr.head.records) orelse (readConfigHalves(gpa, io, dir) orelse 6);
                break :blk memory.weightBytesQuant(c, rank, world, .packed_, stored, halves) catch return 0;
            } else |_| {}
        }
        const halves = readExpertHalves(gpa, io, dir, stored);
        break :blk memory.weightBytesQuant(c, rank, world, .packed_, stored, halves) catch return 0;
    };
    const mode = knobs.parseEngramMode() catch .nvme;
    const e_bytes: u64 = if (mode == .resident) blk: {
        if (engram_pack.locateAffineTable(gpa, io, dir, c.engram_ids[0] - 1)) |loc| {
            var owned = loc;
            defer owned.deinit(gpa);
            const per_row: usize = c.engram_dim * @as(usize, owned.bits) / 8 + 12;
            break :blk memory.engramTableRowBytes(c, rank, world, per_row) catch 0;
        } else |_| {}
        break :blk memory.engramTableBytes(c, rank, world, if (c.engram_fp8_embedding) .packed_ else .stored) catch 0;
    } else 0;
    return w_bytes + e_bytes;
}

/// Rank-0 device bytes reserved for `vit.*` weights + scratch when `--vision` is active.
pub fn visionBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, rank: usize, _: usize) !u64 {
    if (rank != 0) return 0;
    const vc = (try cvis.Config.read(gpa, io, dir)) orelse return 0;
    return @intCast(cvis.weightArenaBytes(vc) + cvis.scratchArenaBytes(vc, @import("../vision_config.zig").max_patches));
}

pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
    const own: *const Owned = @ptrCast(@alignCast(ptr));
    return .{ .ranks = @intCast(own.m.at.world), .group = null };
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.CapturedKernels;
    const sm = try ctx.capability();
    try admit(sm, o.tp, o.rank);
    const priority_copies = try @import("sys").environment.read(bool, "TF_HY4_COPIES", o.drafts);
    const engram_mode = try knobs.parseEngramMode();
    const engram_cache = try knobs.parseEngramCache();
    const c = try config.Config.read(gpa, io, dir);
    const active_layers = try knobs.parseLayersLimit(c.layers);
    const on_pages = try cuda_pages.pagedWanted();
    if (o.context > c.max_positions) return error.PastContext;

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .k = undefined, .s = undefined, .m = undefined, .b = undefined };

    if (o.tp > 1) {
        const mine = try cuda_tp.identity(gpa, io, dir, o.context, prompt_rows, o.tp, active_layers, @backingInt(engram_mode), false, on_pages);
        own.tp_sess = try cuda_tp.Session.open(gpa, io, ctx.d, .{
            .world = o.tp,
            .rank = o.rank,
            .master = o.master,
            .master_port = o.master_port,
            .device = @intCast(ctx.device),
        }, mine);
    }
    errdefer if (own.tp_sess) |ts| ts.close();

    own.k = try fwd.AllKernels.load(ctx, try @import("../fp8_weights.zig").Stored.read(gpa, io, dir));
    errdefer own.k.deinit();
    own.s = try cuda.Stream.init(ctx.d, false);
    errdefer own.s.deinit();
    own.m = try fwd.Model.init(gpa, io, ctx, &own.k, dir, .{
        .at = .{ .rank = o.rank, .world = o.tp },
        .context = o.context,
        .layers_limit = active_layers,
        .engram_mode = engram_mode,
        .engram_cache = engram_cache,
        .tp_sess = own.tp_sess,
        .kv8 = false,
    });
    errdefer own.m.deinit();
    own.b = try be.Backend.init(gpa, own.m, &own.k, own.s, priority_copies);
    errdefer own.b.deinit();
    if (o.vision) |vlim| {
        own.vis = try cvis.Vision.open(gpa, io, ctx.d, dir, o.rank, vlim);
        own.b.vis = own.vis;
    }
    errdefer if (own.vis) |v| v.deinit();
    if (on_pages) {
        try own.m.openSeqPaged(0, own.m.context);
    }
    var peer_room: ?cuda_tp.PeerRoom = null;
    if (own.tp_sess) |ts| {
        const local_room: u64 = if (o.room) |r| r.read(r.ctx) orelse 0 else std.math.maxInt(u64);
        const agreed = try ts.agreeRoom(ctx.d, local_room);
        peer_room = agreed.peer;
    }

    const fixed = own.m.fixedSeqBytes();
    const tok = own.m.tokenSeqBytes();
    const one_full: usize = @intCast(fixed + tok * (o.context + fwd.max_window));

    if (o.rank == 0) {
        std.log.info("hy4: world={d}, layers={d}/{d}, context={d}, kv={s}, paged={}, vision={}, engram={s} (fixed {d:.1} MiB/seq + {d} B/tok)", .{
            o.tp,
            active_layers,
            c.layers,
            o.context,
            if (false) "fp8" else "bf16",
            on_pages,
            own.vis != null,
            @tagName(engram_mode),
            @as(f64, @floatFromInt(fixed)) / (1 << 20),
            tok,
        });
    }

    return .{
        .backend = own.b.backend(),
        .facts = own.b.facts(),
        .rows = be.max_window,
        .stream_bytes = if (on_pages) @intCast(cuda_pages.layout(own.m).fixed_bytes) else one_full,
        .free_streams = if (on_pages) 1 else 0,
        .ctx = own,
        .deinit = release,
        .target = &own.b,
        .layout = if (on_pages) cuda_pages.layout(own.m) else null,
        .engine_paged = on_pages,
        .per_request = if (on_pages) null else .{
            .layout = .{ .fixed_bytes = fixed, .token_bytes = tok, .page_tokens = 0, .snap_bytes = 0 },
            .lookahead = be.max_window,
            .scratch = 0,
        },
        .peer_room = peer_room,
        .follow = if (o.rank > 0) followRank else null,
        .vision = own.vis,
    };
}

pub fn attach(ptr: *anyopaque, extra_streams: u32, pages: usize) !void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    own.m.pages = try cuda_pages.Pages.init(own.gpa, own.m, own.s, 1 + @as(usize, extra_streams), pages, own.m.at.rank == 0);
}

pub fn fits(ptr: *anyopaque, prompt: u32, max_new: u32) bool {
    const own: *const Owned = @ptrCast(@alignCast(ptr));
    if (!be.fits(own.m.context, prompt, max_new)) return true;
    const pg = own.m.pages orelse return std.mem.indexOfScalar(bool, &own.b.free, true) != null;
    const has_slot = std.mem.indexOfScalar(bool, own.b.free[0..pg.streams], true) != null;
    return has_slot and pg.pool.fits(cuda_pages.needPages(prompt, max_new));
}

pub fn kvPool(ptr: *anyopaque) ?kv.Source {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const pg = own.m.pages orelse return null;
    return .{ .pool = &pg.pool, .page_tokens = cuda_pages.page_tokens };
}

pub fn share_pool(ptr: *anyopaque) ?*kv.Pool {
    const b = backendOf(ptr);
    const pg = b.m.pages orelse return null;
    return &pg.pool;
}

pub fn share_attach(ptr: *anyopaque, prompts: ?kp.Prompts) void {
    backendOf(ptr).prompts = prompts;
}

fn followRank(ptr: *anyopaque) anyerror!void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    return own.b.followLoop();
}

fn release(ptr: *anyopaque) void {
    const own: *Owned = @ptrCast(@alignCast(ptr));
    const gpa = own.gpa;
    if (own.vis) |v| v.deinit();
    own.b.deinit();
    own.m.deinit();
    own.s.deinit();
    own.k.deinit();
    if (own.tp_sess) |ts| ts.close();
    gpa.destroy(own);
}

fn backendOf(ptr: *anyopaque) *be.Backend {
    return @ptrCast(@alignCast(ptr));
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    const b = backendOf(ptr);
    if (b.prompts != null) {
        const pg = b.m.pages orelse return snap.bytes(b.m, at);
        const from: u32 = (at / cuda_pages.page_tokens) * cuda_pages.page_tokens;
        return @as(u64, snap.blobPages(b.m, at, from)) * pg.page_bytes;
    }
    return snap.bytes(b.m, at);
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    return @ptrCast(try backendOf(ptr).saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: api.prompt_cache.Saved) anyerror!void {
    return backendOf(ptr).restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
    backendOf(ptr).dropState(@ptrCast(@alignCast(saved)));
}

pub fn snap_spare(ptr: *anyopaque) u64 {
    return backendOf(ptr).spares.bytes();
}

pub fn snap_trim(ptr: *anyopaque, room: u64) void {
    backendOf(ptr).trimSpares(room);
}

pub fn snap_reuses(ptr: *anyopaque, at: u32) bool {
    const b = backendOf(ptr);
    return b.spares.fits(@intCast(snap.bytes(b.m, at)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Hy4RequiresSm121 => "Hy4-flash on CUDA targets GB10 (sm_121) only",
        error.Hy4UnsupportedWorld => "--tp: Hy4-flash on CUDA supports 1, 2 or 4 tensor-parallel ranks (--tp 2 or --tp 4)",
        error.Fp8EngramNeedsPack => "this build's Engram tables are e4m3 rows (an NVFP4 build): pack them with tf-hy4-engram-pack and set TF_HY4_ENGRAM_DIR; engram_fp8_embedding false reads bf16 tables only",
        error.Hy4TooManyStreams => "--parallel: Hy4-flash on CUDA holds at most 32 streams; serve --parallel 32 or fewer",
        error.MissingEngramPackDir => "Hy4-flash requires packed Engram files (engram_layer{1,11,21,31}.hy4e): build with zig build hy4-engram-pack, run tf-hy4-engram-pack pack, and set TF_HY4_ENGRAM_DIR",
        error.BadCheckpointDigest => "TENSORFOLD_CHECKPOINT_SHA256 must be a 64-character hex SHA-256 digest",
        error.RankIdentityMismatch => "Hy4-flash TP ranks disagree on checkpoint digest, config, binary, context, or Engram mode",
        error.CapturedKernels => "TENSORFOLD_CUDA_KERNELS: Hy4-flash runs its own CUDA kernels only; serve with native or unset",
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "insufficient device memory across ranks for this request's KV cache; retry when a stream finishes",
        error.NoHy4Vision => "this Hy4-flash checkpoint carries no vision_config (or server was started without --vision)",
        error.UnsupportedHy4Vision => "--vision: this checkpoint's vision_config differs from Hy4-flash's 27-layer 1152-wide ViT",
        error.Hy4VisionRope2dPercent => "--vision: vision_config.rope_2d_percent must be 1.0",
        error.Hy4VisionRope2dTheta => "--vision: vision_config.rope_2d_theta must be 10000.0",
        error.Hy4VisionFullAttention => "--vision: vision_config.vision_full_attention must be false",
        error.Hy4VideoUnsupported => "video inputs are not served on Hy4-flash CUDA yet; send images or text",
        error.PastContext => "--context exceeds Hy4-flash's max_position_embeddings (1,048,576)",
        error.KvShareWithoutPages => "TF_KV_SHARE keeps Hy4-flash's prompts as pool pages, and TF_HY4_KV_PAGES=0 turns pages off: unset one of the two",
        error.BadKvShare => "TF_KV_SHARE takes a nonnegative count of kept prompt states (0 or unset: copies)",
        error.InvalidPagesEnv => "TF_HY4_KV_PAGES must be 0 or 1",
        else => null,
    };
}

test "admit enforces sm_121 and world in {1, 2, 4}" {
    try admit(121, 1, 0);
    try admit(121, 2, 1);
    try admit(121, 4, 3);
    try std.testing.expectError(error.Hy4RequiresSm121, admit(86, 2, 0));
    try std.testing.expectError(error.Hy4UnsupportedWorld, admit(121, 3, 0));
    try std.testing.expectError(error.BadRank, admit(121, 2, 2));
    std.testing.refAllDecls(@This());
}

test "a vision refusal's explanation names the field and the supported value" {
    const t = std.testing;
    try t.expectEqualStrings("--vision: vision_config.rope_2d_percent must be 1.0", explain(null, error.Hy4VisionRope2dPercent).?);
    try t.expectEqualStrings("--vision: vision_config.rope_2d_theta must be 10000.0", explain(null, error.Hy4VisionRope2dTheta).?);
    try t.expectEqualStrings("--vision: vision_config.vision_full_attention must be false", explain(null, error.Hy4VisionFullAttention).?);
    // the ViT-size message keeps its own error
    try t.expectEqualStrings("--vision: this checkpoint's vision_config differs from Hy4-flash's 27-layer 1152-wide ViT", explain(null, error.UnsupportedHy4Vision).?);
}

test "fitqCodeHalves and readExpertHalves size mixed-code FITQ 2.0 manifests conservatively" {
    const t = std.testing;
    const cases = [_]struct { code: []const u8, want: ?usize }{
        .{ .code = "fq0p5", .want = 1 },
        .{ .code = "fq0p75", .want = 2 },
        .{ .code = "fq1", .want = 2 },
        .{ .code = "fq1p25", .want = 3 },
        .{ .code = "fq1p5", .want = 3 },
        .{ .code = "fq1p75", .want = 4 },
        .{ .code = "fq2", .want = 4 },
        .{ .code = "fq2p5", .want = 5 },
        .{ .code = "fq3", .want = 6 },
        .{ .code = "fq3p5", .want = 7 },
        .{ .code = "fq4", .want = 8 },
        .{ .code = "fq4p5", .want = 9 },
        .{ .code = "fq5", .want = 10 },
        .{ .code = "fq5p5", .want = 11 },
        .{ .code = "fq6", .want = 12 },
        .{ .code = "plain8", .want = 16 },
        .{ .code = "t3", .want = null },
        .{ .code = "unknown", .want = null },
    };
    for (cases) |c| try t.expectEqual(c.want, fitqCodeHalves(c.code));

    // Repo mixed16 fixture has fq0p5..fq6 plus plain8: max is 16 halves (not first code fq2 = 4).
    try t.expectEqual(@as(usize, 16), readExpertHalves(t.allocator, t.io, "zig/tests/fixtures/fitq2_golden/mixed16", .fitq2));

    // Packed-only mixed manifest takes widest code (fq6 = 12), not first (fq2 = 4).
    const packed_mix =
        \\{"tensors":{"a":{"kind":"packed","code":"fq2"},"b":{"kind":"packed","code":"fq6"},"s":{"kind":"signs"}}}
    ;
    try t.expectEqual(@as(?usize, 12), manifestExpertHalves(t.allocator, packed_mix));

    // When routed experts are present, take max across routed experts (ignoring non-expert plain8 head).
    const routed_mix =
        \\{"tensors":{"lm_head":{"kind":"plain8"},"model.layers.1.mlp.experts.0.w":{"kind":"packed","code":"fq2p5"},"model.layers.1.mlp.experts.1.w":{"kind":"packed","code":"fq3p5"}}}
    ;
    try t.expectEqual(@as(?usize, 7), manifestExpertHalves(t.allocator, routed_mix));

    // Routed expert stored as plain8 still counts as 16 halves.
    const routed_plain8 =
        \\{"tensors":{"model.layers.1.mlp.experts.0.w":{"kind":"packed","code":"fq2"},"model.layers.1.mlp.experts.1.w":{"kind":"plain8"}}}
    ;
    try t.expectEqual(@as(?usize, 16), manifestExpertHalves(t.allocator, routed_plain8));
}
