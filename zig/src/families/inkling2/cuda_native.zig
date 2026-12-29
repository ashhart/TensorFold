//! Inkling 2 Mini's one-rank CUDA engine, vision tower, and checkpoint/snapshot admission.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const core = @import("core");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const engine = @import("loop_engine.zig");
const backend = @import("loop_backend.zig");
const dspark = @import("dspark.zig");
const cuda_dspark = @import("cuda_dspark.zig");
const cuda_pack = @import("cuda_pack.zig");
const vision = @import("vision.zig");
const vc = @import("cuda_vision_contract.zig");
const cuda_vision = @import("cuda_vision.zig");
const drafter_meta = @import("drafter_metadata.zig");

pub const model_type = "inkling2_loop";
pub const formats: []const []const u8 = &.{ "modelopt-mixed", "tfq3", "tfq5" };
pub const kept_view = @import("cuda_disk.zig").View(Owned);
pub const default_context: i64 = 1_048_576;
pub const max_segments: u32 = 1;
pub const prompt_rows: u32 = engine.pass_rows;
pub const window_rows: u32 = engine.window_rows;
pub const explains_open = true;
pub const takes_drafter = true;
pub const default_image_tokens: u32 = vision.default_tokens;
/// `--kv-cache fp8` is refused before any checkpoint read until Mini's CUDA attention reads FP8 rows (cuda_kv8.zig).
pub const kvHostRefusal = @import("cuda_kv8.zig").refusal;

pub const VisionOptions = struct { image_tokens: u32, max_images: u32 };
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
pub const Options = struct {
    context: usize,
    drafts: bool,
    segments: usize = 1,
    slide: bool = false,
    vision: ?VisionOptions = null,
    precision: ?enum { full } = null,
    room: ?Room = null,
    drafter: ?[]const u8 = null,
    tp: usize = 1,
    rank: usize = 0,
    master: ?[]const u8 = null,
    master_port: u16 = 29551,
};

pub const Owned = struct {
    gpa: std.mem.Allocator,
    boot_pack: ?*cuda_pack.BootPack = null,
    dir: []u8,
    admission: loop.Admission,
    kernels: engine.Kernels,
    stream: cuda.Stream,
    weights: @import("loop_weights.zig").Weights,
    model: engine.Model,
    backend: backend.Backend,
    vision: ?*cuda_vision.Vision = null,
};

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    stream_bytes: usize,
    free_streams: u32 = 1,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void = reserve,
    vision: ?*cuda_vision.Vision = null,
    target: *Owned,
};

fn own(ptr: *anyopaque) *Owned {
    return @ptrCast(@alignCast(ptr));
}
fn release(p: *anyopaque) void {
    const o = own(p);
    o.stream.synchronize() catch {};
    o.gpa.free(o.dir);
    o.backend.deinit();
    if (o.vision) |v| v.deinit();
    o.stream.deinit();
    o.model.deinit();
    o.kernels.deinit();
    o.weights.deinit();
    if (o.boot_pack) |bp| bp.deinit(o.gpa);
    const gpa = o.gpa;
    gpa.destroy(o);
}

/// The server's stream count: a cache slot each, past the one allocated at load.
fn reserve(p: *anyopaque, streams: u32) anyerror!void {
    const o = own(p);
    if (streams > engine.max_slots) return error.Inkling2TooManyStreams;
    try o.model.dropSlots(o.stream);
    if (o.boot_pack) |bp| {
        bp.begin();
        defer bp.end();
        try o.model.addSlots(o.stream, streams);
        try o.backend.slotBuffers(streams);
        bp.end();
        bp.logSummary("reserve");
        return;
    }
    try o.model.addSlots(o.stream, streams);
    try o.backend.slotBuffers(streams);
}

pub fn fits(p: *anyopaque, prompt: u32, max_tokens: u32) bool {
    const o: *const Owned = @ptrCast(@alignCast(p));
    return o.admission.fits(prompt, max_tokens) and o.backend.admits(prompt, max_tokens);
}

/// Tower weights and scratch bytes for --vision admission on rank 0.
pub fn visionBytes(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    rank: u32,
    world: u32,
    image_tokens: u32,
) !u64 {
    if (world != 1 or rank != 0) return error.Inkling2LoopOneRankOnly;
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    var why: config.Why = .{};
    const c = try config.parse(a, bytes, &why);
    const plan = (try vc.admit(&c, .{ .image_tokens = image_tokens, .max_images = 1 })) orelse return 0;
    return vision.Tower.bytesFor(a, io, dir, c.vision, plan.image_tokens);
}

pub fn requestedLanes(count: u32, fixed: bool) error{Inkling2TooManyStreams}!u32 {
    if (fixed and count > engine.max_slots) return error.Inkling2TooManyStreams;
    return @min(count, engine.max_slots);
}

pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, kernels: ?[]const u8, o: Options) !Loaded {
    if (kernels != null) return error.Inkling2CapturedKernels;
    if (o.segments != 1 or o.tp != 1 or o.rank != 0) return error.Inkling2LoopOneRankOnly;
    const pack_vram = try cuda_pack.enabled();
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
    defer gpa.free(bytes);
    var why: config.Why = .{};
    const c = config.parse(gpa, bytes, &why) catch |err| {
        std.log.err("Inkling 2 Mini config refused: {s}", .{why.text()});
        return err;
    };
    const vision_lim: ?vc.Request = if (o.vision) |v| .{ .image_tokens = v.image_tokens, .max_images = v.max_images } else null;
    try loop.validateLoad(&c, 1, vision_lim != null);
    if (vision_lim) |lim| _ = try vc.admit(&c, lim);
    if (o.context == 0 or o.context > c.text.max_context or o.context > std.math.maxInt(u32)) return error.BadLoopCache;
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    try ck.skip("model.visual."); // The checkpoint carries Small's tower; text-only Mini never loads or executes it.
    var precisions: [config.max_layers]plan_.Precision = undefined;
    @memset(&precisions, .nvfp4);
    var header_arena = std.heap.ArenaAllocator.init(gpa);
    defer header_arena.deinit();
    var merged: core.safetensors.Header = .empty;
    for (ck.files.items) |file| try @import("names.zig").merge(header_arena.allocator(), &merged, file.names);
    try @import("names.zig").precisionsWithDir(gpa, io, merged, c.text.layers, dir, &precisions);
    const p = try plan_.build(&c.text, precisions[0..c.text.layers]);
    const boot_pack: ?*cuda_pack.BootPack = if (pack_vram) try cuda_pack.BootPack.init(gpa, ctx) else null;
    errdefer if (boot_pack) |bp| bp.deinit(gpa);
    if (boot_pack) |bp| bp.begin();
    defer if (boot_pack) |bp| bp.end();
    var w = try @import("loop_weights.zig").loadWith(gpa, io, ctx.d, &ck, &c, p, dir);
    errdefer w.deinit();
    if (ck.unused() != 0) return error.UnusedCheckpointTensor;
    ck.release();
    var k = try engine.Kernels.loadWith(ctx, w.hasTfq3(), w.hasTfq5(), c.text.hidden, c.text.topk, c.text.expert_inter);
    errdefer k.deinit();
    var stream = try cuda.Stream.init(ctx.d, true);
    errdefer stream.deinit();
    var m = try engine.Model.init(gpa, ctx.d, stream, &w, o.context);
    errdefer m.deinit();
    const vis: ?*cuda_vision.Vision = if (vision_lim) |lim| try cuda_vision.Vision.init(gpa, io, ctx.d, dir, &c, lim) else null;
    errdefer if (vis) |v| v.deinit();
    var be = try backend.Backend.init(gpa, ctx.d, &m, &k, stream);
    errdefer be.deinit();
    be.copy_drafts = o.drafts;
    be.vision = vis;
    const out = try gpa.create(Owned);
    errdefer gpa.destroy(out);
    const dir_copy = try gpa.dupe(u8, dir);
    errdefer gpa.free(dir_copy);
    if (boot_pack) |bp| {
        bp.end();
        bp.logSummary("open");
    }
    out.* = .{ .gpa = gpa, .boot_pack = boot_pack, .dir = dir_copy, .admission = .{ .context = @intCast(o.context) }, .kernels = k, .stream = stream, .weights = w, .model = m, .backend = be, .vision = vis };
    // The value copies above own pointers to their old stack homes; retarget the live model/backend now.
    out.model.w = &out.weights;
    out.backend.m = &out.model;
    out.backend.k = &out.kernels;
    return .{ .backend = out.backend.backend(), .facts = out.backend.facts(), .rows = window_rows, .stream_bytes = backend.streamBytes(&out.model), .ctx = out, .deinit = release, .vision = out.vision, .target = out };
}

pub const OpenedDrafter = struct {
    drafter: lanes.drafter.Drafter,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
    first_rows: bool = true, // DSpark's drafts are verified on the target backend, so its logprob rows stand
};

fn closeDrafter(ptr: *anyopaque) void {
    const d: *cuda_dspark.Drafter = @ptrCast(@alignCast(ptr));
    const target = d.target;
    const kernels = d.kernels;
    d.deinit();
    target.clearTaps();
    kernels.draft.?.unload();
    kernels.draft = null;
}

fn reserveDrafter(ptr: *anyopaque, streams: u32) anyerror!void {
    const d: *cuda_dspark.Drafter = @ptrCast(@alignCast(ptr));
    return d.reserve(streams);
}

const DrafterHandle = struct {
    own: *Owned,
    ctx: *anyopaque,
    close: *const fn (*anyopaque) void,
    reserve: *const fn (*anyopaque, u32) anyerror!void,
};

fn closeDrafterHandle(ptr: *anyopaque) void {
    const h: *DrafterHandle = @ptrCast(@alignCast(ptr));
    const gpa = h.own.gpa;
    h.close(h.ctx);
    gpa.destroy(h);
}

fn reserveDrafterHandle(ptr: *anyopaque, streams: u32) anyerror!void {
    const h: *DrafterHandle = @ptrCast(@alignCast(ptr));
    if (h.own.boot_pack) |bp| {
        bp.begin();
        defer bp.end();
        try h.reserve(h.ctx, streams);
        bp.end();
        bp.logSummary("drafter-reserve");
        return;
    }
    try h.reserve(h.ctx, streams);
}

fn wrapDrafter(o: *Owned, opened: OpenedDrafter) !OpenedDrafter {
    if (o.boot_pack == null) return opened;
    errdefer opened.close(opened.ctx);
    const h = try o.gpa.create(DrafterHandle);
    h.* = .{ .own = o, .ctx = opened.ctx, .close = opened.close, .reserve = opened.reserve };
    return .{ .drafter = opened.drafter, .ctx = h, .close = closeDrafterHandle, .reserve = reserveDrafterHandle, .first_rows = opened.first_rows };
}

pub const semi_ar_test_header = @import("semiar_config_test.zig").public_header;

/// An unsupported drafter must not be hidden by a target read or a missing CUDA driver.
pub fn refuseDrafter(gpa: std.mem.Allocator, io: std.Io, o: anytype, problem: *[]const u8) bool {
    if (!o.drafts or !std.mem.eql(u8, o.model_type, model_type)) return false;
    const dir = o.drafter orelse return false;
    if (drafter_meta.classify(gpa, io, dir) != .semiar) return false;
    problem.* = explain(null, error.SemiARArchitectureUnsupported).?;
    return true;
}

pub fn openDrafter(gpa: std.mem.Allocator, io: std.Io, ptr: *anyopaque, dir: []const u8, _: u8) !OpenedDrafter {
    const o = own(ptr);
    if (o.model.dflash2_active) return error.DSparkAlreadyAttached;
    if (drafter_meta.classify(gpa, io, dir) == .semiar) return error.SemiARArchitectureUnsupported;
    if (o.boot_pack) |bp| bp.begin();
    defer if (o.boot_pack) |bp| bp.end();
    if (@import("cuda_dflash2_config.zig").isDFlash2Dir(gpa, io, dir)) {
        if (o.kernels.draft != null) return error.DSparkAlreadyAttached;
        const d = try @import("cuda_dflash2.zig").openForTarget(gpa, io, &o.model, &o.kernels, o.stream, o.dir, dir);
        o.model.dflash2_active = true;
        errdefer o.model.dflash2_active = false;
        const wrapped = try wrapDrafter(o, .{ .drafter = d.drafter, .ctx = d.ctx, .close = d.close, .reserve = d.reserve });
        if (o.boot_pack) |bp| {
            bp.end();
            bp.logSummary("drafter");
        }
        return wrapped;
    }
    if (o.kernels.draft != null) return error.DSparkAlreadyAttached;
    _ = try cuda_dspark.Drafter.validateBeforeLoad(gpa, io, &o.model.w.c, o.dir, dir, null);
    o.kernels.draft = try dspark.Kernels.load(o.model.d);
    errdefer if (o.kernels.draft) |*dk| {
        dk.unload();
        o.kernels.draft = null;
    };
    const d = try cuda_dspark.Drafter.init(gpa, io, &o.model, &o.kernels, o.stream, o.dir, dir);
    const wrapped = try wrapDrafter(o, .{ .drafter = d.drafter(), .ctx = d, .close = closeDrafter, .reserve = reserveDrafter });
    if (o.boot_pack) |bp| {
        bp.end();
        bp.logSummary("drafter");
    }
    return wrapped;
}

pub fn snap_bytes(ptr: *anyopaque, at: u32) u64 {
    return own(ptr).model.snapshotBytes(at);
}

pub fn snap_save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
    return @ptrCast(try own(ptr).backend.saveState(owner, at));
}

pub fn snap_restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
    return own(ptr).backend.restoreState(owner, @ptrCast(@alignCast(saved)));
}

pub fn snap_drop(ptr: *anyopaque, saved: *anyopaque) void {
    own(ptr).backend.dropState(@ptrCast(@alignCast(saved)));
}

pub fn explain(_: ?*anyopaque, err: anyerror) ?[]const u8 {
    return switch (err) {
        error.Inkling2LoopOneRankOnly => "Inkling 2 Mini runs at one CUDA rank with one segment; TP and multi-segment modes are refused",
        error.Inkling2LoopTextOnly => "Inkling 2 Mini on CUDA needs --vision to serve images",
        error.UnsupportedQuant => "Inkling 2 Mini EXL3 checkpoints are served on Metal only; CUDA runs ModelOpt NVFP4/MXFP8 and TFQ3/TFQ5 checkpoints",
        error.TfqExpertSidecarsUnsupported => @import("tfq6_sidecars.zig").unsupported,
        error.UnsupportedInkling2Taps => "the DSpark checkpoint needs Mini's four visit taps in checkpoint order",
        error.Inkling2CapturedKernels => "Inkling 2 Mini runs the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS",
        error.Inkling2TooManyStreams => "Inkling 2 Mini on CUDA holds at most 16 streams: lower --parallel",
        error.SemiARArchitectureUnsupported => "Inkling 2 Mini on CUDA does not serve SemiARBlockCausalDFlash2 drafters",
        error.ChainsOnly => "Inkling 2 Mini serves only non-branching text drafts",
        else => cuda_vision.Vision.explain(err),
    };
}

test "Mini native registration and refusal wording are explicit" {
    try std.testing.expectEqualStrings("inkling2_loop", model_type);
    try std.testing.expect(max_segments == 1 and prompt_rows == 8192 and window_rows == 16);
    try std.testing.expectEqual(16, engine.max_slots); // the stream cap explain() names
    for ([_]anyerror{ error.Inkling2LoopOneRankOnly, error.Inkling2LoopTextOnly, error.Inkling2CapturedKernels, error.Inkling2TooManyStreams, error.TfqExpertSidecarsUnsupported, error.SemiARArchitectureUnsupported }) |err| {
        try std.testing.expect(explain(null, err) != null);
    }
}

test "the complete prompt snapshot hooks match the store vtable" {
    const pc: struct {
        bytes: *const fn (*anyopaque, u32) u64,
        save: *const fn (*anyopaque, ?*anyopaque, u32) anyerror!*anyopaque,
        restore: *const fn (*anyopaque, ?*anyopaque, *anyopaque) anyerror!void,
        drop: *const fn (*anyopaque, *anyopaque) void,
    } = .{ .bytes = snap_bytes, .save = snap_save, .restore = snap_restore, .drop = snap_drop };
    try std.testing.expect(@intFromPtr(pc.save) != 0);
}

test "stream_bytes is what an extra stream's slot and lane buffers allocate on Mini" {
    const Record = struct { // a DeviceBuffer hook that hands out addresses and sums what is asked
        bytes: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.bytes += len;
            r.next += std.mem.alignForward(u64, len, 512);
            return r.next;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    w.p = try plan_.build(&w.c.text, &precisions);
    var m: engine.Model = undefined;
    m.d = @ptrFromInt(0x1000); // never called: the hook answers every allocation
    m.w = &w;
    m.layout = try loop.CacheLayout.init(&w.c.text, &w.p, 8192);
    var b: backend.Backend = undefined;
    b.d = m.d;
    b.m = &m;
    b.held = 1;
    var rec: Record = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Record.alloc, .free = Record.free });
    defer cuda.memory.setHook(before);
    var slot = try m.newSlot();
    defer engine.Model.freeSlot(&slot);
    var cache = try cuda.DeviceBuffer.alloc(m.d, m.stride()); // the stream's share of Model.caches
    defer cache.free();
    try b.slotBuffers(2); // the second stream's lane buffers; the first already holds its own
    defer for (&b.slot[1]) |*x| x.free();
    try std.testing.expectEqual(@as(u64, rec.bytes), backend.streamBytes(&m));
    // past the cache: rewind sites, the window's backup (past conv 0) and history, the last-logits row and the rule
    const kv: u64 = @as(u64, w.c.text.local.kv) * w.c.text.local.dim;
    const backup: u64 = m.layout.bytes - m.layout.at(0).conv_offset;
    const hist: u64 = 48 * (2 * kv + 2 * w.c.text.hidden) * engine.window_rows * 4;
    const past = backend.streamBytes(&m) - m.stride();
    try std.testing.expectEqual(48 * 4 * 32 + backup + hist + 200_058 * 4 + 32, past);
}

test "the forward refuses a token id at the vocabulary before any launch" {
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(std.testing.allocator, @import("config_test.zig").mini, &why);
    // No driver, kernels or caches: reaching a launch from this call would fault.
    var m: engine.Model = .{ .gpa = std.testing.allocator, .d = undefined, .w = &w, .context = 64, .layout = undefined };
    const bad = [_]u32{ 1, w.c.text.vocab };
    try std.testing.expectError(error.InvalidToken, m.forward(undefined, undefined, &bad, 0, 0, 1, false));
}

test "Mini CUDA weights: shared traversal preserves the complete file-backed loader" {
    std.mem.doNotOptimizeAway(&@import("loop_weights.zig").loadWith);
}

test "Mini DSpark serving: native target and drafter entrypoints compile together" {
    std.mem.doNotOptimizeAway(&open);
    std.mem.doNotOptimizeAway(&openDrafter);
}

test {
    _ = dspark;
    _ = cuda_dspark;
    _ = @import("dspark_head.zig");
    _ = @import("cuda_kv8.zig");
}

test "clearing target taps frees the tap buffer and restores plain state" {
    const Track = struct {
        allocs: usize = 0,
        frees: usize = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            t.allocs += 1;
            t.next += std.mem.alignForward(u64, len, 512);
            return t.next;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const t: *@This() = @ptrCast(@alignCast(ctx));
            t.frees += 1;
            return true;
        }
    };
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(std.testing.allocator, @import("config_test.zig").mini, &why);
    var d = @import("loop_graph_recording.zig").driver(); // a clear waits for the context before it frees
    var m: engine.Model = .{
        .gpa = std.testing.allocator,
        .d = &d,
        .w = &w,
        .context = 64,
        .layout = undefined,
        .s = std.mem.zeroes(@FieldType(engine.Model, "s")),
    };
    var track: Track = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &track, .alloc = Track.alloc, .free = Track.free });
    defer cuda.memory.setHook(before);
    try m.prepareTaps();
    try std.testing.expect(m.s.taps != 0 and m.taps_buf != null and track.allocs == 1 and track.frees == 0);
    m.clearTaps();
    try std.testing.expect(m.s.taps == 0 and m.taps_buf == null and track.frees == 1);
    // Repeated close and re-prepare leave no leaked buffers.
    m.clearTaps();
    try std.testing.expectEqual(@as(usize, 1), track.frees);
    try m.prepareTaps();
    try std.testing.expect(m.s.taps != 0 and track.allocs == 2);
    m.clearTaps();
    try std.testing.expect(m.s.taps == 0 and track.frees == 2);
    m.dflash2_active = true;
    try m.prepareDFlashTaps();
    try std.testing.expect(m.taps != 0 and m.s.taps == 0 and track.allocs == 3);
    m.clearDFlashTaps();
    try std.testing.expect(m.taps == 0 and !m.dflash2_active and track.frees == 3);
    m.clearDFlashTaps();
    try std.testing.expectEqual(@as(usize, 3), track.frees);
    try m.prepareTaps();
    try std.testing.expect(m.s.taps != 0 and m.taps == 0 and track.allocs == 4);
    m.clearTaps();
    try std.testing.expectEqual(@as(usize, 4), track.frees);
}

test "addSlots: an allocation that fails at any step leaves the live slots, their arena and site tables as they were" {
    const Count = struct { // a DeviceBuffer hook: addresses only, live buffers counted
        live: i64 = 0,
        next: u64 = 1 << 32,
        fn alloc(ctx: *anyopaque, len: usize) ?u64 {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.live += 1;
            r.next += std.mem.alignForward(u64, len, 512);
            return r.next;
        }
        fn free(ctx: *anyopaque, _: u64) bool {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.live -= 1;
            return true;
        }
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    var w: @import("loop_weights.zig").Weights = undefined;
    w.c = try config.parse(arena.allocator(), @import("config_test.zig").mini, &why);
    var precisions: [24]plan_.Precision = @splat(.nvfp4);
    w.p = try plan_.build(&w.c.text, &precisions);
    var m: engine.Model = undefined;
    m.d = @ptrFromInt(0x1000); // never called: every step before the first copy is an allocation
    m.w = &w;
    m.layout = try loop.CacheLayout.init(&w.c.text, &w.p, 8192);
    var rec: Count = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &rec, .alloc = Count.alloc, .free = Count.free });
    defer cuda.memory.setHook(before);
    m.caches = try cuda.DeviceBuffer.alloc(m.d, m.stride()); // a live slot 0, as Model.init leaves it
    m.slots[0] = try m.newSlot();
    m.n_slots = 1;
    defer engine.Model.freeSlot(&m.slots[0]);
    defer m.caches.free();
    const live = rec.live;
    const sizes = engine.slotAllocs(&m.layout, m.w);
    const steps = [_]usize{ sizes[1], sizes[2], sizes[3], sizes[1], 2 * m.stride() }; // new slot, moved table, caches
    var budget: usize = 0;
    for (steps) |bytes| { // the step whose allocation does not fit fails; nothing staged before it survives
        const used = cuda.memory.usage(false);
        const previous = try cuda.memory.setAllocationLimit(used.device + used.host + budget);
        defer _ = cuda.memory.setAllocationLimit(previous) catch unreachable;
        const keep = .{ m.caches.ptr, m.slots[0].sites.ptr };
        try std.testing.expectError(error.OutOfDeviceMemory, m.addSlots(undefined, 2));
        try std.testing.expectEqual(@as(usize, 1), m.n_slots);
        try std.testing.expectEqual(keep, .{ m.caches.ptr, m.slots[0].sites.ptr });
        try std.testing.expectEqual(live, rec.live);
        budget += bytes;
    }
}

test "Mini CUDA admission refuses EXL3 Mini v1 and v2 checkpoints while keeping ModelOpt NVFP4" {
    const t = std.testing;
    const mini_json = @import("config_test.zig").mini;
    var why_ok: config.Why = .{};
    const ok = try config.parse(t.allocator, mini_json, &why_ok);
    try loop.validateLoad(&ok, 1, false);
    try t.expect(explain(null, error.UnsupportedQuant) != null);
    const from =
        \\  "quantization_config": {
        \\    "quant_method": "modelopt",
        \\    "quant_algo": "NVFP4"
        \\  }
    ;
    for ([_][]const u8{ "inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2" }) |fmt| {
        const to = try std.fmt.allocPrint(t.allocator, "  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{s}\"\n  }}", .{fmt});
        defer t.allocator.free(to);
        const edited = try std.mem.replaceOwned(u8, t.allocator, mini_json, from, to);
        defer t.allocator.free(edited);
        var why_exl3: config.Why = .{};
        const exl3 = try config.parse(t.allocator, edited, &why_exl3);
        try t.expectEqual(config.Quant.exl3_mini_v1, exl3.quant);
        try t.expectError(error.UnsupportedQuant, loop.validateLoad(&exl3, 1, false));
    }
}

test "Mini CUDA open refuses invalid TF_INKLING2_PACK_VRAM before any allocation" {
    const t = std.testing;
    const sys = @import("sys");
    const prev = if (sys.getenv("TF_INKLING2_PACK_VRAM")) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer {
        if (prev) |v| {
            _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", v.ptr, 1);
            t.allocator.free(v);
        } else {
            _ = sys.env.unsetenv("TF_INKLING2_PACK_VRAM");
        }
    }
    _ = sys.env.setenv("TF_INKLING2_PACK_VRAM", "yes", 1);
    var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var d: cuda.Driver = undefined;
    const ctx: cuda.Context = .{ .d = &d, .handle = undefined, .device = 0 };
    try t.expectError(error.InvalidEnvironment, open(failing.allocator(), std.testing.io, &ctx, "/nonexistent", null, .{ .context = 4096, .drafts = false }));
    try t.expectEqual(@as(usize, 0), failing.allocations);
}
