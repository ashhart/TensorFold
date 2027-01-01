//! DeepSeek-V4.1's execution witness on CUDA at one rank: the checkpoint's shards, its assets and Engram tables.
const std = @import("std");
const api = @import("engine_api");
const weights_witness = @import("weights_witness");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const field = weights_witness.field;
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel

/// Before the load: the flag, one rank and text, nothing learned or steered (`Excluded` is checked once loaded).
pub fn wanted(o: api.Open) bool {
    if (weights_witness.wanted(o)) return true;
    return o.execution_witness and o.tp == 2 and o.rank == 0 and o.vision == null and o.drafter == null and
        o.glp == null and !o.slide and o.record == null and o.learn == null and !o.recall and (o.mtp_drafts orelse 0) == 0;
}

/// The path an EXL3 checkpoint at one rank takes, from config.json's `avg_bits`; null: no supported path.
pub fn pathOf(a: Allocator, config_json: []const u8, world: u32) !?[]const u8 {
    if (world != 1 and world != 2) return null;
    const parsed = parseConfig(a, config_json) catch |e| return if (e == error.OutOfMemory) e else null;
    if (parsed != .object) return null;
    const model_type = parsed.object.get("model_type") orelse return null;
    if (model_type != .string or !std.mem.eql(u8, model_type.string, "deepseek_v41")) return null;
    const q = parsed.object.get("quantization_config") orelse return null;
    if (q != .object) return null;
    const method = q.object.get("quant_method") orelse return null;
    if (method != .string or !std.mem.eql(u8, method.string, "exl3")) return null;
    const bits: f64 = switch (q.object.get("avg_bits") orelse return null) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return null,
    };
    if (!(bits > 0 and bits <= 16)) return null;
    var buf: [64]u8 = undefined;
    return try interned(std.fmt.bufPrint(&buf, "deepseek_v41-flash/cuda/tp{d}/exl3-{d:.2}bpw/text", .{ world, bits }) catch return null);
}

fn parseConfig(a: Allocator, config_json: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, config_json, .{});
}

var paths_lock: std.atomic.Mutex = .unlocked;
var paths_seen: [8]?[]const u8 = @splat(null);

/// The server reads a known path in later snapshots, so it lives for the process: one copy per distinct path.
fn interned(path: []const u8) !?[]const u8 {
    while (!paths_lock.tryLock()) std.atomic.spinLoopHint();
    defer paths_lock.unlock();
    for (&paths_seen) |*slot| {
        if (slot.*) |seen| {
            if (std.mem.eql(u8, seen, path)) return seen;
        } else {
            slot.* = try std.heap.page_allocator.dupe(u8, path);
            return slot.*;
        }
    }
    return null; // more distinct paths than one process serves: no path rather than an unbounded table
}

/// config.json's `engram_layer_ids` (text_config, else top level, as config.zig reads it); null: none named.
fn engramLayers(a: Allocator, config_json: []const u8) !?[]const u32 {
    const parsed = try parseConfig(a, config_json);
    if (parsed != .object) return null;
    const text = if (parsed.object.get("text_config")) |t| (if (t == .object) t.object else return error.BadEngramLayers) else parsed.object;
    const ids = text.get("engram_layer_ids") orelse return null;
    if (ids != .array or ids.array.items.len == 0) return null;
    const out = try a.alloc(u32, ids.array.items.len);
    for (ids.array.items, out) |v, *l| l.* = if (v == .integer and v.integer >= 0 and v.integer < 1 << 16) @intCast(v.integer) else return error.BadEngramLayers;
    return out;
}

/// What the path binds beside the shards: the assets and Engram files the load read, the GPU and the run's shape.
pub const Backend = struct {
    pub const domain = "tensorfold deepseek_v41 cuda engine witness v1";
    assets: []const u8 = "",
    engram: ?[]const u8 = null,
    /// The checkpoint, whose config.json names the Engram layers the load opens.
    dir: []const u8 = "",
    /// The files `stamp` added, hashed by `keep` in this order.
    files: []const []const u8 = &.{},
    device: Device = .{},
    /// The world size (1 or 2) and rank-ordered TP=2 peer facts digest (null at TP=1).
    world: u32 = 1,
    peers_digest: ?[32]u8 = null,
    /// The SM count, the context limit, the live slots and the world.
    words: [4]u64 = @splat(0),
    /// Set by the engine's close: a hash in progress stops at its next block.
    stop: std.atomic.Value(bool) = .init(false),

    /// rope.bin, the token map, the captured kernels (aot.json and every file it names) and this rank's Engram shards.
    pub fn stamp(b: *Backend, a: Allocator, io: std.Io, paths: *std.ArrayList([]const u8)) !void {
        var own: std.ArrayList([]const u8) = .empty;
        for ([_][]const u8{ "rope.bin", "engram-token-map.bin" }) |name| try own.append(a, try std.fs.path.join(a, &.{ b.assets, name }));
        try captured(a, io, try std.fs.path.join(a, &.{ b.assets, "aot" }), &own);
        if (b.engram) |dir| {
            const config = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ b.dir, "config.json" }), a, .limited(1 << 24));
            const layers = try engramLayers(a, config) orelse return error.NoEngramLayers;
            for (layers) |l| try own.append(a, try std.fmt.allocPrint(a, "{s}/engram-l{d}-r0of{d}.bin", .{ dir, l, b.world }));
        }
        try paths.appendSlice(a, own.items);
        b.files = own.items;
    }

    /// Each stamped file's name and every byte, then the GPU's facts.
    pub fn keep(b: *const Backend, h: *Sha256, a: Allocator, io: std.Io) !void {
        const buf = try a.alloc(u8, 8 << 20);
        defer a.free(buf);
        for (b.files) |path| {
            field(h, std.fs.path.basename(path));
            field(h, &try hashFile(io, path, &b.stop, buf));
        }
        field(h, b.device.name);
        field(h, std.mem.asBytes(&[2]u64{ b.device.capability, b.device.driver }));
        if (b.peers_digest) |pd| field(h, &pd);
    }

    pub fn tail(b: *const Backend) []const u8 {
        return std.mem.sliceAsBytes(&b.words);
    }
};

pub const Device = struct { name: []const u8 = "", capability: u64 = 0, driver: u64 = 0 };

pub const Witness = weights_witness.Witness(Backend);

/// What a loaded engine runs that its witness does not bind: DSpark, or prepared images (TF_DSV41_PREPARED*).
pub const Excluded = enum {
    dspark,
    prepared,

    /// Prepared images first: their weights, and under _ONLY their config, are not the checkpoint files hashed.
    pub fn of(prepared: bool, drafting: bool) ?Excluded {
        return if (prepared) .prepared else if (drafting) .dspark else null;
    }

    fn why(e: Excluded) []const u8 {
        return switch (e) {
            .dspark => "this engine loaded DSpark; the witness reads feature_excluded (serve with --no-drafts)",
            .prepared => "this engine loaded prepared images; the witness reads feature_excluded (unset TF_DSV41_PREPARED and TF_DSV41_PREPARED_ONLY)",
        };
    }
};

/// After the load: the path, or feature_excluded when `excluded` names a part; false: no path (unsupported_path).
pub fn bind(w: *Witness, config_json: []const u8, world: u32, excluded: ?Excluded, device: Device, words: [4]u64) !bool {
    return bindWithPeers(w, config_json, world, excluded, device, words, null);
}

/// Authenticated TP=2 peer-exchange outcome handed into `bindWithPeerState`.
pub const PeerState = union(enum) {
    agreed: [32]u8,
    prepared_excluded,
};

/// `bind` with optional rank-ordered TP=2 peer facts digest (required at world 2; fails closed if null).
pub fn bindWithPeers(w: *Witness, config_json: []const u8, world: u32, excluded: ?Excluded, device: Device, words: [4]u64, peers_digest: ?[32]u8) !bool {
    return bindWithPeerState(w, config_json, world, excluded, device, words, if (peers_digest) |d| .{ .agreed = d } else null);
}

/// `bind` with authenticated TP=2 peer state: keeps prepared exclusion and requires `.agreed` to attest.
pub fn bindWithPeerState(w: *Witness, config_json: []const u8, world: u32, excluded: ?Excluded, device: Device, words: [4]u64, peer_state: ?PeerState) !bool {
    if (w.backend.engram == null) { // synthetic Engram rows are not the model's table
        if (!quiet) std.log.warn("execution witness: no Engram tables (--dsv41-engram-dir); the witness reads unsupported_path", .{});
        return false;
    }
    if (world == 2 and peer_state == null) {
        if (!quiet) std.log.warn("execution witness: TP=2 peer facts missing or unauthenticated; the witness reads unsupported_path", .{});
        return false;
    }
    const effective_excluded: ?Excluded = if (world == 2 and peer_state.? == .prepared_excluded) .prepared else excluded;
    w.path = try pathOf(w.arena.allocator(), config_json, world) orelse return false;
    if (effective_excluded) |e| { // on the path, never hashed
        w.state = .{ .unknown = .feature_excluded };
        w.begun = true;
        if (!quiet) std.log.warn("execution witness: {s}", .{e.why()});
        return true;
    }
    w.backend.device = .{ .name = try w.arena.allocator().dupe(u8, device.name), .capability = device.capability, .driver = device.driver };
    w.backend.peers_digest = if (world == 2) peer_state.?.agreed else null;
    w.backend.words = words;
    return true;
}

/// A witness stamping the checkpoint, assets and Engram shards before the load, when `o` asks for one at one rank.
pub fn opened(gpa: Allocator, io: std.Io, o: api.Open, assets: []const u8) !?*Witness {
    if (!wanted(o)) return null;
    const engram = @import("sys").environment.Process.get(.{}, "TF_DSV41_ENGRAM_DIR");
    const world: u32 = if (@import("rank_place.zig").Place.of(o)) |p| p.world else if (@import("tp").Config.fromEnv()) |c| c.world else |_| o.tp;
    if (world != 1 and world != 2) return null;
    return try Witness.openOrFailed(gpa, io, o.dir, .{ .assets = assets, .engram = engram, .dir = o.dir, .world = world });
}

/// The served engine's witness, bound to its loaded model and published; else closed, so it reads unsupported_path.
pub fn attach(w: *Witness, s: anytype, io: std.Io, dir: []const u8) void {
    if (!adopt(w, s.m, io, dir)) return;
    s.witness = w;
    s.host.info_.witness = w.source();
}

/// Stops a hash in progress at its next block, then closes the witness.
pub fn close(w: *Witness) void {
    w.backend.stop.store(true, .release);
    w.close();
}

fn adopt(w: *Witness, m: anytype, io: std.Io, dir: []const u8) bool {
    const bound = bindLoaded(w, m, io, dir) catch |e| blk: {
        std.log.warn("execution witness: cannot bind the loaded engine ({s}); the witness reads unsupported_path", .{@errorName(e)});
        break :blk false;
    };
    if (!bound) {
        w.close();
        return false;
    }
    w.adopted = true;
    return true;
}

fn bindLoaded(w: *Witness, m: anytype, io: std.Io, dir: []const u8) !bool {
    const a = w.arena.allocator();
    const config = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(1 << 24));
    var name: [256]u8 = undefined;
    const device: Device = .{ .name = m.ctx.name(&name) catch "GPU", .capability = try m.ctx.capability(), .driver = @intCast(try m.ctx.d.version()) };
    const sms: u64 = @intCast(try m.ctx.attribute(.multiprocessor_count));
    const world: u32 = @intCast(m.f.comm.world());
    const peer_state: ?PeerState = if (m.witness_peer_prepared) .prepared_excluded else if (m.witness_peers) |d| .{ .agreed = d } else null;
    return bindWithPeerState(w, config, world, .of(m.prepared or m.witness_peer_prepared, m.draftPass() != null), device, .{ sms, @intCast(m.f.opts.limit), m.slots, world }, peer_state);
}

/// A captured set's manifest and each cubin it names, as the native CUDA witness reads them.
fn captured(a: Allocator, io: std.Io, dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    const manifest = try std.fs.path.join(a, &.{ dir, "aot.json" });
    try out.append(a, manifest);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, manifest, a, .limited(1 << 24));
    const specs = try @import("cuda").aot.parseSpecs(a, text);
    for (specs.value.kernels) |k| try out.append(a, try std.fmt.allocPrint(a, "{s}/cubins/{s}.cubin", .{ dir, k.hash }));
}

/// SHA-256 of a file's bytes, read in `buf`-sized blocks; a set `stop` ends it with error.Stopped.
fn hashFile(io: std.Io, path: []const u8, stop: *const std.atomic.Value(bool), buf: []u8) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var h = Sha256.init(.{});
    var at: u64 = 0;
    while (true) {
        if (stop.load(.acquire)) return error.Stopped;
        const n = try file.readPositional(io, &.{buf}, at);
        if (n == 0) break;
        h.update(buf[0..n]);
        at += n;
    }
    return h.finalResult();
}

test "DeepSeek execution witness: the path names EXL3 at one rank with its bits, and nothing else" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const exl3 =
        \\{"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3","avg_bits":2.92}}
    ;
    try std.testing.expectEqualStrings("deepseek_v41-flash/cuda/tp1/exl3-2.92bpw/text", (try pathOf(a, exl3, 1)).?);
    try std.testing.expectEqualStrings("deepseek_v41-flash/cuda/tp2/exl3-2.92bpw/text", (try pathOf(a, exl3, 2)).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, exl3, 3));
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, exl3, 4));
    const fp8 =
        \\{"model_type":"deepseek_v41","quantization_config":{"quant_method":"fp8"}}
    ;
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, fp8, 1));
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, "{\"model_type\":\"glm\"}", 1));
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, "not json", 1));
    try std.testing.expect((try pathOf(a, exl3, 1)).?.len <= 64);
}

test "DeepSeek execution witness: Engram layers from text_config, else the top level" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualSlices(u32, &.{ 1, 14 }, (try engramLayers(a, "{\"text_config\":{\"engram_layer_ids\":[1,14]}}")).?);
    try std.testing.expectEqualSlices(u32, &.{3}, (try engramLayers(a, "{\"engram_layer_ids\":[3]}")).?);
    try std.testing.expectEqual(@as(?[]const u32, null), try engramLayers(a, "{\"text_config\":{}}"));
    try std.testing.expectError(error.BadEngramLayers, engramLayers(a, "{\"text_config\":[]}"));
}

test "DeepSeek execution witness: binds the assets, kernels and the config's Engram shards, each byte moving it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDirPath(io, "assets/aot/cubins");
    try tmp.dir.createDirPath(io, "engram");
    try tmp.dir.createDirPath(io, "ckpt");
    try tmp.dir.writeFile(io, .{ .sub_path = "ckpt/config.json", .data = "{\"text_config\":{\"engram_layer_ids\":[1,14]}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "assets/rope.bin", .data = "rope" });
    try tmp.dir.writeFile(io, .{ .sub_path = "assets/engram-token-map.bin", .data = "map" });
    try tmp.dir.writeFile(io, .{ .sub_path = "assets/aot/aot.json", .data =
        \\{"kernels":[{"fn":"f","hash":"aa","name":"a","num_warps":4,"params":[],"consts":{}},
        \\ {"fn":"f","hash":"bb","name":"b","num_warps":4,"params":[],"consts":{}}]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "assets/aot/cubins/aa.cubin", .data = "A" });
    try tmp.dir.writeFile(io, .{ .sub_path = "assets/aot/cubins/bb.cubin", .data = "B" });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l1-r0of1.bin", .data = "one" });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l14-r0of1.bin", .data = "fourteen" });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l1-r0of2.bin", .data = "another world's" });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l7-r0of1.bin", .data = "a layer the config does not name" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var b: Backend = .{ .assets = try std.fs.path.join(a, &.{ root, "assets" }), .engram = try std.fs.path.join(a, &.{ root, "engram" }), .dir = try std.fs.path.join(a, &.{ root, "ckpt" }) };
    var paths: std.ArrayList([]const u8) = .empty;
    try b.stamp(a, io, &paths);
    const want = [_][]const u8{ "assets/rope.bin", "assets/engram-token-map.bin", "assets/aot/aot.json", "assets/aot/cubins/aa.cubin", "assets/aot/cubins/bb.cubin", "engram/engram-l1-r0of1.bin", "engram/engram-l14-r0of1.bin" };
    try std.testing.expectEqual(want.len, paths.items.len);
    for (want, paths.items) |rel, got| try std.testing.expectEqualStrings(rel, got[root.len + 1 ..]);
    const digest = struct {
        fn of(x: *const Backend, al: Allocator, i: std.Io) ![32]u8 {
            var h = Sha256.init(.{});
            try x.keep(&h, al, i);
            return h.finalResult();
        }
    }.of;
    var last = try digest(&b, a, io);
    for (want) |rel| { // every bound file's bytes move the digest
        try tmp.dir.writeFile(io, .{ .sub_path = rel, .data = "changed" });
        const now = try digest(&b, a, io);
        try std.testing.expect(!std.mem.eql(u8, &last, &now));
        last = now;
    }
    // another world's shard and a layer the config does not name are not the load's
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l1-r0of2.bin", .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l7-r0of1.bin", .data = "x" });
    try std.testing.expectEqualSlices(u8, &last, &try digest(&b, a, io));
    // a named shard that is gone cannot be read, so the witness never reads known without it
    try tmp.dir.deleteFile(io, "engram/engram-l14-r0of1.bin");
    try std.testing.expectError(error.FileNotFound, digest(&b, a, io));
}

test "DeepSeek execution witness: bind takes the path, DSpark or prepared images read feature_excluded, no Engram or another world none" {
    const exl3 =
        \\{"model_type":"deepseek_v41","quantization_config":{"quant_method":"exl3","avg_bits":2.92}}
    ;
    const device: Device = .{ .name = "GB10", .capability = 121, .driver = 13000 };
    const Case = struct { engram: ?[]const u8, world: u32, prepared: bool = false, drafting: bool = false, bound: bool };
    for ([_]Case{
        .{ .engram = "/e", .world = 1, .bound = true },
        .{ .engram = "/e", .world = 1, .drafting = true, .bound = true },
        .{ .engram = "/e", .world = 1, .prepared = true, .bound = true },
        .{ .engram = "/e", .world = 1, .prepared = true, .drafting = true, .bound = true },
        .{ .engram = null, .world = 1, .bound = false },
        .{ .engram = "/e", .world = 2, .bound = false },
    }) |c| {
        var w: Witness = .{ .gpa = std.testing.allocator, .io = std.testing.io, .arena = .init(std.testing.allocator), .dir = "", .stamps = &.{}, .backend = .{ .engram = c.engram } };
        defer w.arena.deinit();
        try std.testing.expectEqual(c.bound, try bind(&w, exl3, c.world, .of(c.prepared, c.drafting), device, .{ 48, 32768, 1, c.world }));
        if (!c.bound) continue;
        try std.testing.expectEqualStrings("deepseek_v41-flash/cuda/tp1/exl3-2.92bpw/text", w.path.?);
        if (c.prepared or c.drafting) {
            try std.testing.expectEqual(api.execution_witness.Reason.feature_excluded, w.state.unknown);
        } else {
            try std.testing.expect(w.state == .pending);
            try std.testing.expectEqualStrings("GB10", w.backend.device.name);
        }
    }
}

test "DeepSeek execution witness: boot marks prepared-only and any image read back, and the served engine's bind reads it" {
    const model = @embedFile("cuda_model.zig");
    try std.testing.expect(std.mem.indexOf(u8, model, "m.prepared = prepared_boot != null or (cache != null and cache.?.stats.hits > 0);") != null);
    const Loaded = struct { prepared: bool, drafting: bool, want: ?Excluded };
    for ([_]Loaded{
        .{ .prepared = false, .drafting = false, .want = null },
        .{ .prepared = false, .drafting = true, .want = .dspark },
        .{ .prepared = true, .drafting = false, .want = .prepared },
        .{ .prepared = true, .drafting = true, .want = .prepared },
    }) |l| try std.testing.expectEqual(l.want, Excluded.of(l.prepared, l.drafting));
}

test {
    _ = @import("cuda_witness_peers_test.zig");
}
