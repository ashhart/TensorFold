//! DeepSeek-V4.1's execution witness on CUDA at one rank: the checkpoint's shards, its assets and Engram tables.
const std = @import("std");
const api = @import("engine_api");
const weights_witness = @import("weights_witness");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const field = weights_witness.field;

/// Before the load: the flag, one rank and text, nothing learned or steered (DSpark is checked once loaded).
pub fn wanted(o: api.Open) bool {
    return weights_witness.wanted(o);
}

/// The path an EXL3 checkpoint at one rank takes, from config.json's `avg_bits`; null: no supported path.
pub fn pathOf(a: Allocator, config_json: []const u8, world: u32) !?[]const u8 {
    if (world != 1) return null;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, config_json, .{}) catch return null;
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
    // the server keeps the path for the engine's life and reads it in later snapshots: a process-lifetime copy
    return try std.fmt.allocPrint(std.heap.page_allocator, "deepseek_v41-flash/cuda/tp1/exl3-{d:.2}bpw/text", .{bits});
}

/// What the path binds beside the shards: the assets and Engram files the load read, the GPU and the run's shape.
pub const Backend = struct {
    pub const domain = "tensorfold deepseek_v41 cuda engine witness v1";
    assets: []const u8 = "",
    engram: ?[]const u8 = null,
    /// The files `stamp` added, hashed by `keep` in this order.
    files: []const []const u8 = &.{},
    device: Device = .{},
    /// The SM count, the context limit, the live slots and the world.
    words: [4]u64 = @splat(0),
    /// Set by the engine's close: a hash in progress stops at its next block.
    stop: ?*std.atomic.Value(bool) = null,

    /// rope.bin, the token map, the captured kernels (aot.json and every file it names) and this rank's Engram shards.
    pub fn stamp(b: *Backend, a: Allocator, io: std.Io, paths: *std.ArrayList([]const u8)) !void {
        var own: std.ArrayList([]const u8) = .empty;
        for ([_][]const u8{ "rope.bin", "engram-token-map.bin" }) |name| try own.append(a, try std.fs.path.join(a, &.{ b.assets, name }));
        try captured(a, io, try std.fs.path.join(a, &.{ b.assets, "aot" }), &own);
        if (b.engram) |dir| try shards(a, io, dir, &own);
        try paths.appendSlice(a, own.items);
        b.files = own.items;
    }

    /// Each stamped file's name and every byte, then the GPU's facts.
    pub fn keep(b: *const Backend, h: *Sha256, a: Allocator, io: std.Io) !void {
        _ = a;
        for (b.files) |path| {
            field(h, std.fs.path.basename(path));
            field(h, &try hashFile(io, path, b.stop));
        }
        field(h, b.device.name);
        field(h, std.mem.asBytes(&[2]u64{ b.device.capability, b.device.driver }));
    }

    pub fn tail(b: *const Backend) []const u8 {
        return std.mem.sliceAsBytes(&b.words);
    }
};

pub const Device = struct { name: []const u8 = "", capability: u64 = 0, driver: u64 = 0 };

pub const Witness = weights_witness.Witness(Backend);

/// After the load: the path, or feature_excluded when DSpark loaded; false: no path (unsupported_path).
pub fn bind(w: *Witness, config_json: []const u8, world: u32, drafting: bool, device: Device, words: [4]u64) !bool {
    const path = try pathOf(w.arena.allocator(), config_json, world) orelse return false;
    if (w.backend.engram == null) { // synthetic Engram rows are not the model's table
        std.log.warn("execution witness: no Engram tables (--dsv41-engram-dir); the witness reads unsupported_path", .{});
        return false;
    }
    w.path = path;
    if (drafting) { // the loaded engine drafts with DSpark: on the path, never hashed
        w.state = .{ .unknown = .feature_excluded };
        w.begun = true;
        std.log.warn("execution witness: this engine loaded DSpark; the witness reads feature_excluded (serve with --no-drafts)", .{});
        return true;
    }
    w.backend.device = .{ .name = try w.arena.allocator().dupe(u8, device.name), .capability = device.capability, .driver = device.driver };
    w.backend.words = words;
    return true;
}

/// The loaded model's witness, adopted with its path and facts (true); else closed, so it reads unsupported_path.
pub fn attach(w: *Witness, m: anytype, io: std.Io, dir: []const u8, stop: *std.atomic.Value(bool)) bool {
    const bound = bindLoaded(w, m, io, dir) catch |e| blk: {
        std.log.warn("execution witness: cannot bind the loaded engine ({s}); the witness reads unsupported_path", .{@errorName(e)});
        break :blk false;
    };
    if (!bound) {
        w.close();
        return false;
    }
    w.backend.stop = stop;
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
    return bind(w, config, world, m.draftPass() != null, device, .{ sms, @intCast(m.f.opts.limit), m.slots, world });
}

/// A captured set's manifest and each cubin it names, as the native CUDA witness reads them.
fn captured(a: Allocator, io: std.Io, dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    const manifest = try std.fs.path.join(a, &.{ dir, "aot.json" });
    try out.append(a, manifest);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, manifest, a, .limited(1 << 24));
    const specs = try @import("cuda").aot.parseSpecs(a, text);
    for (specs.value.kernels) |k| try out.append(a, try std.fmt.allocPrint(a, "{s}/cubins/{s}.cubin", .{ dir, k.hash }));
}

/// The Engram shards rank 0 of one opens (`engram-l<L>-r0of1.bin`), sorted; none is an error.
fn shards(a: Allocator, io: std.Io, dir: []const u8, out: *std.ArrayList([]const u8)) !void {
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (std.mem.startsWith(u8, e.name, "engram-l") and std.mem.endsWith(u8, e.name, "-r0of1.bin")) try names.append(a, try a.dupe(u8, e.name));
    }
    if (names.items.len == 0) return error.NoEngramShards;
    std.mem.sort([]const u8, names.items, {}, lessThan);
    for (names.items) |name| try out.append(a, try std.fs.path.join(a, &.{ dir, name }));
}

fn lessThan(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.lessThan(u8, x, y);
}

/// SHA-256 of a file's bytes, read in 8 MiB blocks; a set `stop` ends it with error.Stopped.
fn hashFile(io: std.Io, path: []const u8, stop: ?*std.atomic.Value(bool)) ![32]u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buf: [8 << 20]u8 = undefined;
    var h = Sha256.init(.{});
    var at: u64 = 0;
    while (true) {
        if (stop) |s| if (s.load(.acquire)) return error.Stopped;
        const n = try file.readPositional(io, &.{&buf}, at);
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
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, exl3, 2));
    const fp8 =
        \\{"model_type":"deepseek_v41","quantization_config":{"quant_method":"fp8"}}
    ;
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, fp8, 1));
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, "{\"model_type\":\"glm\"}", 1));
    try std.testing.expectEqual(@as(?[]const u8, null), try pathOf(a, "not json", 1));
    try std.testing.expect((try pathOf(a, exl3, 1)).?.len <= 64);
}

test "DeepSeek execution witness: binds its assets, kernels and Engram shards, and any changed byte moves it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.createDirPath(io, "assets/aot/cubins");
    try tmp.dir.createDirPath(io, "engram");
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
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    var b: Backend = .{ .assets = try std.fs.path.join(a, &.{ root, "assets" }), .engram = try std.fs.path.join(a, &.{ root, "engram" }) };
    var paths: std.ArrayList([]const u8) = .empty;
    try b.stamp(a, io, &paths);
    try std.testing.expectEqual(@as(usize, 7), paths.items.len); // rope, map, aot.json, two cubins, two shards of one
    var first = Sha256.init(.{});
    try b.keep(&first, a, io);
    const before = first.finalResult();
    try tmp.dir.writeFile(io, .{ .sub_path = "engram/engram-l14-r0of1.bin", .data = "fourteeN" });
    var second = Sha256.init(.{});
    try b.keep(&second, a, io);
    try std.testing.expect(!std.mem.eql(u8, &before, &second.finalResult()));
    // no shard of this world is refused, so a run without Engram never reads known
    try tmp.dir.deleteFile(io, "engram/engram-l1-r0of1.bin");
    try tmp.dir.deleteFile(io, "engram/engram-l14-r0of1.bin");
    var none: std.ArrayList([]const u8) = .empty;
    try std.testing.expectError(error.NoEngramShards, b.stamp(a, io, &none));
}
