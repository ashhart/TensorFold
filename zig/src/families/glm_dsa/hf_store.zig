//! An HF safetensors index for GLM-5.3: tensor names to shards, opened per layer and published only once complete.
const std = @import("std");
const Io = std.Io;
const st = @import("../../core/safetensors.zig");

pub const OpenShard = struct {
    file: Io.File,
    meta: st.Metadata,

    fn close(s: *OpenShard, io: Io) void {
        s.file.close(io);
        s.meta.deinit();
    }
};

/// Indexed view over `model.safetensors.index.json`; opens only the shards needed by the active layer.
pub const Store = struct {
    gpa: std.mem.Allocator,
    io: Io,
    root: []const u8,
    arena: std.heap.ArenaAllocator,
    /// tensor_name -> shard filename (owned by arena).
    map: std.StringHashMapUnmanaged([]const u8) = .empty,
    /// Open shard cache for the current layer (kept small to stay far below macOS's fd limit).
    open: std.StringHashMapUnmanaged(OpenShard) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: Io, root: []const u8) !Store {
        const path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{root});
        defer gpa.free(path);
        const text = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20));
        defer gpa.free(text);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{ .allocate = .alloc_always });
        if (parsed != .object) return error.BadSafetensorsIndex;
        const wm = parsed.object.get("weight_map") orelse return error.BadSafetensorsIndex;
        if (wm != .object) return error.BadSafetensorsIndex;
        var map: std.StringHashMapUnmanaged([]const u8) = .empty;
        try map.ensureTotalCapacity(a, @intCast(wm.object.count()));
        var shards: std.StringHashMapUnmanaged(void) = .empty;
        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.BadSafetensorsIndex;
            map.putAssumeCapacity(e.key_ptr.*, e.value_ptr.string);
            try shards.put(a, e.value_ptr.string, {});
        }
        // every shard's slot is reserved here, so opening one never moves a shard another caller still holds
        var open: std.StringHashMapUnmanaged(OpenShard) = .empty;
        try open.ensureTotalCapacity(gpa, shards.count());
        return .{ .gpa = gpa, .io = io, .root = root, .arena = arena, .map = map, .open = open };
    }

    pub fn deinit(s: *Store) void {
        s.clearOpen();
        s.open.deinit(s.gpa);
        s.arena.deinit();
    }

    /// Close currently open layer shards to keep open file descriptors tiny (< 10).
    pub fn clearOpen(s: *Store) void {
        var it = s.open.valueIterator();
        while (it.next()) |sh| sh.close(s.io);
        s.open.clearRetainingCapacity();
    }

    /// Ensure the shard containing `name` is opened and return both shard handle and tensor header entry.
    pub fn locate(s: *Store, name: []const u8) !struct { shard: *const OpenShard, entry: st.Entry } {
        const fname = s.map.get(name) orelse return error.MissingGlmTensor;
        if (!s.open.contains(fname)) {
            const full = try std.fmt.allocPrint(s.gpa, "{s}/{s}", .{ s.root, fname });
            defer s.gpa.free(full);
            var meta = try st.Metadata.read(s.gpa, s.io, full);
            errdefer meta.deinit();
            const file = try Io.Dir.cwd().openFile(s.io, full, .{});
            errdefer file.close(s.io);
            // published only once the file and header are both open
            try s.open.put(s.gpa, fname, .{ .file = file, .meta = meta });
        }
        const sh = s.open.getPtr(fname).?;
        const entry = sh.meta.names.get(name) orelse return error.MissingGlmTensor;
        return .{ .shard = sh, .entry = entry };
    }

    /// Pre-open all shards referenced by a list of tensor names so parallel threads can read lock-free.
    pub fn preopen(s: *Store, name: []const u8) !void {
        _ = try s.locate(name);
    }

    /// Read-only lookup after `preopen` (safe to call from worker threads with no map mutation).
    pub fn locateOpen(s: *const Store, name: []const u8) !struct { shard: *const OpenShard, entry: st.Entry } {
        const fname = s.map.get(name) orelse return error.MissingGlmTensor;
        const sh = s.open.getPtr(fname) orelse return error.MissingGlmTensor;
        const entry = sh.meta.names.get(name) orelse return error.MissingGlmTensor;
        return .{ .shard = sh, .entry = entry };
    }

    pub fn readExact(io: Io, file: Io.File, dst: []u8, offset: u64) !void {
        if (try file.readPositionalAll(io, dst, offset) != dst.len) return error.UnexpectedEof;
    }

    /// Read rows `[r0, r1)` of a 2D tensor `[R, C]` (all columns) into `dst`.
    pub fn readRows(
        io: Io,
        sh: *const OpenShard,
        e: st.Entry,
        r0: usize,
        r1: usize,
        cols: usize,
        elem: usize,
        dst: []u8,
    ) !void {
        const rows = r1 - r0;
        const off = sh.meta.data + e.begin + r0 * cols * elem;
        std.debug.assert(dst.len == rows * cols * elem);
        try readExact(io, sh.file, dst, off);
    }

    /// Read columns `[c0, c1)` of every row `[r0, r1)` of a 2D tensor `[R, C]` into packed `dst` (batched pread).
    pub fn readSubmatrix(
        io: Io,
        sh: *const OpenShard,
        e: st.Entry,
        r0: usize,
        r1: usize,
        total_cols: usize,
        c0: usize,
        c1: usize,
        elem: usize,
        dst: []u8,
        scratch: []u8,
    ) !void {
        const rows = r1 - r0;
        const cols = c1 - c0;
        if (c0 == 0 and c1 == total_cols) {
            return readRows(io, sh, e, r0, r1, total_cols, elem, dst);
        }
        const row_bytes = total_cols * elem;
        const dst_row = cols * elem;
        const col_off = c0 * elem;
        const batch_rows = @max(@as(usize, 1), scratch.len / row_bytes);
        var rr: usize = 0;
        while (rr < rows) {
            const n = @min(batch_rows, rows - rr);
            const buf = scratch[0 .. n * row_bytes];
            try readExact(io, sh.file, buf, sh.meta.data + e.begin + (r0 + rr) * row_bytes);
            for (0..n) |i| {
                @memcpy(dst[(rr + i) * dst_row ..][0..dst_row], buf[i * row_bytes + col_off ..][0..dst_row]);
            }
            rr += n;
        }
    }
};

fn writeFile(dir: Io.Dir, name: []const u8, bytes: []const u8) !void {
    try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = bytes });
}

fn storeAt(tmp: *std.testing.TmpDir, root: *[Io.Dir.max_path_bytes]u8) ![]const u8 {
    const n = try tmp.dir.realPath(std.testing.io, root);
    return root[0..n];
}

test "GLM DSA HF store: a missing or malformed shard is never published, so cleanup closes only opened shards" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const index =
        \\{"weight_map":{"gone":"missing.safetensors","bad":"bad.safetensors","short":"short.safetensors",
        \\"a":"good.safetensors","b":"good.safetensors"}}
    ;
    try writeFile(tmp.dir, "model.safetensors.index.json", index);
    try writeFile(tmp.dir, "bad.safetensors", "\x05\x00\x00\x00\x00\x00\x00\x00{bad}");
    try writeFile(tmp.dir, "short.safetensors", "\x40\x00\x00\x00\x00\x00\x00\x00{}");
    const header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var good: [8 + header.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, good[0..8], header.len, .little);
    @memcpy(good[8..][0..header.len], header);
    try writeFile(tmp.dir, "good.safetensors", &good);
    var root: [Io.Dir.max_path_bytes]u8 = undefined;
    var s = try Store.init(std.testing.allocator, std.testing.io, try storeAt(&tmp, &root));
    defer s.deinit();
    for ([_][]const u8{ "gone", "bad", "short" }) |name| {
        try std.testing.expect(std.meta.isError(s.locate(name)));
        try std.testing.expectEqual(@as(u32, 0), s.open.count());
    }
    try std.testing.expectError(error.MissingGlmTensor, s.locate("absent"));
    const a = try s.locate("a");
    try std.testing.expectEqual(@as(u64, 8), a.entry.end - a.entry.begin);
    try std.testing.expectError(error.MissingGlmTensor, s.locate("b"));
    try std.testing.expect(std.meta.isError(s.locate("gone")));
    try std.testing.expectEqual(a.shard, (try s.locateOpen("a")).shard);
    s.clearOpen();
    try std.testing.expect(std.meta.isError(s.locate("bad")));
}

test "GLM DSA HF store: an allocation failure at every step leaves no shard published and nothing leaked" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeFile(tmp.dir, "model.safetensors.index.json", "{\"weight_map\":{\"a\":\"good.safetensors\"}}");
    const header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var good: [8 + header.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, good[0..8], header.len, .little);
    @memcpy(good[8..][0..header.len], header);
    try writeFile(tmp.dir, "good.safetensors", &good);
    var root: [Io.Dir.max_path_bytes]u8 = undefined;
    const dir = try storeAt(&tmp, &root);
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var s = Store.init(failing.allocator(), std.testing.io, dir) catch continue;
        defer s.deinit();
        if (s.locate("a")) |_| {
            try std.testing.expectEqual(@as(u32, 1), s.open.count());
            break;
        } else |_| try std.testing.expectEqual(@as(u32, 0), s.open.count());
    }
}
