//! Every model-file loader refuses each malformed file in fixtures/malformed: no crash, no hang, no over-allocation.
const std = @import("std");
const core = @import("core");
const sys = @import("sys");
const tfq5 = @import("tfq3_format").tfq5;
const cuda_tfq3 = @import("cuda_tfq3");
const glm_tfq3 = @import("glm_tfq3");
const flashnext_tfq3 = @import("flashnext_tfq3");
const t = std.testing;

/// What one loader may allocate for one file: a malformed header is refused before anything larger.
const limit = 1 << 20;

/// The corpus (tools/zig/loader_corpus.py writes it); each name's prefix picks the loaders that read it.
const names = [_][]const u8{
    "gguf-truncated-header.gguf",    "gguf-tensor-count.gguf",          "gguf-metadata-count.gguf",
    "gguf-key-length.gguf",          "gguf-string-length.gguf",         "gguf-array-count.gguf",
    "gguf-shape-overflow.gguf",      "gguf-rank.gguf",                  "gguf-offset-past-eof.gguf",
    "st-short-file.safetensors",     "st-header-length.safetensors",    "st-header-past-eof.safetensors",
    "st-shape-overflow.safetensors", "st-offsets-past-eof.safetensors", "st-offsets-reversed.safetensors",
    "st-truncated-json.safetensors", "st-negative-dim.safetensors",     "st-rank.safetensors",
    "index-not-object.json",         "index-shard-escape.json",         "index-shard-number.json",
    "exl3-trellis-rows.safetensors", "tfq5-truncated.tfp5",             "tfq5-tensor-count.tfp5",
    "tfq5-weight-words.tfp5",        "tfq5-weights-past-eof.tfp5",      "tfq5-meta-past-eof.tfp5",
    "tfq5tables-truncated.bin",      "tfq3-truncated.tffpw",            "tfq3-expert-count.tffpw",
    "tfq3-stream-words.tffpw",       "tfq3-weights-past-eof.tffpw",     "tfq3-meta-past-eof.tffpw",
    "tfq3tables-truncated.bin",      "tfq3glm-stream-words.tffpw",      "tfq3glm-weights-past-eof.tffpw",
    "tfq3glm-meta-past-eof.tffpw",   "tfq3fn-stream-words.tffpw",       "tfq3fn-weights-past-eof.tffpw",
    "tfq3fn-meta-past-eof.tffpw",
};

/// Passes allocations through until `left` bytes are spent; past that it refuses and records the overrun.
const Limit = struct {
    left: usize = limit,
    over: bool = false,
    fn allocator(l: *Limit) std.mem.Allocator {
        return .{ .ptr = l, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        if (len > l.left) {
            l.over = true;
            return null;
        }
        const ptr = t.allocator.rawAlloc(len, alignment, ra) orelse return null;
        l.left -= len;
        return ptr;
    }
    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, len: usize, ra: usize) bool {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        if (len > memory.len and len - memory.len > l.left) {
            l.over = true;
            return false;
        }
        if (!t.allocator.rawResize(memory, alignment, len, ra)) return false;
        l.left = l.left + memory.len - len;
        return true;
    }
    fn remap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
        return null;
    }
    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const l: *Limit = @ptrCast(@alignCast(ctx));
        l.left += memory.len;
        t.allocator.rawFree(memory, alignment, ra);
    }
};

/// Fails when a loader accepts the file or ran out of its allowance (OutOfMemory is not a refusal).
fn refused(l: *const Limit, result: anytype) !void {
    if (l.over) return error.OverAllocated;
    if (result) |_| return error.Accepted else |e| if (e == error.OutOfMemory) return error.OverAllocated;
}

/// One corpus file through every loader its name selects.
fn check(name: []const u8) !void {
    const path = try std.fs.path.join(t.allocator, &.{ "zig/tests/fixtures/malformed", name });
    defer t.allocator.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(1 << 20));
    defer t.allocator.free(bytes);
    return load(name, bytes);
}

/// `bytes` named `name` through every loader its name selects; the files that need a path go to a fresh folder.
fn load(name: []const u8, bytes: []const u8) !void {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const file = if (std.mem.startsWith(u8, name, "exl3-")) "model.safetensors" else name;
    try tmp.dir.writeFile(io, .{ .sub_path = file, .data = bytes });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, file });
    defer t.allocator.free(path);
    var l: Limit = .{};
    const a = l.allocator();
    if (std.mem.startsWith(u8, name, "gguf-")) {
        const r = core.gguf.File.open(a, io, path, .{});
        if (r) |f| {
            var g = f;
            g.close(io);
        } else |_| {}
        try refused(&l, r);
    } else if (std.mem.startsWith(u8, name, "st-")) {
        const r = core.safetensors.File.open(a, io, path);
        if (r) |f| {
            var s = f;
            s.close(io);
        } else |_| {}
        try refused(&l, r);
        l = .{};
        const m = core.safetensors.Metadata.read(l.allocator(), io, path);
        if (m) |x| {
            var md = x;
            md.deinit();
        } else |_| {}
        try refused(&l, m);
    } else if (std.mem.startsWith(u8, name, "index-")) {
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), bytes, .{});
        try refused(&l, core.safetensors.index.weightMap(root));
    } else if (std.mem.startsWith(u8, name, "exl3-")) {
        var s = try core.exl3_load.scan(a, io, dir);
        defer s.deinit();
        if (l.over) return error.OverAllocated;
        if (s.groups.len != 0) return error.Accepted;
    } else if (std.mem.startsWith(u8, name, "tfq5tables-")) {
        try refused(&l, tfq5.validatePwV5Tables(bytes));
    } else if (std.mem.startsWith(u8, name, "tfq5-")) {
        try refused(&l, tfq5.validateTfp5Shard(bytes));
    } else if (std.mem.startsWith(u8, name, "tfq3tables-")) {
        try refused(&l, cuda_tfq3.validateTables(bytes));
        try refused(&l, glm_tfq3.tables(bytes));
        try refused(&l, flashnext_tfq3.tables(bytes, bytes.len));
    } else if (std.mem.startsWith(u8, name, "tfq3glm-")) {
        try refused(&l, glm_tfq3.layer(bytes, .{ .layer = 0, .experts = 1, .hidden = 4096, .inter = 2048 }));
    } else if (std.mem.startsWith(u8, name, "tfq3fn-")) {
        try refused(&l, flashnext_tfq3.layer(bytes, null));
    } else if (std.mem.startsWith(u8, name, "tfq3-")) {
        try refused(&l, cuda_tfq3.validateTfpw(bytes, null, null, null, null));
        try refused(&l, glm_tfq3.layer(bytes, .{ .layer = 0, .experts = 1, .hidden = 128, .inter = 128 }));
        try refused(&l, flashnext_tfq3.layer(bytes, null));
    } else return error.UnknownCorpusFile;
}

test "loader corpus: every loader refuses each malformed file without a crash, a hang or an allocation past 1 MiB" {
    var failures: usize = 0;
    inline for (names) |name| {
        const outcome = try sys.isolate.run(check, .{name});
        if (outcome != .passed) {
            std.debug.print("loader corpus: {s} {s}\n", .{ name, @tagName(outcome) });
            failures += 1;
        }
    }
    try t.expectEqual(@as(usize, 0), failures);
}

test "loader corpus: the corpus on disk is the list, file for file" {
    var dir = try std.Io.Dir.cwd().openDir(t.io, "zig/tests/fixtures/malformed", .{ .iterate = true });
    defer dir.close(t.io);
    var it = dir.iterate();
    var count: usize = 0;
    while (try it.next(t.io)) |e| {
        count += 1;
        for (names) |n| {
            if (std.mem.eql(u8, n, e.name)) break;
        } else return error.UnlistedCorpusFile;
    }
    try t.expectEqual(names.len, count);
}

test "loader corpus control: valid GGUF and safetensors files are accepted, so each refusal is the file's" {
    var gguf: [32]u8 = @splat(0); // the header padded to the default 32-byte alignment
    @memcpy(gguf[0..4], "GGUF");
    gguf[4] = 3;
    const header = "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var st: [8 + header.len + 4]u8 = @splat(0);
    st[0] = header.len;
    @memcpy(st[8..][0..header.len], header);
    for ([_][2][]const u8{ .{ "gguf-valid.gguf", &gguf }, .{ "st-valid.safetensors", &st } }) |c| {
        try t.expectError(error.Accepted, load(c[0], c[1]));
    }
}

test "loader corpus control: the limit refuses an allocation past it and says so" {
    var l: Limit = .{};
    const a = l.allocator();
    const kept = try a.alloc(u8, limit);
    defer a.free(kept);
    try t.expect(!l.over);
    try t.expectError(error.OutOfMemory, a.alloc(u8, 1));
    try t.expect(l.over);
}
