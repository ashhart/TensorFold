//! A model folder's safetensors as one namespace (every backend's index): shards, mapped tensors, leftovers refused.

const std = @import("std");
const Io = std.Io;
const st = @import("safetensors.zig");
const index_format = @import("checkpoint_index.zig");
const Plan = @import("checkpoint_plan.zig").Plan;
const prefetching = @import("checkpoint_prefetch.zig");
const pread = @import("checkpoint_pread.zig");
const fitq = @import("fitq.zig");
const boot = @import("profile").boot_profile;

pub const cache = @import("checkpoint_cache.zig");
pub const coded = @import("checkpoint_coded.zig");
pub const entropy = @import("checkpoint_entropy.zig");
pub const fitq_model = @import("checkpoint_fitq.zig");
pub const direct = @import("checkpoint_direct.zig");
pub const Tensor = st.Tensor;
pub const DType = st.DType;
pub const Ahead = prefetching.Ahead;
pub const max_readers = prefetching.max_readers;
pub const loadReaders = prefetching.configured;

/// The checkpoint's shard paths by name: model.safetensors.index.json's weight map, else every model*.safetensors.
pub fn shardFiles(gpa: std.mem.Allocator, io: Io, dir: []const u8) ![][:0]u8 {
    var plan = try Plan.read(gpa, io, dir);
    defer plan.deinit();
    const files = try gpa.alloc([:0]u8, plan.paths.len);
    var made: usize = 0;
    errdefer {
        for (files[0..made]) |f| gpa.free(f);
        gpa.free(files);
    }
    for (plan.paths, files) |path, *file| {
        file.* = try gpa.dupeSentinel(u8, path, 0);
        made += 1;
    }
    return files;
}

pub fn freeShardFiles(gpa: std.mem.Allocator, files: [][:0]u8) void {
    for (files) |f| gpa.free(f);
    gpa.free(files);
}

pub const Checkpoint = struct {
    gpa: std.mem.Allocator,
    io: Io,
    files: std.ArrayList(st.File) = .empty,
    used: std.StringHashMapUnmanaged(void) = .empty,

    /// Prepended to the names get, has and skip take ("language_model." for Bolt's LM beside its vision tower).
    scope: []const u8 = "",
    /// Copies `get` returns in place of the mapping's bytes, by full name (checkpoint_direct's current layer).
    copies: ?*const std.StringHashMapUnmanaged([]const u8) = null,
    /// DFloat11 groups answered under their members' weight names (`coded.attach`); null: every name is a header's.
    coded: ?*coded.Coded = null,
    /// Entropy-coded MXFP4 and FP8 groups (checkpoint_entropy), attached by every opener; null: none in the files.
    entropy: ?*entropy.Entropy = null,
    /// A FITQ model's records (`checkpoint_fitq.open`), coded ones included; `get` answers the `exact` ones.
    fitq: ?fitq.Index = null,

    fn scoped(self: *const Checkpoint, buf: *[320]u8, name: []const u8) ![]const u8 {
        if (self.scope.len == 0) return name;
        return std.fmt.bufPrint(buf, "{s}{s}", .{ self.scope, name });
    }

    /// Every shard of `dir`, mapped.
    pub fn openModel(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Checkpoint {
        return openModelPrefix(gpa, io, dir, null);
    }
    pub fn openModelPrefix(gpa: std.mem.Allocator, io: Io, dir: []const u8, prefix: ?[]const u8) !Checkpoint {
        return openModelPrefixes(gpa, io, dir, if (prefix) |p| &.{p} else &.{});
    }
    /// Every shard bound by `bound`, mapped through its stamped descriptors without reopening pathnames.
    pub fn openModelBound(gpa: std.mem.Allocator, io: Io, bound: *const @import("checkpoint_identity.zig").Bound) !Checkpoint {
        const mapping = boot.span(.weights_map);
        defer mapping.end();
        try bound.referenced();
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const scratch = arena.allocator();
        const names = try bound.shardNames();
        var ck: Checkpoint = .{ .gpa = gpa, .io = io };
        errdefer ck.close();
        try ck.files.ensureTotalCapacityPrecise(gpa, names.len);
        for (names, 0..) |name, i| {
            const f = try st.File.openHandleSnapshot(gpa, io, try bound.dupShard(i), name, &.{});
            ck.files.appendAssumeCapacity(f);
            try bound.verifyShardBytes(i, f.map.memory);
        }
        try entropy.attach(&ck, 0);
        if (bound.stampedIndex()) |text| try @import("checkpoint_bindings.zig").validateText(scratch, text, names, ck.files.items, &.{});
        try bound.referenced();
        return ck;
    }

    pub fn openModelMaybeBound(gpa: std.mem.Allocator, io: Io, dir: []const u8, bound: ?*const @import("checkpoint_identity.zig").Bound) !Checkpoint {
        return if (bound) |b| openModelBound(gpa, io, b) else openModel(gpa, io, dir);
    }

    /// Every shard of `dir`, mapped, with only names under `prefixes` indexed (an empty list: every name).
    pub fn openModelPrefixes(gpa: std.mem.Allocator, io: Io, dir: []const u8, prefixes: []const []const u8) !Checkpoint {
        const mapping = boot.span(.weights_map);
        defer mapping.end();
        try @import("save_guard").check(io, dir);
        var plan = try Plan.read(gpa, io, dir);
        defer plan.deinit();
        var ck: Checkpoint = .{ .gpa = gpa, .io = io };
        errdefer ck.close();
        try ck.files.ensureTotalCapacityPrecise(gpa, plan.paths.len);
        try @import("checkpoint_open_shards.zig").openAll(gpa, io, plan.paths, prefixes, .mapped, &ck.files);
        try plan.bind(ck.files.items, prefixes);
        try entropy.attach(&ck, 0);
        return ck;
    }

    /// `openModel` with no shard mapped whole: `get` maps one tensor at a time (safetensors.File.openLazy).
    pub fn openModelLazy(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Checkpoint {
        return openModelLazyPrefixes(gpa, io, dir, &.{});
    }

    /// As `openModelLazy`, with only names under `prefixes` indexed (an empty list: every name).
    pub fn openModelLazyPrefixes(gpa: std.mem.Allocator, io: Io, dir: []const u8, prefixes: []const []const u8) !Checkpoint {
        return pread.openLazy(Checkpoint, gpa, io, dir, prefixes);
    }

    pub const Span = pread.Span;
    /// One read target: disjoint writable `dest` valid until return; zero-length entries are validated but not read.
    pub const ReadJob = pread.ReadJob;
    /// Header metadata for `short` without mapping its bytes or marking it used.
    pub fn meta(self: *const Checkpoint, short: []const u8) ?Span {
        return pread.meta(self, short);
    }
    /// Stored-header span lookup: virtual names fail by kind, absent MissingTensor; validates and marks used, no map.
    pub fn expectSpan(self: *Checkpoint, short: []const u8, dtype: DType, shape: []const usize) !Span {
        return pread.expectSpan(self, short, dtype, shape);
    }
    /// Positional reads (never maps): preflight errors touch nothing; I/O may partly write; Linux errors are ShortRead.
    pub fn readParallel(self: *const Checkpoint, jobs: []const ReadJob, max_threads: usize) !void {
        return pread.readParallel(self, jobs, max_threads);
    }

    /// Whether `openModelLazy` opened this checkpoint.
    pub fn isLazy(self: *const Checkpoint) bool {
        return self.files.items.len > 0 and self.files.items[0].lazy != null;
    }

    /// The count of tensors a lazy checkpoint has mapped so far: what `unmapLazy` takes to drop the later ones.
    pub fn lazyMark(self: *const Checkpoint) u64 {
        return if (self.isLazy()) self.files.items[0].lazy.?.clock.* else 0;
    }

    /// Unmaps the tensors mapped since `mark` (0: all of them); only once none of their slices is in use.
    pub fn unmapLazy(self: *Checkpoint, mark: u64) void {
        for (self.files.items) |*f| f.unmapViews(mark);
    }

    /// Bytes [from, from + dest.len) of the header tensor `short`, read from its file and never mapped.
    pub fn readAt(self: *const Checkpoint, short: []const u8, from: usize, dest: []u8) !void {
        var buf: [320]u8 = undefined;
        const name = try self.scoped(&buf, short);
        for (self.files.items) |*f| if (try f.readAt(self.io, name, from, dest)) return;
        if (self.entropy) |e| if (e.holds(name)) return e.refuseRange(name);
        if (self.coded) |c| if (c.holds(name)) return c.refuseRange(name);
        std.log.err("checkpoint has no tensor {s}", .{name});
        return error.MissingTensor;
    }

    /// On-disk file handle and byte range of header tensor `short` (works in both mapped and lazy modes).
    pub fn locate(self: *Checkpoint, short: []const u8) !st.Location {
        var buf: [320]u8 = undefined;
        const name = try self.scoped(&buf, short);
        for (self.files.items) |*f| if (f.locate(name)) |loc| {
            try self.used.put(self.gpa, f.names.getKey(name).?, {});
            return loc;
        };
        if (self.entropy) |e| if (e.holds(name)) return e.refuseRange(name);
        if (self.coded) |c| if (c.holds(name)) return c.refuseRange(name);
        std.log.err("checkpoint has no tensor {s}", .{name});
        return error.MissingTensor;
    }

    /// One more file (an MTP head beside the model's files).
    pub fn add(self: *Checkpoint, dir: []const u8, name: []const u8) !void {
        if (!index_format.plainName(name)) return error.BadIndex;
        const path = try std.fs.path.join(self.gpa, &.{ dir, name });
        defer self.gpa.free(path);
        try self.files.ensureUnusedCapacity(self.gpa, 1);
        self.files.appendAssumeCapacity(try st.File.open(self.gpa, self.io, path));
        try entropy.attach(self, self.files.items.len - 1);
    }

    pub fn close(self: *Checkpoint) void {
        if (self.coded) |c| c.deinit(self.gpa);
        if (self.entropy) |e| e.deinit(self.gpa);
        for (self.files.items) |*f| f.close(self.io);
        self.files.deinit(self.gpa);
        self.used.deinit(self.gpa);
        self.* = undefined;
    }

    /// The tensor named `name`, marked as used; a missing name is an error naming it.
    pub fn get(self: *Checkpoint, short: []const u8) !Tensor {
        var buf: [320]u8 = undefined;
        return self.find(try self.scoped(&buf, short), null);
    }

    /// The tensor a header names `name` (the full name), or an entropy-coded group's, marked as used; else null.
    pub fn stored(self: *Checkpoint, name: []const u8) !?Tensor {
        for (self.files.items) |*f| if (f.names.getEntry(name)) |kv| {
            const key = kv.key_ptr.*;
            if (self.copies) |c| if (c.get(key)) |bytes| {
                try self.used.put(self.gpa, key, {});
                const e = kv.value_ptr.*;
                return .{ .dtype = e.dtype, .rank = e.rank, .shape = e.shape, .bytes = bytes };
            };
            if (try f.tensor(name)) |t| {
                try self.used.put(self.gpa, key, {});
                return t;
            }
        };
        return if (self.entropy) |e| e.get(self, name) else null;
    }

    /// A header's tensor, else a coded one in `shape` (its loader's shape for the name without one).
    fn find(self: *Checkpoint, name: []const u8, shape: ?[]const usize) !Tensor {
        if (try self.stored(name)) |t| return t;
        if (self.coded) |c| if (try c.get(self, name, shape)) |t| return t;
        std.log.err("checkpoint has no tensor {s}", .{name});
        return error.MissingTensor;
    }

    /// `get` with the dtype and shape checked.
    pub fn expect(self: *Checkpoint, name: []const u8, dtype: DType, shape: []const usize) !Tensor {
        var buf: [320]u8 = undefined;
        const t = try self.find(try self.scoped(&buf, name), shape);
        if (!t.is(dtype, shape)) {
            std.log.err("{s}: {t} {any}, expected {t} {any}", .{ name, t.dtype, t.shape[0..t.rank], dtype, shape });
            return error.UnexpectedTensor;
        }
        return t;
    }

    /// Whether any file holds `name` (it is not marked as used).
    pub fn has(self: *const Checkpoint, short: []const u8) bool {
        var buf: [320]u8 = undefined;
        const name = self.scoped(&buf, short) catch return false;
        for (self.files.items) |*f| if (f.names.contains(name)) return true;
        if (self.entropy) |e| if (e.holds(name)) return true;
        return if (self.coded) |c| c.names.contains(name) else false;
    }

    /// Marks every name starting with `prefix` as used: a part the loader leaves out on purpose.
    pub fn skip(self: *Checkpoint, short: []const u8) !void {
        var buf: [320]u8 = undefined;
        const prefix = try self.scoped(&buf, short);
        for (self.files.items) |*f| for (f.names.keys()) |k| {
            if (std.mem.startsWith(u8, k, prefix)) try self.used.put(self.gpa, k, {});
        };
    }

    /// Every file's pages out of the page cache (safetensors.File.release), and every decoded group freed.
    pub fn release(self: *const Checkpoint) void {
        if (self.coded) |c| c.drop(self.gpa);
        for (self.files.items) |*f| f.release(self.gpa);
        // Windows has no per-range advice: the step's whole set goes, once, rather than once a shard
        @import("sys").working_set.release();
    }

    /// `release`, leaving `keep`'s bytes (parts of these files read later) in the pages they live in.
    pub fn releaseExcept(self: *const Checkpoint, keep: []const []const u8) void {
        for (self.files.items) |*f| f.releaseExcept(keep, self.gpa);
        @import("sys").working_set.release();
    }

    /// Every tensor named `short`... read into the page cache by `readers` threads of their own until `join`.
    pub fn prefetch(self: *const Checkpoint, short: []const u8, readers: usize) Ahead {
        var buf: [320]u8 = undefined;
        return prefetching.start(self, self.scoped(&buf, short) catch return .{}, readers);
    }

    /// `short`'s bytes marked read in no order (safetensors.File.adviseRandom): a table's rows, not its file.
    pub fn adviseRandom(self: *Checkpoint, short: []const u8) !void {
        var buf: [320]u8 = undefined;
        const name = try self.scoped(&buf, short);
        for (self.files.items) |*f| if (f.get(name)) |t| {
            f.adviseRandom(t.bytes);
            return;
        };
        return error.MissingTensor;
    }

    /// Names no `get` took (the loader refuses a checkpoint with leftovers).
    pub fn unused(self: *const Checkpoint) usize {
        var n: usize = 0;
        for (self.files.items) |*f| for (f.names.keys()) |k| {
            if (self.used.contains(k)) continue;
            if (n < 5) std.log.err("unused checkpoint tensor {s}", .{k});
            n += 1;
        };
        return n;
    }
};

/// A safetensors image of one U8 tensor of `bytes` bytes named `name`.
fn testImage(a: std.mem.Allocator, name: []const u8, bytes: usize) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ name, bytes, bytes });
    defer a.free(header);
    const out = try a.alloc(u8, 8 + header.len + bytes);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memset(out[8 + header.len ..], 0);
    return out;
}

/// Fails each allocation of `run` in turn, and every resize; bytes must balance, and `run` must pass when none fails.
fn expectBalanced(comptime run: anytype, io: Io, dir: []const u8) !void {
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
        const gpa = @import("checkpoint_oom_test.zig").allocator(&failing);
        run(gpa, io, dir) catch |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) return;
    }
}

fn listShards(gpa: std.mem.Allocator, io: Io, dir: []const u8) !void {
    freeShardFiles(gpa, try shardFiles(gpa, io, dir));
}

fn openShards(gpa: std.mem.Allocator, io: Io, dir: []const u8) !void {
    var ck = try Checkpoint.openModel(gpa, io, dir);
    ck.close();
}

fn addShard(gpa: std.mem.Allocator, io: Io, dir: []const u8) !void {
    var ck: Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    try ck.add(dir, "model-00001-of-00002.safetensors");
}

test "a failed allocation while a checkpoint opens leaves nothing behind" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var walk = std.testing.tmpDir(.{});
    defer walk.cleanup();
    var indexed = std.testing.tmpDir(.{});
    defer indexed.cleanup();
    const shards = [_][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" };
    for (shards, 1..) |name, i| {
        const image = try testImage(gpa, name[0..11], i * 4);
        defer gpa.free(image);
        try walk.dir.writeFile(io, .{ .sub_path = name, .data = image });
    }
    try walk.dir.writeFile(io, .{ .sub_path = "notes.txt", .data = "" });
    try walk.dir.createDirPath(io, "model-dir.safetensors");
    try indexed.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00001-of-00002.safetensors","c":"model-00002-of-00002.safetensors"}}
    });
    var paths: [2][64]u8 = undefined;
    const walk_dir = try std.fmt.bufPrint(&paths[0], ".zig-cache/tmp/{s}", .{walk.sub_path});
    const indexed_dir = try std.fmt.bufPrint(&paths[1], ".zig-cache/tmp/{s}", .{indexed.sub_path});

    for ([_][]const u8{ walk_dir, indexed_dir }) |dir| {
        const listed = try shardFiles(gpa, io, dir);
        defer freeShardFiles(gpa, listed);
        try std.testing.expectEqual(shards.len, listed.len);
        for (shards, listed) |name, path| try std.testing.expectEqualStrings(name, std.fs.path.basename(path));
    }
    try expectBalanced(listShards, io, indexed_dir);
    try expectBalanced(listShards, io, walk_dir);
    try expectBalanced(openShards, io, walk_dir);
    try expectBalanced(addShard, io, walk_dir);
}

test "the loader reads the folder's own shards: hidden folders (a download's .cache, --slide's snapshot) pass by" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const shards = [_][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" };
    const index = "{\"weight_map\":{\"a\":\"" ++ shards[0] ++ "\",\"b\":\"" ++ shards[1] ++ "\"}}";
    for ([_][]const u8{ "", ".tensorfold-original/", ".cache/huggingface/" }) |at| {
        if (at.len > 0) try tmp.dir.createDirPath(io, at);
        for (shards, [_][]const u8{ "a", "b" }) |name, tensor| {
            const image = try testImage(gpa, tensor, 4);
            defer gpa.free(image);
            var sub: [96]u8 = undefined;
            const sub_path = try std.fmt.bufPrint(&sub, "{s}{s}", .{ at, name });
            try tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = image });
        }
        var sub: [96]u8 = undefined;
        const sub_path = try std.fmt.bufPrint(&sub, "{s}model.safetensors.index.json", .{at});
        try tmp.dir.writeFile(io, .{ .sub_path = sub_path, .data = index });
    }
    var buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    for (0..2) |pass| {
        if (pass == 1) try tmp.dir.deleteFile(io, "model.safetensors.index.json"); // no index: model*.safetensors
        const listed = try shardFiles(gpa, io, dir);
        defer freeShardFiles(gpa, listed);
        try std.testing.expectEqual(shards.len, listed.len);
        for (shards, listed) |name, p| try std.testing.expectEqualStrings(name, p[dir.len + 1 ..]);
        var ck = try Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        for (ck.files.items) |f| try std.testing.expect(std.mem.indexOf(u8, f.path[dir.len..], "/.") == null);
        _ = try ck.get("a");
        _ = try ck.get("b");
        try std.testing.expectEqual(@as(usize, 0), ck.unused());
    }
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const linked = try @import("shard_edit.zig").linked(arena.allocator(), io, dir);
    try std.testing.expect(linked == null); // --slide's startup check
}

test "has finds a name without taking it; skip marks a prefix used" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "mtp.layers.0.w", "backbone.x" }, 0..) |name, i| {
        const image = try testImage(gpa, name, 4);
        defer gpa.free(image);
        var file: [32]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&file, "model-{d}.safetensors", .{i}), .data = image });
    }
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    try std.testing.expect(ck.has("backbone.x") and !ck.has("backbone.y"));
    try ck.skip("mtp.");
    _ = try ck.get("backbone.x");
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
}

/// Whether the smaps block holding `at` is marked read in no order (`rr`, MADV_RANDOM); null with no such block.
fn randomAdviceAt(gpa: std.mem.Allocator, io: Io, at: usize) !?bool {
    // procfs reports size 0: read the stream, not the length
    var file = try Io.Dir.cwd().openFile(io, "/proc/self/smaps", .{});
    defer file.close(io);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    var buf: [64 << 10]u8 = undefined;
    while (true) {
        const got = file.readStreaming(io, &.{&buf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (got == 0) break;
        try text.appendSlice(gpa, buf[0..got]);
    }
    var lines = std.mem.splitScalar(u8, text.items, '\n');
    var inside = false;
    while (lines.next()) |line| {
        if (std.mem.indexOfScalar(u8, line, '-')) |dash| {
            const sp = std.mem.indexOfScalarPos(u8, line, dash, ' ') orelse continue;
            const lo = std.fmt.parseInt(usize, line[0..dash], 16) catch continue;
            const hi = std.fmt.parseInt(usize, line[dash + 1 .. sp], 16) catch continue;
            inside = at >= lo and at < hi;
        } else if (inside and std.mem.startsWith(u8, line, "VmFlags:")) {
            var flags = std.mem.tokenizeAny(u8, line["VmFlags:".len..], " ");
            while (flags.next()) |flag| if (std.mem.eql(u8, flag, "rr")) return true;
            return false;
        }
    }
    return null;
}

test "adviseRandom marks the mapping's pages as read in no order, and leaves the bytes alone" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const image = try testImage(gpa, "x", 64 << 10);
    defer gpa.free(image);
    for (image[image.len - (64 << 10) ..], 0..) |*b, i| b.* = @truncate(i * 7 + 1);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    const t = try ck.get("x");
    const at = @intFromPtr(t.bytes.ptr);
    // a fresh mapping: the kernel has not been told how it will be read
    try std.testing.expectEqual(@as(?bool, false), try randomAdviceAt(gpa, io, at));
    try ck.adviseRandom("x");
    try std.testing.expectEqual(@as(?bool, true), try randomAdviceAt(gpa, io, at));
    try std.testing.expectEqualSlices(u8, image[image.len - (64 << 10) ..], t.bytes);
}

test "after release the mapping stays readable: a later read faults the same bytes back in" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const image = try testImage(gpa, "x", 4096);
    defer gpa.free(image);
    for (image[image.len - 4096 ..], 0..) |*b, i| b.* = @truncate(i * 7 + 1);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    const t = try ck.get("x");
    try std.testing.expectEqualSlices(u8, image[image.len - 4096 ..], t.bytes);
    ck.release();
    try std.testing.expectEqualSlices(u8, image[image.len - 4096 ..], t.bytes);
}

test "releaseExcept keeps the kept tensor's bytes where they are, and a read of them is unchanged" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const image = try testImage(gpa, "x", 1 << 20);
    defer gpa.free(image);
    for (image[image.len - (1 << 20) ..], 0..) |*b, i| b.* = @truncate(i * 13 + 3);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    const t = try ck.get("x");
    // a middle span, so bytes are dropped on both sides of it and the mapping stays readable either way
    const keep = t.bytes[4096 .. 4096 + 8192];
    const copy = try gpa.dupe(u8, keep);
    defer gpa.free(copy);
    ck.releaseExcept(&.{keep});
    try std.testing.expectEqualSlices(u8, copy, keep);
    try std.testing.expectEqualSlices(u8, image[image.len - (1 << 20) ..], t.bytes);
}

test "release keeps a map that fell back to reads (no mmap): its heap copy is the only one" {
    const gpa = std.testing.allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{ .disable_memory_mapping = true });
    defer threaded.deinit();
    const io = threaded.io();
    const n = 1 << 20; // past the allocator's small buckets, so the copy has pages of its own
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const image = try testImage(gpa, "x", n);
    defer gpa.free(image);
    for (image[image.len - n ..], 0..) |*b, i| b.* = @truncate(i * 7 + 1);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    var path: [64]u8 = undefined;
    var ck = try Checkpoint.openModel(gpa, io, try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}));
    defer ck.close();
    try std.testing.expect(ck.files.items[0].map.section == null);
    const t = try ck.get("x");
    ck.release();
    try std.testing.expectEqualSlices(u8, image[image.len - n ..], t.bytes);
}

test "Save recovery: an unresolved partial save refuses actual checkpoint reopening" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const image = try testImage(a, "probe", 32);
    defer a.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = image });
    try tmp.dir.writeFile(io, .{ .sub_path = ".tensorfold-save-pending", .data = "unfinished" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    if (Checkpoint.openModel(a, io, dir)) |opened| {
        var ck = opened;
        ck.close();
        return error.UncertainCheckpointReopened;
    } else |err| try std.testing.expectEqual(error.CheckpointSaveUncertain, err);
}

test "a checkpoint whose index names shards in a folder opens and reads them" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // NVIDIA's own export writes `tensors/model-00001-of-00001.safetensors`.
    try tmp.dir.createDirPath(io, "tensors");
    const image = try testImage(gpa, "a", 4);
    defer gpa.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "tensors/model-00001-of-00001.safetensors", .data = image });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"tensors/model-00001-of-00001.safetensors\"}}" });
    var buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const listed = try shardFiles(gpa, io, dir);
    defer freeShardFiles(gpa, listed);
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings("tensors/model-00001-of-00001.safetensors", listed[0][dir.len + 1 ..]);
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    _ = try ck.get("a");
    try std.testing.expectEqual(@as(usize, 0), ck.unused());
}
