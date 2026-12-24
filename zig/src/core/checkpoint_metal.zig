//! The shared safetensors index read into Metal buffers: one shared buffer a shard, each tensor at its data offset.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("core").safetensors;
const file_cache = @import("core").checkpoint_file_cache;
const loadDirect = platform.environment.loadDirectMetal; // strict: unset or 0 keeps the cached reads
const Bound = @import("core").checkpoint_identity.Bound;
const entropy = @import("checkpoint_metal_entropy.zig");
const boot = @import("profile").boot_profile;

pub const DType = st.DType;

pub const Tensor = struct {
    buffer: mtl.Buffer,
    offset: usize,
    bytes: usize,
    dtype: DType,
    shape: [st.max_rank]usize = @splat(1),
    rank: usize = 0,

    pub fn count(self: Tensor) usize {
        return self.bytes / self.dtype.size();
    }

    /// The tensor's bytes as host memory (shared storage).
    pub fn host(self: Tensor, comptime T: type) []const T {
        const base: [*]const u8 = self.buffer.contents() + self.offset;
        return @as([*]const T, @ptrCast(@alignCast(base)))[0 .. self.bytes / @sizeOf(T)];
    }
};

const Shard = struct { buffer: mtl.Buffer, bytes: usize };

/// A tensor left in its shard file at load: `read` copies its bytes out.
pub const Deferred = struct { file: usize, at: usize, bytes: usize, dtype: DType, shape: [st.max_rank]usize = @splat(1), rank: usize = 0 };

/// Names (of tensors of `rank`) that stay in their files at load: a family reads them once, into layouts it owns.
pub const Later = *const fn (name: []const u8, rank: usize) bool;

/// A shard file that deferred tensors stay in (fd or verified snapshot), and its address-only views.
const File = struct { fd: platform.c.fd_t = -1, end: usize = 0, snapshot: ?[]u8 = null, views: ?[]align(std.heap.page_size_min) u8 = null };
const Source = union(enum) { fd: platform.c.fd_t, snapshot: []u8 };

/// Kept tensors pack at this alignment; reads this large or larger run on 8 threads.
pub const alignment = 256;
const parallel_bytes = 4 << 20;

/// Safetensors read into one buffer a shard from its data start: MLX's files put tensors at odd file offsets.
pub const Checkpoint = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(Shard) = .empty,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,
    deferred: std.StringHashMapUnmanaged(Deferred) = .empty,
    selected_bytes: usize = 0, // what addFileSelected would hold: each file's span from its first selected tensor to its last
    files: std.ArrayList(File) = .empty,

    pub fn init(allocator: std.mem.Allocator) Checkpoint {
        return .{ .allocator = allocator };
    }

    /// Read `path`'s tensors, each named `prefix ++ name`.
    pub fn addFile(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8) !void {
        return self.addFileSplit(device, path, prefix, null, null);
    }

    /// Load only `selected`'s tensor namespace and its contiguous data region; names retain the caller's prefix.
    pub fn addFileSelected(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, selected: ?[]const u8) !void {
        return self.addFileSplit(device, path, prefix, selected, null);
    }

    /// As addFileSelected; with `later`, its named tensors stay in the file for `read`, the rest pack into one buffer.
    pub fn addFileSplit(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, selected: ?[]const u8, later: ?Later) !void {
        const prefixes: []const []const u8 = if (selected) |s| &.{s} else &.{};
        return self.addFileSplitPrefixes(device, path, prefix, prefixes, later);
    }

    /// As addFileSplit, taking ownership of an already-opened shard descriptor.
    pub fn addHandleSplit(self: *Checkpoint, device: mtl.Device, file: std.Io.File, prefix: []const u8, selected: ?[]const u8, later: ?Later) !void {
        const prefixes: []const []const u8 = if (selected) |s| &.{s} else &.{};
        return self.addFdSplitPrefixes(device, file.handle, prefix, prefixes, later);
    }

    /// As addFileSplitPrefixes, taking ownership of an already-opened shard descriptor.
    pub fn addHandleSplitPrefixes(self: *Checkpoint, device: mtl.Device, file: std.Io.File, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        return self.addFdSplitPrefixes(device, file.handle, prefix, prefixes, later);
    }

    /// As addHandleSplitPrefixes, pinning an immutable SHA-256-verified snapshot of `bound` shard `shard_idx`.
    pub fn addBoundSplitPrefixes(self: *Checkpoint, device: mtl.Device, bound: *const Bound, shard_idx: usize, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        const mapping = boot.span(.weights_map);
        defer mapping.end();
        const nocache = try loadDirect(); // refused by name before the shard is opened
        const dup = try bound.dupShard(shard_idx);
        if (nocache) _ = file_cache.bypass(dup.handle); // unaligned edge pages still cache: release stays
        var held = false;
        const snap = blk: {
            defer {
                file_cache.release(dup.handle);
                _ = platform.c.close(dup.handle);
            }
            const end = platform.c.lseek(dup.handle, 0, platform.c.SEEK.END);
            if (end < 8) return error.BadSafetensors;
            const file_size = std.math.cast(usize, end) orelse return error.BadSafetensors;
            const buf = try self.allocator.alloc(u8, file_size);
            errdefer self.allocator.free(buf);
            try readParallel(dup.handle, buf, 0);
            try bound.verifyShardBytes(shard_idx, buf);
            break :blk buf;
        };
        defer if (!held) self.allocator.free(snap);
        const header_len = try st.headerSize(std.mem.readInt(u64, snap[0..8], .little), snap.len);
        return self.addSourceSplitPrefixes(device, .{ .snapshot = snap }, &held, snap[8..][0..header_len], 8 + header_len, snap.len - 8 - header_len, prefix, prefixes, later);
    }

    /// As addFileSplit, selecting any tensor starting with one of `prefixes` (empty selects all).
    pub fn addFileSplitPrefixes(self: *Checkpoint, device: mtl.Device, path: [:0]const u8, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY });
        if (fd < 0) {
            std.log.err("cannot open {s}", .{path});
            return error.OpenFailed;
        }
        return self.addFdSplitPrefixes(device, fd, prefix, prefixes, later);
    }

    fn addFdSplitPrefixes(self: *Checkpoint, device: mtl.Device, fd: platform.c.fd_t, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        const mapping = boot.span(.weights_map);
        defer mapping.end();
        var held = false;
        defer if (!held) {
            file_cache.release(fd);
            _ = platform.c.close(fd);
        };
        // F_NOCACHE keeps the copy's aligned pages out of the cache; release still clears the unaligned edges.
        if (try loadDirect()) _ = file_cache.bypass(fd);
        var head: [8]u8 = undefined;
        try readAll(fd, &head, 0);
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        if (end < 8) return error.BadSafetensors;
        const file_size = std.math.cast(usize, end) orelse return error.BadSafetensors;
        const header_len = try st.headerSize(std.mem.readInt(u64, &head, .little), file_size);
        const header = try self.allocator.alloc(u8, header_len);
        defer self.allocator.free(header);
        try readAll(fd, header, 8);
        return self.addSourceSplitPrefixes(device, .{ .fd = fd }, &held, header, 8 + header_len, file_size - 8 - header_len, prefix, prefixes, later);
    }

    fn addSourceSplitPrefixes(self: *Checkpoint, device: mtl.Device, src: Source, held: *bool, header: []const u8, data_start: usize, data_len: usize, prefix: []const u8, prefixes: []const []const u8, later: ?Later) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const entries = try st.parseHeaderPrefixes(arena.allocator(), header, data_len, prefixes);
        if (entries.count() == 0) return;
        var begin: usize = if (prefixes.len == 0) 0 else data_len;
        var limit: usize = if (prefixes.len == 0) data_len else 0;
        for (entries.values()) |e| {
            begin = @min(begin, e.begin);
            limit = @max(limit, e.end);
        }
        const bytes = limit - begin;
        self.selected_bytes += bytes;
        if (later) |pick| {
            try self.split(device, src, held, data_start, entries, prefix, pick);
            return entropy.attach(self, device, prefix, entries.keys());
        }
        const buffer = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        var transferred = false;
        errdefer if (!transferred) buffer.deinit();
        try readSourceParallel(src, buffer.contents()[0..bytes], data_start + begin);
        try self.shards.append(self.allocator, .{ .buffer = buffer, .bytes = bytes });
        transferred = true;
        var it = entries.iterator();
        while (it.next()) |entry| {
            const e = entry.value_ptr.*;
            var t = Tensor{ .buffer = buffer, .offset = e.begin - begin, .bytes = e.end - e.begin, .dtype = e.dtype, .rank = e.rank };
            for (0..e.rank) |i| t.shape[i] = e.shape[i];
            const name = try std.mem.concat(self.allocator, u8, &.{ prefix, entry.key_ptr.* });
            errdefer self.allocator.free(name);
            const slot = try self.tensors.getOrPut(self.allocator, name);
            if (slot.found_existing) return error.DuplicateTensor;
            slot.value_ptr.* = t;
        }
        try entropy.attach(self, device, prefix, entries.keys());
    }

    /// The kept entries packed into one buffer, the `later` ones recorded for `read`; `held` once the file stays open.
    fn split(self: *Checkpoint, device: mtl.Device, src: Source, held: *bool, data_start: usize, entries: st.Header, prefix: []const u8, later: Later) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const names = try arena.allocator().alloc([]const u8, entries.count());
        const deferred = try arena.allocator().alloc(bool, entries.count());
        var bytes: usize = 0;
        var any = false;
        for (entries.keys(), entries.values(), names, deferred) |key, e, *name, *d| {
            name.* = try std.mem.concat(arena.allocator(), u8, &.{ prefix, key });
            if (self.tensors.contains(name.*) or self.deferred.contains(name.*)) return error.DuplicateTensor;
            d.* = later(name.*, e.rank);
            any = any or d.*;
            if (!d.*) bytes = std.mem.alignForward(usize, bytes, alignment) + (e.end - e.begin);
        }
        var buffer: ?mtl.Buffer = null;
        if (bytes > 0) {
            const b = try device.buffer(bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            self.shards.append(self.allocator, .{ .buffer = b, .bytes = bytes }) catch |err| {
                b.deinit();
                return err;
            };
            buffer = b;
        }
        if (any) {
            switch (src) {
                .fd => |fd| try self.files.append(self.allocator, .{ .fd = fd }),
                .snapshot => |snap| try self.files.append(self.allocator, .{ .snapshot = snap }),
            }
            held.* = true;
        }
        var at: usize = 0;
        for (entries.values(), names, deferred) |e, name, d| {
            var shape: [st.max_rank]usize = @splat(1);
            for (0..e.rank) |i| shape[i] = e.shape[i];
            const n = e.end - e.begin;
            if (!d) {
                at = std.mem.alignForward(usize, at, alignment);
                try readSource(src, buffer.?.contents()[at..][0..n], data_start + e.begin);
            }
            const key = try self.allocator.dupe(u8, name);
            errdefer self.allocator.free(key);
            if (d) {
                const file = &self.files.items[self.files.items.len - 1];
                file.end = @max(file.end, data_start + e.end);
                try self.deferred.put(self.allocator, key, .{ .file = self.files.items.len - 1, .at = data_start + e.begin, .bytes = n, .dtype = e.dtype, .shape = shape, .rank = e.rank });
            } else {
                try self.tensors.put(self.allocator, key, .{ .buffer = buffer.?, .offset = at, .bytes = n, .dtype = e.dtype, .shape = shape, .rank = e.rank });
                at += n;
            }
        }
    }

    /// Bytes [from, from + dest.len) of the deferred tensor `name`, from its snapshot or file.
    pub fn read(self: *const Checkpoint, name: []const u8, from: usize, dest: []u8) !void {
        const mapping = boot.span(.weights_map);
        defer mapping.end();
        const d = self.deferred.get(name) orelse return error.MissingTensor;
        if (from > d.bytes or dest.len > d.bytes - from) return error.ShortRead;
        const f = self.files.items[d.file];
        if (f.snapshot) |snap| {
            @memcpy(dest, snap[d.at + from ..][0..dest.len]);
            return;
        }
        if (f.fd < 0) return error.ShardClosed;
        try readInto(f.fd, dest, d.at + from);
    }

    /// Deferred `name`'s address-only view: its length, unique for the checkpoint's life, unreadable (no memory).
    pub fn view(self: *Checkpoint, name: []const u8) ![]const u8 {
        const d = self.deferred.get(name) orelse return error.MissingTensor;
        const file = &self.files.items[d.file];
        const span = file.views orelse try std.posix.mmap(null, file.end, .{}, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        file.views = span;
        return span[d.at..][0..d.bytes];
    }

    /// Close the files and free immutable snapshots the deferred tensors live in, once load has read them.
    pub fn closeFiles(self: *Checkpoint) void {
        for (self.files.items) |*file| {
            if (file.fd >= 0) {
                file_cache.release(file.fd);
                _ = platform.c.close(file.fd);
                file.fd = -1;
            }
            if (file.snapshot) |snap| {
                self.allocator.free(snap);
                file.snapshot = null;
            }
        }
    }

    /// Name the tensors a safetensors `header` places in `buffer`, its data region of `data_len` bytes.
    pub fn index(self: *Checkpoint, buffer: mtl.Buffer, header: []const u8, data_len: usize, prefix: []const u8) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const entries = try st.parseHeader(arena.allocator(), header, data_len);
        var it = entries.iterator();
        while (it.next()) |entry| {
            const e = entry.value_ptr.*;
            var t = Tensor{ .buffer = buffer, .offset = e.begin, .bytes = e.end - e.begin, .dtype = e.dtype, .rank = e.rank };
            for (0..e.rank) |i| t.shape[i] = e.shape[i];
            const name = try std.mem.concat(self.allocator, u8, &.{ prefix, entry.key_ptr.* });
            try self.tensors.put(self.allocator, name, t);
        }
    }

    pub fn get(self: *const Checkpoint, name: []const u8) !Tensor {
        return self.tensors.get(name) orelse {
            if (self.deferred.contains(name)) {
                std.log.warn("checkpoint tensor {s} stays in its file: read it through a Stage", .{name});
                return error.DeferredTensor;
            }
            std.log.err("checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    /// A tensor's dtype, shape and size, kept in a shard or left in its file.
    pub fn describe(self: *const Checkpoint, name: []const u8) !Deferred {
        if (self.tensors.get(name)) |t| return .{ .file = 0, .at = 0, .bytes = t.bytes, .dtype = t.dtype, .shape = t.shape, .rank = t.rank };
        return self.deferred.get(name) orelse {
            std.log.err("checkpoint has no tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    pub fn has(self: *const Checkpoint, name: []const u8) bool {
        return self.tensors.contains(name) or self.deferred.contains(name);
    }

    /// Hold a buffer made after loading as a shard: the checkpoint frees it.
    pub fn own(self: *Checkpoint, buffer: mtl.Buffer, bytes: usize) !void {
        try self.shards.append(self.allocator, .{ .buffer = buffer, .bytes = bytes });
    }

    /// Name `t` (in a shard or an owned buffer), in place of any tensor already of that name.
    pub fn set(self: *Checkpoint, name: []const u8, t: Tensor) !void {
        if (self.tensors.getPtr(name)) |old| {
            old.* = t;
            return;
        }
        const key = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(key);
        try self.tensors.put(self.allocator, key, t);
    }

    /// Bytes held in shard buffers.
    pub fn residentBytes(self: *const Checkpoint) usize {
        var total: usize = 0;
        for (self.shards.items) |s| total += s.bytes;
        return total;
    }

    pub fn deinit(self: *Checkpoint) void {
        self.closeFiles();
        for (self.files.items) |file| if (file.views) |span| std.posix.munmap(span);
        self.files.deinit(self.allocator);
        var dk = self.deferred.keyIterator();
        while (dk.next()) |k| self.allocator.free(k.*);
        self.deferred.deinit(self.allocator);
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.tensors.deinit(self.allocator);
        for (self.shards.items) |s| s.buffer.deinit();
        self.shards.deinit(self.allocator);
    }
};

/// A `Later` for the layers' linears whose module name ends in one of `modules`: their weight, scales and biases.
pub fn laterModules(comptime modules: []const []const u8) Later {
    return struct {
        fn pick(name: []const u8, _: usize) bool {
            const dot = std.mem.lastIndexOfScalar(u8, name, '.') orelse return false;
            const leaf = name[dot + 1 ..];
            const linear = std.mem.eql(u8, leaf, "weight") or std.mem.eql(u8, leaf, "scales") or std.mem.eql(u8, leaf, "biases");
            if (!linear or std.mem.indexOf(u8, name, ".layers.") == null) return false;
            inline for (modules) |m| if (std.mem.endsWith(u8, name[0..dot], m)) return true;
            return false;
        }
    }.pick;
}

/// A checkpoint read through a Stage (anything that takes `get(name)`): kept tensors in place, deferred ones staged.
pub const Staged = struct {
    c: *const Checkpoint,
    stage: *Stage,

    pub fn get(s: Staged, name: []const u8) !Tensor {
        return s.stage.read(s.c, name);
    }
};

/// A repack's source: deferred tensors read into one reused shared buffer, each view valid until `reset`.
pub const Stage = struct {
    device: mtl.Device,
    buffer: ?mtl.Buffer = null,
    used: usize = 0,

    /// Room for the deferred tensors among `names` (a kept one is read where it is), reserved while the stage is empty.
    pub fn reserve(s: *Stage, ck: *const Checkpoint, names: []const []const u8) !void {
        if (s.used != 0) return error.StageInUse;
        var bytes: usize = 0;
        for (names) |name| {
            if (ck.deferred.get(name)) |d| bytes = std.mem.alignForward(usize, bytes, alignment) + d.bytes else if (!ck.tensors.contains(name)) return error.MissingTensor;
        }
        if (s.buffer) |b| {
            if (b.length() >= bytes) return;
            b.deinit();
            s.buffer = null;
        }
        s.buffer = try s.device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    }

    /// `name`: a kept tensor where it is, a deferred one read into the stage.
    pub fn read(s: *Stage, ck: *const Checkpoint, name: []const u8) !Tensor {
        const d = ck.deferred.get(name) orelse return ck.get(name);
        const buffer = s.buffer orelse return error.StageFull;
        const at = std.mem.alignForward(usize, s.used, alignment);
        if (at + d.bytes > buffer.length()) return error.StageFull;
        try ck.read(name, 0, buffer.contents()[at..][0..d.bytes]);
        s.used = at + d.bytes;
        return .{ .buffer = buffer, .offset = at, .bytes = d.bytes, .dtype = d.dtype, .shape = d.shape, .rank = d.rank };
    }

    pub fn reset(s: *Stage) void {
        s.used = 0;
    }

    pub fn deinit(s: *Stage) void {
        if (s.buffer) |b| b.deinit();
        s.buffer = null;
        s.used = 0;
    }
};

/// The most one pread asks for: macOS refuses a count above INT_MAX, so a longer span takes several calls.
const max_pread = 1 << 30;

fn readAll(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, @min(dest.len - done, max_pread), @intCast(at + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

const Part = struct { fd: platform.c.fd_t, dest: []u8, at: usize, failed: bool = false };

fn readPart(part: *Part) void {
    readAll(part.fd, part.dest, part.at) catch {
        part.failed = true;
    };
}

/// pread `dest.len` bytes from `at` on 8 threads (page cache or disk, the copy is the load's main cost).
fn readParallel(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    const n_threads = 8;
    var parts: [n_threads]Part = undefined;
    var threads: [n_threads]?std.Thread = @splat(null);
    const chunk = (dest.len + n_threads - 1) / n_threads;
    for (0..n_threads) |i| {
        const lo = @min(i * chunk, dest.len);
        const hi = @min(lo + chunk, dest.len);
        parts[i] = .{ .fd = fd, .dest = dest[lo..hi], .at = at + lo };
        threads[i] = std.Thread.spawn(.{}, readPart, .{&parts[i]}) catch null;
        if (threads[i] == null) readPart(&parts[i]);
    }
    for (threads) |t| if (t) |th| th.join();
    for (parts) |p| if (p.failed) return error.ShortRead;
}

/// One tensor's bytes: small ones on this thread, large ones on 8.
fn readInto(fd: platform.c.fd_t, dest: []u8, at: usize) !void {
    return if (dest.len >= parallel_bytes) readParallel(fd, dest, at) else readAll(fd, dest, at);
}

fn readSource(src: Source, dest: []u8, at: usize) !void {
    switch (src) {
        .fd => |fd| try readInto(fd, dest, at),
        .snapshot => |snap| @memcpy(dest, snap[at..][0..dest.len]),
    }
}

fn readSourceParallel(src: Source, dest: []u8, at: usize) !void {
    switch (src) {
        .fd => |fd| try readParallel(fd, dest, at),
        .snapshot => |snap| @memcpy(dest, snap[at..][0..dest.len]),
    }
}

/// A three-tensor safetensors file in `tmp`, each data byte its own offset; returns its path.
fn fixture(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir) ![:0]u8 {
    const header =
        \\{"padding":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
        \\ "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[4,28]},
        \\ "text.scales":{"dtype":"BF16","shape":[1],"data_offsets":[28,30]}}
    ;
    var data: [8 + header.len + 30]u8 = undefined;
    std.mem.writeInt(u64, data[0..8], header.len, .little);
    @memcpy(data[8..][0..header.len], header);
    for (data[8 + header.len ..], 0..) |*b, i| b.* = @intCast(i);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fixture.safetensors", .data = &data });
    return std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/fixture.safetensors", .{tmp.sub_path}, 0);
}

test "full and selected checkpoint views retain data, ownership and relative offsets" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a host Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(gpa, &tmp);
    defer gpa.free(path);
    var full = Checkpoint.init(gpa);
    defer full.deinit();
    try full.addFile(device, path, "");
    var selected = Checkpoint.init(gpa);
    defer selected.deinit();
    try selected.addFileSelected(device, path, "", "text.");
    try std.testing.expectEqual(@as(usize, 30), full.residentBytes());
    try std.testing.expectEqual(@as(usize, 26), selected.residentBytes());
    try std.testing.expectEqual(selected.residentBytes(), selected.selected_bytes);
    const a = try full.get("text.weight");
    const b = try selected.get("text.weight");
    try std.testing.expectEqual(@as(usize, 4), a.offset);
    try std.testing.expectEqual(@as(usize, 0), b.offset);
    try std.testing.expectEqualSlices(u32, a.host(u32), b.host(u32));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try selected.get("text.scales")).host(u16));
    try std.testing.expect(!selected.has("padding"));
    try std.testing.expectError(error.DuplicateTensor, selected.addFileSelected(device, path, "", "text."));
    try selected.addFileSelected(device, path, "", "absent.");
}

test "a split checkpoint keeps later tensors in the file, packs the rest, and stages the same bytes" {
    const log_level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = log_level;
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest; // a host Metal stand-in has no device
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try fixture(gpa, &tmp);
    defer gpa.free(path);
    var full = Checkpoint.init(gpa);
    defer full.deinit();
    try full.addFile(device, path, "");
    const Weights = struct {
        fn later(name: []const u8, rank: usize) bool {
            return rank == 2 and std.mem.endsWith(u8, name, ".weight");
        }
    };
    var split = Checkpoint.init(gpa);
    defer split.deinit();
    try split.addFileSplit(device, path, "", "text.", Weights.later);
    try std.testing.expectEqual(@as(usize, 2), split.residentBytes());
    try std.testing.expectEqual(@as(usize, 26), split.selected_bytes); // the span addFileSelected holds for "text."
    try std.testing.expect(split.has("text.weight"));
    try std.testing.expectError(error.DeferredTensor, split.get("text.weight"));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try split.get("text.scales")).host(u16));
    var stage = Stage{ .device = device };
    defer stage.deinit();
    try stage.reserve(&split, &.{ "text.weight", "text.scales" });
    const w = try stage.read(&split, "text.weight");
    try std.testing.expectEqualSlices(u32, (try full.get("text.weight")).host(u32), w.host(u32));
    try std.testing.expectEqual((try split.get("text.scales")).buffer.id, (try stage.read(&split, "text.scales")).buffer.id);
    try std.testing.expectError(error.StageInUse, stage.reserve(&split, &.{"text.weight"}));
    var part: [8]u8 = undefined;
    try split.read("text.weight", 4, &part);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes((try full.get("text.weight")).host(u32))[4..12], &part);
    try std.testing.expectError(error.ShortRead, split.read("text.weight", 20, &part));
    const v = try split.view("text.weight");
    try std.testing.expectEqual(@as(usize, 24), v.len);
    try std.testing.expect(v.ptr == (try split.view("text.weight")).ptr);
    split.closeFiles();
    try std.testing.expectError(error.ShardClosed, split.read("text.weight", 0, &part));
    try std.testing.expectEqualSlices(u32, (try full.get("text.weight")).host(u32), w.host(u32));
    try std.testing.expectEqualSlices(u16, (try full.get("text.scales")).host(u16), (try split.get("text.scales")).host(u16));
}

test "a span longer than one pread may ask for is read whole" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const len: usize = (1 << 31) + 4096;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}/sparse.bin", .{tmp.sub_path}, 0);
    defer gpa.free(path);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.SkipZigTest;
    defer _ = platform.c.close(fd);
    const tail = "the last bytes";
    if (platform.c.pwrite(fd, tail.ptr, tail.len, @intCast(len - tail.len)) != tail.len) return error.SkipZigTest;
    const dest = std.posix.mmap(null, len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.SkipZigTest;
    defer std.posix.munmap(dest);
    try readAll(fd, dest, 0);
    try std.testing.expectEqualStrings(tail, dest[len - tail.len ..]);
    try std.testing.expectEqual(@as(u8, 0), dest[max_pread]);
    try std.testing.expectError(error.ShortRead, readAll(fd, dest[0..2], len - 1));
}

test "laterModules picks the named layer linears' three tensors and nothing else" {
    const later = laterModules(&.{ "_proj", ".mixer.in" });
    for ([_][]const u8{ "model.layers.3.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.biases", "x.layers.1.mixer.in.scales" }) |n| try std.testing.expect(later(n, 2));
    for ([_][]const u8{ "model.embed_tokens.weight", "model.layers.3.input_layernorm.weight", "model.layers.3.self_attn.q_proj", "lm_head.weight", "model.layers.2.mixer.in_norm.weight" }) |n| try std.testing.expect(!later(n, 2));
}

test {
    _ = file_cache;
}
