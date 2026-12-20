//! Device plumbing of the Gemma 4 E4B XPU runner: safetensors shards (mmap), Level Zero device, launches, GPU time.
const std = @import("std");
const ze = @import("ze");
const st = @import("core").safetensors;

pub const alloc = std.heap.c_allocator;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, off: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
extern "c" fn creat(path: [*:0]const u8, mode: c_uint) c_int;
extern "c" fn write(fd: c_int, buf: [*]const u8, n: usize) isize;
extern "c" fn clock_gettime(clk: c_int, ts: *[2]i64) c_int;

pub fn now() f64 {
    var ts: [2]i64 = undefined;
    _ = clock_gettime(1, &ts);
    return @as(f64, @floatFromInt(ts[0])) + @as(f64, @floatFromInt(ts[1])) * 1e-9;
}

pub const Tensor = struct { name: []const u8, dtype: []const u8, shape: [8]u64, rank: usize, bytes: []const u8 };

/// A dtype's safetensors name ("BF16", "F8_E4M3", ...): core's tag in upper case.
fn dtypeName(d: st.DType) []const u8 {
    return switch (d) {
        inline else => |tag| comptime blk: {
            const s = @tagName(tag);
            var b: [s.len]u8 = undefined;
            for (s, 0..) |ch, i| b[i] = std.ascii.toUpper(ch);
            const out = b;
            break :blk &out;
        },
    };
}

/// Appends a safetensors file's tensors as core indexes them (ranges, sizes, overlaps checked); names live in arena.
fn parseShard(gpa: std.mem.Allocator, file: []const u8, out: *std.ArrayList(Tensor)) !std.heap.ArenaAllocator {
    if (file.len < 8) return error.BadSafetensors;
    const n = try st.headerSize(std.mem.readInt(u64, file[0..8], .little), file.len);
    const data = file[8 + n ..];
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const names = try st.parseHeader(arena.allocator(), file[8..][0..n], data.len);
    const had = out.items.len;
    errdefer out.shrinkRetainingCapacity(had);
    for (names.keys(), names.values()) |name, e| {
        var t: Tensor = .{ .name = name, .dtype = dtypeName(e.dtype), .shape = @splat(1), .rank = e.rank, .bytes = data[e.begin..e.end] };
        for (e.shape[0..e.rank], 0..) |d, i| t.shape[i] = d;
        try out.append(gpa, t);
    }
    return arena;
}

/// A whole file mapped read-only (the caller never unmaps it: the process is short-lived).
pub fn mapFile(path: []const u8) ![]const u8 {
    const z = try std.fmt.allocPrintSentinel(alloc, "{s}", .{path}, 0);
    defer alloc.free(z);
    const fd = open(z.ptr, 0);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);
    const end = lseek(fd, 0, 2);
    if (end <= 0) return error.EmptyFile;
    const size: usize = @intCast(end);
    const base = mmap(null, size, 1, 2, fd, 0) orelse return error.MmapFailed;
    if (@intFromPtr(base) == std.math.maxInt(usize)) return error.MmapFailed;
    return @as([*]const u8, @ptrCast(base))[0..size];
}

pub fn writeFile(path: []const u8, parts: []const []const u8) !void {
    const z = try std.fmt.allocPrintSentinel(alloc, "{s}", .{path}, 0);
    defer alloc.free(z);
    const fd = creat(z.ptr, 0o644);
    if (fd < 0) return error.CannotCreate;
    defer _ = close(fd);
    for (parts) |p| {
        var done: usize = 0;
        while (done < p.len) {
            const n = write(fd, p.ptr + done, p.len - done);
            if (n <= 0) return error.ShortWrite;
            done += @intCast(n);
        }
    }
}

pub const Checkpoint = struct {
    tensors: std.ArrayList(Tensor) = .empty,
    maps: std.ArrayList([]const u8) = .empty,
    headers: std.ArrayList(std.heap.ArenaAllocator) = .empty,

    pub fn addShard(c: *Checkpoint, path: []const u8) !void {
        const bytes = try mapFile(path);
        try c.maps.ensureUnusedCapacity(alloc, 1);
        try c.headers.ensureUnusedCapacity(alloc, 1);
        c.headers.appendAssumeCapacity(try parseShard(alloc, bytes, &c.tensors));
        c.maps.appendAssumeCapacity(bytes);
    }

    /// Every shard the checkpoint's index names.
    pub fn open(c: *Checkpoint, dir: []const u8) !void {
        const index_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{dir});
        defer alloc.free(index_path);
        const raw = try mapFile(index_path);
        defer _ = munmap(@ptrCast(@constCast(raw.ptr)), raw.len);
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, raw, .{}) catch return error.BadIndex;
        defer parsed.deinit();
        const map = st.index.weightMap(parsed.value) catch return error.BadIndex;
        var seen: std.ArrayList([]const u8) = .empty;
        defer seen.deinit(alloc);
        for (map.values()) |e| {
            const f = e.string;
            for (seen.items) |s| {
                if (std.mem.eql(u8, s, f)) break;
            } else {
                try seen.append(alloc, f);
                const shard = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, f });
                defer alloc.free(shard);
                try c.addShard(shard);
            }
        }
    }

    pub fn deinit(c: *Checkpoint) void {
        for (c.headers.items) |h| h.deinit();
        for (c.maps.items) |m| _ = munmap(@ptrCast(@constCast(m.ptr)), m.len);
        c.tensors.deinit(alloc);
        c.maps.deinit(alloc);
        c.headers.deinit(alloc);
        c.* = .{};
    }

    pub fn get(c: *const Checkpoint, name: []const u8) !Tensor {
        for (c.tensors.items) |t| if (std.mem.eql(u8, t.name, name)) return t;
        std.debug.print("missing tensor: {s}\n", .{name});
        return error.MissingTensor;
    }
};

pub fn off(p: *anyopaque, bytes: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

pub const Dev = struct {
    g: ze.Gpu,
    list: ze.H,
    staging: []u8 = &.{},
    allocated: usize = 0,
    names: std.ArrayList(struct { k: ze.H, name: []const u8 }) = .empty,
    // XPU_PROFILE: GPU time per kernel
    prof_on: bool = false,
    events: [4096]ze.H = @splat(null),
    used: usize = 0,
    ev_kernel: [4096]ze.H = @splat(null),
    ev_tag: [4096][]const u8 = @splat(""),
    tag: []const u8 = "", // XPU_PROFILE: a launch with a tag is timed under it, else under its kernel's name
    total: std.StringArrayHashMapUnmanaged(struct { s: f64, n: u64 }) = .empty,

    pub fn open(device_id: u32) !*Dev {
        const d = try alloc.create(Dev);
        errdefer alloc.destroy(d);
        d.* = .{ .g = try ze.Gpu.open(device_id), .list = undefined };
        errdefer d.g.close();
        d.list = try d.g.immediate(0, 0);
        return d;
    }

    pub fn deinit(d: *Dev) void {
        d.settle();
        d.g.close();
        alloc.destroy(d);
    }

    pub fn settle(d: *Dev) void {
        const rc = d.g.api.zeCommandListHostSynchronize(d.list, std.math.maxInt(u64));
        if (rc != 0) {
            std.log.err("XPU: a command list did not drain (Level Zero 0x{x}); the process ends", .{rc});
            std.process.exit(1);
        }
    }

    pub fn kernel(d: *Dev, m: ze.H, name: [:0]const u8, local: u32) !ze.H {
        const k = try d.g.kernel(m, name.ptr);
        try ze.check(d.g.api.zeKernelSetGroupSize(k, local, 1, 1));
        try d.names.append(alloc, .{ .k = k, .name = name });
        return k;
    }

    pub fn alloc_(d: *Dev, bytes: usize) !*anyopaque {
        d.allocated += @max(bytes, 64);
        return d.g.deviceAlloc(@max(bytes, 64));
    }

    pub fn upload(d: *Dev, bytes: []const u8) !*anyopaque {
        const p = try d.alloc_(bytes.len);
        try d.copyIn(p, bytes);
        return p;
    }

    /// Host bytes (mmap included) to the device through the USM staging buffer.
    pub fn copyIn(d: *Dev, dst: *anyopaque, bytes: []const u8) !void {
        if (d.staging.len == 0) d.staging = @as([*]u8, @ptrCast(try d.g.hostAlloc(256 << 20)))[0 .. 256 << 20];
        var done: usize = 0;
        while (done < bytes.len) {
            const n = @min(d.staging.len, bytes.len - done);
            @memcpy(d.staging[0..n], bytes[done .. done + n]);
            try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, off(dst, done), d.staging.ptr, n, null, 0, null));
            try d.sync();
            done += n;
        }
    }

    pub fn fill(d: *Dev, p: *anyopaque, pattern: anytype, bytes: usize) !void {
        const T = @TypeOf(pattern);
        const host = try alloc.alloc(T, bytes / @sizeOf(T));
        defer alloc.free(host);
        @memset(host, pattern);
        try d.copyIn(p, std.mem.sliceAsBytes(host));
    }

    /// Device bytes to the host, waiting for the queue.
    pub fn read(d: *Dev, dst: []u8, src: *anyopaque) !void {
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst.ptr, src, dst.len, null, 0, null));
        try d.sync();
    }

    pub fn copy(d: *Dev, dst: *anyopaque, src: *anyopaque, n: usize) !void {
        try ze.check(d.g.api.zeCommandListAppendMemoryCopy(d.list, dst, src, n, null, 0, null));
    }

    pub fn launch(d: *Dev, k: ze.H, groups: ze.GroupCount, args: anytype) !void {
        inline for (args, 0..) |a, i| try d.g.arg(k, i, a);
        var ev: ze.H = null;
        if (d.prof_on) {
            if (d.used == d.events.len) try d.sync();
            ev = d.events[d.used];
            d.ev_kernel[d.used] = k;
            d.ev_tag[d.used] = d.tag;
            d.used += 1;
        }
        try ze.check(d.g.api.zeCommandListAppendLaunchKernel(d.list, k, &groups, ev, 0, null));
    }

    pub fn sync(d: *Dev) !void {
        d.settle();
        if (d.prof_on) {
            for (d.events[0..d.used], d.ev_kernel[0..d.used], d.ev_tag[0..d.used]) |e, k, tag| {
                const t = try d.g.seconds(e);
                try ze.check(d.g.api.zeEventHostReset(e));
                var label = tag;
                if (label.len == 0) for (d.names.items) |n| if (n.k == k) {
                    label = n.name;
                    break;
                };
                const slot = try d.total.getOrPut(alloc, label);
                if (!slot.found_existing) slot.value_ptr.* = .{ .s = 0, .n = 0 };
                slot.value_ptr.s += t;
                slot.value_ptr.n += 1;
            }
            d.used = 0;
        }
    }

    pub fn profOn(d: *Dev) !void {
        d.events = try d.g.events(4096);
        d.prof_on = true;
    }

    pub fn profReport(d: *Dev, label: []const u8) void {
        if (!d.prof_on) return;
        var sum: f64 = 0;
        for (d.total.values()) |v| sum += v.s;
        std.debug.print("GPU time, {s}: {d:.1} ms\n", .{ label, sum * 1e3 });
        for (d.total.keys(), d.total.values()) |name, v| if (v.s > 0)
            std.debug.print("  {s:<18} {d:8.2} ms {d:5.1} %  {d:6} launches {d:7.1} us each\n", .{ name, v.s * 1e3, v.s / sum * 100, v.n, v.s / @as(f64, @floatFromInt(v.n)) * 1e6 });
        d.total.clearRetainingCapacity();
    }
};

test "a shard header is read as core reads it: wrong sizes, overlaps and malformed entries are refused, names kept" {
    const a = std.testing.allocator;
    const bad = [_][]const u8{
        "[]",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[0,2]},\"v\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}}",
        "{\"w\":{\"dtype\":\"Q4\",\"shape\":[4],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,4],\"data_offsets\":[0,4]}}",
    };
    for (bad) |header| {
        var file: [8 + 128]u8 = @splat(0);
        std.mem.writeInt(u64, file[0..8], header.len, .little);
        @memcpy(file[8..][0..header.len], header);
        var out: std.ArrayList(Tensor) = .empty;
        defer out.deinit(a);
        if (parseShard(a, file[0 .. 8 + header.len + 4], &out)) |arena| {
            arena.deinit();
            return error.TestUnexpectedResult;
        } else |_| try std.testing.expectEqual(@as(usize, 0), out.items.len);
    }
    const header = "{\"__metadata__\":{\"format\":\"mlx\"},\"w\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[0,4]}}";
    var file: [8 + header.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, file[0..8], header.len, .little);
    @memcpy(file[8..][0..header.len], header);
    var out: std.ArrayList(Tensor) = .empty;
    defer out.deinit(a);
    const arena = try parseShard(a, &file, &out);
    defer arena.deinit();
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqualStrings("BF16", out.items[0].dtype);
    try std.testing.expectEqual(@as(usize, 2), out.items[0].rank);
    try std.testing.expectEqual(@as(usize, 4), out.items[0].bytes.len);
}

test "checkpoint weight_map JSON refuses shard path traversal" {
    const bad = [_][]const u8{
        "{\"weight_map\":{\"w\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"w\":\"/etc/passwd\"}}",
        "{\"weight_map\":{\"w\":\"..\\\\victim.safetensors\"}}",
    };
    for (bad) |idx| {
        const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, idx, .{});
        defer parsed.deinit();
        try std.testing.expectError(error.BadIndex, st.index.weightMap(parsed.value));
    }
}

test "checkpoint open refuses shard path traversal in weight_map" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const model = try std.fs.path.join(a, &.{ root, "model" });
    defer a.free(model);
    const hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    var shard: [8 + hdr.len + 4]u8 = @splat(0);
    std.mem.writeInt(u64, shard[0..8], hdr.len, .little);
    @memcpy(shard[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "victim.safetensors", .data = &shard });
    const bad = [_][]const u8{
        "{\"weight_map\":{\"w\":\"../victim.safetensors\"}}",
        "{\"weight_map\":{\"w\":\"/etc/passwd\"}}",
        "{\"weight_map\":{\"w\":\"..\\\\victim.safetensors\"}}",
    };
    for (bad) |idx| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = idx });
        var ck: Checkpoint = .{};
        defer ck.deinit();
        try std.testing.expectError(error.BadIndex, ck.open(model));
    }
}
