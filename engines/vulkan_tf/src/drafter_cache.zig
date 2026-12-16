//! The drafter weight cache: what a load writes, its fingerprint over the drafter files, and its path.
const drafter = @import("drafter.zig");
const gpu = @import("gpu.zig");
const kpack = @import("kernels_pack.zig");
const os = @import("os.zig");
const pcache = @import("pack_cache.zig");
const std = @import("std");
const Buffer = drafter.Buffer;
const DFlashConfig = drafter.DFlashConfig;

pub const CacheWriteState = struct {
    writer: *pcache.Writer,
    enabled: bool = false,
    bytes: usize = 0,
    const max_bytes: usize = 16 * 1024 * 1024 * 1024;

    pub fn recordBytes(self: *CacheWriteState, stem: []const u8, n: u32, k: u32, data: []const u8) void {
        if (!self.enabled) return;
        const next_bytes = std.math.add(usize, self.bytes, data.len) catch {
            self.enabled = false;
            return;
        };
        if (stem.len == 0 or stem.len >= pcache.max_name_len or next_bytes > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addBytes(stem, n, k, pcache.FORMAT_QK4_256, data) catch {
            self.enabled = false;
            return;
        };
        self.bytes = next_bytes;
    }

    pub fn recordGpu(self: *CacheWriteState, ctx: *gpu.Context, stem: []const u8, n: u32, k: u32, buf: Buffer, byte_len: usize) void {
        if (!self.enabled) return;
        const next_bytes = std.math.add(usize, self.bytes, byte_len) catch {
            self.enabled = false;
            return;
        };
        if (stem.len == 0 or stem.len >= pcache.max_name_len or next_bytes > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addGpuBuffer(ctx, stem, n, k, buf, 0, byte_len) catch {
            self.enabled = false;
            return;
        };
        self.bytes = next_bytes;
    }
};

pub fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeDflashFingerprint(a: std.mem.Allocator, drafter_dir: []const u8, c: DFlashConfig, maps: []const []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, "dflash_qk4_v2");
    fnvUpdate(&h, &pcache.cache_magic);
    const ver = pcache.cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, drafter_dir);
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.num_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.num_kv_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.head_dim));
    fnvUpdate(&h, std.mem.asBytes(&c.conv_group));
    const n_taps: u32 = @intCast(c.num_target_layers);
    fnvUpdate(&h, std.mem.asBytes(&n_taps));

    if (std.fs.path.join(a, &.{ drafter_dir, "config.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    if (std.fs.path.join(a, &.{ drafter_dir, "model.safetensors.index.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    const shard_cnt: u64 = maps.len;
    fnvUpdate(&h, std.mem.asBytes(&shard_cnt));
    for (maps) |m| {
        const sz: u64 = m.len;
        const digest: u64 = std.hash.XxHash64.hash(0, m);
        fnvUpdate(&h, std.mem.asBytes(&sz));
        fnvUpdate(&h, std.mem.asBytes(&digest));
    }
    return h;
}

pub fn dflashCachePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    return pcache.packCachePath(a, "dflash_", fingerprint);
}

test "FX117 host cache budget refuses overflow before allocation" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var writer = pcache.Writer.init(failing.allocator());
    defer writer.deinit();
    for ([_]usize{ std.math.maxInt(usize), std.math.maxInt(usize) - 1, CacheWriteState.max_bytes }) |bytes| {
        var state = CacheWriteState{ .writer = &writer, .enabled = true, .bytes = bytes };
        state.recordBytes("w", 1, 2, &.{ 0x12, 0x34 });
        try std.testing.expect(!state.enabled);
        try std.testing.expectEqual(bytes, state.bytes);
        try std.testing.expectEqual(@as(usize, 0), writer.items.items.len);
        try std.testing.expect(!failing.has_induced_failure);
    }
}

test "FX117 GPU cache budget refuses overflow before device access" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var writer = pcache.Writer.init(failing.allocator());
    defer writer.deinit();
    var ctx: gpu.Context = undefined;
    var state = CacheWriteState{ .writer = &writer, .enabled = true, .bytes = 1 };
    state.recordGpu(&ctx, "w", 1, 2, .{}, std.math.maxInt(usize));
    try std.testing.expect(!state.enabled);
    try std.testing.expectEqual(@as(usize, 1), state.bytes);
    try std.testing.expectEqual(@as(usize, 0), writer.items.items.len);
    try std.testing.expect(!failing.has_induced_failure);
}

test "FX117 successful host cache records preserve exact bytes and budget boundaries" {
    var writer = pcache.Writer.init(std.testing.allocator);
    defer writer.deinit();
    const payload = [_]u8{ 0, 1, 127, 255 };
    var state = CacheWriteState{ .writer = &writer, .enabled = true, .bytes = CacheWriteState.max_bytes - payload.len };
    state.recordBytes("w", 2, 8, &payload);
    try std.testing.expect(state.enabled);
    try std.testing.expectEqual(CacheWriteState.max_bytes, state.bytes);
    try std.testing.expectEqual(@as(usize, 1), writer.items.items.len);
    const entry = writer.items.items[0];
    try std.testing.expectEqualStrings("w", entry.name);
    try std.testing.expectEqualSlices(u8, &payload, entry.data);
    try std.testing.expectEqual(@as(u32, 2), entry.n);
    try std.testing.expectEqual(@as(u32, 8), entry.k);
    try std.testing.expectEqual(pcache.FORMAT_QK4_256, entry.format);
    state.recordBytes("empty", 0, 0, &.{});
    try std.testing.expect(state.enabled);
    try std.testing.expectEqual(@as(usize, 2), writer.items.items.len);
    try std.testing.expectEqual(CacheWriteState.max_bytes, state.bytes);
    state.recordBytes("over", 1, 1, &.{42});
    try std.testing.expect(!state.enabled);
    try std.testing.expectEqual(@as(usize, 2), writer.items.items.len);
    try std.testing.expectEqualSlices(u8, &payload, writer.items.items[0].data);
}

test "FX117 cache allocation failures disable recording without advancing bytes" {
    for (0..3) |fail_index| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var writer = pcache.Writer.init(failing.allocator());
        defer writer.deinit();
        var state = CacheWriteState{ .writer = &writer, .enabled = true, .bytes = 7 };
        state.recordBytes("w", 1, 2, &.{ 0x12, 0x34 });
        try std.testing.expect(failing.has_induced_failure);
        try std.testing.expect(!state.enabled);
        try std.testing.expectEqual(@as(usize, 7), state.bytes);
        try std.testing.expectEqual(@as(usize, 0), writer.items.items.len);
    }
}

test "drafter cache fingerprint reflects shard content and order" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{}" });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const c = DFlashConfig{};
    const old = [_]u8{ 0, 1, 2, 3 };
    const changed = [_]u8{ 0, 1, 2, 4 };
    const first = computeDflashFingerprint(a, dir, c, &.{&old});
    try std.testing.expectEqual(first, computeDflashFingerprint(a, dir, c, &.{&old}));
    try std.testing.expect(first != computeDflashFingerprint(a, dir, c, &.{&changed}));
    const ordered = computeDflashFingerprint(a, dir, c, &.{ &old, &changed });
    try std.testing.expect(ordered != computeDflashFingerprint(a, dir, c, &.{ &changed, &old }));
    const longer = [_]u8{ 0, 1, 2, 3, 4 };
    try std.testing.expect(first != computeDflashFingerprint(a, dir, c, &.{&longer}));
}
