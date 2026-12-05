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
        if (stem.len == 0 or stem.len >= pcache.max_name_len or self.bytes + data.len > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addBytes(stem, n, k, pcache.FORMAT_QK4_256, data) catch {
            self.enabled = false;
            return;
        };
        self.bytes += data.len;
    }

    pub fn recordGpu(self: *CacheWriteState, ctx: *gpu.Context, stem: []const u8, n: u32, k: u32, buf: Buffer, byte_len: usize) void {
        if (!self.enabled) return;
        if (stem.len == 0 or stem.len >= pcache.max_name_len or self.bytes + byte_len > max_bytes) {
            self.enabled = false;
            return;
        }
        self.writer.addGpuBuffer(ctx, stem, n, k, buf, 0, byte_len) catch {
            self.enabled = false;
            return;
        };
        self.bytes += byte_len;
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
    fnvUpdate(&h, "dflash_qk4_v1");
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
        fnvUpdate(&h, std.mem.asBytes(&sz));
    }
    return h;
}

pub fn dflashCachePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
    var base_owned: ?[]u8 = null;
    defer if (base_owned) |b| a.free(b);

    const pack_dir: []u8 = if (os.getEnv("VULKAN_TF_CACHE_DIR")) |ev|
        try std.fs.path.join(a, &.{ ev, "pack_cache" })
    else blk: {
        const cdir = try os.getCacheDir(a);
        base_owned = cdir;
        break :blk try std.fs.path.join(a, &.{ cdir, "pack_cache" });
    };
    defer a.free(pack_dir);
    os.ensureDir(a, pack_dir);

    var fname_buf: [40]u8 = undefined;
    const fname = std.fmt.bufPrint(&fname_buf, "dflash_{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}
