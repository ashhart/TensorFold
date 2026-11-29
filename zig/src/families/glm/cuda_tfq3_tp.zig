//! GLM routed TFQ3 admission and absorbed attention views for the existing tensor-parallel loader.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const Share = @import("cuda_shard.zig").Share;

pub fn admit(c: *const Config, world: usize, nonmoe: bool) !void {
    if (world == 1) return;
    if (world != 2 and world != 4) return error.UnsupportedTfq3World;
    if (nonmoe) return error.UnsupportedTfq3DensePartition;
    if (c.dsa or c.exl3) return error.UnsupportedTfq3Architecture;
    for (0..world) |rank| {
        const share = try Share.of(c, rank, world);
        _ = try cuda.tfq3_partition.Cut.init(c.hidden, c.moe_inter, share.moe.lo, share.moe.len());
    }
}

pub fn residualConfig(a: std.mem.Allocator, text: []const u8) !usize {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedTfq3Residual;
    const q = parsed.value.object.get("quantization") orelse parsed.value.object.get("quantization_config") orelse return 0;
    if (q == .null) return 0;
    if (q != .object) return error.UnsupportedTfq3Residual;
    const group = q.object.get("group_size") orelse return error.UnsupportedTfq3Residual;
    const bits = q.object.get("bits") orelse return error.UnsupportedTfq3Residual;
    if (group != .integer or group.integer != 64 or bits != .integer or (bits.integer != 4 and bits.integer != 8)) return error.UnsupportedTfq3Residual;
    return 64;
}

pub fn hasAbsorbed(L: anytype, i: u32) bool {
    if (comptime !@hasField(@TypeOf(L.w.*), "tfq3")) return false;
    if (L.w.tfq3 == null or L.w.share.world == 1) return false;
    var b: [192]u8 = undefined;
    const key = std.fmt.bufPrint(&b, "{s}layers.{d}.self_attn.embed_q.weight", .{ L.prefix, i }) catch return false;
    return L.ck.has(key);
}

pub fn absorbedKeys(a: std.mem.Allocator, eq: core.checkpoint.Tensor, heads: usize, latent: usize, nope: usize, lo: usize, hi: usize) ![]u16 {
    if (!eq.is(.bf16, &.{ heads, latent, nope }) or hi < lo or hi > heads) return error.UnexpectedTensor;
    const count = try std.math.mul(usize, try std.math.mul(usize, hi - lo, nope), latent);
    const out = try a.alloc(u16, count);
    for (lo..hi) |head| for (0..nope) |r| for (0..latent) |col| {
        const from = (head * latent + col) * nope + r;
        out[((head - lo) * nope + r) * latent + col] = std.mem.readInt(u16, eq.bytes[from * 2 ..][0..2], .little);
    };
    return out;
}

pub fn loadAbsorbed(L: anytype, i: u32) ![2]u64 {
    const c = &L.w.config;
    const h = L.w.share.mla;
    const eq = try L.get("layers.{d}.self_attn.embed_q.weight", .{i});
    const uo = try L.get("layers.{d}.self_attn.unembed_out.weight", .{i});
    const keys = try absorbedKeys(L.gpa, eq, c.mla_heads, c.kv_lora, c.nope, h.lo, h.hi);
    defer L.gpa.free(keys);
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(keys));
    const wk = try L.put("layers.{d}.dsa.absorb.wk", .{i});
    if (!uo.is(.bf16, &.{ c.mla_heads, c.v_dim, c.kv_lora })) return error.UnexpectedTensor;
    try L.rows(uo, h.lo, h.hi, c.mla_heads, .bf16);
    return .{ wk, try L.put("layers.{d}.dsa.absorb.wv", .{i}) };
}

// TFPW shards are outside the safetensors index; rank agreement and prompt caches must include their bytes.
pub fn fingerprint(a: std.mem.Allocator, io: std.Io, dir: []const u8, base: [32]u8) ![32]u8 {
    const root = try core.digest_cache.environmentRoot(a);
    defer if (root) |p| a.free(p);
    const cache: core.digest_cache.Cache = .{ .root = root };
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update("GLM-TFQ3-TP-v1");
    hash.update(&base);
    const tables = try std.fs.path.join(a, &.{ dir, "pw_v3_tables.bin" });
    defer a.free(tables);
    try hashFile(a, io, cache, &hash, tables);
    const paths = try cuda.tfq3_format.listShards(a, io, dir, "layer_");
    defer cuda.tfq3_format.freePaths(a, paths);
    for (paths) |path| try hashFile(a, io, cache, &hash, path);
    return hash.finalResult();
}

fn hashFile(a: std.mem.Allocator, io: std.Io, cache: core.digest_cache.Cache, hash: *std.crypto.hash.sha2.Sha256, path: []const u8) !void {
    const item = try cache.get(a, io, path, false, FileHash{ .io = io });
    const name = std.fs.path.basename(path);
    const n: u64 = name.len;
    hash.update(std.mem.asBytes(&n));
    hash.update(name);
    hash.update(&item.value.sha256);
}

const FileHash = struct {
    io: std.Io,
    pub fn read(self: FileHash, file: std.Io.File, size: u64) !core.digest_cache.Value {
        var buffer: [256 * 1024]u8 = undefined;
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        var pos: u64 = 0;
        while (pos < size) {
            const count: usize = @intCast(@min(size - pos, buffer.len));
            if (try file.readPositionalAll(self.io, buffer[0..count], pos) != count) return error.ShortTfq3File;
            hash.update(buffer[0..count]);
            pos += count;
        }
        return .{ .sha256 = hash.finalResult() };
    }
};

pub fn open(a: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, c: *const Config, share: Share) !?*@import("cuda_tfq3.zig").Store {
    const tf = @import("cuda_tfq3.zig");
    if (share.world == 1 or !tf.isTfq3(a, io, dir)) return null;
    try refuseTfq4(a, io, dir);
    try admit(c, share.world, tf.hasNonMoe(a, io, dir));
    const group = try residualConfigFile(a, io, dir);
    const store = try tf.Store.openRouted(a, io, d, dir);
    store.residual_group_size = group;
    return store;
}

pub fn residualConfigFile(a: std.mem.Allocator, io: std.Io, dir: []const u8) !usize {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24));
    defer a.free(text);
    return residualConfig(a, text);
}

pub fn configure(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *Config, world: usize, text: []const u8) !void {
    if (world != 1) try refuseTfq4(a, io, dir);
    const nonmoe = @import("cuda_tfq3.zig").hasNonMoe(a, io, dir);
    if (nonmoe) c.head_unit = 128;
    if (world == 1) return;
    try admit(c, world, nonmoe);
    _ = try residualConfig(a, text);
}

// Refuse TFQ4 before the routed-only store reads or uploads the TFQ3 table sidecar.
fn refuseTfq4(a: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ dir, "pw_v4_e8p_tables.bin" });
    defer a.free(path);
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    return error.UnsupportedTfq4Partition;
}

pub fn identity(a: std.mem.Allocator, io: std.Io, dir: []const u8, partitioned: bool) ![32]u8 {
    const base = try core.checkpoint_identity.fullIdentity(a, io, dir);
    return if (partitioned) fingerprint(a, io, dir, base) else base;
}

// A partitioned TFQ3 instance owns one scratch set; paired prompt streams cannot share it.
pub fn paired(tfq3: bool, world: usize, wanted: bool) bool {
    return wanted and !(tfq3 and world > 1);
}
