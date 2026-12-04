//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const os = @import("os.zig");
const cfg_mod = @import("config.zig");
const kpack = @import("kernels_pack.zig");
const cache_magic = owner.cache_magic;
const cache_version = owner.cache_version;
const fileSizeOpt = owner.fileSizeOpt;

pub fn fnvUpdate(h: *u64, bytes: []const u8) void {
    var x = h.*;
    for (bytes) |byte| {
        x ^= @as(u64, byte);
        x *%= 0x100000001b3;
    }
    h.* = x;
}

pub fn computeFingerprint(a: std.mem.Allocator, model_dir: []const u8, c: cfg_mod.ModelConfig) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, &cache_magic);
    const ver = cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, model_dir);
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.vocab_size));
    fnvUpdate(&h, std.mem.asBytes(&c.bits));
    fnvUpdate(&h, std.mem.asBytes(&c.group_size));
    const arch_u32: u32 = @backingInt(c.arch);
    fnvUpdate(&h, std.mem.asBytes(&arch_u32));

    // Include config.json bytes and shard sizes for automatic cache invalidation.
    if (std.fs.path.join(a, &.{ model_dir, "config.json" })) |p| {
        defer a.free(p);
        if (os.mapFile(a, p)) |raw| {
            defer os.unmapFile(raw);
            fnvUpdate(&h, raw);
        } else |_| {}
    } else |_| {}

    const probes = [_][]const u8{
        "model.safetensors.index.json",
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model-00001-of-00004.safetensors",
        "model-00001-of-00008.safetensors",
    };
    for (probes) |name| {
        if (std.fs.path.join(a, &.{ model_dir, name })) |p| {
            defer a.free(p);
            if (fileSizeOpt(a, p)) |sz| {
                fnvUpdate(&h, name);
                fnvUpdate(&h, std.mem.asBytes(&sz));
            }
        } else |_| {}
    }
    return h;
}

pub fn computeGgufFingerprint(gguf_path: []const u8, file_size: u64, c: cfg_mod.ModelConfig) u64 {
    var h: u64 = 0xcbf29ce484222325;
    fnvUpdate(&h, &cache_magic);
    const ver = cache_version;
    const te = kpack.QK4_TILE_ELEMS;
    const tb = kpack.QK4_TILE_BYTES;
    fnvUpdate(&h, std.mem.asBytes(&ver));
    fnvUpdate(&h, std.mem.asBytes(&te));
    fnvUpdate(&h, std.mem.asBytes(&tb));
    fnvUpdate(&h, "gguf_std_v1");
    fnvUpdate(&h, gguf_path);
    fnvUpdate(&h, std.mem.asBytes(&file_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_layers));
    fnvUpdate(&h, std.mem.asBytes(&c.hidden_size));
    fnvUpdate(&h, std.mem.asBytes(&c.intermediate_size));
    fnvUpdate(&h, std.mem.asBytes(&c.vocab_size));
    fnvUpdate(&h, std.mem.asBytes(&c.num_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.num_kv_heads));
    fnvUpdate(&h, std.mem.asBytes(&c.head_dim));
    fnvUpdate(&h, std.mem.asBytes(&c.n_routed_experts));
    fnvUpdate(&h, std.mem.asBytes(&c.moe_intermediate_size));
    return h;
}

pub fn cacheFilePath(a: std.mem.Allocator, fingerprint: u64) ![]u8 {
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

    var fname_buf: [32]u8 = undefined;
    const fname = std.fmt.bufPrint(&fname_buf, "{x:0>16}.vktf", .{fingerprint}) catch unreachable;
    return std.fs.path.join(a, &.{ pack_dir, fname });
}
