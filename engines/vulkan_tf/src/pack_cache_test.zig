//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const cfg_mod = @import("config.zig");
const kpack = @import("kernels_pack.zig");
const page_size = owner.page_size;
const FORMAT_QK4_256 = owner.FORMAT_QK4_256;
const FileHeader = owner.FileHeader;
const TensorEntry = owner.TensorEntry;
const removeFile = owner.removeFile;
const computeGgufFingerprint = owner.computeGgufFingerprint;
const validateMapped = owner.validateMapped;
const PackCache = owner.PackCache;
const Writer = owner.Writer;
const cacheFileIn = owner.cacheFileIn;
const remove = struct {
    extern "c" fn remove(path: [*:0]const u8) c_int;
}.remove;

test "vktf pack cache write and validate round-trip" {
    const a = std.testing.allocator;
    const path = "/tmp/vktf_pack_cache_test.vktf";
    defer removeFile(a, path);

    var w = Writer.init(a);
    defer w.deinit();

    var tile0: [kpack.QK4_TILE_BYTES]u8 = undefined;
    for (&tile0, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    var tile1: [kpack.QK4_TILE_BYTES * 2]u8 = undefined;
    for (&tile1, 0..) |*b, i| b.* = @truncate(i * 13 + 5);

    try w.addBytes("layers.0.self_attn.q_proj", 1, 256, FORMAT_QK4_256, &tile0);
    try w.addBytes("layers.0.mlp.down_proj", 2, 256, FORMAT_QK4_256, &tile1);

    const fp: u64 = 0x123456789ABCDEF0;
    try w.saveToPath(path, fp);

    const mapped = try os.mapFile(a, path);
    defer os.unmapFile(mapped);

    const parsed = try validateMapped(mapped, fp);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_entries);
    try std.testing.expectEqual(@as(u64, page_size), parsed.hdr.data_offset);
    try std.testing.expectEqual(@as(u64, page_size * 2), parsed.hdr.data_bytes);
    try std.testing.expectEqualStrings("layers.0.self_attn.q_proj", parsed.entries[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.mlp.down_proj", parsed.entries[1].nameSlice());

    const base: usize = @intCast(parsed.hdr.data_offset);
    const s0 = mapped[base + @as(usize, @intCast(parsed.entries[0].data_off)) ..][0..tile0.len];
    const s1 = mapped[base + @as(usize, @intCast(parsed.entries[1].data_off)) ..][0..tile1.len];
    try std.testing.expectEqualSlices(u8, &tile0, s0);
    try std.testing.expectEqualSlices(u8, &tile1, s1);
    try std.testing.expectError(error.InvalidHeader, validateMapped(mapped, fp ^ 1));
}

test "vktf pack cache validateMapped refuses offsets whose sums wrap u64" {
    const a = std.testing.allocator;
    const buf = try a.alloc(u8, 3 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const good = FileHeader{
        .data_offset = page_size,
        .data_bytes = 2 * page_size,
        .total_file_bytes = 3 * page_size,
    };
    @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&good));
    _ = try validateMapped(buf, null);

    const bad_headers = [_]FileHeader{
        // data_offset + data_bytes wraps u64 back inside the file
        .{ .data_offset = std.math.maxInt(u64) - page_size + 1, .data_bytes = 2 * page_size, .total_file_bytes = 3 * page_size },
        // data_bytes so large the checked sum wraps to a small value
        .{ .data_offset = page_size, .data_bytes = std.math.maxInt(u64) - page_size + 1, .total_file_bytes = 3 * page_size },
    };
    for (bad_headers) |h| {
        @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&h));
        try std.testing.expectError(error.InvalidHeader, validateMapped(buf, null));
    }

    // a tensor entry whose data_off + byte_len wraps below data_bytes
    @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&FileHeader{
        .num_entries = 1,
        .data_offset = page_size,
        .data_bytes = 2 * page_size,
        .total_file_bytes = 3 * page_size,
    }));
    var e = TensorEntry{ .data_off = std.math.maxInt(u64) - page_size + 1, .byte_len = page_size };
    @memcpy(e.name[0..4], "wk.0");
    @memcpy(buf[@sizeOf(FileHeader)..][0..@sizeOf(TensorEntry)], std.mem.asBytes(&e));
    try std.testing.expectError(error.InvalidEntry, validateMapped(buf, null));
}

test "computeGgufFingerprint determinism and field sensitivity" {
    const base_cfg = cfg_mod.ModelConfig{
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_layers = 32,
        .vocab_size = 128256,
        .num_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .n_routed_experts = 0,
        .moe_intermediate_size = 0,
        .rms_eps = 1e-5,
        .rope_dims = 128,
        .rope_theta = 500_000.0,
    };

    const fp0 = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, base_cfg);
    const fp0_repeat = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, base_cfg);
    try std.testing.expect(fp0 != 0);
    try std.testing.expectEqual(fp0, fp0_repeat);

    const fp_path = computeGgufFingerprint("/models/llama3-8b-q8_0.gguf", 4_920_000_000, base_cfg);
    try std.testing.expect(fp0 != fp_path);

    const fp_size = computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_001, base_cfg);
    try std.testing.expect(fp0 != fp_size);

    var c_layers = base_cfg;
    c_layers.num_layers = 28;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_layers));

    var c_hidden = base_cfg;
    c_hidden.hidden_size = 2048;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_hidden));

    var c_inter = base_cfg;
    c_inter.intermediate_size = 11008;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_inter));

    var c_vocab = base_cfg;
    c_vocab.vocab_size = 151936;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_vocab));

    var c_heads = base_cfg;
    c_heads.num_heads = 16;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_heads));

    var c_kv = base_cfg;
    c_kv.num_kv_heads = 4;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_kv));

    var c_hd = base_cfg;
    c_hd.head_dim = 64;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_hd));

    var c_exp = base_cfg;
    c_exp.n_routed_experts = 8;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_exp));

    var c_moe_i = base_cfg;
    c_moe_i.moe_intermediate_size = 768;
    try std.testing.expect(fp0 != computeGgufFingerprint("/models/llama3-8b-q4_k_m.gguf", 4_920_000_000, c_moe_i));

    _ = &PackCache.tryLoadGguf;
    _ = &Writer.saveGguf;
}

test "shouldUseStreamingCache routes Intel UMA to streaming unless force_zero_copy" {
    const intel_uma = gpu.DeviceCaps{
        .vendor_id = 0x8086,
        .is_uma = true,
        .has_ext_host_mem = true,
    };
    const amd_uma = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = true,
        .has_ext_host_mem = true,
    };
    const discrete_amd = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = false,
        .has_ext_host_mem = true,
    };
    const no_host_mem = gpu.DeviceCaps{
        .vendor_id = gpu.amd_vendor_id,
        .is_uma = true,
        .has_ext_host_mem = false,
    };

    try std.testing.expect(PackCache.shouldUseStreamingCache(false, false, intel_uma));
    try std.testing.expect(!PackCache.shouldUseStreamingCache(false, true, intel_uma));
    try std.testing.expect(!PackCache.shouldUseStreamingCache(false, false, amd_uma));
    try std.testing.expect(PackCache.shouldUseStreamingCache(true, false, amd_uma));
    try std.testing.expect(!PackCache.shouldUseStreamingCache(true, true, amd_uma));
    try std.testing.expect(PackCache.shouldUseStreamingCache(false, false, discrete_amd));
    try std.testing.expect(PackCache.shouldUseStreamingCache(false, false, no_host_mem));
}

test "pack cache dir: a root that is a file refuses the path with DirUnavailable and leaks nothing" {
    const a = std.testing.allocator;
    const root = "/tmp/vktf_cache_dir_refusal";
    try os.writeFile(a, root, "not a directory");
    defer removeFile(a, root);
    try std.testing.expectError(error.DirUnavailable, cacheFileIn(a, root, "", 0xab));
    try std.testing.expectError(error.DirUnavailable, cacheFileIn(a, root, "dflash_", 0xab));
    try std.testing.expectError(error.DirUnavailable, os.makeDirs(a, root ++ "/pack_cache/deeper"));
}

test "pack cache dir: missing directories are made, names keep 16 hex digits, and no failed allocation leaks" {
    const a = std.testing.allocator;
    const root = "/tmp/vktf_cache_dir_made/nested";
    defer _ = remove("/tmp/vktf_cache_dir_made");
    defer _ = remove(root);
    defer _ = remove(root ++ "/pack_cache");
    const path = try cacheFileIn(a, root, "dflash_", 0xab);
    defer a.free(path);
    try std.testing.expectEqualStrings(root ++ "/pack_cache/dflash_00000000000000ab.vktf", path);
    try os.makeDirs(a, root ++ "/pack_cache");
    try std.testing.checkAllAllocationFailures(a, madePath, .{root});
}

fn madePath(a: std.mem.Allocator, root: []const u8) !void {
    const path = try cacheFileIn(a, root, "", std.math.maxInt(u64));
    defer a.free(path);
    try std.testing.expect(std.mem.endsWith(u8, path, "/pack_cache/ffffffffffffffff.vktf"));
}
