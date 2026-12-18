//! Operations moved from pack_cache.zig; bodies are unchanged.
const owner = @import("pack_cache.zig");
const std = @import("std");
const os = @import("os.zig");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const cfg_mod = @import("config.zig");
const kpack = @import("kernels_pack.zig");
const page_size = owner.page_size;
const FORMAT_QK4_256 = owner.FORMAT_QK4_256;
const FileHeader = owner.FileHeader;
const TensorEntry = owner.TensorEntry;
const StreamFile = owner.StreamFile;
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

const MockVk = struct {
    var storage: [16384]u8 align(4096) = @splat(0);
    var alloc_size: u64 = 0;

    fn createBuffer(_: vk.VkDevice, info: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, out: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
        alloc_size = info.size;
        out.* = 1;
        return vk.VK_SUCCESS;
    }

    fn destroyBuffer(_: vk.VkDevice, _: vk.VkBuffer, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}

    fn getBufferMemoryRequirements(_: vk.VkDevice, _: vk.VkBuffer, req: *vk.VkMemoryRequirements) callconv(vk.VKAPI_CALL) void {
        req.* = .{ .size = alloc_size, .alignment = 16, .memoryTypeBits = 1 };
    }

    fn allocateMemory(_: vk.VkDevice, _: *const vk.VkMemoryAllocateInfo, _: ?*const anyopaque, out: *vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = 1;
        return vk.VK_SUCCESS;
    }

    fn freeMemory(_: vk.VkDevice, _: vk.VkDeviceMemory, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}

    fn bindBufferMemory(_: vk.VkDevice, _: vk.VkBuffer, _: vk.VkDeviceMemory, _: vk.VkDeviceSize) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }

    fn mapMemory(_: vk.VkDevice, _: vk.VkDeviceMemory, _: vk.VkDeviceSize, _: vk.VkDeviceSize, _: u32, out: *?*anyopaque) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = @ptrCast(&storage);
        return vk.VK_SUCCESS;
    }

    fn unmapMemory(_: vk.VkDevice, _: vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) void {}

    fn getBufferDeviceAddress(_: vk.VkDevice, _: *const vk.VkBufferDeviceAddressInfo) callconv(vk.VKAPI_CALL) vk.VkDeviceAddress {
        return 0x10000;
    }

    fn deviceWaitIdle(_: vk.VkDevice) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }

    fn waitSemaphores(_: vk.VkDevice, _: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }

    fn initCtx(a: std.mem.Allocator) gpu.Context {
        var ctx = gpu.Context{
            .a = a,
            .loader = undefined,
            .instance = @ptrFromInt(1),
            .inst = undefined,
            .phys = @ptrFromInt(1),
            .device = @ptrFromInt(1),
            .dev = undefined,
            .compute_queue = @ptrFromInt(1),
            .timeline_sem = vk.VK_NULL_HANDLE,
            .tick = 0,
            .waited_tick = 0,
            .uncertain_submission = false,
            .staging_buf = null,
            .dma_buffers = .empty,
            .device_bytes_allocated = 0,
            .non_coherent_atom_size = 64,
            .requested_context = 0,
            .last_memory_failure = null,
            .caps = .{
                .is_uma = true,
                .has_ext_host_mem = false,
                .has_memory_budget = false,
                .max_alloc_bytes = storage.len,
            },
            .mem_props = .{ .memoryTypeCount = 1 },
        };
        ctx.mem_props.memoryTypes[0].propertyFlags = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
            vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        ctx.dev.createBuffer = createBuffer;
        ctx.dev.destroyBuffer = destroyBuffer;
        ctx.dev.getBufferMemoryRequirements = getBufferMemoryRequirements;
        ctx.dev.allocateMemory = allocateMemory;
        ctx.dev.freeMemory = freeMemory;
        ctx.dev.bindBufferMemory = bindBufferMemory;
        ctx.dev.mapMemory = mapMemory;
        ctx.dev.unmapMemory = unmapMemory;
        ctx.dev.getBufferDeviceAddress = getBufferDeviceAddress;
        ctx.dev.deviceWaitIdle = deviceWaitIdle;
        ctx.dev.waitSemaphores = waitSemaphores;
        return ctx;
    }
};

test "vktf pack cache refuses non-monotonic entry offsets across mapped and streaming loaders" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "nonmono.vktf" });
    defer a.free(path);

    const buf = try a.alloc(u8, 3 * page_size);
    defer a.free(buf);
    @memset(buf, 0);

    const fp: u64 = 0x55AA1234;
    const hdr = FileHeader{
        .fingerprint = fp,
        .num_entries = 2,
        .data_offset = page_size,
        .data_bytes = 2 * page_size,
        .total_file_bytes = 3 * page_size,
    };
    @memcpy(buf[0..@sizeOf(FileHeader)], std.mem.asBytes(&hdr));

    var e0 = TensorEntry{ .data_off = page_size, .byte_len = 256, .n = 1, .k = 256 };
    @memcpy(e0.name[0..2], "w1");
    var e1 = TensorEntry{ .data_off = 0, .byte_len = 0, .n = 1, .k = 256 };
    @memcpy(e1.name[0..2], "w0");
    @memcpy(buf[@sizeOf(FileHeader)..][0..@sizeOf(TensorEntry)], std.mem.asBytes(&e0));
    @memcpy(buf[@sizeOf(FileHeader) + @sizeOf(TensorEntry) ..][0..@sizeOf(TensorEntry)], std.mem.asBytes(&e1));

    try std.testing.expectError(error.InvalidEntry, validateMapped(buf, fp));

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "nonmono.vktf", .data = buf });
    var ctx = MockVk.initCtx(a);
    try std.testing.expect((try PackCache.tryLoadPathStreaming(a, &ctx, path, fp)) == null);
    try std.testing.expect((try PackCache.tryLoadPathChecked(a, &ctx, path, fp, true)) == null);
}

test "vktf pack cache duplicate entry names do not leak keys across mapped and streaming loaders" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "dup.vktf" });
    defer a.free(path);

    var w = Writer.init(a);
    defer w.deinit();
    var t0: [kpack.QK4_TILE_BYTES]u8 = @splat(0x11);
    var t1: [kpack.QK4_TILE_BYTES * 2]u8 = @splat(0x22);
    var t2: [kpack.QK4_TILE_BYTES]u8 = @splat(0x33);
    try w.addBytes("layers.0.q_proj", 1, 256, FORMAT_QK4_256, &t0);
    try w.addBytes("layers.0.q_proj", 2, 256, FORMAT_QK4_256, &t1);
    try w.addBytes("layers.0.k_proj", 3, 256, FORMAT_QK4_256, &t2);
    const fp: u64 = 0xCAFEBABE;
    try w.saveToPath(path, fp);

    var ctx = MockVk.initCtx(a);
    var streamed = (try PackCache.tryLoadPathStreaming(a, &ctx, path, fp)).?;
    defer streamed.deinit();
    try std.testing.expectEqual(@as(usize, 2), streamed.count());
    try std.testing.expectEqual(@as(u32, 2), streamed.get("layers.0.q_proj").?.n);
    try std.testing.expectEqual(@as(u32, 3), streamed.get("layers.0.k_proj").?.n);

    var checked = (try PackCache.tryLoadPathChecked(a, &ctx, path, fp, true)).?;
    defer checked.deinit();
    try std.testing.expectEqual(@as(usize, 2), checked.count());
    try std.testing.expectEqual(@as(u32, 2), checked.get("layers.0.q_proj").?.n);
    try std.testing.expectEqual(@as(u32, 3), checked.get("layers.0.k_proj").?.n);

    for ([_]bool{ false, true }) |use_mapped| {
        var null_injections: usize = 0;
        var oom_injections: usize = 0;
        var succeeded = false;
        var fail_idx: usize = 0;
        while (fail_idx < 64) : (fail_idx += 1) {
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            const loaded_opt = if (use_mapped)
                PackCache.tryLoadPathChecked(fa.allocator(), &ctx, path, fp, true)
            else
                PackCache.tryLoadPathStreaming(fa.allocator(), &ctx, path, fp);
            const loaded = loaded_opt catch |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expect(fa.has_induced_failure);
                oom_injections += 1;
                continue;
            };
            if (loaded == null) {
                try std.testing.expect(fa.has_induced_failure);
                null_injections += 1;
                continue;
            }
            var mut_c = loaded.?;
            defer mut_c.deinit();
            try std.testing.expect(!fa.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 2), mut_c.count());
            try std.testing.expectEqual(@as(u32, 2), mut_c.get("layers.0.q_proj").?.n);
            try std.testing.expectEqual(@as(u32, 3), mut_c.get("layers.0.k_proj").?.n);
            succeeded = true;
            break;
        }
        try std.testing.expect(succeeded);
        try std.testing.expect(null_injections > 0);
        try std.testing.expect(oom_injections >= 4);
    }
}

test "vktf StreamFile close is idempotent after explicit close and failed save rename" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const file_path = try std.fs.path.join(a, &.{ dir, "stream.bin" });
    defer a.free(file_path);

    var sf = try StreamFile.create(a, file_path);
    sf.close();
    sf.close();
    if (!owner.is_windows) {
        try std.testing.expectEqual(@as(c_int, -1), sf.fd);
    }

    var w = Writer.init(a);
    defer w.deinit();
    var tile: [kpack.QK4_TILE_BYTES]u8 = @splat(0x33);
    try w.addBytes("w0", 1, 256, FORMAT_QK4_256, &tile);
    try std.testing.expectError(error.CacheRenameFailed, w.saveToPath(dir, 1234));
}

test "pack cache security: getCacheDir refuses missing HOME/XDG instead of /tmp and uses 0700" {
    if (owner.is_windows) return error.SkipZigTest;
    const Env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const a = std.testing.allocator;
    const old_xdg = if (os.getEnv("XDG_CACHE_HOME")) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (old_xdg) |v| {
            _ = Env.setenv("XDG_CACHE_HOME", v.ptr, 1);
            a.free(v);
        } else {
            _ = Env.unsetenv("XDG_CACHE_HOME");
        }
    }
    const old_home = if (os.getEnv("HOME")) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (old_home) |v| {
            _ = Env.setenv("HOME", v.ptr, 1);
            a.free(v);
        } else {
            _ = Env.unsetenv("HOME");
        }
    }

    _ = Env.unsetenv("XDG_CACHE_HOME");
    _ = Env.unsetenv("HOME");
    try std.testing.expectError(error.NoHomeDir, os.getCacheDir(a));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(base);
    const zbase = try a.dupeSentinel(u8, base, 0);
    defer a.free(zbase);
    _ = Env.setenv("XDG_CACHE_HOME", zbase.ptr, 1);
    const cdir = try os.getCacheDir(a);
    defer a.free(cdir);
    const zcdir = try a.dupeSentinel(u8, cdir, 0);
    defer a.free(zcdir);
    try std.testing.expectEqual(@as(u32, 0o700), try testPathMode(zcdir));
}

test "pack cache security: StreamFile.create uses 0600 and refuses existing files or symlinks" {
    if (owner.is_windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);

    const target = try std.fs.path.join(a, &.{ dir, "target.txt" });
    defer a.free(target);
    try os.writeFile(a, target, "keep");
    const link = try std.fs.path.join(a, &.{ dir, "planted.tmp" });
    defer a.free(link);
    const ztarget = try a.dupeSentinel(u8, target, 0);
    defer a.free(ztarget);
    const zlink = try a.dupeSentinel(u8, link, 0);
    defer a.free(zlink);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(ztarget.ptr, zlink.ptr));
    try std.testing.expectError(error.CacheWriteFailed, StreamFile.create(a, link));
    const kept = try os.readFileAlloc(a, target);
    defer a.free(kept);
    try std.testing.expectEqualStrings("keep", kept);

    const fresh = try std.fs.path.join(a, &.{ dir, "fresh.tmp" });
    defer a.free(fresh);
    var sf = try StreamFile.create(a, fresh);
    sf.close();
    const zfresh = try a.dupeSentinel(u8, fresh, 0);
    defer a.free(zfresh);
    try std.testing.expectEqual(@as(u32, 0o600), try testPathMode(zfresh));
    try std.testing.expectError(error.CacheWriteFailed, StreamFile.create(a, fresh));
}

fn testPathMode(path: [:0]const u8) !u32 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true });
    if (fd < 0) return error.Unexpected;
    defer _ = std.c.close(fd);
    return (os.fdModeAndUid(fd) orelse return error.Unexpected).mode & 0o777;
}
