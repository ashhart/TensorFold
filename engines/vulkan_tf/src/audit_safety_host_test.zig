//! Host-only memory-safety, DMA lifetime, bounds, and cache-coherency tests for vulkan_tf.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const st = @import("safetensors.zig");
const faults = @import("exact_accel_faults.zig");
const Mock = faults.Mock;
const wio = @import("nemochonk_weights_io.zig");
const nc_cfg = @import("nemochonk_config.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_tekken = @import("nemochonk_tekken.zig");
const nc_serve = @import("nemochonk_serve.zig");
const drafter_propose = @import("drafter_propose.zig");
const inkling2 = @import("inkling2.zig");
const drafter = @import("drafter.zig");
const drafter_config = @import("drafter_config.zig");
const drafter_init = @import("drafter_init.zig");
const drafter_dispatch = @import("drafter_dispatch.zig");
const pcache = @import("pack_cache.zig");
const weights_layers = @import("weights_layers.zig");
const cfg_mod = @import("config.zig");
const paged_kv = @import("paged_kv.zig");

var fail_create_after: usize = std.math.maxInt(usize);
var pipe_creates: usize = 0;
var pipe_destroys: usize = 0;
var fail_pipe_after: usize = std.math.maxInt(usize);
var flush_calls: usize = 0;
var flush_bytes: u64 = 0;
var dispatch_calls: usize = 0;
var wait_fail_after_submits: usize = std.math.maxInt(usize);
var real_create_buf: ?*const fn (
    vk.VkDevice,
    *const vk.VkBufferCreateInfo,
    ?*const anyopaque,
    *vk.VkBuffer,
) callconv(vk.VKAPI_CALL) vk.VkResult = null;
var real_submit: ?*const fn (
    vk.VkQueue,
    u32,
    [*]const vk.VkSubmitInfo2,
    vk.VkFence,
) callconv(vk.VKAPI_CALL) vk.VkResult = null;

fn countingCreateBuf(
    dev: vk.VkDevice,
    info: *const vk.VkBufferCreateInfo,
    alloc: ?*const anyopaque,
    out: *vk.VkBuffer,
) callconv(vk.VKAPI_CALL) vk.VkResult {
    if (Mock.creates >= fail_create_after) return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return real_create_buf.?(dev, info, alloc, out);
}

fn countingSubmit(
    q: vk.VkQueue,
    cnt: u32,
    infos: [*]const vk.VkSubmitInfo2,
    fence: vk.VkFence,
) callconv(vk.VKAPI_CALL) vk.VkResult {
    const res = real_submit.?(q, cnt, infos, fence);
    if (Mock.submits >= wait_fail_after_submits) Mock.wait_fails = true;
    return res;
}

fn stubCreateShader(
    _: vk.VkDevice,
    _: *const vk.VkShaderModuleCreateInfo,
    _: ?*const anyopaque,
    out: *vk.VkShaderModule,
) callconv(vk.VKAPI_CALL) vk.VkResult {
    out.* = 1;
    return vk.VK_SUCCESS;
}

fn stubDestroyShader(_: vk.VkDevice, _: vk.VkShaderModule, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {}

fn stubCreatePipe(
    _: vk.VkDevice,
    _: vk.VkPipelineCache,
    _: u32,
    _: [*]const vk.VkComputePipelineCreateInfo,
    _: ?*const anyopaque,
    out: [*]vk.VkPipeline,
) callconv(vk.VKAPI_CALL) vk.VkResult {
    if (pipe_creates >= fail_pipe_after) return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
    pipe_creates += 1;
    out[0] = @intCast(1000 + pipe_creates);
    return vk.VK_SUCCESS;
}

fn stubDestroyPipe(_: vk.VkDevice, p: vk.VkPipeline, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
    if (p != vk.VK_NULL_HANDLE) {
        Mock.early_release = Mock.early_release or Mock.outstanding;
        pipe_destroys += 1;
    }
}

fn stubFlushRanges(
    _: vk.VkDevice,
    cnt: u32,
    ranges: [*]const vk.VkMappedMemoryRange,
) callconv(vk.VKAPI_CALL) vk.VkResult {
    for (ranges[0..cnt]) |r| {
        flush_calls += 1;
        flush_bytes += r.size;
    }
    return vk.VK_SUCCESS;
}

fn stubBindPipe(_: vk.VkCommandBuffer, _: i32, _: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {}
fn stubPushConst(_: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, _: *const anyopaque) callconv(vk.VKAPI_CALL) void {}
fn stubDispatch(_: vk.VkCommandBuffer, _: u32, _: u32, _: u32) callconv(vk.VKAPI_CALL) void {
    dispatch_calls += 1;
}
fn stubBindSparse(_: vk.VkQueue, _: u32, _: [*]const vk.VkBindSparseInfo, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
    return vk.VK_SUCCESS;
}
fn stubLegacyBarrier(
    _: vk.VkCommandBuffer,
    _: vk.VkPipelineStageFlags,
    _: vk.VkPipelineStageFlags,
    _: vk.VkDependencyFlags,
    _: u32,
    _: ?[*]const vk.VkMemoryBarrier,
    _: u32,
    _: ?*const anyopaque,
    _: u32,
    _: ?*const anyopaque,
) callconv(vk.VKAPI_CALL) void {}

fn initMockCtx(a: std.mem.Allocator, bytes: []u8) gpu.Context {
    var ctx = Mock.init(a, bytes);
    fail_create_after = std.math.maxInt(usize);
    pipe_creates = 0;
    pipe_destroys = 0;
    fail_pipe_after = std.math.maxInt(usize);
    flush_calls = 0;
    flush_bytes = 0;
    dispatch_calls = 0;
    wait_fail_after_submits = std.math.maxInt(usize);
    real_create_buf = ctx.dev.createBuffer;
    real_submit = ctx.dev.queueSubmit2;
    ctx.dev.createBuffer = countingCreateBuf;
    ctx.dev.queueSubmit2 = countingSubmit;
    ctx.dev.createShaderModule = stubCreateShader;
    ctx.dev.destroyShaderModule = stubDestroyShader;
    ctx.dev.createComputePipelines = stubCreatePipe;
    ctx.dev.destroyPipeline = stubDestroyPipe;
    ctx.dev.flushMappedMemoryRanges = stubFlushRanges;
    ctx.dev.invalidateMappedMemoryRanges = stubFlushRanges;
    ctx.dev.cmdBindPipeline = stubBindPipe;
    ctx.dev.cmdPushConstants = stubPushConst;
    ctx.dev.cmdDispatch = stubDispatch;
    ctx.dev.cmdPipelineBarrier = stubLegacyBarrier;
    ctx.dev.queueBindSparse = stubBindSparse;
    return ctx;
}

test "audit safety: nemochonk SlabArena frees GPU buffer on slabs append OOM" {
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(std.testing.allocator, &storage);
    defer Mock.cleanup(&ctx) catch {};

    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var arena = wio.SlabArena.init(failing.allocator(), &ctx);
    defer arena.deinit();

    try std.testing.expectError(error.OutOfMemory, arena.alloc(64));
    try std.testing.expectEqual(@as(usize, 1), Mock.creates);
    try std.testing.expectEqual(@as(usize, 1), Mock.destroys);
}

test "audit safety: nemochonk ShardMeta rejects malformed header and offsets without panic" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"a\":\"bad.safetensors\"}}",
    });

    // Overflowing header length (u64 max - 2) must return InvalidCheckpoint, not panic.
    var bad_hdr: [16]u8 = @splat(0);
    std.mem.writeInt(u64, bad_hdr[0..8], std.math.maxInt(u64) - 2, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.safetensors", .data = &bad_hdr });
    try std.testing.expectError(error.InvalidCheckpoint, wio.ShardMeta.open(a, dir));

    // Negative and non-integer data_offsets must return InvalidCheckpoint, not panic.
    const bad_jsons = [_][]const u8{
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[-4,4]}}",
        "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[\"bad\",4]}}",
    };
    for (bad_jsons) |hdr_json| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(a);
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr_json.len, .little);
        try bytes.appendSlice(a, &len_le);
        try bytes.appendSlice(a, hdr_json);
        try bytes.appendSlice(a, "12345678");
        try tmp.dir.writeFile(io, .{ .sub_path = "bad.safetensors", .data = bytes.items });
        try std.testing.expectError(error.InvalidCheckpoint, wio.ShardMeta.open(a, dir));
    }
}

test "audit safety: nemochonk StreamPlanner flushes non-coherent mapped GPU buffers" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const hdr_json = "{\"t\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
    var shard: std.ArrayList(u8) = .empty;
    defer shard.deinit(a);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_json.len, .little);
    try shard.appendSlice(a, &len_le);
    try shard.appendSlice(a, hdr_json);
    try shard.appendSlice(a, "ABCDEFGH");
    try tmp.dir.writeFile(io, .{ .sub_path = "s.safetensors", .data = shard.items });
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"t\":\"s.safetensors\"}}",
    });

    var storage: [256]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    var meta = try wio.ShardMeta.open(a, dir);
    defer meta.deinit();
    var arena = wio.SlabArena.init(a, &ctx);
    defer arena.deinit();
    var pl = wio.StreamPlanner{ .a = a, .ctx = &ctx, .arena = &arena, .meta = &meta };
    defer pl.deinit();

    var dst_mem: [64]u8 = @splat(0);
    const dst = gpu.Buffer{ .handle = 77, .memory = 88, .ptr = &dst_mem, .len = dst_mem.len, .coherent = false };
    try pl.scheduleToBuf("t", 8, dst, 0);
    try pl.executeStreaming();
    try std.testing.expectEqualStrings("ABCDEFGH", dst_mem[0..8]);
    try std.testing.expect(flush_calls >= 1);
}

test "audit safety: nemochonk Pipelines refuse a device with no matrix capabilities before creating any" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};
    try std.testing.expectError(error.Unsupported, nc_state.Pipelines.init(a, &ctx));
    try std.testing.expectEqual(@as(usize, 0), pipe_creates);
    ctx.caps.has_wmma_fp16_f32 = true;
    fail_pipe_after = 0;
    try std.testing.expectError(error.PipelineFailed, nc_state.Pipelines.init(a, &ctx));
    ctx = initMockCtx(a, &storage);
    ctx.caps.has_wmma_bf16_f32 = true;
    fail_pipe_after = 0;
    try std.testing.expectError(error.PipelineFailed, nc_state.Pipelines.init(a, &ctx));
}

test "audit safety: nemochonk State, Scratch, Pipelines, and PrefixSnapshot free partial state on failure" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    // Pipelines.init failure on pipeline #3 must destroy pipelines #1 and #2.
    ctx.caps.has_wmma_bf16_f32 = true;
    fail_pipe_after = 2;
    try std.testing.expectError(error.PipelineFailed, nc_state.Pipelines.init(a, &ctx));
    try std.testing.expectEqual(@as(usize, 2), pipe_creates);
    try std.testing.expectEqual(@as(usize, 2), pipe_destroys);

    // State.init failure mid-GdpState must free earlier buffers in the same iteration.
    var c = nc_cfg.Config{};
    c.num_gdp = 1;
    c.num_dsa = 1;
    ctx = initMockCtx(a, &storage);
    fail_create_after = 3;
    try std.testing.expectError(error.OutOfDeviceMemory, nc_state.State.init(a, &ctx, c, 16, false));
    try std.testing.expectEqual(@as(usize, 3), Mock.creates);
    try std.testing.expectEqual(@as(usize, 3), Mock.destroys);

    // Scratch.init failure on buffer #5 must free buffers #1..#4.
    ctx = initMockCtx(a, &storage);
    fail_create_after = 4;
    try std.testing.expectError(error.OutOfDeviceMemory, nc_state.Scratch.init(&ctx, &c, 16, 16));
    try std.testing.expectEqual(@as(usize, 4), Mock.creates);
    try std.testing.expectEqual(@as(usize, 4), Mock.destroys);

    // PrefixSnapshot.save OOM at every allocation point must clean up with zero leaks.
    var st_ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&st_ctx) catch {};
    var dummy_buf: [64]u8 = @splat(0);
    const host_b = gpu.Buffer{ .handle = 50, .ptr = &dummy_buf, .len = 64, .host_cached = true, .coherent = true };
    var gdp_arr = [_]nc_state.GdpState{.{ .S = host_b, .conv = host_b, .log_g = host_b, .log_k = host_b, .log_u = host_b, .log_x = host_b }};
    var dsa_arr = [_]nc_state.DsaState{.{ .kv = host_b, .ix = host_b }};
    var small_c = nc_cfg.Config{};
    small_c.hidden = 4;
    small_c.num_gdp = 1;
    small_c.num_dsa = 1;
    const state = nc_state.State{ .a = a, .ctx = &st_ctx, .c = small_c, .max_ctx = 16, .gdp = &gdp_arr, .dsa = &dsa_arr, .pos = 0, .mtp_pos = 0 };
    const Runner = struct {
        ctx_ptr: *gpu.Context,
        st_ptr: *const nc_state.State,
        hb: gpu.Buffer,
        fn run(alloc: std.mem.Allocator, self: @This()) !void {
            var snap = try nc_state.PrefixSnapshot.save(alloc, self.ctx_ptr, self.st_ptr, &.{ 1, 2 }, self.hb, 0, 7);
            snap.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, Runner.run, .{Runner{ .ctx_ptr = &st_ctx, .st_ptr = &state, .hb = host_b }});
}

test "audit safety: nemochonk Tekken handles duplicate rank and num_special > vocab" {
    const a = std.testing.allocator;
    const dup_json =
        \\{"config":{"default_num_special_tokens":4,"default_vocab_size":5},
        \\"special_tokens":[],
        \\"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":0,"token_bytes":"Yg=="}]}
    ;
    var tk = try nc_tekken.Tekken.parse(a, dup_json);
    defer tk.deinit();

    // vocab < num_special must not underflow the raw-byte range loop.
    const sl = try tk.buildAsciiShortlistAlloc(a, 2, 2);
    defer a.free(sl);
    try std.testing.expectEqual(@as(usize, 2), sl.len);
}

test "audit safety: inkling2 savePrefixSnapshot defers snapshot frees while DMA is in flight" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    var m: inkling2.Inkling2Model = undefined;
    m.ctx = &ctx;
    m.pos = 4;
    m.local_ring = 64;
    m.global_ring = 64;
    m.global_pages = null;
    m.dspark_drafter = null;
    m.pending_dspark_commit = null;
    m.conv_hist_buf = .{ .handle = 1, .len = 64 };
    for (&m.visit_k_buf, 0..) |*b, i| b.* = .{ .handle = @intCast(200 + i), .len = 1 << 20 };
    for (&m.visit_v_buf, 0..) |*b, i| b.* = .{ .handle = @intCast(300 + i), .len = 1 << 20 };
    m.visit_k_off = @splat(0);
    m.visit_v_off = @splat(0);

    Mock.wait_fails = true;
    try std.testing.expectError(error.GpuTimeout, m.savePrefixSnapshot(a, &.{ 1, 2, 3, 4 }));
    try std.testing.expect(!Mock.early_release);
    try std.testing.expectEqual(@as(usize, 0), Mock.destroys);

    Mock.wait_fails = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 18), Mock.destroys);
}

test "audit safety: DFlashDrafter packQ4ToQk4Gpu defers temporary buffers on waitIdle failure" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    var d: drafter.DFlashDrafter = undefined;
    d.a = a;
    d.ctx = &ctx;
    d.bufs = .empty;
    defer {
        Mock.wait_fails = false;
        ctx.waitIdle() catch {};
        for (d.bufs.items) |b| ctx.freeBuffer(b);
        d.bufs.deinit(a);
    }

    var raw: [512]u8 = @splat(0);
    const t_w = st.Tensor{ .bytes = &raw, .dtype = .u32, .shape = .{ 32, 8, 0, 0, 0, 0 }, .rank = 2 };
    const t_s = st.Tensor{ .bytes = raw[0..64], .dtype = .bf16, .shape = .{ 32, 1, 0, 0, 0, 0 }, .rank = 2 };
    const t_b = st.Tensor{ .bytes = raw[0..64], .dtype = .bf16, .shape = .{ 32, 1, 0, 0, 0, 0 }, .rank = 2 };

    // Uploads use 3 submits; fail waitIdle on submit #4 (the pack compute dispatch).
    wait_fail_after_submits = 4;
    try std.testing.expectError(error.GpuTimeout, drafter_init.packQ4ToQk4Gpu(&d, t_w, t_s, t_b, 32, 64, 64, true));
    try std.testing.expect(!Mock.early_release);
}

test "audit safety: DFlashConfig rejects block_size 1 and dispatchTargetHeadSlice skips zero rows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"sliding_window\":1,\"block_size\":1}" });
    try std.testing.expectError(error.InvalidConfig, drafter_config.DFlashConfig.load(a, dir));

    var storage: [256]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};
    var target: drafter.Model = undefined;
    target.w.lm_head = .{ .kind = .qk4, .w = .{ .gpu_addr = 4096 }, .n = 64, .k = 64 };
    var d: drafter.DFlashDrafter = undefined;
    d.ctx = &ctx;
    d.target = &target;
    d.p_gemv_qk4 = .{ .handle = 1 };
    var enc = gpu.Encoder{ .ctx = &ctx, .cmd = @ptrFromInt(100) };
    _ = drafter_dispatch.dispatchTargetHeadSlice(&d, &enc, .{ .gpu_addr = 8192 }, .{ .gpu_addr = 12288 }, 0, 0, 64, false);
    try std.testing.expectEqual(@as(usize, 0), dispatch_calls);
}

test "audit safety: DFlashDrafter edgeScore bounds-checks selector_rank > 256" {
    var d: drafter.DFlashDrafter = undefined;
    d.c = .{ .selector_rank = 512, .block_size = 32 };
    var cb_mem: [2048]u16 = @splat(0x3F80);
    d.pred_codebook = &cb_mem;
    d.succ_codebook = &cb_mem;
    d.cand_proj = @splat(1.0);
    try std.testing.expectEqual(@as(f64, 0.0), d.edgeScore(0, 1, 16));
}

test "audit safety: PackCache tryLoadPathStreaming flushes non-coherent host-cached slabs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const path = try std.fs.path.join(a, &.{ dir, "noncoh.vktf" });
    defer a.free(path);

    const page_size: usize = 4096;
    const total_len: usize = 2 * page_size;
    const file_buf = try a.alloc(u8, total_len);
    defer a.free(file_buf);
    @memset(file_buf, 0);

    const hdr: *pcache.FileHeader = @ptrCast(@alignCast(file_buf.ptr));
    hdr.* = .{
        .fingerprint = 0x123456789ABCDEF0,
        .num_entries = 1,
        .data_offset = page_size,
        .data_bytes = page_size,
        .total_file_bytes = total_len,
    };
    const ent: *pcache.TensorEntry = @ptrCast(@alignCast(file_buf.ptr + @sizeOf(pcache.FileHeader)));
    ent.* = .{ .data_off = 0, .byte_len = 256, .n = 32, .k = 64 };
    @memcpy(ent.name[0..2], "w0");
    @memset(file_buf[page_size .. page_size + 256], 0xAB);
    try tmp.dir.writeFile(io, .{ .sub_path = "noncoh.vktf", .data = file_buf });

    var storage: [8192]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};
    ctx.caps.is_uma = true;
    ctx.mem_props.memoryTypeCount = 1;
    ctx.mem_props.memoryTypes[0].propertyFlags = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    var loaded = (try pcache.PackCache.tryLoadPathStreaming(a, &ctx, path, hdr.fingerprint)).?;
    defer loaded.deinit();
    try std.testing.expect(flush_calls >= 1);
}

test "audit safety: loadShortConvLayer refuses zero-dim and undersized conv.conv.weight" {
    const a = std.testing.allocator;
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    const c = cfg_mod.ModelConfig{
        .hidden_size = 16,
        .intermediate_size = 32,
        .num_layers = 1,
        .vocab_size = 8,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 8,
        .rms_eps = 1e-6,
        .rope_dims = 8,
        .rope_theta = 1e4,
        .conv_l_cache = 3,
    };
    try ck.tensors.put(a, "m.layers.0.conv.conv.weight", .{
        .bytes = &.{},
        .dtype = .bf16,
        .shape = .{ 3, 0, 16, 0, 0, 0 },
        .rank = 3,
    });
    try std.testing.expectError(error.ShapeMismatch, weights_layers.loadShortConvLayer(undefined, undefined, &ck, "m.", 0, c));
}

test "audit safety: paged_kv prepareWrite tracks DMA operands on uncertain commit" {
    const a = std.testing.allocator;
    var storage: [4096]u8 = @splat(0);
    var ctx = initMockCtx(a, &storage);
    defer Mock.cleanup(&ctx) catch {};

    var bufs = [_]gpu.Buffer{.{ .handle = 42, .len = 1 << 20 }};
    var pool = paged_kv.Pool{
        .a = a,
        .ctx = &ctx,
        .buffers = &bufs,
        .stripes = 1,
        .stripe_bytes = 64 * 128,
        .virtual_pages = 64,
        .memory_types = 1,
        .active = try a.alloc(u32, 1),
    };
    defer {
        pool.slabs.deinit(a);
        pool.free.deinit(a);
        pool.refs.deinit(a);
        a.free(pool.active);
    }
    pool.active[0] = 0;
    try pool.slabs.append(a, .{ .handle = 99, .len = 1 << 20 });
    try pool.free.append(a, 1);
    try pool.refs.appendSlice(a, &.{ 2, 0 });

    Mock.submit_fails = true;
    Mock.submit_uncertain = true;
    try std.testing.expectError(error.SubmitFailed, pool.prepareWrite(1, 2));
    try std.testing.expectEqual(@as(usize, 2), ctx.dma_buffers.items.len);
}

test "audit safety: drafter loadCodebookBf16 converts f32/f16 and rejects unsupported dtype or short bytes" {
    const a = std.testing.allocator;
    const f32_vals = [_]f32{ 1.0, -2.0 };
    const t_f32 = st.Tensor{
        .bytes = std.mem.sliceAsBytes(&f32_vals),
        .dtype = .f32,
        .shape = .{ 2, 0, 0, 0, 0, 0 },
        .rank = 1,
    };
    const bf = try drafter_propose.loadCodebookBf16(a, t_f32);
    defer a.free(bf);
    try std.testing.expectEqual(@as(u16, 0x3F80), bf[0]);
    try std.testing.expectEqual(@as(u16, 0xC000), bf[1]);

    const bad_dtype = st.Tensor{ .bytes = "abcd", .dtype = .u8, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 };
    try std.testing.expectError(error.UnsupportedDType, drafter_propose.loadCodebookBf16(a, bad_dtype));
    const bad_len = st.Tensor{ .bytes = "ab", .dtype = .bf16, .shape = .{ 4, 0, 0, 0, 0, 0 }, .rank = 1 };
    try std.testing.expectError(error.InvalidConfig, drafter_propose.loadCodebookBf16(a, bad_len));
}

test "audit safety: nemochonk serve body slicing ignores overflowing Content-Length and flushToolCalls frees on OOM" {
    const a = std.testing.allocator;
    const req = "POST /v1/chat/completions HTTP/1.1\r\n\r\n{\"a\":1}";
    const body = nc_serve.sliceHttpBody(req, 38, std.math.maxInt(usize));
    try std.testing.expectEqualStrings("{\"a\":1}", body);

    const payload = "[TOOL_CALLS]ping[ARGS]{\"x\":1}";
    var fail_at: usize = 0;
    while (fail_at < 12) : (fail_at += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_at });
        var ctx = nc_serve.NcEmitCtx{
            .a = fa.allocator(),
            .sock = undefined,
            .tok = undefined,
            .model_name = "m",
            .is_chat = true,
            .stream = false,
            .stops = .{},
        };
        defer ctx.deinit();
        ctx.tool_buf.appendSlice(fa.allocator(), payload) catch continue;
        ctx.flushToolCalls();
    }
}
