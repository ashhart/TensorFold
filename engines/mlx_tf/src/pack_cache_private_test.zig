//! Host regression tests for saving pure-QK4 `.mlxtf` caches with GPU-only private buffers.
const std = @import("std");
const cfg_mod = @import("config.zig");
const mtl = @import("metal4.zig");
const pcache = @import("pack_cache.zig");
const pcv = @import("pack_cache_validate.zig");
const w_mod = @import("weights.zig");

const FakeReadbackCtx = struct {
    a: std.mem.Allocator,
    priv_ids: [2]@import("objc.zig").Id,
    priv_data: [2][]const u8,
    max_chunk: usize = 4096,
    alloc_count: usize = 0,
    free_count: usize = 0,
    blit_calls: usize = 0,
    blit_bytes: usize = 0,

    pub fn allocBuffer(self: *@This(), byte_len: usize) !mtl.Buffer {
        const cap = @min(byte_len, self.max_chunk);
        const mem = try self.a.alloc(u8, cap);
        self.alloc_count += 1;
        return .{ .id = @ptrCast(mem.ptr), .gpu_addr = 0x1000, .ptr = mem.ptr, .len = cap, .is_private = false };
    }

    pub fn freeBuffer(self: *@This(), buf: mtl.Buffer) void {
        self.a.free(buf.ptr[0..buf.len]);
        self.free_count += 1;
    }

    pub fn blitCopySync(self: *@This(), src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, byte_len: usize) void {
        std.debug.assert(src.is_private);
        std.debug.assert(@intFromPtr(src.ptr) == 16);
        std.debug.assert(!dst.is_private);
        std.debug.assert(@intFromPtr(dst.ptr) > 16);
        for (self.priv_ids, self.priv_data) |id, data| {
            if (id == src.id) {
                @memcpy(dst.ptr[dst_off..][0..byte_len], data[src_off..][0..byte_len]);
                self.blit_calls += 1;
                self.blit_bytes += byte_len;
                return;
            }
        }
        unreachable;
    }
};

fn makePureQk4Config() cfg_mod.ModelConfig {
    var c = cfg_mod.ModelConfig{
        .arch = .qwen35_hybrid,
        .hidden_size = 64,
        .intermediate_size = 32,
        .num_layers = 1,
        .vocab_size = 32,
        .num_heads = 1,
        .num_kv_heads = 1,
        .head_dim = 64,
        .rms_eps = 1e-5,
        .rope_dims = 64,
        .rope_theta = 1e4,
        .quant_format = .affine,
        .bits = 4,
        .group_size = 64,
    };
    c.layer_kinds[0] = .full;
    c.layer_is_moe[0] = false;
    return c;
}

test "pack cache: pure-QK4 save reads back private buffers without sentinel 16 reads or dropped buffers" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const dst_path = try std.fs.path.join(a, &.{ dir, "pure_qk4_private.mlxtf" });
    defer a.free(dst_path);

    const shared_mem = try a.alloc(u8, 4096);
    defer a.free(shared_mem);
    for (shared_mem, 0..) |*byte, i| byte.* = @truncate(0x10 +% i);

    const priv_small_gpu = try a.alloc(u8, 512);
    defer a.free(priv_small_gpu);
    for (priv_small_gpu, 0..) |*byte, i| byte.* = @truncate(0xA0 ^ i);

    const priv_layer_gpu = try a.alloc(u8, 12288);
    defer a.free(priv_layer_gpu);
    for (priv_layer_gpu, 0..) |*byte, i| byte.* = @truncate(0x55 ^ (i *% 3));

    var id_tags: [3]u8 = .{ 1, 2, 3 };
    const shared_buf = mtl.Buffer{
        .id = @ptrCast(&id_tags[0]),
        .gpu_addr = 0x10000,
        .ptr = shared_mem.ptr,
        .len = shared_mem.len,
        .is_private = false,
    };
    const priv_small = mtl.Buffer{
        .id = @ptrCast(&id_tags[1]),
        .gpu_addr = 0x20000,
        .ptr = @ptrFromInt(16),
        .len = priv_small_gpu.len,
        .is_private = true,
    };
    const priv_layer = mtl.Buffer{
        .id = @ptrCast(&id_tags[2]),
        .gpu_addr = 0x30000,
        .ptr = @ptrFromInt(16),
        .len = priv_layer_gpu.len,
        .is_private = true,
    };

    const c = makePureQk4Config();
    const layers = try a.alloc(w_mod.LayerWeights, 1);
    defer a.free(layers);
    layers[0] = .{
        .kind = .full,
        .input_norm = priv_small.view(128),
        .post_attn_norm = priv_small.view(256),
        .gate_up = .{ .qk4 = .{ .ref = priv_layer.view(4608), .n = 32, .k = 64 } },
        .down_proj = .{ .qk4 = .{ .ref = priv_layer.view(6912), .n = 32, .k = 64 } },
        .full = .{
            .qkv_proj = .{ .qk4 = .{ .ref = priv_layer.view(0), .n = 32, .k = 64 } },
            .o_proj = .{ .qk4 = .{ .ref = priv_layer.view(2304), .n = 32, .k = 64 } },
            .q_norm = priv_small.view(0),
            .k_norm = priv_small.view(0),
        },
    };

    var w = w_mod.ModelWeights{
        .a = a,
        .embed = .{
            .codes = shared_buf.view(0),
            .scales = shared_buf.view(128),
            .biases = shared_buf.view(256),
            .bits = 4,
            .gs = 64,
            .sb_dtype = .bf16,
        },
        .final_norm = priv_small.view(0),
        .lm_head = .{ .qk4 = .{ .ref = shared_buf.view(512), .n = 32, .k = 64 } },
        .layers = layers,
    };
    defer w.buffers.deinit(a);
    try w.buffers.appendSlice(a, &.{ shared_buf, priv_small, priv_layer });
    try std.testing.expect(w.isPureQk4(c));

    var ctx = FakeReadbackCtx{
        .a = a,
        .priv_ids = .{ priv_small.id, priv_layer.id },
        .priv_data = .{ priv_small_gpu, priv_layer_gpu },
    };
    const test_hash: u64 = 0x51A7E123456789AB;
    try pcache.saveToPath(a, &ctx, c, test_hash, dst_path, &w);

    try std.testing.expectEqual(@as(usize, 1), ctx.alloc_count);
    try std.testing.expectEqual(@as(usize, 1), ctx.free_count);
    try std.testing.expectEqual(@as(usize, 4), ctx.blit_calls);
    try std.testing.expectEqual(priv_small.len + priv_layer.len, ctx.blit_bytes);

    const saved = try std.Io.Dir.cwd().readFileAlloc(io, dst_path, a, .limited(256 * 1024));
    defer a.free(saved);
    const validated = try pcv.validateMappedCache(saved, test_hash, @backingInt(c.arch), c.num_layers, false);
    try std.testing.expectEqual(@as(usize, 3), validated.buf_descs.len);

    const expected = [_][]const u8{ shared_mem, priv_small_gpu, priv_layer_gpu };
    for (validated.buf_descs, expected) |bd, want| {
        const foff: usize = @intCast(bd.file_off);
        const blen: usize = @intCast(bd.byte_len);
        try std.testing.expectEqualSlices(u8, want, saved[foff..][0..want.len]);
        for (saved[foff + want.len .. foff + blen]) |pad| try std.testing.expectEqual(@as(u8, 0), pad);
    }

    // A non-private buffer carrying sentinel address 16 must fail cleanly without passing it to write().
    w.buffers.items[1].is_private = false;
    const bad_path = try std.fs.path.join(a, &.{ dir, "bad_sentinel.mlxtf" });
    defer a.free(bad_path);
    try std.testing.expectError(error.InvalidCache, pcache.saveToPath(a, &ctx, c, test_hash, bad_path, &w));
}
