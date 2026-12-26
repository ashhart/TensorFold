//! Host and Metal unit tests for GLM-5.4 (glm_loop).
const std = @import("std");
const posix = std.posix;
const mtl = @import("metal");
const gl = @import("glm_loop");
const metallib_mod = @import("glm_loop_metallib");
const auth = @import("sys").rank_auth;

test {
    _ = gl;
    _ = @import("test_gpu.zig");
}

test "glm_loop: metallib pipelines compile and dispatch bounds checks refuse zero dims" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();

    const queue = try device.queue();
    defer queue.deinit();
    const buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeEmbed(enc, buf, .{ .buf = buf }, buf, 0, 32, 64));
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeRms(enc, buf, .{ .buf = buf }, buf, 1, 0, 1e-5));
    try std.testing.expectError(error.InvalidDispatchDims, k.encodeMoeRoute(enc, buf, .{ .buf = buf }, buf, buf, 1, 0, 1, 1.0));
    try std.testing.expectError(error.BufferOutOfBounds, k.encodeEmbed(enc, buf, .{ .buf = buf }, buf, 1, 1024, 1024));
    enc.end();
}

test "glm_loop: vision smartResize enforces patch*merge divisibility and token cap" {
    const vc: gl.config.VisionConfig = .{};
    const sz = try gl.vision.smartResize(vc, 448, 448, 256);
    try std.testing.expectEqual(@as(u32, 448), sz[0]);
    try std.testing.expectEqual(@as(u32, 448), sz[1]);
    const big = try gl.vision.smartResize(vc, 4096, 2048, 512);
    try std.testing.expect((big[0] % 28) == 0 and (big[1] % 28) == 0);
    try std.testing.expect((big[0] / 28) * (big[1] / 28) <= 512);
}

test "glm_loop expert_cache: LRU evicts oldest unpinned slot without clobbering same-batch hits" {
    const t = std.testing;
    var lru = try gl.expert_cache.LruTable.init(t.allocator, 4, 2);
    defer lru.deinit();

    var slots: [4]u32 = undefined;
    var misses: [4]gl.expert_cache.LruTable.Miss = undefined;
    const m1 = try lru.prepareBatch(3, &.{ 0, 1, 2, 3 }, &slots, &misses);
    try t.expectEqual(@as(usize, 4), m1);
    try t.expectEqual(@as(u64, 0), lru.hits);
    try t.expectEqual(@as(u64, 4), lru.misses);

    const m2 = try lru.prepareBatch(3, &.{ 0, 3, 4, 5 }, &slots, &misses);
    try t.expectEqual(@as(usize, 2), m2);
    try t.expectEqual(@as(u64, 2), lru.hits);
    try t.expectEqual(@as(u64, 6), lru.misses);
    try t.expect(lru.map[3 * gl.config.max_experts + 0] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 3] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 4] >= 0);
    try t.expect(lru.map[3 * gl.config.max_experts + 5] >= 0);
    try t.expectEqual(@as(i32, -1), lru.map[3 * gl.config.max_experts + 1]);
    try t.expectEqual(@as(i32, -1), lru.map[3 * gl.config.max_experts + 2]);
}

test "glm_loop: encodeRmsStrided refuses invalid stride and shardNumber partitions deterministically" {
    const t = std.testing;
    try t.expectEqual(@as(?u32, 1), gl.shards.shardNumber("model-00001-of-00282.safetensors"));
    try t.expectEqual(@as(?u32, 274), gl.shards.shardNumber("/dir/model-00274-of-00282.safetensors"));
    try t.expectEqual(@as(?u32, null), gl.shards.shardNumber("model.safetensors"));
    try t.expect(!gl.shards.isRank0EpShard("model-00001-of-00282.safetensors"));
    try t.expect(!gl.shards.isRank0EpShard("model-00002-of-00282.safetensors"));
    try t.expect(gl.shards.isRank0EpShard("model-00004-of-00282.safetensors"));
    try t.expect(gl.shards.isRank0EpShard("model-00005-of-00282.safetensors"));

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const lib = try mtl.Library.fromBytes(device, metallib_mod.bytes);
    defer lib.deinit();
    var k = try gl.kernels.Kernels.init(device, lib);
    defer k.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const buf = try device.buffer(256, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const cb = queue.commandBufferUnretained();
    const enc = cb.compute(.serial);
    try t.expectError(error.InvalidDispatchDims, k.encodeRmsStrided(enc, buf, 0, .{ .buf = buf }, buf, 0, 1, 32, 16, 32, 1e-5));
    try t.expectError(error.BufferOutOfBounds, k.encodeRmsStrided(enc, buf, 0, .{ .buf = buf }, buf, 0, 4, 64, 64, 128, 1e-5));
    enc.end();
}

test "glm_loop config: refuses u32 wraparound, bad bounds, excess eos, and zero vision divisors" {
    const t = std.testing;
    const cases = [_][]const u8{
        // u32 wraparound: 4294967295 + 2 + 3 wraps to 4 == num_hidden_layers
        \\{"model_type":"glm_loop_text","num_hidden_layers":4,"loop_prelude_layers":4294967295,"loop_layers":2,"loop_coda_layers":3,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":4,"qk_rope_head_dim":8,"v_head_dim":4,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}}
        ,
        // nope > 256 exceeds qs[8][256]
        \\{"model_type":"glm_loop_text","num_hidden_layers":4,"loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":512,"qk_rope_head_dim":8,"v_head_dim":4,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}}
        ,
        // topk > 16
        \\{"model_type":"glm_loop_text","num_hidden_layers":4,"loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":4,"qk_rope_head_dim":8,"v_head_dim":4,"n_routed_experts":32,"num_experts_per_tok":20,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}}
        ,
        // eos_token_id > 4 entries
        \\{"model_type":"glm_loop_text","eos_token_id":[1,2,3,4,5],"num_hidden_layers":4,"loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":4,"qk_rope_head_dim":8,"v_head_dim":4,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}}
        ,
        // heads * v_dim overflow
        \\{"model_type":"glm_loop_text","num_hidden_layers":4,"loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":100000,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":4,"qk_rope_head_dim":8,"v_head_dim":100000,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}}
        ,
        // zero vision patch_size
        \\{"model_type":"glm_loop","text_config":{"num_hidden_layers":4,"loop_prelude_layers":1,"loop_layers":2,"loop_coda_layers":1,"loop_cycles":2,"hidden_size":32,"intermediate_size":64,"moe_intermediate_size":16,"vocab_size":64,"num_attention_heads":4,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":4,"qk_rope_head_dim":8,"v_head_dim":4,"n_routed_experts":4,"num_experts_per_tok":2,"first_k_dense_replace":1,"index_n_heads":2,"index_head_dim":16,"index_topk":4,"rope_parameters":{"mrope_section":[1,2,1]}},"vision_config":{"patch_size":0}}
    };
    for (cases) |json| {
        try t.expectError(error.UnsupportedGlmLoopShape, gl.config.parse(t.allocator, json, null));
    }
}

test "glm_loop rdma_moe: rank-auth handshake accepts matching secret and rejects wrong secret" {
    const t = std.testing;
    const good = try auth.Secret.fromBytes("0123456789abcdef0123456789abcdef");
    const bad = try auth.Secret.fromBytes("fedcba9876543210fedcba9876543210");
    const lfd = try gl.rdma_moe.listenTcp("127.0.0.1", 0);
    defer _ = std.c.close(lfd);

    var sa: posix.sockaddr.in = undefined;
    var slen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try t.expectEqual(@as(c_int, 0), std.c.getsockname(lfd, @ptrCast(&sa), &slen));
    const port: u16 = std.mem.bigToNative(u16, sa.port);

    const OneShot = struct {
        lfd: posix.fd_t,
        sec: auth.Secret,
        echo: bool = false,
        res: anyerror!void = {},
        fn run(ctx: *@This()) void {
            const fd = std.c.accept(ctx.lfd, null, null);
            if (fd < 0) return;
            defer _ = std.c.close(fd);
            const sess = gl.rdma_moe.authServer(fd, &ctx.sec) catch |e| {
                ctx.res = e;
                return;
            };
            if (ctx.echo) {
                var seal = auth.seal.Seal.init(&sess, false);
                var msg: [8]u8 = undefined;
                gl.rdma_moe.recvSealed(fd, &seal, &msg) catch |e| {
                    ctx.res = e;
                    return;
                };
                gl.rdma_moe.sendSealed(fd, &seal, &msg) catch |e| {
                    ctx.res = e;
                    return;
                };
            }
        }
    };

    // 1) Matching secret proves both ends and seals wire frames
    var s1: OneShot = .{ .lfd = lfd, .sec = good, .echo = true };
    const t1 = try std.Thread.spawn(.{}, OneShot.run, .{&s1});
    {
        const c1 = try gl.rdma_moe.connectTcp("127.0.0.1", port);
        defer _ = std.c.close(c1);
        const sess = try gl.rdma_moe.authClient(c1, &good);
        var seal = auth.seal.Seal.init(&sess, true);
        try gl.rdma_moe.sendSealed(c1, &seal, "GLQP_OK!");
        var got: [8]u8 = undefined;
        try gl.rdma_moe.recvSealed(c1, &seal, &got);
        try t.expectEqualStrings("GLQP_OK!", &got);
    }
    t1.join();
    try s1.res;

    // 2) Mismatched secret is rejected with RankAuthWrongKey
    var s2: OneShot = .{ .lfd = lfd, .sec = good };
    const t2 = try std.Thread.spawn(.{}, OneShot.run, .{&s2});
    {
        const c2 = try gl.rdma_moe.connectTcp("127.0.0.1", port);
        defer _ = std.c.close(c2);
        try t.expectError(error.RankAuthWrongKey, gl.rdma_moe.authClient(c2, &bad));
    }
    t2.join();
    try t.expectError(error.RankAuthClosed, s2.res);

    // 3) Unauthenticated raw bytes are rejected with RankAuthNotARank
    var s3: OneShot = .{ .lfd = lfd, .sec = good };
    const t3 = try std.Thread.spawn(.{}, OneShot.run, .{&s3});
    {
        const c3 = try gl.rdma_moe.connectTcp("127.0.0.1", port);
        defer _ = std.c.close(c3);
        const raw: [60]u8 = @splat('X');
        _ = std.c.write(c3, &raw, raw.len);
    }
    t3.join();
    try t.expectError(error.RankAuthNotARank, s3.res);
}
