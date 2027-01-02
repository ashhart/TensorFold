// Host admission, boundary, transform-validation, and partial-load cleanup tests for NemoChonk CUDA EXL3.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const kt = @import("kernel_types.zig");
const kernels = @import("kernels.zig");
const kernels_dense = @import("kernels_dense.zig");
const kernels_exl3 = @import("kernels_exl3.zig");
const shards_mod = @import("shards.zig");
const wt = @import("weight_types.zig");
const weights = @import("weights.zig");
const weights_exl3 = @import("weights_exl3.zig");
const layer = @import("layer.zig");
const state_mod = @import("state.zig");
const round = @import("round.zig");

const FakeDriver = struct {
    var next_ptr: cuda.abi.DevicePtr = 0x1000_0000;
    var allocs: usize = 0;
    var frees: usize = 0;
    var host_allocs: usize = 0;
    var host_frees: usize = 0;
    var host_slice: ?[]u8 = null;

    fn reset() void {
        next_ptr = 0x1000_0000;
        allocs = 0;
        frees = 0;
        host_allocs = 0;
        host_frees = 0;
        host_slice = null;
    }

    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        p.* = next_ptr;
        next_ptr += @max(len, 256);
        return cuda.abi.success;
    }

    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        return cuda.abi.success;
    }

    fn allocHost(p: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        host_allocs += 1;
        const s = std.heap.page_allocator.alloc(u8, len) catch return 2;
        host_slice = s;
        p.* = @ptrCast(s.ptr);
        return cuda.abi.success;
    }

    fn freeHost(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
        host_frees += 1;
        if (host_slice) |s| {
            std.heap.page_allocator.free(s);
            host_slice = null;
        }
        return cuda.abi.success;
    }

    fn copyHtoD(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn copyHtoDAsync(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }

    fn make() cuda.Driver {
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemHostAlloc = allocHost;
        d.api.cuMemFreeHost = freeHost;
        d.api.cuMemcpyHtoD_v2 = copyHtoD;
        d.api.cuMemcpyHtoDAsync_v2 = copyHtoDAsync;
        d.api.cuStreamSynchronize = sync;
        return d;
    }
};

const TensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u32,
    data: []const u8,
};

fn writeFakeShardDir(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    params_json: []const u8,
    specs: []const TensorSpec,
) !void {
    try dir.writeFile(io, .{ .sub_path = "params.json", .data = params_json });

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(gpa);
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(gpa);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(gpa);

    try hdr.appendSlice(gpa, "{");
    try idx_json.appendSlice(gpa, "{\"weight_map\":{");
    for (specs, 0..) |sp, i| {
        if (i > 0) {
            try hdr.append(gpa, ',');
            try idx_json.append(gpa, ',');
        }
        const start = payload.items.len;
        try payload.appendSlice(gpa, sp.data);
        const end = payload.items.len;
        const idx_entry = try std.fmt.allocPrint(gpa, "\"{s}\":\"consolidated-00001.safetensors\"", .{sp.name});
        defer gpa.free(idx_entry);
        try idx_json.appendSlice(gpa, idx_entry);

        const shape_str = switch (sp.shape.len) {
            1 => try std.fmt.allocPrint(gpa, "[{d}]", .{sp.shape[0]}),
            2 => try std.fmt.allocPrint(gpa, "[{d},{d}]", .{ sp.shape[0], sp.shape[1] }),
            3 => try std.fmt.allocPrint(gpa, "[{d},{d},{d}]", .{ sp.shape[0], sp.shape[1], sp.shape[2] }),
            else => return error.InvalidShape,
        };
        defer gpa.free(shape_str);
        const hdr_entry = try std.fmt.allocPrint(
            gpa,
            "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}",
            .{ sp.name, sp.dtype, shape_str, start, end },
        );
        defer gpa.free(hdr_entry);
        try hdr.appendSlice(gpa, hdr_entry);
    }
    try hdr.appendSlice(gpa, "}");
    try idx_json.appendSlice(gpa, "}}");

    var st_bytes: std.ArrayList(u8) = .empty;
    defer st_bytes.deinit(gpa);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.items.len, .little);
    try st_bytes.appendSlice(gpa, &len_le);
    try st_bytes.appendSlice(gpa, hdr.items);
    try st_bytes.appendSlice(gpa, payload.items);

    try dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = idx_json.items });
    try dir.writeFile(io, .{ .sub_path = "consolidated-00001.safetensors", .data = st_bytes.items });
}

fn minimalParamsJson() []const u8 {
    return "{\"dim\":128,\"n_layers\":1,\"head_dim\":128,\"hidden_dim\":128,\"n_heads\":1,\"n_kv_heads\":1,\"vocab_size\":256,\"norm_eps\":1e-5,\"max_position_embeddings\":256,\"hybrid_layer_pattern\":\"*\",\"gdp\":{},\"moe\":{\"num_experts\":2,\"num_experts_per_tok\":1,\"expert_hidden_dim\":256,\"expert_latent_dim\":128}}";
}

fn fillU16Pattern(buf: []u8, val: u16) void {
    var i: usize = 0;
    while (i + 1 < buf.len) : (i += 2) {
        std.mem.writeInt(u16, buf[i..][0..2], val, .little);
    }
}

fn dummyExl3Weight(N: u32, K: u32) kt.Exl3DenseWeight {
    return .{ .trellis = .{ .ptr = 0x1000 }, .suh = .{ .ptr = 0x2000 }, .svh = .{ .ptr = 0x3000 }, .N = N, .K = K, .ks = 128, .ns = 128, .bits = 4 };
}

fn dummyBf16Weight(N: u32, K: u32) kt.Bf16Weight {
    return .{ .w = .{ .ptr = 0x4000 }, .N = N, .K = K };
}

test "active_i validation rejects negative, oversized, and unaligned widths" {
    var raw: [4]u8 = undefined;
    for ([_]i32{ -1, -128, std.math.minInt(i32), 4097, std.math.maxInt(i32) }) |bad| {
        std.mem.writeInt(i32, &raw, bad, .little);
        try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&raw, 4096));
    }
    std.mem.writeInt(i32, &raw, 128, .little);
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&raw, 0));
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&raw, 64));
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&raw, 4000));

    const ok_cases = [_]struct { in: i32, act: u32, pad: u32 }{
        .{ .in = 0, .act = 0, .pad = 128 },
        .{ .in = 1, .act = 1, .pad = 128 },
        .{ .in = 128, .act = 128, .pad = 128 },
        .{ .in = 129, .act = 129, .pad = 256 },
        .{ .in = 4095, .act = 4095, .pad = 4096 },
        .{ .in = 4096, .act = 4096, .pad = 4096 },
    };
    for (ok_cases) |tc| {
        std.mem.writeInt(i32, &raw, tc.in, .little);
        const v = try weights_exl3.validateActiveI(&raw, 4096);
        try std.testing.expectEqual(tc.act, v.active);
        try std.testing.expectEqual(tc.pad, v.padded);
    }
}

test "checkedExpertSlabBytes rejects bad alignment and arithmetic overflow" {
    const b4 = try weights_exl3.checkedExpertSlabBytes(768, 256, 128);
    try std.testing.expectEqual(@as(usize, 2 * (48 * 16 * 128) + 2 * 512 + 1536), b4);
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(64, 128, 128));
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(128, 100, 128));
    try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(128, 128, 0));
    try std.testing.expectError(error.Overflow, weights_exl3.checkedExpertSlabBytes(768, 4096, std.math.maxInt(usize)));
}

test "mixed EXL3 and BF16 FFN pairs are rejected at load and layer dispatch without aborting" {
    try weights_exl3.validateFfnPair(false, false);
    try weights_exl3.validateFfnPair(true, true);
    try std.testing.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(true, false));
    try std.testing.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(false, true));

    const c = config.Config{};
    var k: kernels.Kernels = undefined;
    k.exl3_loaded = null;
    k.cublas = null;
    var st: state_mod.State = undefined;
    var sc: round.Scratch = undefined;
    const dummy_buf = cuda.DeviceBuffer{ .d = undefined, .ptr = 0x1000, .len = 4096, .borrowed = true };
    sc.exl3_x_rot = dummy_buf;
    sc.exl3_sums = dummy_buf;
    sc.x_ffn = dummy_buf;
    sc.f_out = dummy_buf;
    sc.s_out = dummy_buf;
    sc.dense_act = dummy_buf;
    sc.sh_act = dummy_buf;
    sc.lbf11_tmp_a = dummy_buf;
    var m: weights.Model = undefined;
    m.c = c;
    m.rank = 0;
    m.world = 1;
    const ctx = layer.Ctx{ .c = &c, .m = &m, .k = &k, .st = &st, .sc = &sc };
    const s = cuda.Stream{ .d = undefined, .handle = null };

    const df_mixed_a = wt.DenseFfn{ .w1 = .{ .exl3 = dummyExl3Weight(c.dense_inter, c.hidden) }, .w2 = .{ .bf16 = dummyBf16Weight(c.hidden, c.dense_inter) } };
    const df_mixed_b = wt.DenseFfn{ .w1 = .{ .bf16 = dummyBf16Weight(c.dense_inter, c.hidden) }, .w2 = .{ .exl3 = dummyExl3Weight(c.hidden, c.dense_inter) } };
    try std.testing.expectError(error.MixedExl3FfnPair, layer.runDenseFfn(ctx, s, &df_mixed_a, 1));
    try std.testing.expectError(error.MixedExl3FfnPair, layer.runDenseFfn(ctx, s, &df_mixed_b, 1));

    var moe_a = wt.Moe.empty();
    moe_a.shared_w1 = .{ .exl3 = dummyExl3Weight(c.moe_inter, c.hidden) };
    moe_a.shared_w2 = .{ .bf16 = dummyBf16Weight(c.hidden, c.moe_inter) };
    try std.testing.expectError(error.MixedExl3FfnPair, layer.runMoeShared(ctx, s, &moe_a, 1));

    var moe_b = wt.Moe.empty();
    moe_b.shared_w1 = .{ .bf16 = dummyBf16Weight(c.moe_inter, c.hidden) };
    moe_b.shared_w2 = .{ .exl3 = dummyExl3Weight(c.hidden, c.moe_inter) };
    try std.testing.expectError(error.MixedExl3FfnPair, layer.runMoeShared(ctx, s, &moe_b, 1));

    const dw_exl3 = kt.DenseWeight{ .exl3 = dummyExl3Weight(128, 128) };
    const da = kt.DenseArgs{ .K = 128, .N = 128, .rows = 1, .x_stride = 128, .y_stride = 128 };
    const ga = kt.GateDownArgs{ .K = 128, .N_gate = 64, .N_down = 64, .rows = 1 };
    try std.testing.expectError(error.UnsupportedExl3DenseDispatch, kernels_dense.Ops.denseMat(&k, s, .{ .ptr = 0 }, dw_exl3, .{ .ptr = 0 }, null, false, da));
    try std.testing.expectError(error.UnsupportedExl3DenseDispatch, kernels_dense.Ops.gateDown(&k, s, .{ .ptr = 0 }, dw_exl3, .{ .ptr = 0 }, .{ .ptr = 0 }, null, ga));

    // Lazy EXL3 init guard: dispatching EXL3 ops before loadExl3 returns a clean error.
    try std.testing.expectError(error.Exl3KernelsNotLoaded, kernels_exl3.Ops.dense(&k, s, .{ .ptr = 0 }, dummyExl3Weight(128, 128), .{ .ptr = 0 }, sc.exl3Refs(), 1, 128, 128));
}

test "shared .suh validation enforces equality and presence across fused projections and experts" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var suh_a: [256]u8 = undefined;
    var suh_b: [256]u8 = undefined;
    fillU16Pattern(&suh_a, 0x3C00);
    fillU16Pattern(&suh_b, 0x3C00);
    suh_b[10] ^= 0x01;

    const specs = [_]TensorSpec{
        .{ .name = "ok.a.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "ok.b.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "bad.a.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "bad.b.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_b },
        .{ .name = "miss.a.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "layers.0.experts.2.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "layers.0.experts.3.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "layers.1.experts.0.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
        .{ .name = "layers.1.experts.1.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_b },
        .{ .name = "layers.2.experts.0.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh_a },
    };
    try writeFakeShardDir(gpa, io, tmp.dir, minimalParamsJson(), &specs);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    var sh = try shards_mod.Shards.open(gpa, io, dir_path);
    defer sh.deinit();

    var out_suh: [256]u8 = undefined;
    var tmp_suh: [256]u8 = undefined;
    try weights_exl3.loadValidatedSharedSuh(&sh, &.{ "ok.a", "ok.b" }, 128, &out_suh, &tmp_suh);
    try std.testing.expectEqualSlices(u8, &suh_a, &out_suh);
    try std.testing.expectError(error.Exl3TransformMismatch, weights_exl3.loadValidatedSharedSuh(&sh, &.{ "bad.a", "bad.b" }, 128, &out_suh, &tmp_suh));
    try std.testing.expectError(error.MissingTensor, weights_exl3.loadValidatedSharedSuh(&sh, &.{ "miss.a", "miss.b" }, 128, &out_suh, &tmp_suh));

    // EP slice starting at e_lo = 2 (no expert 0 needed) succeeds when 2 and 3 match.
    try weights_exl3.loadValidatedExpertSuh(&sh, "layers.0", 2, 2, 128, &out_suh, &tmp_suh);
    try std.testing.expectEqualSlices(u8, &suh_a, &out_suh);
    try std.testing.expectError(error.Exl3TransformMismatch, weights_exl3.loadValidatedExpertSuh(&sh, "layers.1", 0, 2, 128, &out_suh, &tmp_suh));
    try std.testing.expectError(error.MissingTensor, weights_exl3.loadValidatedExpertSuh(&sh, "layers.2", 0, 2, 128, &out_suh, &tmp_suh));
}

test "tryLoadMoeEp rejects invalid active_i and mixed dense FFN pairs, and partial Model.load leaks zero EXL3 slabs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    FakeDriver.reset();
    const d = FakeDriver.make();
    const stream = cuda.Stream{ .d = &d, .handle = null };
    var stage_mem: [64 * 1024]u8 align(16) = undefined;
    const h_stage = cuda.HostBuffer{ .d = &d, .bytes = stage_mem[0..] };

    var c = config.Config{};
    c.hidden = 128;
    c.dense_inter = 128;
    c.moe_inter = 256;
    c.latent = 128;
    c.experts = 2;
    c.topk = 1;
    c.num_blocks = 1;
    c.num_gdp = 0;
    c.num_dsa = 1;
    c.num_moe = 1;
    c.num_dense_ffn = 0;
    c.attn_heads = 1;
    c.kv_heads = 1;
    c.head_dim = 128;
    c.vocab = 256;
    c.mtp = null;

    var suh: [256]u8 = undefined;
    fillU16Pattern(&suh, 0x3C00);
    var trellis_4b: [8 * 8 * 128]u8 = @splat(0);
    var act_neg: [8]u8 = undefined;
    std.mem.writeInt(i32, act_neg[0..4], -5, .little);
    std.mem.writeInt(i32, act_neg[4..8], 128, .little);

    // 1. Negative active_i in tryLoadMoeEp returns clean error with 0 leaked device allocs.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const specs = [_]TensorSpec{
            .{ .name = "layers.0.experts.active_i", .dtype = "I32", .shape = &.{2}, .data = &act_neg },
            .{ .name = "layers.0.experts.0.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
        };
        try writeFakeShardDir(gpa, io, tmp.dir, minimalParamsJson(), &specs);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir_path);
        var sh = try shards_mod.Shards.open(gpa, io, dir_path);
        defer sh.deinit();
        var owned = wt.Owned{ .gpa = gpa, .d = &d };
        defer owned.deinit();
        try std.testing.expectError(error.InvalidExl3ActiveInter, weights_exl3.tryLoadMoeEp(gpa, &d, stream, &c, "layers.0", &sh, &owned, h_stage, 0, 1));
    }

    // 2. Mixed DenseFFN (EXL3 W1, BF16 W2) rejected at load time by tryLoadDenseFfn.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const specs = [_]TensorSpec{
            .{ .name = "layers.0.ffn.ffn.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
            .{ .name = "layers.0.ffn.ffn.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.ffn.ffn.w1.svh", .dtype = "F16", .shape = &.{128}, .data = &suh },
        };
        try writeFakeShardDir(gpa, io, tmp.dir, minimalParamsJson(), &specs);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir_path);
        var sh = try shards_mod.Shards.open(gpa, io, dir_path);
        defer sh.deinit();
        var owned = wt.Owned{ .gpa = gpa, .d = &d };
        defer owned.deinit();
        var has_exl3 = false;
        try std.testing.expectError(error.MixedExl3FfnPair, weights_exl3.tryLoadDenseFfn(gpa, &d, stream, &c, 0, &sh, &owned, h_stage, 0, 1, &has_exl3));
    }

    // 3. Partial block load after EXL3 MoE slab allocation: missing shared_experts.w2.weight frees slab cleanly.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var act_ok: [8]u8 = undefined;
        std.mem.writeInt(i32, act_ok[0..4], 128, .little);
        std.mem.writeInt(i32, act_ok[4..8], 128, .little);
        var bf16_3: [6]u8 = @splat(0);
        var bf16_h: [256]u8 = @splat(0);
        var f32_2: [8]u8 = @splat(0);
        var bf16_2x128: [2 * 128 * 2]u8 = @splat(0);
        var bf16_128x128: [128 * 128 * 2]u8 = @splat(0);
        var bf16_256x128: [256 * 128 * 2]u8 = @splat(0);

        // Configure block 0 as DSA (no indexer) + MoE so Model.load reaches queueMoe immediately.
        var c_moe = c;
        c_moe.sublayers = 1;
        c_moe.blocks_buf[0] = .{ .block_idx = 0, .mixer = .dsa, .mixer_sub = 0, .ffn = .moe, .ffn_sub = 0, .has_indexer = false, .use_sparse = false };

        const specs = [_]TensorSpec{
            .{ .name = "layers.0.attention_norm.weight", .dtype = "BF16", .shape = &.{128}, .data = &bf16_h },
            .{ .name = "layers.0.attention_connection.reader.read_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.attention_connection.writer.write_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.attention_connection.writer.discount.retention_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.attention.wo.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.attention.wq.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.attention.wk.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.attention.wv.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.ffn_norm.weight", .dtype = "BF16", .shape = &.{128}, .data = &bf16_h },
            .{ .name = "layers.0.ffn_connection.reader.read_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.ffn_connection.writer.write_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.ffn_connection.writer.discount.retention_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.shortcut_moe_reader.read_logit", .dtype = "BF16", .shape = &.{3}, .data = &bf16_3 },
            .{ .name = "layers.0.shortcut_moe_pre_norm.weight", .dtype = "BF16", .shape = &.{128}, .data = &bf16_h },
            .{ .name = "layers.0.gate.weight", .dtype = "BF16", .shape = &.{ 2, 128 }, .data = &bf16_2x128 },
            .{ .name = "layers.0.router_biases", .dtype = "F32", .shape = &.{2}, .data = &f32_2 },
            .{ .name = "layers.0.routed_expert_down_proj.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.routed_expert_norm.weight", .dtype = "BF16", .shape = &.{128}, .data = &bf16_h },
            .{ .name = "layers.0.routed_expert_up_proj.weight", .dtype = "BF16", .shape = &.{ 128, 128 }, .data = &bf16_128x128 },
            .{ .name = "layers.0.shared_experts.w1.weight", .dtype = "BF16", .shape = &.{ 256, 128 }, .data = &bf16_256x128 },
            // Omit layers.0.shared_experts.w2.weight so queueMoe fails AFTER EXL3 MoE slab allocation.
            .{ .name = "layers.0.experts.active_i", .dtype = "I32", .shape = &.{2}, .data = &act_ok },
            .{ .name = "layers.0.experts.0.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.1.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.0.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
            .{ .name = "layers.0.experts.0.w2.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
            .{ .name = "layers.0.experts.0.w1.svh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.0.w2.suh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.0.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.1.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
            .{ .name = "layers.0.experts.1.w2.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &trellis_4b },
            .{ .name = "layers.0.experts.1.w1.svh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.1.w2.suh", .dtype = "F16", .shape = &.{128}, .data = &suh },
            .{ .name = "layers.0.experts.1.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh },
        };
        try writeFakeShardDir(gpa, io, tmp.dir, minimalParamsJson(), &specs);
        const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir_path);
        var sh = try shards_mod.Shards.open(gpa, io, dir_path);
        defer sh.deinit();

        var k_stub: kernels.Kernels = undefined;
        k_stub.exl3_loaded = null;
        k_stub.cublas = null;
        const before_allocs = FakeDriver.allocs;
        const before_frees = FakeDriver.frees;
        try std.testing.expectError(
            error.MissingTensor,
            weights.Model.load(gpa, io, &d, stream, &k_stub, c_moe, &sh, .{ .load_mtp = false }),
        );
        // Verify the EXL3 MoE slab was actually allocated and then released on partial-load failure.
        try std.testing.expect(FakeDriver.allocs > before_allocs);
        try std.testing.expectEqual(FakeDriver.allocs - before_allocs, FakeDriver.frees - before_frees);
    }

    // 4. Moe.freeExperts is idempotent (second call does not double-free).
    {
        const before_f = FakeDriver.frees;
        var m = wt.Moe.empty();
        m.exl3_moe = .{
            .slab = try cuda.DeviceBuffer.alloc(&d, 4096),
            .table = .{ .d = &d, .ptr = 0x9999, .len = 128, .borrowed = true },
            .w1_suh = .{ .ptr = 0x8888 },
            .max_padded_i = 128,
            .e_lo = 0,
            .e_count = 1,
            .bits = 4,
        };
        m.freeExperts();
        m.freeExperts();
        try std.testing.expectEqual(before_f + 1, FakeDriver.frees);
        try std.testing.expect(m.exl3_moe == null);
    }
}

test "TP=2 EXL3 sharding splits dense FFN, DSA, and EP routed MoE across ranks and rejects misaligned slices" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    FakeDriver.reset();
    const d = FakeDriver.make();
    const stream = cuda.Stream{ .d = &d, .handle = null };
    var stage_mem: [64 * 1024]u8 align(16) = undefined;
    const h_stage = cuda.HostBuffer{ .d = &d, .bytes = stage_mem[0..] };

    const r0 = try weights_exl3.shardRange(256, 0, 2);
    const r1 = try weights_exl3.shardRange(256, 1, 2);
    try std.testing.expectEqual(@as(u32, 0), r0.off);
    try std.testing.expectEqual(@as(u32, 128), r0.len);
    try std.testing.expectEqual(@as(u32, 128), r1.off);
    try std.testing.expectEqual(@as(u32, 128), r1.len);
    try std.testing.expectError(error.TensorShape, weights_exl3.shardRange(256, 0, 0));
    try std.testing.expectError(error.TensorShape, weights_exl3.shardRange(256, 2, 2));
    try std.testing.expectError(error.TensorShape, weights_exl3.shardRange(128, 0, 2));
    try std.testing.expectError(error.TensorShape, weights_exl3.shardRange(384, 0, 2));

    var c = config.Config{};
    c.hidden = 128;
    c.dense_inter = 256;
    c.moe_inter = 256;
    c.latent = 128;
    c.experts = 2;
    c.topk = 1;
    c.attn_heads = 2;
    c.kv_heads = 1;
    c.head_dim = 128;

    var suh128: [256]u8 = undefined;
    var suh256: [512]u8 = undefined;
    fillU16Pattern(&suh128, 0x3C00);
    fillU16Pattern(&suh256, 0x3C00);
    var tr_128x256: [8 * 16 * 128]u8 = @splat(0x11);
    var tr_256x128: [16 * 8 * 128]u8 = @splat(0x22);
    var tr_128x128: [8 * 8 * 128]u8 = @splat(0x33);
    var act_ok: [8]u8 = undefined;
    std.mem.writeInt(i32, act_ok[0..4], 128, .little);
    std.mem.writeInt(i32, act_ok[4..8], 128, .little);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const specs = [_]TensorSpec{
        .{ .name = "layers.0.attention.wq.trellis", .dtype = "I16", .shape = &.{ 8, 16, 64 }, .data = &tr_128x256 },
        .{ .name = "layers.0.attention.wq.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.attention.wq.svh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.attention.wk.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.attention.wk.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.attention.wk.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.attention.wv.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.attention.wv.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.attention.wv.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.attention.wo.trellis", .dtype = "I16", .shape = &.{ 16, 8, 64 }, .data = &tr_256x128 },
        .{ .name = "layers.0.attention.wo.suh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.attention.wo.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.ffn.ffn.w1.trellis", .dtype = "I16", .shape = &.{ 8, 16, 64 }, .data = &tr_128x256 },
        .{ .name = "layers.0.ffn.ffn.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.ffn.ffn.w1.svh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.ffn.ffn.w2.trellis", .dtype = "I16", .shape = &.{ 16, 8, 64 }, .data = &tr_256x128 },
        .{ .name = "layers.0.ffn.ffn.w2.suh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.ffn.ffn.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.shared_experts.w1.trellis", .dtype = "I16", .shape = &.{ 8, 16, 64 }, .data = &tr_128x256 },
        .{ .name = "layers.0.shared_experts.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.shared_experts.w1.svh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.shared_experts.w2.trellis", .dtype = "I16", .shape = &.{ 16, 8, 64 }, .data = &tr_256x128 },
        .{ .name = "layers.0.shared_experts.w2.suh", .dtype = "F16", .shape = &.{256}, .data = &suh256 },
        .{ .name = "layers.0.shared_experts.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.active_i", .dtype = "I32", .shape = &.{2}, .data = &act_ok },
        .{ .name = "layers.0.experts.0.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.1.w1.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.0.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.experts.0.w2.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.experts.0.w1.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.0.w2.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.0.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.1.w1.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.experts.1.w2.trellis", .dtype = "I16", .shape = &.{ 8, 8, 64 }, .data = &tr_128x128 },
        .{ .name = "layers.0.experts.1.w1.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.1.w2.suh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
        .{ .name = "layers.0.experts.1.w2.svh", .dtype = "F16", .shape = &.{128}, .data = &suh128 },
    };
    try writeFakeShardDir(gpa, io, tmp.dir, minimalParamsJson(), &specs);
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);
    var sh = try shards_mod.Shards.open(gpa, io, dir_path);
    defer sh.deinit();

    const before_a = FakeDriver.allocs;
    const before_f = FakeDriver.frees;
    for ([_]u32{ 0, 1 }) |rank| {
        var owned = wt.Owned{ .gpa = gpa, .d = &d };
        defer owned.deinit();
        var has_exl3 = false;
        const dsa = try weights_exl3.tryLoadDsa(gpa, &d, stream, &c, "layers.0", &sh, &owned, h_stage, rank, 2, &has_exl3);
        const df = try weights_exl3.tryLoadDenseFfn(gpa, &d, stream, &c, 0, &sh, &owned, h_stage, rank, 2, &has_exl3);
        var moe = try weights_exl3.tryLoadMoe(gpa, &d, stream, &c, "layers.0", &sh, &owned, h_stage, rank, 2, &has_exl3);
        defer if (moe.moe) |*em| em.slab.free();
        try std.testing.expect(has_exl3 and dsa.a.?.N == 384 and dsa.b.?.K == 128 and df.a.?.N == 128 and df.b.?.K == 128);
        try std.testing.expect(moe.sw1.?.N == 128 and moe.sw2.?.K == 128 and moe.moe.?.e_lo == rank and moe.moe.?.e_count == 1);
    }
    try std.testing.expectEqual(FakeDriver.allocs - before_a, FakeDriver.frees - before_f);

    var owned = wt.Owned{ .gpa = gpa, .d = &d };
    defer owned.deinit();
    const a0 = FakeDriver.allocs;
    try std.testing.expectError(error.TensorShape, weights_exl3.tryLoadDenseSlice(gpa, &d, stream, &sh, &owned, h_stage, "layers.0.ffn.ffn.w1", 256, 128, 64, 128, 0, 128));
    try std.testing.expectError(error.TensorShape, weights_exl3.tryLoadDenseSlice(gpa, &d, stream, &sh, &owned, h_stage, "layers.0.ffn.ffn.w1", 256, 128, 192, 128, 0, 128));
    try std.testing.expectEqual(a0, FakeDriver.allocs);
}
