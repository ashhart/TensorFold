//! Load-time bounds for Ergo: the router kernels' threadgroup arrays and a TFQ tensor's weight-word range.
const std = @import("std");
const shaders = @import("shaders");
const ModelConfig = @import("config.zig").ModelConfig;
const tfq5 = @import("tfq5.zig");

fn parseErgo(experts: u32, top_k: u32) !ModelConfig {
    var buf: [512]u8 = undefined;
    const json = try std.fmt.bufPrint(&buf,
        \\{{"model_type": "ergo", "hidden_size": 8192, "num_hidden_layers": 64, "vocab_size": 262144,
        \\ "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        \\ "num_routed_experts": {d}, "num_experts_per_tok": {d}}}
    , .{ experts, top_k });
    return ModelConfig.parseJson(std.testing.allocator, json);
}

test "Ergo router bounds: the published config and the array sizes load, one past either is refused by name" {
    const published = try parseErgo(256, 8);
    try std.testing.expectEqual(@as(usize, 256), published.n_routed_experts);
    try std.testing.expectEqual(@as(usize, 8), published.num_experts_per_tok);
    const widest = try parseErgo(shaders.ergo_max_router_experts, shaders.ergo_max_router_topk);
    try std.testing.expectEqual(@as(usize, shaders.ergo_max_router_experts), widest.n_routed_experts);
    try std.testing.expectEqual(@as(usize, shaders.ergo_max_router_topk), widest.num_experts_per_tok);
    try std.testing.expectError(error.TooManyRouterExperts, parseErgo(shaders.ergo_max_router_experts + 1, 8));
    try std.testing.expectError(error.RouterTopKTooLarge, parseErgo(256, shaders.ergo_max_router_topk + 1));
}

test "TFP5 header: range checks refuse fields whose sums wrap u64" {
    var buf: [4 * tfq5.page_size]u8 = @splat(0);
    const good = std.mem.zeroInit(tfq5.Tfp5Header, .{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .off_meta = @sizeOf(tfq5.Tfp5Header),
        .off_scales = tfq5.page_size,
        .off_su_sv = tfq5.page_size,
        .off_weights = 2 * tfq5.page_size,
        .total_weight_words = tfq5.page_size / 4,
    });
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&good));
    _ = try tfq5.validateTfp5Header(&buf);

    var bad = good;
    bad.num_tensors = 1;
    bad.off_meta = std.math.maxInt(u64) - @sizeOf(tfq5.Tfp5TensorMeta) + 1; // the meta table's end wraps to below off_scales
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5Header(&buf));

    bad = good;
    bad.total_scale_halfs = @as(u64, 1) << 63; // * 2 bytes wraps to zero
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5Header(&buf));

    bad = good;
    bad.total_weight_words = @as(u64, 1) << 62; // * 4 bytes wraps to zero
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5Header(&buf));

    bad = good;
    bad.off_weights = std.math.maxInt(u64) - tfq5.page_size + 1; // still page aligned; the end wraps inside the file
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&bad));
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5Header(&buf));
}

test "TFQ tensor meta: a weight-word range that ends past the total is refused, a near-2^64 offset included" {
    const words = tfq5.tensorU32Words(256, 128, 6);
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 2, .total_weight_words = 2 * words });
    var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
    m.R = 256;
    m.C = 128;
    m.orig_R = 256;
    m.orig_C = 128;
    m.rate_x2 = 6;
    m.word_count = words;
    m.word_off = words; // ends exactly at the total
    try tfq5.validateTfp5TensorMeta(&hdr, "", &m, null, null);
    m.word_off = words + 1;
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5TensorMeta(&hdr, "", &m, null, null));
    m.word_off = std.math.maxInt(u64) - 7; // the sum with word_count wraps to a small value
    try std.testing.expectError(error.Tfq5BadBounds, tfq5.validateTfp5TensorMeta(&hdr, "", &m, null, null));
}

fn makeMeta(name: []const u8, r: u32, c: u32, rate_x2: u32, flags: u32, sc_off: u32, word_off: u64, word_count: u64, block_meta_off: u64) tfq5.Tfp5TensorMeta {
    var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
    @memcpy(m.name[0..name.len], name);
    m.R = r;
    m.C = c;
    m.orig_R = r;
    m.orig_C = c;
    m.rate_x2 = rate_x2;
    m.flags = flags;
    m.sc_off = sc_off;
    m.word_off = word_off;
    m.word_count = word_count;
    m.block_meta_off = block_meta_off;
    return m;
}

test "TFP5 header: parseMoeShardMetas refuses max_eid overflow and frees cleanly on OOM" {
    const a = std.testing.allocator;
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 64, .total_weight_words = 100_000 });
    const bad_eid = [_]tfq5.Tfp5TensorMeta{makeMeta("e4294967295.up", 128, 128, 6, 0, 0, 0, 256 * 6, 0)};
    try std.testing.expectError(error.Tfq5BadMoeShard, tfq5.parseMoeShardMetas(a, &hdr, "", &bad_eid));

    var file_buf: [256]u8 = @splat(0);
    const rates = [_]u8{6};
    const w_words = try tfq5.writeRowblkMeta(&rates, 1, 1, file_buf[64..]);
    const metas = [_]tfq5.Tfp5TensorMeta{
        makeMeta("e000.up", 128, 128, 0, tfq5.flag_per_rowblk_rate, 0, 0, w_words, 64),
        makeMeta("e000.down", 128, 128, 0, tfq5.flag_per_rowblk_rate, 1, w_words, w_words, 64),
    };

    var ok = try tfq5.parseMoeShardMetas(a, &hdr, &file_buf, &metas);
    defer ok.deinit(a);
    try std.testing.expectEqual(@as(u32, 1), ok.num_experts);
    try std.testing.expectEqual(@as(usize, 2), ok.rb_rates.len);
    try std.testing.expectEqual(@as(usize, 4), ok.rb_woffs.len);

    var fail_idx: usize = 0;
    while (fail_idx < 24) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        if (tfq5.parseMoeShardMetas(fa.allocator(), &hdr, &file_buf, &metas)) |*p| {
            var owned = p.*;
            owned.deinit(fa.allocator());
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }

    const bad_dim = [_]tfq5.Tfp5TensorMeta{
        makeMeta("e000.up", 64, 128, 0, tfq5.flag_per_rowblk_rate, 0, 0, w_words, 64),
        makeMeta("e000.down", 128, 64, 0, tfq5.flag_per_rowblk_rate, 1, w_words, w_words, 64),
    };
    try std.testing.expectError(error.Tfq5BadTensorMeta, tfq5.parseMoeShardMetas(a, &hdr, &file_buf, &bad_dim));

    var tiny_woffs: [1]u64 = .{0};
    try std.testing.expect(!tfq5.validateRowblkMeta(&file_buf, std.math.maxInt(u32), 1, 0, null, &tiny_woffs));
    try std.testing.expect(!tfq5.validateRowblkMeta(file_buf[64..], 1, 1, w_words, null, &tiny_woffs));
}
