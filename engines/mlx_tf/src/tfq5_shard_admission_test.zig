//! TFP5 shard admission: a per-rowblock meta is validated before its R sizes the rate and word-offset tables.
const std = @import("std");
const tfq5 = @import("tfq5.zig");
const store = @import("tfq5_store.zig");
const t = std.testing;

fn meta(name: []const u8, r: u32, c: u32, sc_off: u32, word_off: u64, word_count: u64, block_meta_off: u64) tfq5.Tfp5TensorMeta {
    var m = std.mem.zeroes(tfq5.Tfp5TensorMeta);
    @memcpy(m.name[0..name.len], name);
    m.R = r;
    m.C = c;
    m.orig_R = r;
    m.orig_C = c;
    m.flags = tfq5.flag_per_rowblk_rate;
    m.sc_off = sc_off;
    m.word_off = word_off;
    m.word_count = word_count;
    m.block_meta_off = block_meta_off;
    return m;
}

/// Parses with a 64 KiB arena: a table sized by a forged R cannot fit, so a refusal by name proves none was sized.
fn parseSmall(hdr: *const tfq5.Tfp5Header, file: []const u8, metas: []const tfq5.Tfp5TensorMeta) !void {
    var mem: [64 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&mem);
    var p = try tfq5.parseMoeShardMetas(fba.allocator(), hdr, file, metas);
    p.deinit(fba.allocator());
}

test "TFP5 shard admission: a forged R is refused by its meta before any rate table is sized" {
    var file: [256]u8 = @splat(0);
    const w_words = try tfq5.writeRowblkMeta(&.{6}, 1, 1, file[64..]);
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 64, .total_weight_words = 100_000 });
    // R = 0xFFFFFF80 asks for 33554431 rate bytes and 33554432 word offsets (~300 MB) before any check.
    const scales = [_]tfq5.Tfp5TensorMeta{
        meta("e000.up", 0xFFFF_FF80, 128, 0, 0, w_words, 64),
        meta("e000.down", 128, 128, 1, w_words, w_words, 64),
    };
    try t.expectError(error.Tfq5BadBounds, parseSmall(&hdr, &file, &scales));
    // Scales that fit, but rowblock metadata that would run past the 256-byte file.
    const wide = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 1 << 40, .total_weight_words = 100_000 });
    const past_eof = [_]tfq5.Tfp5TensorMeta{
        meta("e000.up", 0xFFFF_FF80, 128, 0, 0, w_words, 64),
        meta("e000.down", 128, 128, 1, w_words, w_words, 64),
    };
    try t.expectError(error.Tfq5BadRowblkMeta, parseSmall(&wide, &file, &past_eof));
}

test "TFP5 shard admission: well-formed shards keep every rate, word offset and descriptor" {
    const a = t.allocator;
    var file: [512]u8 = @splat(0);
    // up is [inter 384, hidden 256]; down is its transpose, [256, 384], with its own rowblock rates.
    const up_rates = [_]u8{ 6, 8, 4 };
    const down_rates = [_]u8{ 8, 6 };
    const up_words = try tfq5.writeRowblkMeta(&up_rates, 3, 2, file[64..]);
    const down_words = try tfq5.writeRowblkMeta(&down_rates, 2, 3, file[256..]);
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 64, .total_weight_words = 100_000 });
    const metas = [_]tfq5.Tfp5TensorMeta{
        meta("e000.up", 384, 256, 0, 0, up_words, 64),
        meta("e000.down", 256, 384, 6, up_words, down_words, 256),
    };
    var p = try tfq5.parseMoeShardMetas(a, &hdr, &file, &metas);
    defer p.deinit(a);
    try t.expectEqual(@as(u32, 1), p.num_experts);
    try t.expectEqual(@as(u32, 256), p.hidden_size);
    try t.expectEqual(@as(u32, 384), p.moe_inter);
    try t.expectEqualSlices(u8, &(up_rates ++ down_rates), p.rb_rates);
    try t.expectEqual(@as(usize, 7), p.rb_woffs.len);
    try t.expectEqual(@as(u64, 0), p.rb_woffs[0]);
    try t.expectEqual(@as(u64, 0), p.rb_woffs[4]);
    try t.expectEqual(up_words, p.rb_woffs[3]);
    try t.expectEqual(down_words, p.rb_woffs[6]);
    try t.expectEqual(@as(u32, 0), p.up_descs[0].rb_rates_off);
    try t.expectEqual(@as(u32, 3), p.down_descs[0].rb_rates_off);
    try t.expectEqual(@as(u32, 4), p.down_descs[0].rb_woffs_off);
    try t.expectEqual(up_words, p.down_descs[0].word_off);
}

/// Fills a dense shard's tables with a 64 KiB arena: a table sized by a forged R cannot fit there either.
fn fillDenseSmall(hdr: *const tfq5.Tfp5Header, file: []const u8, metas: []const tfq5.Tfp5TensorMeta) !void {
    var mem: [64 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&mem);
    var rates: std.ArrayList(u8) = .empty;
    var woffs: std.ArrayList(u64) = .empty;
    var r_offs: [2]u32 = undefined;
    var w_offs: [2]u32 = undefined;
    try store.fillDenseRowblkTables(fba.allocator(), hdr, file, metas, r_offs[0..metas.len], w_offs[0..metas.len], &rates, &woffs);
}

test "TFP5 shard admission: a dense shard refuses a forged R by its meta before sizing any rate table" {
    var file: [256]u8 = @splat(0);
    const w_words = try tfq5.writeRowblkMeta(&.{6}, 1, 1, file[64..]);
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 64, .total_weight_words = 100_000 });
    const scales = [_]tfq5.Tfp5TensorMeta{
        meta("layers.0.mlp.down_proj", 128, 128, 0, 0, w_words, 64),
        meta("layers.0.mlp.up_proj", 0xFFFF_FF80, 128, 1, w_words, w_words, 64),
    };
    try t.expectError(error.Tfq5BadBounds, fillDenseSmall(&hdr, &file, &scales));
    const wide = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 1 << 40, .total_weight_words = 100_000 });
    try t.expectError(error.Tfq5BadRowblkMeta, fillDenseSmall(&wide, &file, &scales));
}

test "TFP5 shard admission: dense rowblock tables keep every rate and word offset" {
    const a = t.allocator;
    var file: [512]u8 = @splat(0);
    const up_rates = [_]u8{ 6, 8, 4 };
    const down_rates = [_]u8{ 8, 6 };
    const up_words = try tfq5.writeRowblkMeta(&up_rates, 3, 2, file[64..]);
    const down_words = try tfq5.writeRowblkMeta(&down_rates, 2, 3, file[256..]);
    const hdr = std.mem.zeroInit(tfq5.Tfp5Header, .{ .total_scale_halfs = 64, .total_weight_words = 100_000 });
    const metas = [_]tfq5.Tfp5TensorMeta{
        meta("layers.0.mlp.up_proj", 384, 256, 0, 0, up_words, 64),
        meta("layers.0.mlp.down_proj", 256, 384, 6, up_words, down_words, 256),
    };
    var rates: std.ArrayList(u8) = .empty;
    defer rates.deinit(a);
    var woffs: std.ArrayList(u64) = .empty;
    defer woffs.deinit(a);
    var r_offs: [2]u32 = undefined;
    var w_offs: [2]u32 = undefined;
    try store.fillDenseRowblkTables(a, &hdr, &file, &metas, &r_offs, &w_offs, &rates, &woffs);
    try t.expectEqualSlices(u8, &(up_rates ++ down_rates), rates.items);
    try t.expectEqual(@as(usize, 7), woffs.items.len);
    try t.expectEqual(@as(u64, 0), woffs.items[0]);
    try t.expectEqual(up_words, woffs.items[3]);
    try t.expectEqual(@as(u64, 0), woffs.items[4]);
    try t.expectEqual(down_words, woffs.items[6]);
    try t.expectEqualSlices(u32, &.{ 0, 3 }, &r_offs);
    try t.expectEqualSlices(u32, &.{ 0, 4 }, &w_offs);
}
