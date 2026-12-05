//! The convert subcommand: an MLX or Hugging Face checkpoint to TensorFold TFQ.
const main_mod = @import("main.zig");
const conv_mod = @import("convert.zig");
const std = @import("std");
const tfq3_conv = @import("tfq3_convert.zig");

pub fn cmdConvert(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var format: []const u8 = "tfq";
    var bits: usize = 4;
    var gs: usize = 64;
    var profile: []const u8 = "";
    var head_bits: usize = 0;
    var quantize_head = true;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--format") and i + 1 < rest.len) {
            i += 1;
            format = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--bits") and i + 1 < rest.len) {
            i += 1;
            bits = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--group-size") and i + 1 < rest.len) {
            i += 1;
            gs = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--profile") and i + 1 < rest.len) {
            i += 1;
            profile = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--head-bits") and i + 1 < rest.len) {
            i += 1;
            head_bits = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--keep-head-bf16")) {
            quantize_head = false;
        }
    }

    if (std.mem.eql(u8, format, "tfq") or std.mem.eql(u8, format, "tfq3")) {
        const stats = try tfq3_conv.convertModelTfq3(a, src_dir, dst_dir, .{
            .bits = bits,
            .profile = profile,
            .head_bits = head_bits,
            .quantize_head = quantize_head,
        });
        std.debug.print("Converted {s} -> {s} (TFQ)\n", .{ src_dir, dst_dir });
        std.debug.print("  Tensors: {d} TFQ ({s}{d}-bit, mean SNR {d:.2} dB) + {d} BF16 residual across {d} shard(s)\n", .{
            stats.tensors_tfq3,
            if (profile.len > 0) profile else "",
            bits,
            stats.mean_snr_db,
            stats.tensors_residual,
            stats.shards_written,
        });
        std.debug.print("  Size   : {d:.1} MiB -> {d:.1} MiB ({d:.2}x compression) in {d:.0} ms\n", .{
            @as(f64, @floatFromInt(stats.bytes_in)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(stats.bytes_out)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(stats.bytes_in)) / @max(1.0, @as(f64, @floatFromInt(stats.bytes_out))),
            stats.elapsed_ms,
        });
        return 0;
    }

    const stats = try conv_mod.convertModel(a, src_dir, dst_dir, .{ .bits = bits, .group_size = gs });
    std.debug.print("Converted {s} -> {s}\n", .{ src_dir, dst_dir });
    std.debug.print("  Tensors: {d} in ({d} quantized to {d}-bit g{d}) -> {d} out\n", .{
        stats.tensors_in, stats.tensors_quantized, bits, gs, stats.tensors_out,
    });
    std.debug.print("  Size   : {d:.1} MiB -> {d:.1} MiB ({d:.2}x compression) in {d:.0} ms\n", .{
        @as(f64, @floatFromInt(stats.bytes_in)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(stats.bytes_out)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(stats.bytes_in)) / @max(1.0, @as(f64, @floatFromInt(stats.bytes_out))),
        stats.elapsed_ms,
    });
    return 0;
}
