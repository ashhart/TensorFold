//! Small release and TFQ sidecar files for the real Metal layer loader's host ownership checks.
const std = @import("std");
const host = @import("dsv41");
const tfq = @import("core").tfq6_format;

pub fn config() host.config.Config {
    return .{
        .format = .release_fp8,
        .layers = 1,
        .hidden = 128,
        .heads = 2,
        .q_lora = 128,
        .o_lora = 128,
        .o_groups = 2,
        .expert_width = 128,
        .experts = 1,
        .topk = 1,
        .mtp_layers = 0,
        .compress_ratios = host.config.Ids.of(&.{0}),
        .kv_sources = host.config.Ids.of(&.{}),
        .index_sources = host.config.Ids.of(&.{}),
        .engram_layers = host.config.Ids.of(&.{}),
    };
}

pub fn write(dir: std.Io.Dir, c: *const host.config.Config) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var specs: std.ArrayList(host.pack.Spec) = .empty;
    const natives = try host.names.blockNatives(c, 0);
    for (natives.items()) |s| {
        const dims = try a.alloc(usize, s.rank);
        for (dims, s.dims()) |*dst, dim| dst.* = dim;
        const dtype: []const u8 = if (s.store == .norm or s.store == .param or s.store == .half) "BF16" else "F32";
        try specs.append(a, .{ .name = try std.fmt.allocPrint(a, "layers.0.{s}", .{s.suffix}), .dtype = dtype, .shape = dims });
    }
    const projs = [_]struct { []const u8, usize, usize }{
        .{ "attn.wq_a", c.q_lora, c.hidden },                   .{ "attn.wkv", c.head_dim, c.hidden },
        .{ "attn.wq_b", c.heads * c.head_dim, c.q_lora },       .{ "attn.wo_a", c.o_groups * c.o_lora, c.heads / c.o_groups * c.head_dim },
        .{ "attn.wo_b", c.hidden, c.o_groups * c.o_lora },      .{ "ffn.shared_experts.w1", c.expert_width, c.hidden },
        .{ "ffn.shared_experts.w2", c.hidden, c.expert_width }, .{ "ffn.shared_experts.w3", c.expert_width, c.hidden },
    };
    for (projs) |p| {
        const dims = try a.dupe(usize, &.{ p[1], p[2], p[1] / 32, p[2] / 32 });
        try specs.append(a, .{ .name = try std.fmt.allocPrint(a, "layers.0.{s}.weight", .{p[0]}), .dtype = "F8_E4M3", .shape = dims[0..2] });
        try specs.append(a, .{ .name = try std.fmt.allocPrint(a, "layers.0.{s}.scale", .{p[0]}), .dtype = "F8_E8M0", .shape = dims[2..4], .fill = 127 });
    }
    const bytes = try host.pack.image(a, specs.items);
    try dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = bytes });
    try sidecar(dir, a);
}

fn sidecar(dir: std.Io.Dir, a: std.mem.Allocator) !void {
    const words = try tfq.tensorU32Words(128, 128, 8);
    const header: tfq.Tfp6Header = .{
        .magic = tfq.magic_tfp6,
        .version = tfq.format_version,
        .num_tensors = 3,
        .flags = 0,
        .off_meta = 64,
        .off_scales = 16384,
        .off_su_sv = 32768,
        .off_weights = 32768,
        .total_scale_halfs = 3,
        .total_weight_words = 3 * words,
    };
    const bytes = try a.alloc(u8, @intCast(tfq.alignUp16k(header.off_weights + 3 * words * 4)));
    @memset(bytes, 0);
    @memcpy(bytes[0..64], std.mem.asBytes(&header));
    for ([_][]const u8{ "e000.gate", "e000.up", "e000.down" }, 0..) |name, i| {
        var meta = std.mem.zeroes(tfq.Tfp6TensorMeta);
        @memcpy(meta.name[0..name.len], name);
        meta.r = 128;
        meta.c = 128;
        meta.rate_x2 = 8;
        meta.sc_off = @intCast(i);
        meta.su_off = tfq.no_vec;
        meta.sv_off = tfq.no_vec;
        meta.word_off = i * words;
        meta.word_count = words;
        meta.weight_xxh64 = std.hash.XxHash64.hash(0, bytes[32768..][0..@intCast(words * 4)]);
        @memcpy(bytes[64 + 128 * i ..][0..128], std.mem.asBytes(&meta));
        std.mem.writeInt(u16, bytes[16384 + 2 * i ..][0..2], @bitCast(@as(f16, 1)), .little);
    }
    _ = try tfq.validateTfp6Shard(bytes);
    try dir.writeFile(std.testing.io, .{ .sub_path = "moe_L00.tffp6", .data = bytes });
}
