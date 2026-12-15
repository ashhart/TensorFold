//! Test folders: the release's config and index, sparse safetensors (payload never written), payload-free sidecars.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");
const format = @import("tfq3_format").tfq6;

pub const config_json = @embedFile("fixtures/config.json");
pub const index_json = @embedFile("fixtures/model.safetensors.index.json");
pub const nonmoe = "model-nonmoe-00001-of-00001.safetensors";

/// A safetensors file with `tensors` back to back after the header and a sparse payload of their size.
pub fn safetensors(a: std.mem.Allocator, dir: std.Io.Dir, file: []const u8, tensors: []const names.Tensor) !void {
    const io = std.testing.io;
    var text: std.ArrayList(u8) = .empty;
    try text.append(a, '{');
    var off: u64 = 0;
    for (tensors, 0..) |t, i| {
        const shape = if (t.cols == 0) try std.fmt.allocPrint(a, "[{d}]", .{t.rows}) else try std.fmt.allocPrint(a, "[{d},{d}]", .{ t.rows, t.cols });
        try text.print(a, "{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{ if (i == 0) "" else ",", t.name, t.dtype.name(), shape, off, off + t.bytes() });
        off += t.bytes();
    }
    try text.append(a, '}');
    var f = try dir.createFile(io, file, .{});
    defer f.close(io);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, text.items.len, .little);
    try f.writePositionalAll(io, &len, 0);
    try f.writePositionalAll(io, text.items, 8);
    try f.setLength(io, 8 + text.items.len + off);
}

/// A whole sidecar container for `tensors` tensors with zero scales and words: records end before the scales.
pub fn container(tensors: u32) format.Tfp6Header {
    const scales = format.alignUp16k(64 + @as(u64, tensors) * @sizeOf(format.Tfp6TensorMeta));
    return .{ .magic = format.magic_tfp6, .version = format.format_version, .num_tensors = tensors, .flags = 0, .off_meta = 64, .off_scales = scales, .off_su_sv = scales, .off_weights = scales, .total_scale_halfs = 0, .total_weight_words = 0 };
}

/// A sparse sidecar of `size` bytes holding the header `h`: enough for admission, not for binding.
pub fn sidecarWith(dir: std.Io.Dir, file: []const u8, h: format.Tfp6Header, size: u64) !void {
    const io = std.testing.io;
    var f = try dir.createFile(io, file, .{});
    defer f.close(io);
    try f.writePositionalAll(io, std.mem.asBytes(&h), 0);
    try f.setLength(io, size);
}

/// The whole container for `tensors` tensors, sized to end where its (empty) scales and words begin.
pub fn sidecar(dir: std.Io.Dir, file: []const u8, tensors: u32) !void {
    const h = container(tensors);
    return sidecarWith(dir, file, h, h.off_weights);
}

/// One 16 KiB block declaring `tensors` tensors at byte 64 and every later section at its end: records cannot fit.
pub fn headerOnly(dir: std.Io.Dir, file: []const u8, tensors: u32) !void {
    var h = container(tensors);
    h.off_scales = format.align_16k;
    h.off_su_sv = format.align_16k;
    h.off_weights = format.align_16k;
    return sidecarWith(dir, file, h, format.align_16k);
}

/// The TFQ-4.50 release folder: its config.json and index, the non-expert file's header, moe_L01 to moe_L27.
pub fn release(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]const u8 {
    var why: []const u8 = "";
    const c = (try cfg.parse(a, config_json, &why)).?;
    return tfqFolder(a, tmp, c, config_json, index_json);
}

pub fn tfqFolder(a: std.mem.Allocator, tmp: *std.testing.TmpDir, c: cfg.Config, config: []const u8, index: []const u8) ![]const u8 {
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    try safetensors(a, tmp.dir, nonmoe, try names.list(a, c, .tfq));
    for (0..c.layers) |l| if (c.isMoe(l)) {
        var buf: [32]u8 = undefined;
        try sidecar(tmp.dir, try names.sidecarName(&buf, l), names.sidecarTensors(c));
    };
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

/// A small minicpm5_moe config.json: the release's keys at widths a BF16 folder can be built for in a test.
pub fn smallConfig(a: std.mem.Allocator, layers: u32, dense: u32) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe", "eos_token_id": [1, 2],
        \\ "hidden_act": "silu", "hidden_size": 256, "intermediate_size": 512, "max_position_embeddings": 4096,
        \\ "num_attention_heads": 4, "num_hidden_layers": {d}, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
        \\ "rope_scaling": null, "rope_theta": 5000000, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
        \\ "vocab_size": 1024, "head_dim": 64, "moe_intermediate_size": 128, "n_routed_experts": 4,
        \\ "n_shared_experts": 1, "num_experts_per_tok": 2, "first_k_dense_replace": {d},
        \\ "routed_scaling_factor": 3.66, "use_gated_attention": true}}
    , .{ layers, dense });
}

/// An index for `tensors`, all in `file`, with the total_size they add up to.
pub fn indexFor(a: std.mem.Allocator, tensors: []const names.Tensor, file: []const u8) ![]u8 {
    var text: std.ArrayList(u8) = .empty;
    try text.print(a, "{{\"metadata\": {{\"total_size\": {d}}}, \"weight_map\": {{", .{names.totalBytes(tensors)});
    for (tensors, 0..) |t, i| try text.print(a, "{s}\"{s}\": \"{s}\"", .{ if (i == 0) "" else ", ", t.name, file });
    try text.appendSlice(a, "}}");
    return text.items;
}
