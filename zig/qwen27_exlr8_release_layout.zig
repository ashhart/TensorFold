//! kindlingai/qwen3.8-27b-exlr8-bit235@f107b46b49's folder as published: every path, each file a tiny stand-in.
const std = @import("std");

/// A stand-in manifest with the release's format and profile name; the real one's widths are not needed to route.
pub const manifest = "{\"format\":\"exlr8-v4-manifest\",\"name\":\"bit235\",\"layers\":{},\"dense\":{}}";
const top = [_][]const u8{ ".gitattributes", "LICENSE", "README.md", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json" };

/// Stand-in sizes: each layer file, the vocabulary, the MTP head and the tower.
pub const layer_bytes = 3;
pub const vocab_bytes = 5;
pub const mtp_bytes = 7;
pub const vision_bytes = 11;
pub const layers = 64;

/// Writes all 80 paths of the release under `dir`: no top-level safetensors and no index, as published.
pub fn write(dir: std.Io.Dir, io: std.Io) !void {
    for (top) |name| try dir.writeFile(io, .{ .sub_path = name, .data = "{}" });
    try dir.createDirPath(io, "manifests");
    try dir.writeFile(io, .{ .sub_path = "manifests/exlr8-manifest-bit235.json", .data = manifest });
    try dir.createDirPath(io, "dense");
    const pad: [16]u8 = @splat('x');
    var buf: [64]u8 = undefined;
    for (0..layers) |id| try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "dense/exlr8-dense-{d:0>3}.safetensors", .{id}), .data = pad[0..layer_bytes] });
    try dir.writeFile(io, .{ .sub_path = "dense/exlr8-vocab.safetensors", .data = pad[0..vocab_bytes] });
    try dir.writeFile(io, .{ .sub_path = "dense/exlr8-extra-mtp.safetensors", .data = pad[0..mtp_bytes] });
    try dir.writeFile(io, .{ .sub_path = "dense/exlr8-extra-vision.safetensors", .data = pad[0..vision_bytes] });
}
