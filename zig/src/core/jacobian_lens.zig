//! Jacobian lenses use safetensors with BF16 J.<zero-based layer> matrices and string metadata.
const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const Target = struct {
    model_id: []const u8,
    revision: []const u8,
    width: usize,
    layer_count: u32,
};

/// Validate the header against the target and return its sorted layer IDs, owned by the caller.
pub fn readLayers(gpa: std.mem.Allocator, io: std.Io, path: []const u8, target: Target) ![]u32 {
    var file = try safetensors.Metadata.read(gpa, io, path);
    defer file.deinit();
    const metadata = file.user_metadata orelse return error.BadLensMetadata;
    if (metadata != .object) return error.BadLensMetadata;
    const model_id = try metadataString(metadata.object, "model_id");
    const revision = try metadataString(metadata.object, "revision");
    _ = try metadataString(metadata.object, "fit_settings");
    if (!std.mem.eql(u8, model_id, target.model_id)) return error.LensModelMismatch;
    if (!std.mem.eql(u8, revision, target.revision)) return error.LensRevisionMismatch;
    if (file.names.count() == 0) return error.EmptyLens;

    const layers = try gpa.alloc(u32, file.names.count());
    errdefer gpa.free(layers);
    for (file.names.keys(), file.names.values(), layers) |name, entry, *layer| {
        layer.* = try layerId(name);
        if (layer.* >= target.layer_count) return error.LensLayerOutOfRange;
        if (entry.dtype != .bf16) return error.LensDTypeMismatch;
        if (target.width == 0 or entry.rank != 2 or entry.shape[0] != target.width or entry.shape[1] != target.width)
            return error.LensWidthMismatch;
    }
    std.mem.sort(u32, layers, {}, std.sort.asc(u32));
    return layers;
}

fn metadataString(metadata: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const value = metadata.get(key) orelse return error.BadLensMetadata;
    if (value != .string or value.string.len == 0) return error.BadLensMetadata;
    return value.string;
}

fn layerId(name: []const u8) !u32 {
    if (!std.mem.startsWith(u8, name, "J.")) return error.BadLensLayerName;
    const suffix = name[2..];
    if (suffix.len == 0 or (suffix.len > 1 and suffix[0] == '0')) return error.BadLensLayerName;
    for (suffix) |c| if (!std.ascii.isDigit(c)) return error.BadLensLayerName;
    return std.fmt.parseInt(u32, suffix, 10) catch error.BadLensLayerName;
}

test {
    _ = @import("jacobian_lens_test.zig");
}
