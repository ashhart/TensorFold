//! The manifest, an image's first section: which model it holds, which engine built it and for which chips.
const std = @import("std");

pub const schema_name = "tensorfold.image.v1";

pub const Model = struct {
    name: []const u8,
    /// The checkpoint's commit, or empty for a folder that has none.
    revision: []const u8,
    family: []const u8,
};

pub const Manifest = struct {
    schema: []const u8,
    /// The TensorFold version that built the kernels. Another version may call them differently.
    engine: []const u8,
    model: Model,
    /// The chips the image has kernels for, in table order.
    targets: []const []const u8,
};

pub fn encode(gpa: std.mem.Allocator, manifest: Manifest) error{OutOfMemory}![]u8 {
    return std.json.Stringify.valueAlloc(gpa, manifest, .{});
}

/// Reads a manifest in the exact bytes `encode` writes, so no two readers can take one file two ways.
pub fn parse(gpa: std.mem.Allocator, json: []const u8) error{ OutOfMemory, BadManifest }!std.json.Parsed(Manifest) {
    const parsed = std.json.parseFromSlice(Manifest, gpa, json, .{ .allocate = .alloc_always }) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadManifest,
    };
    errdefer parsed.deinit();
    const m = parsed.value;
    if (!std.mem.eql(u8, m.schema, schema_name)) return error.BadManifest;
    if (m.engine.len == 0 or m.model.name.len == 0 or m.model.family.len == 0) return error.BadManifest;
    for ([_][]const u8{ m.engine, m.model.name, m.model.revision, m.model.family }) |text| {
        if (!std.unicode.utf8ValidateSlice(text)) return error.BadManifest;
        for (text) |c| if (c < 0x20 or c == 0x7f) return error.BadManifest;
    }
    const again = try encode(gpa, m);
    defer gpa.free(again);
    if (!std.mem.eql(u8, again, json)) return error.BadManifest;
    return parsed;
}

test "tfimage manifest: one encoding reads back, and any other spelling is refused" {
    const gpa = std.testing.allocator;
    const good =
        \\{"schema":"tensorfold.image.v1","engine":"1.0.0","model":{"name":"a/b","revision":"","family":"c"},"targets":["apple-m5"]}
    ;
    const parsed = try parse(gpa, good);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("a/b", parsed.value.model.name);
    try std.testing.expectEqualStrings("apple-m5", parsed.value.targets[0]);
    const bad = [_][]const u8{
        "",
        "{}",
        good ++ "\n",
        \\{"schema":"tensorfold.image.v2","engine":"1.0.0","model":{"name":"a/b","revision":"","family":"c"},"targets":[]}
        ,
        \\{"schema":"tensorfold.image.v1","engine":"","model":{"name":"a/b","revision":"","family":"c"},"targets":[]}
        ,
        \\{"schema":"tensorfold.image.v1","engine":"1.0.0","model":{"name":"a\nb","revision":"","family":"c"},"targets":[]}
        ,
        \\{"schema":"tensorfold.image.v1","engine":"1.0.0","model":{"name":"\u0061/b","revision":"","family":"c"},"targets":[]}
        ,
        \\{"schema":"tensorfold.image.v1","engine":"1.0.0","model":{"name":[97],"revision":"","family":"c"},"targets":[]}
        ,
        \\{"schema":"tensorfold.image.v1","engine":"1.0.0","model":{"name":"a/b","revision":"","family":"c"},"targets":[],"x":1}
        ,
    };
    for (bad) |json| try std.testing.expectError(error.BadManifest, parse(gpa, json));
}
