//! Bundled DFlash2 sidecar auto-detection (<pack>/drafter/ or <pack>/dflash2/) for Inkling 2 Mini.
const std = @import("std");

pub const subdirs = [_][]const u8{ "drafter", "dflash2" };

/// TF_INK_AUTO_DRAFTER (default 1): auto-load a bundled DFlash2 sidecar when --drafter is omitted.
pub fn autoEnabled() !bool {
    return (try @import("sys").environment.read(u32, "TF_INK_AUTO_DRAFTER", 1)) != 0;
}

/// True when `dir` holds both a DFlash2 config.json (`dflash_config` object) and `model.safetensors`.
pub fn isBundledDFlash2(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20)) catch return false;
    defer a.free(bytes);
    var doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const df = doc.value.object.get("dflash_config") orelse return false;
    if (df != .object) return false;
    const w_path = std.fs.path.join(a, &.{ dir, "model.safetensors" }) catch return false;
    defer a.free(w_path);
    _ = std.Io.Dir.cwd().statFile(io, w_path, .{}) catch return false;
    return true;
}

/// Returns the first valid bundled DFlash2 sidecar under `pack_dir`, or null when none exists.
pub fn detect(a: std.mem.Allocator, io: std.Io, pack_dir: []const u8) !?[]const u8 {
    for (subdirs) |sub| {
        const cand = try std.fs.path.join(a, &.{ pack_dir, sub });
        if (isBundledDFlash2(a, io, cand)) return cand;
        a.free(cand);
    }
    return null;
}

pub const Resolved = struct {
    dir: ?[]const u8 = null,
    automatic: bool = false,
};

/// Resolves Inkling 2 Mini drafter path: explicit --drafter wins, else bundled sidecar when enabled.
pub fn resolveWith(
    a: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    explicit: ?[]const u8,
    drafter_name: ?[]const u8,
    drafts: bool,
    auto_on: bool,
) !Resolved {
    if (!drafts) return .{};
    if (explicit) |d| return if (std.mem.eql(u8, d, "none")) .{} else .{ .dir = d };
    if (drafter_name) |n| if (std.mem.eql(u8, n, "none")) return .{};
    if (!auto_on) return .{};
    const found = try detect(a, io, pack_dir) orelse return .{};
    return .{ .dir = found, .automatic = true };
}

pub fn resolve(
    a: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    explicit: ?[]const u8,
    drafter_name: ?[]const u8,
    drafts: bool,
) !Resolved {
    return resolveWith(a, io, pack_dir, explicit, drafter_name, drafts, try autoEnabled());
}

test "drafter sidecar: detects bundled drafter/ and dflash2/ and leaves plain packs untouched" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.createDirPath(io, "plain");
    const plain = try std.fs.path.join(a, &.{ root, "plain" });
    try std.testing.expect((try detect(a, io, plain)) == null);

    try tmp.dir.createDirPath(io, "only_df2/dflash2");
    try tmp.dir.writeFile(io, .{ .sub_path = "only_df2/dflash2/config.json", .data = "{\"dflash_config\":{}}" });
    const only_df2 = try std.fs.path.join(a, &.{ root, "only_df2" });
    // missing model.safetensors stays undetected
    try std.testing.expect((try detect(a, io, only_df2)) == null);
    try tmp.dir.writeFile(io, .{ .sub_path = "only_df2/dflash2/model.safetensors", .data = "" });
    const got_df2 = try resolveWith(a, io, only_df2, null, null, true, true);
    try std.testing.expect(got_df2.automatic);
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ only_df2, "dflash2" }), got_df2.dir.?);

    // drafter/ takes priority when both drafter/ and dflash2/ exist
    try tmp.dir.createDirPath(io, "only_df2/drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "only_df2/drafter/config.json", .data = "{\"dflash_config\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "only_df2/drafter/model.safetensors", .data = "" });
    const got_both = try resolveWith(a, io, only_df2, null, null, true, true);
    try std.testing.expect(got_both.automatic);
    try std.testing.expectEqualStrings(try std.fs.path.join(a, &.{ only_df2, "drafter" }), got_both.dir.?);

    // explicit override, --drafter none, --no-drafts, and TF_INK_AUTO_DRAFTER=0
    const ov = try resolveWith(a, io, only_df2, "/custom/df2", null, true, true);
    try std.testing.expect(!ov.automatic);
    try std.testing.expectEqualStrings("/custom/df2", ov.dir.?);
    try std.testing.expect((try resolveWith(a, io, only_df2, "none", null, true, true)).dir == null);
    try std.testing.expect((try resolveWith(a, io, only_df2, null, "none", true, true)).dir == null);
    try std.testing.expect((try resolveWith(a, io, only_df2, null, null, false, true)).dir == null);
    try std.testing.expect((try resolveWith(a, io, only_df2, null, null, true, false)).dir == null);

    // non-dflash2 config.json in drafter/ is ignored
    try tmp.dir.createDirPath(io, "bad/drafter");
    try tmp.dir.writeFile(io, .{ .sub_path = "bad/drafter/config.json", .data = "{\"model_type\":\"other\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "bad/drafter/model.safetensors", .data = "" });
    try std.testing.expect((try detect(a, io, try std.fs.path.join(a, &.{ root, "bad" }))) == null);
}
