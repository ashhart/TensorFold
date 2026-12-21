//! macOS APFS purgeable capacity probe (`NSURLVolumeAvailableCapacityForImportantUsage`) with `df -k -P` fallback.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const Allocator = std.mem.Allocator;

/// Raw `df` capacity alongside APFS purgeable-aware important-usage capacity on macOS.
pub const MacCapacity = struct {
    raw_free_bytes: ?u64 = null,
    apfs_important_bytes: ?u64 = null,
    effective_free_bytes: ?u64 = null,
};

pub const CapacityProbeFn = *const fn (ctx: *const anyopaque, path: []const u8) ?u64;

/// Combines APFS important-available capacity with raw `df` fallback, preserving both measurements.
pub fn probeMacCapacityWith(
    path: []const u8,
    ctx: *const anyopaque,
    apfs_probe: CapacityProbeFn,
    df_probe: CapacityProbeFn,
) MacCapacity {
    const apfs = apfs_probe(ctx, path);
    const raw = df_probe(ctx, path);
    const effective: ?u64 = if (apfs) |imp|
        if (raw) |r| @max(imp, r) else imp
    else
        raw;
    return .{
        .raw_free_bytes = raw,
        .apfs_important_bytes = apfs,
        .effective_free_bytes = effective,
    };
}

/// Queries macOS APFS important-usage capacity via Foundation ObjC and raw `df -k -P` fallback.
pub fn probeMacCapacity(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    run_cmd: *const fn (Allocator, std.Io, []const []const u8) ?[]u8,
    parse_df: *const fn ([]const u8) ?u64,
) MacCapacity {
    const Ctx = struct {
        a: Allocator,
        io: std.Io,
        run_cmd: *const fn (Allocator, std.Io, []const []const u8) ?[]u8,
        parse_df: *const fn ([]const u8) ?u64,

        fn runApfs(ptr: *const anyopaque, target: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            return queryApfsImportantBytes(self.a, target);
        }

        fn runDf(ptr: *const anyopaque, target: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            const out = self.run_cmd(self.a, self.io, &.{ "/bin/df", "-k", "-P", target }) orelse return null;
            return self.parse_df(out);
        }
    };
    const ctx: Ctx = .{ .a = a, .io = io, .run_cmd = run_cmd, .parse_df = parse_df };
    return probeMacCapacityWith(path, &ctx, Ctx.runApfs, Ctx.runDf);
}

/// Dynamically queries `NSURLVolumeAvailableCapacityForImportantUsage` via Foundation ObjC on macOS.
pub fn queryApfsImportantBytes(a: Allocator, path: []const u8) ?u64 {
    if (comptime builtin.os.tag != .macos) return null;
    if (path.len == 0) return null;
    var libobjc = platform.DynLib.open("/usr/lib/libobjc.A.dylib") catch return null;
    defer libobjc.close();
    var foundation = platform.DynLib.open(
        "/System/Library/Frameworks/Foundation.framework/Foundation",
    ) catch return null;
    defer foundation.close();

    const PoolPush = *const fn () callconv(.c) ?*anyopaque;
    const PoolPop = *const fn (?*anyopaque) callconv(.c) void;
    const GetClass = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const RegSel = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const MsgFromUtf8 = *const fn (*anyopaque, *anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque;
    const MsgFileUrl = *const fn (*anyopaque, *anyopaque, *anyopaque, bool) callconv(.c) ?*anyopaque;
    const MsgResVal = *const fn (
        *anyopaque,
        *anyopaque,
        *?*anyopaque,
        *anyopaque,
        *?*anyopaque,
    ) callconv(.c) bool;
    const MsgLongLong = *const fn (*anyopaque, *anyopaque) callconv(.c) i64;

    const push = libobjc.lookup(PoolPush, "objc_autoreleasePoolPush") orelse return null;
    const pop = libobjc.lookup(PoolPop, "objc_autoreleasePoolPop") orelse return null;
    const get_class = libobjc.lookup(GetClass, "objc_getClass") orelse return null;
    const reg_sel = libobjc.lookup(RegSel, "sel_registerName") orelse return null;
    const msg_raw = libobjc.lookup(*const anyopaque, "objc_msgSend") orelse return null;
    const key_sym = foundation.lookup(
        *const ?*anyopaque,
        "NSURLVolumeAvailableCapacityForImportantUsageKey",
    ) orelse return null;
    const key = key_sym.* orelse return null;

    const pool = push();
    defer pop(pool);

    const path_z = a.dupeSentinel(u8, path, 0) catch return null;
    defer a.free(path_z);

    const ns_string_cls = get_class("NSString") orelse return null;
    const ns_url_cls = get_class("NSURL") orelse return null;
    const sel_utf8 = reg_sel("stringWithUTF8String:") orelse return null;
    const sel_file_url = reg_sel("fileURLWithPath:isDirectory:") orelse return null;
    const sel_get_res = reg_sel("getResourceValue:forKey:error:") orelse return null;
    const sel_ll = reg_sel("longLongValue") orelse return null;

    const msg_utf8: MsgFromUtf8 = @ptrCast(@alignCast(msg_raw));
    const msg_url: MsgFileUrl = @ptrCast(@alignCast(msg_raw));
    const msg_res: MsgResVal = @ptrCast(@alignCast(msg_raw));
    const msg_ll: MsgLongLong = @ptrCast(@alignCast(msg_raw));

    const ns_path = msg_utf8(ns_string_cls, sel_utf8, path_z.ptr) orelse return null;
    const url = msg_url(ns_url_cls, sel_file_url, ns_path, true) orelse return null;
    var value: ?*anyopaque = null;
    var err_obj: ?*anyopaque = null;
    if (!msg_res(url, sel_get_res, &value, key, &err_obj)) return null;
    const number_obj = value orelse return null;
    const bytes = msg_ll(number_obj, sel_ll);
    if (bytes < 0) return null;
    return @intCast(bytes);
}

/// Formats both raw `df` and APFS important-available byte counts (with purgeable delta) for diagnostics.
pub fn formatCapacityDetail(a: Allocator, cap: MacCapacity) Allocator.Error!?[]u8 {
    if (cap.raw_free_bytes == null and cap.apfs_important_bytes == null) return null;
    const gib: f64 = @floatFromInt(@as(u64, 1) << 30);
    if (cap.raw_free_bytes) |raw| {
        if (cap.apfs_important_bytes) |imp| {
            if (imp > raw) {
                return try std.fmt.allocPrint(
                    a,
                    "raw {d:.1} GiB, APFS important-available {d:.1} GiB ({d:.1} GiB purgeable)",
                    .{
                        @as(f64, @floatFromInt(raw)) / gib,
                        @as(f64, @floatFromInt(imp)) / gib,
                        @as(f64, @floatFromInt(imp - raw)) / gib,
                    },
                );
            }
            return try std.fmt.allocPrint(
                a,
                "raw {d:.1} GiB, APFS important-available {d:.1} GiB",
                .{ @as(f64, @floatFromInt(raw)) / gib, @as(f64, @floatFromInt(imp)) / gib },
            );
        }
        return try std.fmt.allocPrint(a, "raw {d:.1} GiB (df fallback)", .{@as(f64, @floatFromInt(raw)) / gib});
    }
    return try std.fmt.allocPrint(
        a,
        "APFS important-available {d:.1} GiB",
        .{@as(f64, @floatFromInt(cap.apfs_important_bytes.?)) / gib},
    );
}

/// Formats macOS APFS capacity detail across cache and spill probes for `doctor` reports.
pub fn formatStorageDetail(
    a: Allocator,
    cache_raw: ?u64,
    cache_imp: ?u64,
    spill_raw: ?u64,
    spill_imp: ?u64,
) Allocator.Error!?[]u8 {
    if (cache_imp == null and spill_imp == null) return null;
    const c_detail = if (cache_imp != null)
        try formatCapacityDetail(a, .{ .raw_free_bytes = cache_raw, .apfs_important_bytes = cache_imp })
    else
        null;
    defer if (c_detail) |d| a.free(d);
    const same = cache_raw == spill_raw and cache_imp == spill_imp;
    const s_detail = if (spill_imp != null and (!same or c_detail == null))
        try formatCapacityDetail(a, .{ .raw_free_bytes = spill_raw, .apfs_important_bytes = spill_imp })
    else
        null;
    defer if (s_detail) |d| a.free(d);
    if (c_detail) |cd| {
        if (s_detail) |sd| return try std.fmt.allocPrint(a, "APFS capacity: cache {s}; spill {s}", .{ cd, sd });
        return try std.fmt.allocPrint(a, "APFS capacity: {s}", .{cd});
    }
    if (s_detail) |sd| return try std.fmt.allocPrint(a, "APFS capacity (spill): {s}", .{sd});
    return null;
}

test "doctor apfs: prefers purgeable important-available bytes and preserves raw df measurement" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const Stub = struct {
        apfs: ?u64,
        raw: ?u64,

        fn getApfs(ptr: *const anyopaque, _: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            return self.apfs;
        }
        fn getDf(ptr: *const anyopaque, _: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            return self.raw;
        }
    };

    const purgeable: Stub = .{ .apfs = 180 * gib, .raw = 4 * gib };
    const cap = probeMacCapacityWith("/Volumes/SystemData", &purgeable, Stub.getApfs, Stub.getDf);
    try t.expectEqual(@as(?u64, 4 * gib), cap.raw_free_bytes);
    try t.expectEqual(@as(?u64, 180 * gib), cap.apfs_important_bytes);
    try t.expectEqual(@as(?u64, 180 * gib), cap.effective_free_bytes);

    const detail = (try formatCapacityDetail(t.allocator, cap)).?;
    defer t.allocator.free(detail);
    try t.expect(std.mem.indexOf(u8, detail, "raw 4.0 GiB") != null);
    try t.expect(std.mem.indexOf(u8, detail, "APFS important-available 180.0 GiB") != null);
}

test "doctor apfs: falls back cleanly to df -k -P when Foundation query is unavailable" {
    const t = std.testing;
    const gib: u64 = 1 << 30;
    const Stub = struct {
        apfs: ?u64,
        raw: ?u64,

        fn getApfs(ptr: *const anyopaque, _: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            return self.apfs;
        }
        fn getDf(ptr: *const anyopaque, _: []const u8) ?u64 {
            const self: *const @This() = @ptrCast(@alignCast(ptr));
            return self.raw;
        }
    };

    const fallback: Stub = .{ .apfs = null, .raw = 64 * gib };
    const cap = probeMacCapacityWith("/Volumes/Data", &fallback, Stub.getApfs, Stub.getDf);
    try t.expectEqual(@as(?u64, 64 * gib), cap.raw_free_bytes);
    try t.expectEqual(@as(?u64, null), cap.apfs_important_bytes);
    try t.expectEqual(@as(?u64, 64 * gib), cap.effective_free_bytes);

    const detail = (try formatCapacityDetail(t.allocator, cap)).?;
    defer t.allocator.free(detail);
    try t.expect(std.mem.indexOf(u8, detail, "df fallback") != null);

    const none: Stub = .{ .apfs = null, .raw = null };
    const empty = probeMacCapacityWith("/Volumes/Missing", &none, Stub.getApfs, Stub.getDf);
    try t.expectEqual(@as(?u64, null), empty.effective_free_bytes);
    try t.expectEqual(@as(?[]u8, null), try formatCapacityDetail(t.allocator, empty));
}
