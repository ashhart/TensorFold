//! Inkling 2 Mini Metal disk prompt-cache image (`--prompt-cache-disk`): zero-copy `.shared` snapshots + pread.
const std = @import("std");
const api = @import("engine_api");
const platform = @import("sys");
const backend = @import("../families/inkling2/metal/backend.zig");
const snapshot = @import("../families/inkling2/metal/snapshot.zig");
const state = @import("../families/inkling2/metal/state.zig");
const ap = @import("../families/inkling2/metal/attention_plan.zig");
const kept = @import("../families/inkling2/kept_state.zig");
const plan = @import("../families/inkling2/plan.zig");
const kv = @import("inkling2_kv_splice.zig");
const df2_splice = @import("../families/inkling2/metal/dflash2_state_splice.zig");
const tfq5_store = @import("../core/tfq5_metal_store.zig");
const mtl = @import("metal");
const rows = api.prompt_cache.rows;
const VTable = api.prompt_cache.Snapshots.VTable;
const Metal = backend.Metal;
const SavedSnap = backend.SavedSnap;
const Allocator = std.mem.Allocator;

const heads_per_side: usize = state.kv_width / ap.head_dim; // 8 KV heads
const row_bytes: u32 = ap.head_dim * 2; // 128 * bf16 = 256 bytes

/// The disk row store's view of an Inkling 2 Mini Metal snapshot (exact `kept_state.Walk` order + conv states).
pub const image: rows.Image = .{
    .parts = parts,
    .gather = gather,
    .blank = blank,
    .blank_bytes = blankBytes,
    .scatter = scatter,
};

/// Only DFlash2 can restart from target rows alone after disk restore or splice.
pub fn needsDrafterState(drafter: ?backend.DrafterHandle) bool {
    return if (drafter) |d| d != .dflash2 else false;
}

pub fn on(want: bool, needs_snapshot: bool) bool {
    return want and !needs_snapshot;
}

/// Static `kv.vtable` plus rows; splice as `kv.on` admits; spliced entries never reach disk or `gather`.
pub fn vtable(kv_splice: bool) *const VTable {
    const T = struct {
        fn withRows(base: *const VTable) VTable {
            var v = base.*;
            v.rows = &image;
            return v;
        }
        const plain: VTable = withRows(kv.vtable(false));
        const spliced: VTable = withRows(kv.vtable(true));
    };
    return if (kv_splice) &T.spliced else &T.plain;
}

fn metal(ptr: *anyopaque) *Metal {
    return @ptrCast(@alignCast(ptr));
}

/// Appends `rows_image.Part` entries matching `snapshot.zig` (`kept_state.Walk` global planes, sliding rows, conv).
pub fn appendParts(schedule: *const plan.Plan, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) !void {
    const sliding_rows = kept.kept(false, state.sliding_window, at);
    const sliding_visit_bytes: u64 = 2 * heads_per_side * sliding_rows * row_bytes;
    const global_head_bytes: u64 = @as(u64, at) * row_bytes;
    for (0..state.visit_slots) |slot| {
        const is_global = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        if (is_global) {
            for (0..2 * heads_per_side) |_| {
                try out.append(a, .{ .bytes = global_head_bytes, .row = row_bytes, .window = 0 });
            }
        } else {
            try out.append(a, .{ .bytes = sliding_visit_bytes, .row = 0 });
        }
    }
    try out.append(a, .{ .bytes = state.conv_bytes, .row = 0 });
}

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    try appendParts(&metal(ptr).model.weight_plan, at, out, a);
}

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    try metal(ptr).drainQueue();
    const snap: *const SavedSnap = @ptrCast(@alignCast(saved));
    try checkRanges(snap.target.bytes, ranges, out.len);
    const src = try sharedBytes(snap);
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(out[o..][0..len], src[@intCast(g.off)..][0..len]);
        o += len;
    }
}

/// Every range within `total`, their lengths summing to `payload` (as `kept_disk.checkRanges`, another module's).
fn checkRanges(total: u64, ranges: []const rows.image.Range, payload: usize) !void {
    var sum: u64 = 0;
    for (ranges) |r| {
        if (r.off > total or r.len > total - r.off) return error.Inkling2SnapshotGeometry;
        sum = std.math.add(u64, sum, r.len) catch return error.Inkling2SnapshotGeometry;
    }
    if (sum != payload) return error.Inkling2SnapshotGeometry;
}

/// Host bytes of a `.shared` snapshot; GPU-private ones (spliced, RAM-only) are refused before `contents` (NULL there).
fn sharedBytes(snap: *const SavedSnap) ![*]u8 {
    const storage_mode_shared: usize = 0; // MTLStorageModeShared
    const buf = snap.target.buf;
    if (mtl.objc.msg(usize, buf.id, "storageMode", .{}) != storage_mode_shared) return error.Inkling2SnapshotNotShared;
    return buf.contents();
}

fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const b = metal(ptr);
    if (needsDrafterState(b.drafter)) return error.Inkling2DiskUnsupportedDrafter;
    const snap = try b.gpa.create(SavedSnap);
    errdefer b.gpa.destroy(snap);
    snap.* = .{ .target = try snapshot.blankShared(b.model.device, at), .drafter = if (b.drafter != null) .{ .dflash2 = df2_splice.emptyAt(at) } else null };
    return snap;
}

fn blankBytes(_: *anyopaque, at: u32) u64 {
    return snapshot.bytes(at);
}

fn scatter(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const snap: *const SavedSnap = @ptrCast(@alignCast(saved));
    try checkRanges(snap.target.bytes, ranges, in.len);
    const dst = try sharedBytes(snap);
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(dst[@intCast(g.off)..][0..len], in[o..][0..len]);
        o += len;
    }
}

/// Stable cache identity for Inkling 2 Mini Metal disk states: executable, loaded files, quant, device and OS build.
pub fn identity(a: Allocator, io: std.Io, dir: []const u8, b: *const Metal) !u64 {
    var h = std.hash.Wyhash.init(0x6932_6d74);
    try platform.file_identity.current(&h, a, io);
    const checkpoint = @import("core").disk_checkpoint_identity;
    try checkpoint.promptFiles(&h, a, io, dir);
    try checkpoint.forLoader(&h, a, io, dir); // the safetensors shards `model.zig` opens
    const m = b.model;
    try activeFiles(&h, a, io, dir, &m.weight_plan, .{ .v3 = m.tfq3_tables != null, .v4 = m.tfq4_tables != null, .v5 = m.tfq5_tables != null });
    const quant_tag: u64 = @backingInt(b.model.config.quant);
    const units_tag: u64 = @intFromBool(b.model.experts.units != null);
    const slots_tag: u64 = state.visit_slots;
    const win_tag: u64 = state.sliding_window;
    for ([_]u64{ quant_tag, units_tag, slots_tag, win_tag }) |w| h.update(std.mem.asBytes(&w));
    var os: [64]u8 = undefined;
    h.update(api.prompt_imprint.osBuild(&os));
    h.update(std.mem.span(b.model.device.name()));
    h.update("inkling2_loop:metal:v1");
    return h.final();
}

/// Which TFQ tables `model.zig` loaded: `pw_v3_tables.bin`, `pw_v4_e8p_tables.bin`, `pw_v5_tables.bin`.
pub const Tables = struct { v3: bool, v4: bool, v5: bool };

/// Stamps the TFQ3/4 `.tffpw` and TFQ5 `.tffp5` expert shards each layer's precision loads, and the loaded tables.
pub fn activeFiles(h: *std.hash.Wyhash, a: Allocator, io: std.Io, dir: []const u8, schedule: *const plan.Plan, tables: Tables) !void {
    var name: [32]u8 = undefined;
    for (schedule.layers[0..schedule.n], 0..) |l, i| switch (l.precision) {
        .tfq5 => {
            const path = tfq5_store.findMoeShard(a, io, dir, i) orelse return error.Inkling2Tfq5ShardMissing;
            defer a.free(path);
            try stamp(h, a, io, dir, std.fs.path.basename(path));
        },
        .tfq3 => try stamp(h, a, io, dir, try std.fmt.bufPrint(&name, "layer_{d:0>2}.tffpw", .{i})),
        else => {},
    };
    if (tables.v3) try stamp(h, a, io, dir, "pw_v3_tables.bin");
    if (tables.v4) try stamp(h, a, io, dir, "pw_v4_e8p_tables.bin");
    if (tables.v5) try stamp(h, a, io, dir, "pw_v5_tables.bin");
}

/// A file's name and stat stamp (size, inode, mtime, ctime), as `disk_checkpoint_identity` stamps shards.
fn stamp(h: *std.hash.Wyhash, a: Allocator, io: std.Io, dir: []const u8, name: []const u8) !void {
    const path = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(path);
    const info = try std.Io.Dir.cwd().statFile(io, path, .{});
    const s = [4]i128{ info.size, info.inode, info.mtime.nanoseconds, info.ctime.nanoseconds };
    h.update(name);
    h.update(std.mem.sliceAsBytes(&s));
}

pub fn gibBytes(g: f64) u64 {
    return @intFromFloat(@max(0.0, g) * @as(f64, 1 << 30));
}

/// Multi-threaded pread helper (`rows_file.parallelPread`) re-exported for Inkling 2 disk tests & benchmarks.
pub const parallelPread = rows.file.parallelPread;

test "inkling2_disk: Semi-AR and DSpark never restore a target-only snapshot" {
    try std.testing.expect(!needsDrafterState(null));
    try std.testing.expect(!needsDrafterState(.{ .dflash2 = undefined }));
    for ([_]backend.DrafterHandle{ .{ .semiar = undefined }, .{ .dspark = undefined } }) |d| {
        var b: Metal = undefined;
        b.drafter = d;
        const needs_snapshot = needsDrafterState(b.drafter);
        try std.testing.expect(!on(true, needs_snapshot));
        try std.testing.expect(!kv.on(true, needs_snapshot));
        try std.testing.expectError(error.Inkling2DiskUnsupportedDrafter, blank(&b, 2048));
    }
}

test "inkling2_disk: --prompt-cache-disk keeps main's splice vtables and DSpark admission, adding only rows" {
    for ([_]bool{ false, true }) |env_on| for ([_]bool{ false, true }) |is_dspark| {
        const kv_splice = kv.on(env_on, is_dspark);
        const ram = kv.vtable(kv_splice);
        const disk = vtable(kv_splice);
        try std.testing.expect(ram.rows == null);
        try std.testing.expectEqual(@intFromPtr(&image), @intFromPtr(disk.rows.?));
        try std.testing.expectEqual(disk, vtable(kv_splice));
        try std.testing.expectEqual(@intFromPtr(ram.bytes), @intFromPtr(disk.bytes));
        try std.testing.expectEqual(@intFromPtr(ram.save), @intFromPtr(disk.save));
        try std.testing.expectEqual(@intFromPtr(ram.restore), @intFromPtr(disk.restore));
        try std.testing.expectEqual(@intFromPtr(ram.drop), @intFromPtr(disk.drop));
        try std.testing.expectEqual(ram.splice == null, disk.splice == null);
        if (ram.splice) |f| try std.testing.expectEqual(@intFromPtr(f), @intFromPtr(disk.splice.?));
        // DSpark admission: neither splice nor the disk cache, whatever TF_INK2_KV_SPLICE and --prompt-cache-disk say.
        try std.testing.expectEqual(env_on and !is_dspark, disk.splice != null);
        try std.testing.expectEqual(!is_dspark, on(true, is_dspark));
        try std.testing.expect(!on(false, is_dspark));
        if (is_dspark) try std.testing.expect(!kv_splice and !on(true, is_dspark));
        const r = kv.rules(256, kv_splice, false);
        try std.testing.expectEqual(if (kv_splice) api.prompt_cache.splice.inkling2_min_tail else 0, r.splice_min_tail);
    };
}

test "inkling2_disk: identity stamps the active TFQ4 and TFQ5 shards and tables, without requiring TFQ3 tables" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cfg = @import("../families/inkling2/config.zig");
    var why: cfg.Why = .{};
    const parsed = try cfg.parse(a, @embedFile("../families/inkling2/fixtures/mini_config.json"), &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    precisions[0] = .tfq3; // a TFQ4 layer: `layer_00.tffpw` read through `pw_v4_e8p_tables.bin`, no `pw_v3_tables.bin`
    precisions[1] = .tfq5;
    const schedule = try plan.build(&parsed.text, &precisions);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var tfp5: [16]u8 = @splat(0);
    std.mem.writeInt(u32, tfp5[0..4], @import("tfq3_format").tfq5.magic_tfp5, .little);
    std.mem.writeInt(u32, tfp5[4..8], @import("tfq3_format").tfq5.format_version, .little);
    std.mem.writeInt(u32, tfp5[8..12], 1, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = &tfp5 });
    try tmp.dir.writeFile(io, .{ .sub_path = "layer_00.tffpw", .data = "tfq4" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v4_e8p_tables.bin", .data = "v4" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v5_tables.bin", .data = "v5" });
    const tables: Tables = .{ .v3 = false, .v4 = true, .v5 = true };
    const Id = struct {
        fn of(d: []const u8, p: *const plan.Plan, t: Tables) !u64 {
            var h = std.hash.Wyhash.init(0);
            try activeFiles(&h, std.testing.allocator, std.testing.io, d, p, t);
            return h.final();
        }
    };
    const first = try Id.of(dir, &schedule, tables);
    try std.testing.expectEqual(first, try Id.of(dir, &schedule, tables));
    // each active file is in the identity: rewriting any of them changes it
    var seen = first;
    for ([_][]const u8{ "pw_v4_e8p_tables.bin", "pw_v5_tables.bin", "layer_00.tffpw" }) |name| {
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "rewritten" });
        const now = try Id.of(dir, &schedule, tables);
        try std.testing.expect(now != seen);
        seen = now;
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = &(tfp5 ++ [_]u8{0}) });
    try std.testing.expect(try Id.of(dir, &schedule, tables) != seen);
    // a missing active shard fails the identity instead of naming another checkpoint's states
    try tmp.dir.deleteFile(io, "moe_L01.tffp5");
    try std.testing.expectError(error.Inkling2Tfq5ShardMissing, Id.of(dir, &schedule, tables));
}

test "inkling2_disk: parts byte total and global/sliding offsets match snapshot.bytes and kept_state.Walk" {
    const cfg = @import("../families/inkling2/config.zig");
    var why: cfg.Why = .{};
    const parsed = try cfg.parse(std.testing.allocator, @embedFile("../families/inkling2/fixtures/mini_config.json"), &why);
    var precisions: [24]plan.Precision = @splat(.nvfp4);
    for (20..24) |i| precisions[i] = .mxfp8;
    const schedule = try plan.build(&parsed.text, &precisions);

    var visits: [state.visit_slots]kept.Visit = undefined;
    for (&visits, 0..) |*v, slot| {
        const is_global = schedule.at(schedule.visit(@intCast(slot)).layer).kind == .global;
        v.* = .{ .k = 0, .v = 0, .heads = heads_per_side, .ring = if (is_global) 32768 else 2048, .row = row_bytes, .global = is_global };
    }

    var parts_list: std.ArrayList(rows.image.Part) = .empty;
    defer parts_list.deinit(std.testing.allocator);

    for ([_]u32{ 1, 256, 1023, 1024, 2048, 16384 }) |at| {
        parts_list.clearRetainingCapacity();
        try appendParts(&schedule, at, &parts_list, std.testing.allocator);
        var total: u64 = 0;
        var global_parts: usize = 0;
        for (parts_list.items) |p| {
            total += p.bytes;
            if (p.row == row_bytes and p.window == 0) global_parts += 1;
        }
        try std.testing.expectEqual(snapshot.bytes(at), total);
        try std.testing.expectEqual(@as(usize, 8 * 2 * heads_per_side), global_parts);
        try std.testing.expectEqual(kept.bytes(&visits, state.sliding_window, at) + state.conv_bytes, total);
    }
}

test "inkling2_disk: parallelPread reads multi-MiB file bit-identically across 8 threads" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const len: usize = 3 * 1024 * 1024 + 4096;
    const src = try a.alloc(u8, len);
    defer a.free(src);
    var prng = std.Random.DefaultPrng.init(0x1234_5678);
    prng.random().bytes(src);
    try tmp.dir.writeFile(io, .{ .sub_path = "kv_blob.bin", .data = src });

    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    const file_path = try std.fmt.allocPrintSentinel(a, "{s}/kv_blob.bin", .{dir_path}, 0);
    defer a.free(file_path);
    const fd = platform.c.open(file_path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    try std.testing.expect(fd >= 0);
    defer _ = platform.c.close(fd);

    const dst = try a.alignedAlloc(u8, .fromByteUnits(4096), len);
    defer a.free(dst);
    @memset(dst, 0);
    try std.testing.expect(parallelPread(fd, dst, 0, 8));
    try std.testing.expectEqualSlices(u8, src, dst);
}
