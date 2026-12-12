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
const rows = api.prompt_cache.rows;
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
    const src = snap.target.buf.contents();
    if (@intFromPtr(src) == 0) return error.Inkling2SnapshotNotShared;
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(out[o..][0..len], src[@intCast(g.off)..][0..len]);
        o += len;
    }
}

fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const b = metal(ptr);
    const snap = try b.gpa.create(SavedSnap);
    errdefer b.gpa.destroy(snap);
    snap.* = .{
        .target = try snapshot.blankShared(b.model.device, at),
        .drafter = if (b.drafter) |d| switch (d) {
            .dflash2 => .{ .dflash2 = .{ .from = at, .end = at, .bytes_held = 0 } },
            .dspark => null,
        } else null,
    };
    return snap;
}

fn blankBytes(_: *anyopaque, at: u32) u64 {
    return snapshot.bytes(at);
}

fn scatter(_: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const snap: *SavedSnap = @ptrCast(@alignCast(saved));
    const dst = snap.target.buf.contents();
    if (@intFromPtr(dst) == 0) return error.Inkling2SnapshotNotShared;
    var o: usize = 0;
    for (ranges) |g| {
        const len: usize = @intCast(g.len);
        @memcpy(dst[@intCast(g.off)..][0..len], in[o..][0..len]);
        o += len;
    }
}

/// Stable cache identity for Inkling 2 Mini Metal disk states: executable, shards, quant mode, device, and OS build.
pub fn identity(a: Allocator, io: std.Io, dir: []const u8, b: *const Metal) !u64 {
    var h = std.hash.Wyhash.init(0x6932_6d74);
    try platform.file_identity.current(&h, a, io);
    try @import("core").disk_checkpoint_identity.checkpoint(&h, a, io, dir);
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

pub fn gibBytes(g: f64) u64 {
    return @intFromFloat(@max(0.0, g) * @as(f64, 1 << 30));
}

/// Multi-threaded pread helper (`rows_file.parallelPread`) re-exported for Inkling 2 disk tests & benchmarks.
pub const parallelPread = rows.file.parallelPread;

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
