// Host tests for NemoChonk CUDA --learn files: `.tfsnap` write/read hooks, refusals and the serve gate.
const std = @import("std");
const api = @import("engine_api");
const config = @import("../config.zig");
const snapshot = @import("snapshot.zig");
const lane = @import("tfsnap_lane.zig");
const learn = @import("tfsnap_learn.zig");
const se = @import("serve_engine.zig");

const t = std.testing;
const A = std.mem.Allocator;
const Snap = snapshot.Snap;

fn geometry(has_mtp: bool) lane.Geometry {
    var c = config.Config{};
    c.num_gdp = 2;
    c.gdp_heads = 2;
    c.gdp_qk_dim = 8;
    c.gdp_v_dim = 4;
    c.num_dsa = 2;
    c.hidden = 16;
    c.vocab = 24;
    return lane.Geometry.fromConfig(&c, c.gdp_heads, 32, has_mtp, 1);
}

fn filled(a: A, n: usize, salt: u8) ![]u8 {
    const out = try a.alloc(u8, n);
    for (out, 0..) |*x, i| x.* = @truncate(i *% 37 +% salt);
    return out;
}

/// A kept state as `snapshot.save` leaves it after `at` tokens, every part salted.
fn makeSnap(a: A, g: lane.Geometry, at: u32, salt: u8) !*Snap {
    const l = g.lens(at);
    const s = try a.create(Snap);
    const logits = try a.alloc(f32, g.vocab);
    for (logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) * -0.375 + @as(f32, @floatFromInt(salt));
    s.* = .{
        .at = at,
        .has_mtp = g.has_mtp,
        .last_argmax = 11 + @as(u32, salt),
        .gdp_s = try filled(a, l.gdp_s, salt),
        .gdp_conv = try filled(a, l.gdp_conv, salt +% 1),
        .dsa_kv = try filled(a, l.dsa_kv, salt +% 2),
        .dsa_ix = try filled(a, l.dsa_ix, salt +% 3),
        .mtp_kv = try filled(a, l.mtp_kv, salt +% 4),
        .mtp_ix = try filled(a, l.mtp_ix, salt +% 5),
        .h_last = try filled(a, l.h_last, salt +% 6),
        .last_logits = logits,
    };
    return s;
}

fn expectSameSnap(want: *const Snap, got: *const Snap) !void {
    try t.expectEqual(want.at, got.at);
    try t.expectEqual(want.has_mtp, got.has_mtp);
    try t.expectEqual(want.last_argmax, got.last_argmax);
    for ([_][2][]const u8{
        .{ want.gdp_s, got.gdp_s },   .{ want.gdp_conv, got.gdp_conv }, .{ want.dsa_kv, got.dsa_kv },
        .{ want.dsa_ix, got.dsa_ix }, .{ want.mtp_kv, got.mtp_kv },     .{ want.mtp_ix, got.mtp_ix },
        .{ want.h_last, got.h_last },
    }) |pair| try t.expectEqualSlices(u8, pair[0], pair[1]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.last_logits), std.mem.sliceAsBytes(got.last_logits));
    try t.expect(got.df2 == null);
}

const model: [32]u8 = @splat(0x4c);

fn tmpDirPath(a: A, tmp: *const t.TmpDir) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path}, 0);
}

test "nemochonk learn: a kept state round-trips through its .tfsnap file bit-identically, with no .part left" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(a, &tmp);
    const g = geometry(true);
    const disk: learn.Disk = .{ .io = t.io, .gpa = t.allocator, .geometry = g, .model_digest = model };
    const snap = try makeSnap(a, g, 9, 21);
    try disk.write(snap, dir, 0xfeed);
    var name_buf: [64]u8 = undefined;
    const bytes = try tmp.dir.readFileAlloc(t.io, "000000000000feed.bin", a, .unlimited);
    try t.expectEqualStrings("TFSN", bytes[0..4]);
    try t.expectError(error.FileNotFound, tmp.dir.statFile(t.io, try std.fmt.bufPrint(&name_buf, "{x:0>16}.bin.part", .{@as(u64, 0xfeed)}), .{}));
    const back = try disk.read(dir, 0xfeed, 9);
    defer back.deinit(t.allocator);
    try expectSameSnap(snap, back);

    try disk.write(snap, dir, 0xfeed);
    const again = try tmp.dir.readFileAlloc(t.io, "000000000000feed.bin", a, .unlimited);
    try t.expectEqualSlices(u8, bytes, again);
}

test "nemochonk learn: reading refuses position, key, model, layout, quant and corruption mismatches" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(a, &tmp);
    const g = geometry(true);
    const disk: learn.Disk = .{ .io = t.io, .gpa = t.allocator, .geometry = g, .model_digest = model };
    try disk.write(try makeSnap(a, g, 5, 3), dir, 1);
    try t.expectError(error.LearnedPositionMismatch, disk.read(dir, 1, 6));
    const bytes = try tmp.dir.readFileAlloc(t.io, "0000000000000001.bin", a, .unlimited);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "0000000000000002.bin", .data = bytes });
    try t.expectError(error.LaneKeyMismatch, disk.read(dir, 2, 5));

    var other = disk;
    other.model_digest[0] ^= 1;
    try t.expectError(error.ModelDigestMismatch, other.read(dir, 1, 5));
    other = disk;
    other.geometry = geometry(false);
    try t.expectError(error.ContractDigestMismatch, other.read(dir, 1, 5));
    other = disk;
    other.geometry.fp8_indexer = !g.fp8_indexer;
    try t.expectError(error.ContractDigestMismatch, other.read(dir, 1, 5));
    other = disk;
    other.geometry.max_ctx = 4;
    try t.expectError(error.LaneShapeMismatch, other.read(dir, 1, 5));

    const bad = try a.dupe(u8, bytes);
    bad[bad.len - 40] ^= 0x80;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "0000000000000003.bin", .data = bad });
    try t.expectError(error.SnapshotChecksumMismatch, disk.read(dir, 3, 5));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "0000000000000004.bin", .data = bytes[0 .. bytes.len / 2] });
    if (disk.read(dir, 4, 5)) |s| {
        s.deinit(t.allocator);
        return error.TestUnexpectedResult;
    } else |_| {}
    try t.expectError(error.FileNotFound, disk.read(dir, 5, 5));
}

const FakeHost = struct {
    learned: ?struct { disk: learn.Disk } = null,

    fn bytes(_: *anyopaque, _: u32) u64 {
        return 0;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
        return error.Unused;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
    fn drop(_: *anyopaque, _: api.prompt_cache.Saved) void {}

    const base: api.prompt_cache.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop };
    const disk_vt = learn.withDisk(FakeHost, base);
};

test "nemochonk learn: the prompt-cache disk hooks write, reclaim, read and forget the same file" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmpDirPath(a, &tmp);
    const g = geometry(false);
    var host: FakeHost = .{ .learned = .{ .disk = .{ .io = t.io, .gpa = t.allocator, .geometry = g, .model_digest = model } } };
    const vt = FakeHost.disk_vt;
    try t.expect(vt.bytes == FakeHost.base.bytes and vt.save == FakeHost.base.save and vt.drop == FakeHost.base.drop);
    try t.expect(FakeHost.base.write == null and FakeHost.base.read == null);
    const snap = try makeSnap(a, g, 12, 40);
    try vt.write.?(&host, snap, dir, 0xabc);
    const st = try tmp.dir.statFile(t.io, "0000000000000abc.bin", .{});
    try t.expectEqual(st.size, try vt.reclaim.?(&host, dir, 0xabc));
    const saved = try vt.read.?(&host, dir, 0xabc, 12);
    const back: *Snap = @ptrCast(@alignCast(saved));
    defer back.deinit(t.allocator);
    try expectSameSnap(snap, back);
    try vt.forget_checked.?(&host, dir, 0xabc);
    try t.expectError(error.FileNotFound, tmp.dir.statFile(t.io, "0000000000000abc.bin", .{}));
    vt.forget.?(&host, dir, 0xabc);

    var off: FakeHost = .{};
    try t.expectError(error.NemochonkNotLearning, vt.write.?(&off, snap, dir, 1));
    try t.expectError(error.NemochonkNotLearning, vt.read.?(&off, dir, 1, 12));
}

test "nemochonk learn: --learn serves one rank without a drafter and with a prompt cache; other disk modes stay refused" {
    try t.expect(learn.refusal(.{ .dir = "x", .model_type = "nemochonk" }) == null);
    try t.expect(learn.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root" }) == null);
    try t.expect(se.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root" }) == null);
    const tp2 = se.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root", .tp = 2 }) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, tp2, "--tp 1") != null);
    const rank1 = learn.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root", .rank = 1 }) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, rank1, "--tp 1") != null);
    const conf = se.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root", .confidential = true }) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, conf, "--confidential") != null);
    const drafter = se.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root", .drafts = true, .drafter = "d" }) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, drafter, "--drafter") != null);
    const no_cache = se.refusal(.{ .dir = "x", .model_type = "nemochonk", .learn = "root", .prompt_cache_gib = 0 }) orelse return error.TestExpectedRefusal;
    try t.expect(std.mem.indexOf(u8, no_cache, "prompt cache") != null);
    for ([_]api.Open{
        .{ .dir = "x", .model_type = "nemochonk", .learn = "root", .learn_conversations = true },
        .{ .dir = "x", .model_type = "nemochonk", .recall = true },
        .{ .dir = "x", .model_type = "nemochonk", .slide = true },
    }) |o| try t.expect(std.mem.indexOf(u8, se.refusal(o) orelse return error.TestExpectedRefusal, "only --learn") != null);
}

test "nemochonk learn: the learned identity follows both the model digest and the lane contract" {
    const g = geometry(true);
    const id = learn.identity(model, g.contract());
    var m2 = model;
    m2[31] ^= 1;
    try t.expect(id != learn.identity(m2, g.contract()));
    try t.expect(id != learn.identity(model, geometry(false).contract()));
    try t.expectEqual(id, learn.identity(model, geometry(true).contract()));
}
