//! Speed-up mode's slot commands: rank 0 sends each slot operation before it runs it; rank 1 runs the same, in order.
const std = @import("std");
const platform = @import("sys");
const eng = @import("engine.zig");
const slots_mod = @import("slots.zig");
const st = @import("state.zig");
const snapshot = @import("snapshot.zig");
const Engine = eng.Engine;
const Slots = slots_mod.Slots;
const Win = slots_mod.Win;
const Draft = slots_mod.Draft;

pub const Kind = enum(u32) { begin = 1, chunk, window, keep, draft, release, save, restore, drop, persist, load, forget, disk_need, disk_reclaim, disk_reserve, disk_finish, disk_other_next, disk_other_bytes, disk_other_remove, disk_other_used, copy_out };

/// Rank 0 of a pair sends the command; one Mac sends nothing.
pub fn send(e: *Engine, kind: Kind, words: []const u32) !void {
    const ep = e.ep orelse return;
    if (ep.rank != 0) return error.FollowsPeer;
    try e.checkPair();
    try ep.ctl.sendCommand(@backingInt(kind), words);
}

/// A window command: rank 0's last window digest, then each window's slot, pending token, held count and host drafts.
pub fn windowWords(out: *std.ArrayList(u32), gpa: std.mem.Allocator, digest: u64, wins: []const Win) !void {
    out.clearRetainingCapacity();
    try out.appendSlice(gpa, &.{ @truncate(digest), @truncate(digest >> 32), @intCast(wins.len) });
    for (wins) |w| {
        try out.appendSlice(gpa, &.{ w.slot, w.pending, w.held, @intCast(w.tokens.len) });
        try out.appendSlice(gpa, w.tokens);
    }
}

/// A window command's windows into `out` (their drafts point into `words`) and rank 0's digest.
pub fn readWindows(words: []const u32, out: []Win) !struct { digest: u64, n: usize } {
    if (words.len < 3 or words[2] == 0 or words[2] > out.len) return error.CommandOutOfStep;
    const n = words[2];
    var at: usize = 3;
    for (out[0..n]) |*w| {
        if (at + 4 > words.len or at + 4 + words[at + 3] > words.len) return error.CommandOutOfStep;
        w.* = .{ .slot = words[at], .pending = words[at + 1], .held = words[at + 2], .tokens = words[at + 4 ..][0..words[at + 3]] };
        at += 4 + words[at + 3];
    }
    if (at != words.len) return error.CommandOutOfStep;
    return .{ .digest = @as(u64, words[0]) | @as(u64, words[1]) << 32, .n = n };
}

/// A draft command: each stream's slot, whether it absorbs the prompt's last row, its depth and its next tokens.
pub fn draftWords(out: *std.ArrayList(u32), gpa: std.mem.Allocator, reqs: []const Draft) !void {
    out.clearRetainingCapacity();
    try out.append(gpa, @intCast(reqs.len));
    for (reqs) |r| {
        try out.appendSlice(gpa, &.{ r.slot, @intFromBool(r.prompt), r.depth, @intCast(r.follow.len) });
        try out.appendSlice(gpa, r.follow);
    }
}

/// A draft command's streams into `out` (their tokens point into `words`).
pub fn readDrafts(words: []const u32, out: []Draft) !usize {
    if (words.len < 1 or words[0] == 0 or words[0] > out.len) return error.CommandOutOfStep;
    var at: usize = 1;
    for (out[0..words[0]]) |*d| {
        if (at + 4 > words.len or at + 4 + words[at + 3] > words.len) return error.CommandOutOfStep;
        d.* = .{ .slot = words[at], .prompt = words[at + 1] != 0, .depth = words[at + 2], .follow = words[at + 4 ..][0..words[at + 3]] };
        at += 4 + words[at + 3];
    }
    if (at != words.len) return error.CommandOutOfStep;
    return words[0];
}

/// Rank 1's learned root is covered when rank 0 names the same root of its active transaction lease.
pub fn sendDisk(e: *Engine, kind: Kind, words: []const u32, dir: [:0]const u8) !void {
    const root = @import("lanes").learned_dirs.rootOf(dir);
    if (words.len == 0 or words.len > 5) return error.CommandOutOfStep;
    if (root.len > 1100) return error.LearnedPathTooLong;
    var out: [5 + 1 + (1100 + 3) / 4]u32 = undefined;
    @memcpy(out[0..words.len], words);
    out[words.len] = @intCast(root.len);
    const packed_len = (root.len + 3) / 4;
    out[words.len + packed_len] = 0;
    const packed_bytes = std.mem.sliceAsBytes(out[words.len + 1 ..][0..packed_len]);
    @memcpy(packed_bytes[0..root.len], root);
    try send(e, kind, out[0 .. words.len + 1 + packed_len]);
}

/// Rank 1: run rank 0's requests and slot commands in order until rank 0 closes or this Mac stops following.
pub fn follow(e: *Engine, sl: *Slots) !void {
    const ep = e.ep orelse return;
    defer releaseDisk(sl);
    defer sl.flush() catch {}; // the open command buffer's pool is this thread's
    var wins: [st.max_rows]Win = undefined;
    var drafts: [st.max_rows]Draft = undefined;
    var dummy: u8 = 0;
    const quiet: eng.Out = .{ .ctx = &dummy, .prefilled = eng.Quiet.prefilled, .tokens = eng.Quiet.tokens, .cancelled = eng.Quiet.cancelled };
    while (try ep.ctl.waitCommand()) |cmd| switch (cmd) {
        .request => |r| _ = e.generate(r.prompt, r.max_tokens, r.eos, r.depth, quiet) catch |err| switch (err) {
            // refused before its first step, on rank 0 too
            error.ContextFull, error.EmptyPrompt, error.TokenOutsideVocabulary => continue,
            else => return err,
        },
        .lanes => |l| try apply(sl, l.kind, l.words, &wins, &drafts),
    };
}

fn learnedDiskKind(k: Kind) bool {
    return switch (k) {
        .forget, .disk_need, .disk_reclaim, .disk_reserve, .disk_finish, .disk_other_next, .disk_other_bytes, .disk_other_remove, .disk_other_used => true,
        else => false,
    };
}

fn required(k: Kind) usize {
    return switch (k) {
        .begin, .keep, .restore, .forget => 2,
        .chunk, .window, .save, .persist => 3,
        .load => 4,
        .draft, .release, .drop => 1,
        .disk_need => 3,
        .disk_reclaim => 2,
        .disk_reserve => 5,
        .disk_finish => 3,
        .disk_other_next => 3,
        .disk_other_bytes, .disk_other_remove, .disk_other_used => 2,
        .copy_out => 1,
    };
}

/// One slot command, as rank 0 ran it.
pub fn apply(sl: *Slots, kind: u32, w: []const u32, wins: []Win, drafts: []Draft) !void {
    errdefer releaseDisk(sl);
    const k = std.enums.fromInt(Kind, kind) orelse return error.CommandOutOfStep;
    if (k == .persist or k == .load) return applySnapshot(sl, k, w);
    if (learnedDiskKind(k)) return applyDisk(sl, kind, w);
    if (w.len < required(k)) return error.CommandOutOfStep;
    switch (k) {
        .begin => try sl.begin(w[0], w[2..], w[1] != 0),
        .chunk => try sl.chunk(w[0], w[1], w[2], null),
        .window => {
            const r = try readWindows(w, wins);
            if (r.digest != sl.digest) { // the last window's picks differ between the Macs: their caches have parted
                std.log.err("speed-up mode: window {d}'s picks differ from rank 0's", .{sl.windows});
                return error.PairOutOfStep;
            }
            try sl.window(wins[0..r.n], null); // rank 1 replays rank 0's picks greedily: the digest check keeps it in step
        },
        .keep => try sl.keep(w[0], w[1]),
        .draft => try sl.draftAll(drafts[0..try readDrafts(w, drafts)]),
        .release => sl.release(w[0]),
        .save => _ = try sl.save(w[1], w[2], w[0], sl.resident()),
        .restore => try sl.restore(w[0], w[1]),
        .copy_out => try sl.copyIds(w[0], w[1..]),
        .drop => sl.drop(w[0]),
        else => unreachable,
    }
}

pub fn releaseDisk(sl: *Slots) void {
    sl.disk.release();
}

/// Snapshot loads stay read-only; persists join or start the same leased disk transaction.
fn applySnapshot(sl: *Slots, k: Kind, w: []const u32) !void {
    errdefer releaseDisk(sl);
    if (w.len < required(k)) return error.CommandOutOfStep;
    if (k == .persist) {
        if (sl.learned) |dir| if (!try leaseDisk(sl, k, w, dir)) return;
    }
    learned(sl, k, w) catch |err| { // replied as failed: rank 0 forgets the state and the pair stays in step
        std.log.warn("speed-up mode: this Mac's half of a learned state failed ({s})", .{@errorName(err)});
        return sl.e.ep.?.ctl.reply(false);
    };
    try sl.e.ep.?.ctl.reply(true);
}

fn leaseDisk(sl: *Slots, k: Kind, w: []const u32, dir: [:0]const u8) !bool {
    if (sl.disk.lease != null or sl.disk.covered) return true;
    // Rootless legacy commands proceed without acquiring a follower lease.
    const leader_root = try initiatingRoot(w, required(k)) orelse return true;
    if (k == .disk_finish) {
        try refuseDisk(sl, k);
        return false;
    }
    const root = @import("lanes").learned_dirs.rootOf(dir);
    if (std.mem.eql(u8, root, leader_root)) sl.disk.covered = true;
    if (!sl.disk.covered) sl.disk.lease = platform.folder_lock.hold(sl.gpa, root, true) catch {
        try refuseDisk(sl, k);
        return false;
    };
    return true;
}

fn initiatingRoot(w: []const u32, need: usize) !?[]const u8 {
    if (w.len == need) return null;
    if (w.len < need + 2) return error.CommandOutOfStep;
    const bytes = std.mem.sliceAsBytes(w[need + 1 ..]);
    const len: usize = w[need];
    if (len == 0 or len > bytes.len or bytes.len > len + 3) return error.CommandOutOfStep;
    return bytes[0..len];
}

fn refuseDisk(sl: *Slots, k: Kind) !void {
    releaseDisk(sl);
    switch (k) {
        .disk_need, .disk_reclaim, .disk_other_next, .disk_other_bytes, .disk_other_used => {
            try sl.e.ep.?.ctl.replyValue(std.math.maxInt(u64));
        },
        else => try sl.e.ep.?.ctl.reply(false),
    }
}

/// Learned commands own their root for a whole transaction, or borrow rank 0's proven identical-root lease.
pub fn applyDisk(sl: *Slots, kind: u32, w: []const u32) !void {
    errdefer releaseDisk(sl);
    const k = std.enums.fromInt(Kind, kind) orelse return error.CommandOutOfStep;
    if (!learnedDiskKind(k) or w.len < required(k)) return error.CommandOutOfStep;
    const dir = sl.learned orelse {
        if (k == .forget) return sl.e.ep.?.ctl.reply(false);
        return error.NotLearning;
    };
    const dirs = @import("lanes").learned_dirs;
    const root = dirs.rootOf(dir);
    const active = sl.disk.lease != null or sl.disk.covered;
    if (!try leaseDisk(sl, k, w, dir)) return;
    defer if (k == .disk_finish or (k == .forget and !active)) releaseDisk(sl);
    switch (k) {
        .forget => {
            forgetHalf(sl, @as(u64, w[0]) | @as(u64, w[1]) << 32) catch {
                return sl.e.ep.?.ctl.reply(false);
            };
            try sl.e.ep.?.ctl.reply(true);
        },
        .disk_other_next, .disk_other_bytes, .disk_other_remove, .disk_other_used => {
            const id = @as(u64, w[0]) | @as(u64, w[1]) << 32;
            if (k == .disk_other_next) {
                const found = dirs.next(root, dir, if (w[2] != 0) id else null) catch return refuseDisk(sl, k);
                if (found) |value| try sl.e.ep.?.ctl.replyValue(value) else try sl.e.ep.?.ctl.reply(false);
            } else if (k == .disk_other_used) {
                const value = dirs.used(root, id) catch return refuseDisk(sl, k);
                try sl.e.ep.?.ctl.replyValue(value);
            } else if (k == .disk_other_bytes) {
                const count = dirs.otherBytes(root, dir, id) catch return refuseDisk(sl, k);
                try sl.e.ep.?.ctl.replyValue(count);
            } else {
                dirs.removeOther(root, dir, id) catch return refuseDisk(sl, k);
                try sl.e.ep.?.ctl.reply(true);
            }
        },
        .disk_need => {
            const snap = sl.snaps.get(w[0]) orelse return refuseDisk(sl, k);
            const extra = @as(u64, w[1]) | @as(u64, w[2]) << 32;
            const disk_need_value = sl.disk.need(dir, snap.bytes, extra);
            if (disk_need_value == std.math.maxInt(u64)) releaseDisk(sl);
            try sl.e.ep.?.ctl.replyValue(disk_need_value);
        },
        .disk_reclaim => {
            var path: [1100]u8 = undefined;
            const file = try snapshot.path(&path, dir, @as(u64, w[0]) | @as(u64, w[1]) << 32, 1);
            try sl.e.ep.?.ctl.replyValue(fileBytes(file));
        },
        .disk_reserve => {
            const snap = sl.snaps.get(w[0]) orelse return refuseDisk(sl, k);
            const key = @as(u64, w[1]) | @as(u64, w[2]) << 32;
            const extra = @as(u64, w[3]) | @as(u64, w[4]) << 32;
            sl.disk.reserve(dir, key, snap.bytes, extra) catch return refuseDisk(sl, k);
            try sl.e.ep.?.ctl.reply(true);
        },
        .disk_finish => {
            const key = @as(u64, w[0]) | @as(u64, w[1]) << 32;
            sl.disk.finish(dir, key, w[2] != 0) catch return refuseDisk(sl, k);
            try sl.e.ep.?.ctl.reply(true);
        },
        else => unreachable,
    }
}

/// Rank 1's half of a forgotten learned state removed; rank 0 hears whether it went.
fn forgetHalf(sl: *Slots, key: u64) !void {
    var buf: [1100]u8 = undefined;
    try @import("lanes").learned_dirs.unlink(try snapshot.path(&buf, sl.learned orelse return error.NotLearning, key, 1));
}

/// Rank 1's half of a learned state (--learn): snapshot w[0] written to its file, or read back from it as w[0].
fn learned(sl: *Slots, k: Kind, w: []const u32) !void {
    var buf: [1100]u8 = undefined;
    const file = try snapshot.path(&buf, sl.learned orelse return error.NotLearning, @as(u64, w[1]) | @as(u64, w[2]) << 32, 1);
    if (k == .persist) {
        const pending = sl.disk.pending orelse return error.PeerDiskOutOfStep;
        if (pending.key != (@as(u64, w[1]) | @as(u64, w[2]) << 32)) return error.PeerDiskOutOfStep;
        return sl.writeSnap(w[0], file);
    }
    _ = try sl.readSnap(w[0], w[3], file);
}

pub fn fileBytes(file: [:0]const u8) u64 {
    const fd = platform.c.open(file, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = platform.c.close(fd);
    const n = platform.c.lseek(fd, 0, platform.c.SEEK.END);
    return if (n > 0) @intCast(n) else 0;
}

test "draft commands carry every stream's head request" {
    const gpa = std.testing.allocator;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(gpa);
    const reqs = [_]Draft{ .{ .slot = 3, .prompt = true, .follow = &.{9}, .depth = 2 }, .{ .slot = 1, .prompt = false, .follow = &.{ 4, 5 }, .depth = 0 } };
    try draftWords(&words, gpa, &reqs);
    var back: [st.max_rows]Draft = undefined;
    const n = try readDrafts(words.items, &back);
    try std.testing.expectEqual(@as(usize, 2), n);
    for (reqs, back[0..n]) |a, b| {
        try std.testing.expectEqual(a.slot, b.slot);
        try std.testing.expectEqual(a.prompt, b.prompt);
        try std.testing.expectEqual(a.depth, b.depth);
        try std.testing.expectEqualSlices(u32, a.follow, b.follow);
    }
    try std.testing.expectError(error.CommandOutOfStep, readDrafts(words.items[0 .. words.items.len - 1], &back));
}

test "window commands carry every window's rows and the digest" {
    const gpa = std.testing.allocator;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(gpa);
    const wins = [_]Win{
        .{ .slot = 2, .pending = 11, .held = 2, .tokens = &.{} },
        .{ .slot = 0, .pending = 12, .held = 0, .tokens = &.{ 5, 6, 7 } },
    };
    try windowWords(&words, gpa, 0x0123456789abcdef, &wins);
    var back: [st.max_rows]Win = undefined;
    const r = try readWindows(words.items, &back);
    try std.testing.expectEqual(@as(u64, 0x0123456789abcdef), r.digest);
    try std.testing.expectEqual(@as(usize, 2), r.n);
    for (wins, back[0..2]) |a, b| {
        try std.testing.expectEqual(a.slot, b.slot);
        try std.testing.expectEqual(a.pending, b.pending);
        try std.testing.expectEqual(a.held, b.held);
        try std.testing.expectEqualSlices(u32, a.tokens, b.tokens);
    }
    try std.testing.expectError(error.CommandOutOfStep, readWindows(words.items[0 .. words.items.len - 1], &back));
    words.items[2] = 0;
    try std.testing.expectError(error.CommandOutOfStep, readWindows(words.items, &back));
}
