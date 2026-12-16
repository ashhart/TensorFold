//! The prompt cache's copies of a Flash Next lane's state (cuda_snap.zig), called with the lane namespace's target.
const std = @import("std");
const lanes = @import("lanes");
const snap = @import("cuda_snap.zig");
const kvl = @import("cuda_kv_lanes.zig");
const parts = @import("cuda_batch_state.zig");

/// Marks inside a chunk kept without cutting the pass (TF_FLASHNEXT_KEEP_INPASS=0: cut there), read once at load.
pub fn keepInPass() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_KEEP_INPASS", true) catch true;
}

/// V16.6-B1: Enable in-pass prompt-cache snapshotting for multimodal streams (`media != null`),
/// eliminating the hidden trailing 4-token split pass (~21.5 ms / ~18 GB weight re-read per request).
/// Default OFF (exact V16.5 behavior); enable with `TF_THOR_V166_MEDIA_INPASS=1`.
pub const v166_media_inpass_env = "TF_THOR_V166_MEDIA_INPASS";

pub fn mediaInPassEnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn mediaInPassEnabled() bool {
    const raw = if (std.c.getenv(v166_media_inpass_env)) |v| std.mem.span(v) else null;
    return mediaInPassEnabledFor(raw);
}

/// Pure host-testable gate for `Snaps.cut` in-pass snapshotting:
/// - Text-only (`has_media == false`): 100% identical to V16.5 (`media_inpass` has zero effect).
/// - Multimodal (`has_media == true`): permitted only when `media_inpass == true` (`TF_THOR_V166_MEDIA_INPASS=1`).
pub fn allowInPass(
    forms_in_pass: bool,
    has_ranks: bool,
    has_media: bool,
    media_inpass: bool,
    gdn_fused: bool,
    gdn_state_f32: bool,
    has_gdn_recover: bool,
) bool {
    const media_ok = !has_media or media_inpass;
    return forms_in_pass and !has_ranks and media_ok and gdn_fused and (gdn_state_f32 or has_gdn_recover);
}

pub fn Snaps(comptime Cuda: type) type {
    return struct {
        /// The n-gram history (the last two tokens) at position `to` of a pass from `from` that began at `old`.
        pub fn historyAt(old: [2]i64, ids: []const u32, from: usize, to: usize) [2]i64 {
            if (to - from >= 2) return .{ ids[to - 2], ids[to - 1] };
            if (to - from == 1) return .{ old[1], ids[to - 1] };
            return old;
        }

        /// The chunk's stop: the first cache mark in [at, stop0) it cannot keep on the way; kept ones into `marks`.
        /// Under `TF_THOR_V19_PF_SNAP_TAIL=256` (credit: @Blackwellboy PR #17, Apache-2.0), also injects the
        /// 128-token-aligned pre-tail snapshot mark `(ids.len - tail) & ~127` in-pass (with precedence when
        /// `parts.max_marks` would otherwise fill) so follow-up turns on 32K-128K prompts resume ~256 tokens
        /// before the end with zero extra prefill splits.
        pub fn cut(self: *Cuda, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop0: usize, marks: *[parts.max_marks]parts.Mark) struct { stop: usize, kept: usize } {
            var n: usize = 0;
            const forms = self.engine.batch_k.forms; // TF_FLASHNEXT_KEEP_INPASS and _GDN_FUSED as the load read them
            const inpass = allowInPass(
                forms.in_pass,
                self.ranks != null,
                l.seq.media != null,
                mediaInPassEnabled(),
                forms.gdn_fused,
                l.seq.gdn_state_fmt == .f32,
                self.engine.batch_k.gdn_recover != null,
            );
            const tail_mark: ?usize = if (inpass and s.reuse.hook != null) blk: {
                const tm = snap.preTailMark(ids.len, snap.pfSnapTail()) orelse break :blk null;
                break :blk if (tm > at and tm < stop0) tm else null;
            } else null;
            var tail_inserted = false;

            for (s.reuse.marks) |m| if (m > at and m < stop0) {
                // Insert pre-tail mark in ascending order if it precedes `m`.
                if (tail_mark) |tm| {
                    if (!tail_inserted and tm < m and n < parts.max_marks) {
                        if (snap.prepareModeFmt(self.gpa, self.engine.driver, tm, historyAt(l.seq.history, ids, at, tm), l.draft != null, l.seq.heads, l.seq.kv_nvfp4, l.seq.gdn_state_fmt)) |p| {
                            l.prepared[n] = p;
                            marks[n] = .{ .at = tm, .base = p.buf.ptr };
                            n += 1;
                            tail_inserted = true;
                        } else |_| {}
                    } else if (tm == m) {
                        tail_inserted = true;
                    }
                }
                // Reserve one in-pass slot for an upcoming pre-tail mark if `m` would fill the last slot:
                // stopping at `m` saves `m` via cuda_lanes.zig (m is in s.reuse.marks) and captures `tm` in-pass next chunk!
                const reserve_for_tail = tail_mark != null and !tail_inserted and tail_mark.? > m;
                const cap_now: usize = if (reserve_for_tail) @as(usize, parts.max_marks) -| 1 else @as(usize, parts.max_marks);
                if (inpass and n < cap_now) {
                    if (snap.prepareModeFmt(self.gpa, self.engine.driver, m, historyAt(l.seq.history, ids, at, m), l.draft != null, l.seq.heads, l.seq.kv_nvfp4, l.seq.gdn_state_fmt)) |p| {
                        l.prepared[n] = p;
                        marks[n] = .{ .at = m, .base = p.buf.ptr };
                        n += 1;
                        continue;
                    } else |_| {} // no room for it now: the pass stops at the mark as before
                }
                return .{ .stop = m, .kept = n };
            };
            if (tail_mark) |tm| if (!tail_inserted and n < parts.max_marks) {
                if (snap.prepareModeFmt(self.gpa, self.engine.driver, tm, historyAt(l.seq.history, ids, at, tm), l.draft != null, l.seq.heads, l.seq.kv_nvfp4, l.seq.gdn_state_fmt)) |p| {
                    l.prepared[n] = p;
                    marks[n] = .{ .at = tm, .base = p.buf.ptr };
                    n += 1;
                } else |_| {}
            };
            return .{ .stop = stop0, .kept = n };
        }

        /// After the pass: each kept state finished (its attention rows), then offered to the cache (save takes it).
        pub fn handOver(self: *Cuda, s: *lanes.Stream, l: anytype, marks: []const parts.Mark) !void {
            for (l.prepared[0..marks.len]) |p| try snap.finish(self.stream, &l.seq, if (l.draft) |*d| d else null, p.?);
            try self.stream.synchronize();
            if (s.reuse.hook) |k| for (marks) |m| k.at(k.ptr, s, @intCast(m.at));
        }

        /// The kept states a chunk prepared that the cache did not take.
        pub fn dropPrepared(self: *Cuda, l: anytype) void {
            for (&l.prepared) |*p| if (p.*) |x| {
                snap.drop(self.gpa, self.stream, x);
                p.* = null;
            };
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        pub fn bytes(ptr: *anyopaque, at: u32) u64 {
            const self = of(ptr);
            return snap.bytesModeFmt(at, self.head != null, self.engine.heads, self.engine.kv_nvfp4, self.engine.gdn_state_fmt);
        }

        /// The owner stream's state, its prompt pass standing at `at` (a drafting stream's with the head's rows).
        pub fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            // a state its chunk kept on the way (TF_FLASHNEXT_KEEP_INPASS): the cache takes it as it is
            for (&l.prepared) |*p| if (p.*) |x| if (x.at == at) {
                p.* = null;
                return x;
            };
            if (l.seq.fed != at) return error.NotAtMark;
            // pending DeltaNet rows into the states first: a snapshot holds them as they stand
            if (l.draft) |*d| {
                d.settle(&l.seq);
                try self.ops().flushLate(&l.seq, d);
            }
            if (self.ranks) |r| return try r.save(&l.seq, if (l.draft) |*d| d else null);
            return try snap.save(self.gpa, self.engine.driver, self.stream, &l.seq, if (l.draft) |*d| d else null);
        }

        /// The kept state the stream's reuse names, restored when it fits: the prompt pass starts there.
        pub fn resumeKept(self: *Cuda, s: *lanes.Stream, l: anytype, len: usize) !void {
            const saved = s.reuse.saved orelse return;
            const kept: *snap.Snap = @ptrCast(@alignCast(saved));
            const zero_gap = kvl.v151C64ZeroGap();
            if (kept.at != s.reuse.at or kept.at == 0 or kept.at >= len) {
                s.reuse_failed = true;
            } else if (if (self.ranks) |r| r.restore(&l.seq, if (l.draft) |*d| d else null, kept) else snap.restoreMode(self.stream, &l.seq, if (l.draft) |*d| d else null, kept, !zero_gap, zero_gap)) |_| {
                l.filled = kept.at;
                s.cached = @intCast(kept.at);
            } else |err| switch (err) {
                error.SequenceTooShort, error.NoHeadState => s.reuse_failed = true,
                else => return err,
            }
        }

        pub fn restore(ptr: *anyopaque, owner: ?*anyopaque, saved: *anyopaque) anyerror!void {
            const self = of(ptr);
            const s: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
            const l = try self.lane(s);
            if (self.ranks) |r| return r.restore(&l.seq, if (l.draft) |*d| d else null, @ptrCast(@alignCast(saved)));
            const zero_gap = kvl.v151C64ZeroGap();
            try snap.restoreMode(self.stream, &l.seq, if (l.draft) |*d| d else null, @ptrCast(@alignCast(saved)), !zero_gap, zero_gap);
        }

        pub fn drop(ptr: *anyopaque, saved: *anyopaque) void {
            const self = of(ptr);
            if (self.ranks) |r| return r.dropSaved(@ptrCast(@alignCast(saved)));
            snap.drop(self.gpa, self.stream, @ptrCast(@alignCast(saved)));
        }
    };
}

test "V16.6-B1 media in-pass snapshot env gating preserves text invariance and unlocks media!=null" {
    const t = std.testing;
    try t.expect(!mediaInPassEnabledFor(null));
    try t.expect(!mediaInPassEnabledFor("0"));
    try t.expect(!mediaInPassEnabledFor("false"));
    try t.expect(mediaInPassEnabledFor("1"));
    try t.expect(mediaInPassEnabledFor("true"));
    try t.expect(mediaInPassEnabledFor("ON"));

    // Text-only (has_media == false): 100% invariant regardless of media_inpass flag.
    try t.expect(allowInPass(true, false, false, false, true, false, true));
    try t.expect(allowInPass(true, false, false, true, true, false, true));
    try t.expect(!allowInPass(false, false, false, true, true, false, true));
    try t.expect(!allowInPass(true, true, false, true, true, false, true));
    try t.expect(!allowInPass(true, false, false, true, false, true, true));
    try t.expect(!allowInPass(true, false, false, true, true, false, false));

    // Multimodal (has_media == true): OFF by default (V16.5 parity), ON when TF_THOR_V166_MEDIA_INPASS=1.
    try t.expect(!allowInPass(true, false, true, false, true, false, true));
    try t.expect(allowInPass(true, false, true, true, true, false, true));
    try t.expect(allowInPass(true, false, true, true, true, true, false));
    // All safety invariants (ranks, TF_FLASHNEXT_KEEP_INPASS=0, gdn_fused, compact GDN recover) still enforced.
    try t.expect(!allowInPass(false, false, true, true, true, false, true));
    try t.expect(!allowInPass(true, true, true, true, true, false, true));
    try t.expect(!allowInPass(true, false, true, true, false, true, true));
    try t.expect(!allowInPass(true, false, true, true, true, false, false));
}
