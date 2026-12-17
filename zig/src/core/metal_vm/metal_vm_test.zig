//! Deterministic host tests for NSProcessInfo activity guard contract and targeted-tail VM eviction.
const std = @import("std");
const builtin = @import("builtin");
const ag = @import("activity_guard.zig");
const te = @import("tail_evict.zig");

const FakeActivityOps = struct {
    pub const supported: bool = true;
    var token_a: u8 = 1;
    var token_b: u8 = 2;
    var begins: usize = 0;
    var ends: usize = 0;
    var last_options: u64 = 0;
    var last_reason_len: usize = 0;
    var last_reason_buf: [ag.max_reason_bytes]u8 = undefined;
    var last_ended: ?*anyopaque = null;
    var fail_begin: bool = false;

    fn reset() void {
        begins = 0;
        ends = 0;
        last_options = 0;
        last_reason_len = 0;
        last_ended = null;
        fail_begin = false;
    }

    pub fn begin(options: u64, reason: []const u8) ?*anyopaque {
        begins += 1;
        last_options = options;
        last_reason_len = reason.len;
        @memcpy(last_reason_buf[0..reason.len], reason);
        if (fail_begin) return null;
        return if ((begins & 1) == 1) @ptrCast(&token_a) else @ptrCast(&token_b);
    }

    pub fn end(tok: *anyopaque) void {
        ends += 1;
        last_ended = tok;
    }
};

fn RecordingVmOps(comptime os: te.OsKind) type {
    return struct {
        pub const os_kind: te.OsKind = os;
        pub const Kind = enum { munlock, madvise, reuse };
        pub const Call = struct { kind: Kind, addr: usize, len: usize, advice: u32 = 0 };

        var log_buf: [32]Call = undefined;
        var count: usize = 0;
        var munlock_err: ?te.Error = null;
        var madvise_err: ?te.Error = null;
        var reuse_err: ?te.Error = null;

        fn reset() void {
            count = 0;
            munlock_err = null;
            madvise_err = null;
            reuse_err = null;
        }

        fn calls() []const Call {
            return log_buf[0..count];
        }

        pub fn munlock(addr: usize, len: usize) te.Error!void {
            log_buf[count] = .{ .kind = .munlock, .addr = addr, .len = len };
            count += 1;
            if (munlock_err) |err| return err;
        }

        pub fn madvise(addr: usize, len: usize, advice: u32) te.Error!void {
            log_buf[count] = .{ .kind = .madvise, .addr = addr, .len = len, .advice = advice };
            count += 1;
            if (madvise_err) |err| return err;
        }

        pub fn adviseReuse(addr: usize, len: usize) te.Error!void {
            log_buf[count] = .{ .kind = .reuse, .addr = addr, .len = len, .advice = te.darwin_madv_free_reuse };
            count += 1;
            if (reuse_err) |err| return err;
        }
    };
}

const MacOps = RecordingVmOps(.macos);
const LinuxOps = RecordingVmOps(.linux);
const OtherOps = RecordingVmOps(.other);

test "activity guard: exact Apple NSActivityOptions constants and toggle parser" {
    try std.testing.expectEqual(@as(u64, 1 << 40), ag.activity_idle_display_sleep_disabled);
    try std.testing.expectEqual(@as(u64, 1 << 20), ag.activity_idle_system_sleep_disabled);
    try std.testing.expectEqual(@as(u64, 1 << 14), ag.activity_sudden_termination_disabled);
    try std.testing.expectEqual(@as(u64, 1 << 15), ag.activity_automatic_termination_disabled);
    try std.testing.expectEqual(@as(u64, 0x00FFFFFF), ag.activity_user_initiated);
    try std.testing.expectEqual(@as(u64, 0x00EFFFFF), ag.activity_user_initiated_allowing_idle_sleep);
    try std.testing.expectEqual(@as(u64, 0x000000FF), ag.activity_background);
    try std.testing.expectEqual(@as(u64, 0xFF00000000), ag.activity_latency_critical);
    try std.testing.expectEqual(@as(u64, 0x000000FF00FFFFFF), ag.activity_user_interactive);
    try std.testing.expectEqual(ag.activity_user_interactive, ag.default_serve_options);

    try std.testing.expect(try ag.parseToggle(null));
    try std.testing.expect(try ag.parseToggle("1"));
    try std.testing.expect(!try ag.parseToggle("0"));
    for ([_][]const u8{ "", " ", "00", "01", "true", "false", "2", " 1", "0 " }) |bad| {
        try std.testing.expectError(error.InvalidToggle, ag.parseToggle(bad));
    }
}

test "activity guard: active lifecycle, idempotent double-deinit, opt-out and refusals" {
    const Guard = ag.LatencyGuardFor(FakeActivityOps);
    FakeActivityOps.reset();

    var g = try Guard.begin(.{});
    try std.testing.expect(g.isActive());
    try std.testing.expectEqual(ag.State.active, g.state);
    try std.testing.expectEqual(ag.default_serve_options, g.heldOptions());
    try std.testing.expectEqual(@as(usize, 1), FakeActivityOps.begins);
    try std.testing.expectEqualStrings(ag.default_reason, FakeActivityOps.last_reason_buf[0..FakeActivityOps.last_reason_len]);

    g.deinit();
    g.deinit();
    g.deinit();
    try std.testing.expect(!g.isActive());
    try std.testing.expectEqual(ag.State.inactive, g.state);
    try std.testing.expectEqual(@as(u64, 0), g.heldOptions());
    try std.testing.expectEqual(@as(usize, 1), FakeActivityOps.ends);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(&FakeActivityOps.token_a)), FakeActivityOps.last_ended);

    FakeActivityOps.reset();
    var off = try Guard.begin(.{ .enabled = false });
    try std.testing.expect(!off.isActive());
    try std.testing.expectEqual(ag.State.disabled, off.state);
    try std.testing.expectEqual(@as(usize, 0), FakeActivityOps.begins);
    off.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeActivityOps.ends);

    var noop = try ag.HostGuard.begin(.{});
    try std.testing.expect(!noop.isActive());
    try std.testing.expectEqual(ag.State.unsupported_os, noop.state);
    noop.deinit();

    FakeActivityOps.reset();
    FakeActivityOps.fail_begin = true;
    try std.testing.expectError(error.BeginFailed, Guard.begin(.{}));

    var too_long: [ag.max_reason_bytes + 1]u8 = undefined;
    @memset(&too_long, 0x61);
    try std.testing.expectError(error.EmptyReason, Guard.begin(.{ .reason = "" }));
    try std.testing.expectError(error.ReasonTooLong, Guard.begin(.{ .reason = &too_long }));
    try std.testing.expectError(error.ReasonContainsNul, Guard.begin(.{ .reason = "abc\x00def" }));
    try std.testing.expectError(error.InvalidReasonUtf8, Guard.begin(.{ .reason = &.{ 0xFF, 0xFE } }));
    try std.testing.expectError(error.InvalidOptions, Guard.begin(.{ .options = 0 }));
}

test "tail evict: inward alignment rounding and boundary-page protection at 4 KiB and 16 KiB" {
    for ([_]usize{ 4096, 16384 }) |pg| {
        const base: usize = 64 * pg;
        const total: usize = 8 * pg;
        const deltas = [_]usize{ 0, 1, 7, pg / 2, pg - 1, pg, pg + 1, 2 * pg - 1, 2 * pg, 2 * pg + 1 };
        for (deltas) |hot| {
            const req: te.TailRequest = .{
                .base = base,
                .total_len = total,
                .hot_len = hot,
                .tail_offset = hot,
                .tail_len = total - hot,
                .page_size = pg,
            };
            const plan = try te.planTailRange(req);
            if (plan.len > 0) {
                try std.testing.expectEqual(@as(usize, 0), plan.start % pg);
                try std.testing.expectEqual(@as(usize, 0), plan.len % pg);
                try std.testing.expect(plan.start >= base + hot);
                try std.testing.expect(plan.start + plan.len <= base + total);
                try std.testing.expectEqual(plan.len / pg, plan.pages);
                if (hot > 0) {
                    const last_hot_page = (base + hot - 1) & ~(pg - 1);
                    try std.testing.expect(plan.start >= last_hot_page + pg);
                }
            }
        }
        const unaligned_req: te.TailRequest = .{
            .base = base + 313,
            .total_len = 5 * pg,
            .hot_len = 500,
            .tail_offset = 500,
            .tail_len = 4 * pg,
            .page_size = pg,
        };
        const plan = try te.planTailRange(unaligned_req);
        try std.testing.expectEqual(base + pg, plan.start);
        try std.testing.expectEqual(3 * pg, plan.len);
        try std.testing.expectEqual(@as(usize, 3), plan.pages);
        try std.testing.expectEqual(pg - 813, plan.skipped_prefix_bytes);
        try std.testing.expectEqual(@as(usize, 813), plan.skipped_suffix_bytes);
    }
}

test "tail evict: zero-length and sub-page ranges perform zero syscalls" {
    const MacEvictor = te.EvictorFor(MacOps);
    const pg: usize = 16384;
    const base: usize = 16 * pg;

    MacOps.reset();
    const empty = try MacEvictor.releaseTail(.{
        .base = base,
        .total_len = 4 * pg,
        .hot_len = 4 * pg,
        .tail_offset = 4 * pg,
        .tail_len = 0,
        .page_size = pg,
    });
    try std.testing.expectEqual(te.ReleaseStatus.empty_noop, empty.status);
    try std.testing.expectEqual(@as(usize, 0), empty.pages_released);
    try std.testing.expectEqual(@as(usize, 0), MacOps.calls().len);

    const sub = try MacEvictor.releaseTail(.{
        .base = base,
        .total_len = 4 * pg,
        .hot_len = pg - 512,
        .tail_offset = pg - 512,
        .tail_len = 1024,
        .page_size = pg,
    });
    try std.testing.expectEqual(te.ReleaseStatus.sub_page_noop, sub.status);
    try std.testing.expectEqual(@as(usize, 0), sub.pages_released);
    try std.testing.expectEqual(@as(usize, 1024), sub.skipped_prefix_bytes);
    try std.testing.expectEqual(@as(usize, 0), MacOps.calls().len);

    const near_top = try te.planTailRange(.{
        .base = std.math.maxInt(usize) - (pg - 1),
        .total_len = pg - 1,
        .hot_len = 0,
        .tail_offset = 0,
        .tail_len = pg - 1,
        .page_size = pg,
    });
    try std.testing.expectEqual(@as(usize, 0), near_top.len);
}

test "tail evict: macOS MADV_FREE_REUSABLE, Linux MADV_DONTNEED and non-destructive policy guard" {
    const pg: usize = 16384;
    const base: usize = 10 * pg;
    const req: te.TailRequest = .{
        .base = base,
        .total_len = 6 * pg,
        .hot_len = pg + 17,
        .tail_offset = pg + 17,
        .tail_len = 5 * pg - 17,
        .page_size = pg,
        .unlock = true,
        .policy = .discard_evicted,
    };

    MacOps.reset();
    const mac_r = try te.EvictorFor(MacOps).releaseTail(req);
    try std.testing.expectEqual(te.ReleaseStatus.released, mac_r.status);
    try std.testing.expectEqual(base + 2 * pg, mac_r.aligned_start);
    try std.testing.expectEqual(4 * pg, mac_r.aligned_len);
    try std.testing.expectEqual(@as(usize, 4), mac_r.pages_released);
    try std.testing.expect(mac_r.unlocked and mac_r.advised and !mac_r.policy_guarded);
    try std.testing.expectEqual(@as(?u32, te.darwin_madv_free_reusable), mac_r.advice);
    try std.testing.expectEqual(@as(usize, 2), MacOps.calls().len);
    try std.testing.expectEqual(MacOps.Kind.munlock, MacOps.calls()[0].kind);
    try std.testing.expectEqual(MacOps.Kind.madvise, MacOps.calls()[1].kind);
    try std.testing.expectEqual(te.darwin_madv_free_reusable, MacOps.calls()[1].advice);

    LinuxOps.reset();
    const lin_r = try te.EvictorFor(LinuxOps).releaseTail(req);
    try std.testing.expectEqual(te.ReleaseStatus.released, lin_r.status);
    try std.testing.expectEqual(@as(?u32, te.posix_madv_dontneed), lin_r.advice);
    try std.testing.expectEqual(@as(usize, 2), LinuxOps.calls().len);
    try std.testing.expectEqual(LinuxOps.Kind.munlock, LinuxOps.calls()[0].kind);
    try std.testing.expectEqual(LinuxOps.Kind.madvise, LinuxOps.calls()[1].kind);
    try std.testing.expectEqual(te.posix_madv_dontneed, LinuxOps.calls()[1].advice);

    var safe_req = req;
    safe_req.policy = .preserve_contents;
    LinuxOps.reset();
    const guarded = try te.EvictorFor(LinuxOps).releaseTail(safe_req);
    try std.testing.expectEqual(te.ReleaseStatus.unlocked_only, guarded.status);
    try std.testing.expect(guarded.unlocked and !guarded.advised and guarded.policy_guarded);
    try std.testing.expectEqual(@as(?u32, null), guarded.advice);
    try std.testing.expectEqual(@as(usize, 1), LinuxOps.calls().len);
    try std.testing.expectEqual(LinuxOps.Kind.munlock, LinuxOps.calls()[0].kind);

    var file_req = req;
    file_req.policy = .clean_file_backed;
    MacOps.reset();
    const file_r = try te.EvictorFor(MacOps).releaseTail(file_req);
    try std.testing.expectEqual(@as(?u32, te.posix_madv_dontneed), file_r.advice);

    OtherOps.reset();
    const win_r = try te.EvictorFor(OtherOps).releaseTail(req);
    try std.testing.expectEqual(te.ReleaseStatus.unsupported_os, win_r.status);
    try std.testing.expectEqual(@as(usize, 0), OtherOps.calls().len);
}

test "tail evict: invalid-range, overlap and OOM refusals never run madvise after failed munlock" {
    const pg: usize = 4096;
    const base: usize = 8 * pg;
    const Evictor = te.EvictorFor(MacOps);

    try std.testing.expectError(error.InvalidPageSize, te.planTailRange(.{ .base = base, .total_len = pg, .hot_len = 0, .tail_offset = 0, .tail_len = pg, .page_size = 0 }));
    try std.testing.expectError(error.InvalidPageSize, te.planTailRange(.{ .base = base, .total_len = pg, .hot_len = 0, .tail_offset = 0, .tail_len = pg, .page_size = 3000 }));
    try std.testing.expectError(error.NullBase, te.planTailRange(.{ .base = 0, .total_len = pg, .hot_len = 0, .tail_offset = 0, .tail_len = pg, .page_size = pg }));
    try std.testing.expectError(error.RangeOverflow, te.planTailRange(.{ .base = std.math.maxInt(usize) - 10, .total_len = 64, .hot_len = 0, .tail_offset = 0, .tail_len = 32, .page_size = pg }));
    try std.testing.expectError(error.TailOutOfBounds, te.planTailRange(.{ .base = base, .total_len = 2 * pg, .hot_len = 3 * pg, .tail_offset = 3 * pg, .tail_len = 0, .page_size = pg }));
    try std.testing.expectError(error.TailOutOfBounds, te.planTailRange(.{ .base = base, .total_len = 2 * pg, .hot_len = 0, .tail_offset = pg, .tail_len = 2 * pg, .page_size = pg }));
    try std.testing.expectError(error.OverlapsHotPrefix, te.planTailRange(.{ .base = base, .total_len = 4 * pg, .hot_len = 2 * pg, .tail_offset = pg, .tail_len = 2 * pg, .page_size = pg }));

    MacOps.reset();
    MacOps.munlock_err = error.OutOfMemory;
    try std.testing.expectError(error.OutOfMemory, Evictor.releaseTail(.{ .base = base, .total_len = 4 * pg, .hot_len = pg, .tail_offset = pg, .tail_len = 3 * pg, .page_size = pg }));
    try std.testing.expectEqual(@as(usize, 1), MacOps.calls().len);

    MacOps.reset();
    MacOps.madvise_err = error.InvalidRange;
    try std.testing.expectError(error.InvalidRange, Evictor.releaseTail(.{ .base = base, .total_len = 4 * pg, .hot_len = pg, .tail_offset = pg, .tail_len = 3 * pg, .page_size = pg }));
    try std.testing.expectEqual(@as(usize, 2), MacOps.calls().len);
}

test "tail evict: stateful idempotent double-release, incremental delta, error rollback and reclaim" {
    const pg: usize = 16384;
    const base: usize = 32 * pg;
    const Tracker = te.TailResidencyFor(MacOps);

    try std.testing.expectError(error.InvalidPageSize, Tracker.init(base, 6 * pg, 0));
    try std.testing.expectError(error.NullBase, Tracker.init(0, 6 * pg, pg));

    MacOps.reset();
    var tr = try Tracker.init(base, 6 * pg, pg);

    const first = try tr.evictAfter(2 * pg + 99, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.released, first.status);
    try std.testing.expectEqual(base + 3 * pg, first.aligned_start);
    try std.testing.expectEqual(@as(usize, 3), first.pages_released);
    try std.testing.expectEqual(3 * pg, tr.released_from);
    try std.testing.expectEqual(@as(usize, 2), MacOps.calls().len);

    const dup = try tr.evictAfter(2 * pg + 99, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.already_released, dup.status);
    try std.testing.expectEqual(@as(usize, 0), dup.pages_released);
    try std.testing.expectEqual(@as(usize, 2), MacOps.calls().len);

    const higher = try tr.evictAfter(4 * pg, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.already_released, higher.status);
    try std.testing.expectEqual(@as(usize, 2), MacOps.calls().len);

    MacOps.munlock_err = error.OutOfMemory;
    try std.testing.expectError(error.OutOfMemory, tr.evictAfter(pg, .discard_evicted, true));
    try std.testing.expectEqual(3 * pg, tr.released_from);
    try std.testing.expectEqual(@as(usize, 1), tr.release_calls);

    MacOps.munlock_err = null;
    const delta = try tr.evictAfter(pg, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.released, delta.status);
    try std.testing.expectEqual(base + pg, delta.aligned_start);
    try std.testing.expectEqual(2 * pg, delta.aligned_len);
    try std.testing.expectEqual(@as(usize, 2), delta.pages_released);
    try std.testing.expectEqual(pg, tr.released_from);
    try std.testing.expectEqual(@as(usize, 5), tr.total_pages_released);

    try tr.reclaimTo(3 * pg);
    try std.testing.expectEqual(3 * pg, tr.released_from);
    const last_call = MacOps.calls()[MacOps.calls().len - 1];
    try std.testing.expectEqual(MacOps.Kind.reuse, last_call.kind);
    try std.testing.expectEqual(base + pg, last_call.addr);
    try std.testing.expectEqual(2 * pg, last_call.len);

    const re_evict = try tr.evictAfter(2 * pg, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.released, re_evict.status);
    try std.testing.expectEqual(base + 2 * pg, re_evict.aligned_start);
    try std.testing.expectEqual(@as(usize, 1), re_evict.pages_released);
}

test "tail evict: live OS mmap boundary-page protection and non-destructive guard" {
    if (comptime builtin.os.tag == .windows) return;
    const pg = std.heap.pageSize();
    const total = 6 * pg;
    const mem = try std.posix.mmap(null, total, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    defer std.posix.munmap(mem);

    for (mem, 0..) |*byte, i| byte.* = @truncate((i *% 37 +% 13) & 0xFF);
    const hot_len = 2 * pg + 137;
    const base = @intFromPtr(mem.ptr);

    var guarded_tr = try te.HostTailResidency.init(base, total, pg);
    const guarded_r = try guarded_tr.evictAfter(hot_len, .preserve_contents, true);
    try std.testing.expectEqual(te.ReleaseStatus.unlocked_only, guarded_r.status);
    try std.testing.expect(guarded_r.policy_guarded and !guarded_r.advised);
    try std.testing.expectEqual(@as(usize, 3), guarded_r.pages_released);
    for (mem, 0..) |byte, i| {
        try std.testing.expectEqual(@as(u8, @truncate((i *% 37 +% 13) & 0xFF)), byte);
    }

    var discard_tr = try te.HostTailResidency.init(base, total, pg);
    const discard_r = try discard_tr.evictAfter(hot_len, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.released, discard_r.status);
    try std.testing.expectEqual(base + 3 * pg, discard_r.aligned_start);
    try std.testing.expectEqual(@as(usize, 3), discard_r.pages_released);
    for (mem[0 .. 3 * pg], 0..) |byte, i| {
        try std.testing.expectEqual(@as(u8, @truncate((i *% 37 +% 13) & 0xFF)), byte);
    }

    const dup_r = try discard_tr.evictAfter(hot_len, .discard_evicted, true);
    try std.testing.expectEqual(te.ReleaseStatus.already_released, dup_r.status);
    try std.testing.expectEqual(@as(usize, 0), dup_r.pages_released);
}
