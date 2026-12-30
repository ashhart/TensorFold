//! Snapshot disk I/O regression at the real lane-host and Qwen27 adapter boundary.
const std = @import("std");
const fixture = @import("idle_release_fixture.zig");
const Host = fixture.Host;
const Marks = fixture.Marks;
const Fake = fixture.Fake;
const idle = fixture.idle;
const tempRoot = fixture.tempRoot;

const SnapshotGate = struct {
    const t = std.testing;
    const api = @import("engine_api");
    const timeout: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } };
    var entered: std.Io.Event = .unset;
    var resume_io: std.Io.Event = .unset;

    fn write(userdata: ?*anyopaque, file: std.Io.File, header: []const u8, data: []const []const u8, splat: usize, offset: u64) std.Io.File.WritePositionalError!usize {
        entered.set(t.io);
        resume_io.waitUncancelable(t.io);
        return t.io.vtable.fileWritePositional(userdata, file, header, data, splat, offset);
    }

    fn read(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
        entered.set(t.io);
        resume_io.waitUncancelable(t.io);
        return t.io.vtable.fileReadPositional(userdata, file, data, offset);
    }

    const Calls = struct {
        engine: api.Engine,
        id: api.Id = 1,
        request: *const api.Request,
        submitted: std.Io.Event = .unset,
        checked: std.Io.Event = .unset,
        cancelled: std.Io.Event = .unset,
        delivered: std.Io.Event = .unset,
        submit_error: ?api.SubmitError = null,
        marks: *Marks,
        owner: ?*Host = null,
        released: bool = false,
        volatile_at_done: usize = undefined,
        reason: api.Reason = undefined,

        fn submit(self: *Calls) void {
            self.engine.submit(self.id, self.request, .{ .ctx = self, .event = event }) catch |err| {
                self.submit_error = err;
            };
            self.submitted.set(t.io);
            if (self.owner) |owner| self.released = owner.isReleased();
            self.checked.set(t.io);
        }

        fn cancel(self: *Calls) void {
            self.engine.cancel(self.id);
            self.cancelled.set(t.io);
        }

        fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
            const self: *Calls = @ptrCast(@alignCast(ctx));
            if (ev.* != .finished) return;
            self.reason = ev.finished.reason;
            self.volatile_at_done = self.marks.volatile_calls;
            self.delivered.set(t.io);
        }
    };
};

test "weight release: real Qwen27 snapshot allows submit and cancel on both lane loops" {
    try snapshotProgress(false);
}

test "weight release: stalled Qwen27 restore refuses another submit and preserves cancel on both lane loops" {
    try snapshotProgress(true);
}

fn snapshotProgress(comptime restoring: bool) !void {
    const t = std.testing;
    const api = @import("engine_api");
    const lanes = @import("lanes");
    const Gate = SnapshotGate;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tempRoot(&tmp, t.allocator);
    defer t.allocator.free(root);
    var vtable = t.io.vtable.*;
    if (restoring) vtable.fileReadPositional = Gate.read else vtable.fileWritePositional = Gate.write;
    const io: std.Io = .{ .userdata = t.io.userdata, .vtable = &vtable };
    for ([_]bool{ false, true }) |planned| {
        Gate.entered = .unset;
        Gate.resume_io = .unset;
        var bytes = [_]u8{ 1, 2, 3, 4 };
        var marks: Marks = .{};
        const owner = (try Host.init(t.allocator, io, root, &.{.{ .bytes = &bytes, .marks = &marks }}, std.time.ns_per_ms)).?;
        defer owner.deinit();
        var cfg = try lanes.Config.init(t.allocator, .{}, 1, 0);
        defer cfg.deinit(t.allocator);
        var fake: lanes.fake.Fake = .{ .gpa = t.allocator };
        defer fake.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(t.allocator, &cfg, if (planned) fake.pieceBackend() else fake.backend(), clock.clock());
        defer core.deinit();
        const Resident = struct {
            pub fn removeNow(_: *@This(), _: []const Fake.Buffer) void {}
            pub fn tryAddNow(_: *@This(), _: []const Fake.Buffer) bool {
                return true;
            }
        };
        var served = struct { host: api.LaneHost, resident: ?Resident = null }{
            .host = api.LaneHost.init(t.allocator, t.io, &core, .{ .lanes = 1 }),
        };
        @import("idle_adapter").attach(&served, owner);
        if (planned) served.host.rounds = .{ .ctx = &served, .vtable = &api.IdleTestPlan.vt };
        const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1 };
        var calls: Gate.Calls = .{ .engine = served.host.engine(), .request = &request, .marks = &marks };
        if (restoring) {
            idle(owner, 0);
            idle(owner, std.time.ns_per_ms);
            try t.expect(owner.isReleased());
        }
        try served.host.start();
        defer served.host.stop();
        defer Gate.resume_io.set(t.io);
        if (!restoring) try Gate.entered.waitTimeout(t.io, Gate.timeout);
        {
            const submitter = try std.Thread.spawn(.{}, Gate.Calls.submit, .{&calls});
            defer submitter.join();
            defer Gate.resume_io.set(t.io);
            if (restoring) {
                try Gate.entered.waitTimeout(t.io, Gate.timeout);
                var other: Gate.Calls = .{ .engine = calls.engine, .id = 2, .owner = owner, .request = &request, .marks = &marks };
                const second = try std.Thread.spawn(.{}, Gate.Calls.submit, .{&other});
                const submitted = other.checked.waitTimeout(t.io, Gate.timeout);
                if (submitted == error.Timeout) Gate.resume_io.set(t.io);
                second.join();
                try submitted;
                try t.expectEqual(@as(?api.SubmitError, error.Busy), other.submit_error);
                try t.expect(other.released);
            } else try calls.submitted.waitTimeout(t.io, Gate.timeout);
            const canceller = try std.Thread.spawn(.{}, Gate.Calls.cancel, .{&calls});
            defer canceller.join();
            defer Gate.resume_io.set(t.io);
            try calls.cancelled.waitTimeout(t.io, Gate.timeout);
            if (restoring) try t.expect(!calls.submitted.isSet());
        }
        try t.expectEqual(null, calls.submit_error);
        try calls.delivered.waitTimeout(t.io, Gate.timeout);
        try t.expectEqual(@as(usize, if (restoring) 1 else 0), calls.volatile_at_done);
        try t.expectEqual(api.Reason.cancelled, calls.reason);
    }
}
