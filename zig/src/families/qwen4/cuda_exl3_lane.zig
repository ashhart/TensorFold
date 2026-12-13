//! One preallocated stream per EXL3 owner. Event edges protect both scratch reuse and the final mix.
const std = @import("std");

pub fn Lane(comptime C: type) type {
    return struct {
        const Self = @This();
        stream: C.Stream,
        ready: C.Event,
        done: C.Event,
        poisoned: bool = false,

        pub fn init(driver: *const C.Driver) !Self {
            var stream = try C.Stream.init(driver, true);
            errdefer stream.deinit();
            var ready = try C.Event.init(driver, false);
            errdefer ready.deinit();
            return .{ .stream = stream, .ready = ready, .done = try C.Event.init(driver, false) };
        }

        pub fn deinit(l: *Self) void {
            if (l.poisoned) @panic("EXL3 completion unproved; owner retained");
            l.stream.deinit();
            l.done.deinit();
            l.ready.deinit();
        }

        pub fn fork(l: Self, main: C.Stream) !void {
            if (l.poisoned) return error.Qwen4UnprovedCompletion;
            if (l.stream.d != main.d or l.stream.handle == main.handle or main.handle == null) return error.Qwen4DeviceContext;
            try l.ready.record(main);
            try l.stream.wait(l.ready);
        }

        pub fn signal(l: Self) !void {
            if (l.poisoned) return error.Qwen4UnprovedCompletion;
            try l.done.record(l.stream);
        }

        pub fn join(l: Self, main: C.Stream) !void {
            if (l.poisoned) return error.Qwen4UnprovedCompletion;
            try main.wait(l.done);
        }

        /// On a failed enqueue there may be no final wait on the caller's stream.
        pub fn drain(l: *Self, owner: anytype) !void {
            if (l.poisoned) return error.Qwen4UnprovedCompletion;
            l.stream.synchronize() catch {
                owner.drainContext() catch {
                    l.poisoned = true;
                    owner.poison();
                    return error.Qwen4UnprovedCompletion;
                };
            };
        }
    };
}

const Record = struct {
    const Driver = struct { id: u8 = 0 };
    var streams: usize = 0;
    var events: usize = 0;
    var refuse_second = false;
    var calls: [32]u8 = undefined;
    var n: usize = 0;

    fn note(code: u8) void {
        calls[n] = code;
        n += 1;
    }

    const Stream = struct {
        d: *const Driver,
        handle: ?usize,

        fn init(d: *const Driver, nonblocking: bool) !Stream {
            try std.testing.expect(nonblocking);
            streams += 1;
            return .{ .d = d, .handle = 2 };
        }
        fn deinit(_: *Stream) void {
            streams -= 1;
        }
        fn wait(s: Stream, e: Event) !void {
            if (e.id == 1 and s.handle == 2) return note('w');
            if (e.id == 2 and s.handle == 1) return note('j');
            return error.BadWait;
        }
        fn synchronize(s: Stream) !void {
            try std.testing.expectEqual(@as(?usize, 2), s.handle);
            note('d');
        }
    };

    const Event = struct {
        id: usize,
        fn init(_: *const Driver, timing: bool) !Event {
            try std.testing.expect(!timing);
            if (events == 1 and refuse_second) return error.Fault;
            events += 1;
            return .{ .id = events };
        }
        fn deinit(_: *Event) void {
            events -= 1;
        }
        fn record(e: Event, s: Stream) !void {
            if (s.handle != e.id) return error.BadRecord;
            note(if (e.id == 1) 'r' else 's');
        }
    };
};

test "Qwen4 EXL3 overlap: partial setup unwinds and event edges survive reuse and cancellation" {
    const T = std.testing;
    const L = Lane(Record);
    const d: Record.Driver = .{};
    Record.refuse_second = true;
    try T.expectError(error.Fault, L.init(&d));
    try T.expectEqual(0, Record.events + Record.streams);
    Record.refuse_second = false;
    var lane = try L.init(&d);
    const main: Record.Stream = .{ .d = &d, .handle = 1 };
    try T.expectError(error.Qwen4DeviceContext, lane.fork(lane.stream));
    try T.expectError(error.Qwen4DeviceContext, lane.fork(.{ .d = &d, .handle = null }));
    for (0..2) |_| {
        try lane.fork(main);
        try lane.signal();
        try lane.join(main);
    }
    try lane.fork(main);
    var owner = struct {
        fn drainContext(_: *@This()) !void {}
        fn poison(_: *@This()) void {}
    }{};
    try lane.drain(&owner);
    try T.expectEqualStrings("rwsjrwsjrwd", Record.calls[0..Record.n]);
    lane.deinit();
    try T.expectEqual(0, Record.events + Record.streams);
}
