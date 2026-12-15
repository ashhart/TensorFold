//! The owner of one shared-expert overlap: a side stream, fork and join events and the dedicated shared output.
const ep = @import("ep_overlap.zig");
const Driver = @import("driver.zig").Driver;
const streams = @import("stream.zig");
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

/// The driver's streams, events and device memory; the side stream never waits on the legacy default stream.
pub const Cuda = struct {
    d: *const Driver,
    pub const Stream = streams.Stream;
    pub const Event = streams.Event;
    pub const Buffer = DeviceBuffer;

    pub fn stream(g: Cuda) !Stream {
        return Stream.init(g.d, true);
    }
    pub fn event(g: Cuda) !Event {
        return Event.init(g.d, false);
    }
    pub fn buffer(g: Cuda, bytes: usize) !Buffer {
        return DeviceBuffer.alloc(g.d, bytes);
    }
    /// A drain that proves every queued item done, or fails without releasing anything.
    pub fn sync(s: Stream) !void {
        try s.synchronize();
    }
    /// Synchronizes before destroying, so no queued shared-chain write outlives the buffer.
    pub fn dropStream(s: *Stream) void {
        s.deinit();
    }
    pub fn dropEvent(e: *Event) void {
        e.deinit();
    }
    pub fn dropBuffer(b: *Buffer) void {
        b.free();
    }
    pub fn record(e: Event, s: Stream) !void {
        try e.record(s);
    }
    pub fn wait(s: Stream, e: Event) !void {
        try s.wait(e);
    }
    pub fn span(b: Buffer) ep.Span {
        return .{ .ptr = b.ptr, .len = b.len };
    }
};

pub const CudaOwner = Owner(Cuda);

/// Each step forks the shared chain to the side stream after the router and joins it before the main stream's merge.
pub fn Owner(comptime G: type) type {
    return struct {
        main: G.Stream,
        side: G.Stream,
        fork: G.Event,
        join: G.Event,
        shared: G.Buffer,
        hidden: usize,
        elem: usize,
        failed: bool = false,
        const Self = @This();

        /// Null when off: the default path holds no extra stream, event or buffer. A failed create unwinds the rest.
        pub fn init(g: G, main: G.Stream, m: ep.Mode, hidden: usize, elem: usize) !?Self {
            const c = try ep.cost(m, hidden, elem);
            if (c.streams == 0) return null;
            var side = try g.stream();
            errdefer G.dropStream(&side);
            var fork = try g.event();
            errdefer G.dropEvent(&fork);
            var join = try g.event();
            errdefer G.dropEvent(&join);
            const shared = try g.buffer(c.bytes);
            return .{ .main = main, .side = side, .fork = fork, .join = join, .shared = shared, .hidden = hidden, .elem = elem };
        }

        /// Frees nothing until side and main (whose merge reads `shared`) are proven drained; a failed drain keeps all.
        pub fn deinit(o: *Self) !void {
            inline for (.{ o.side, o.main }) |s| G.sync(s) catch |e| {
                o.failed = true;
                return e;
            };
            G.dropStream(&o.side);
            G.dropEvent(&o.join);
            G.dropEvent(&o.fork);
            G.dropBuffer(&o.shared);
            o.* = undefined;
        }

        /// False (nothing issued) above the row cap: the caller's unchanged serial path runs. Errors fail closed.
        pub fn step(o: *Self, rows: usize, x: ep.Span, routed: ep.Span, kernels: anytype) !bool {
            if (o.failed) return error.OverlapFailed;
            if (!ep.overlaps(.on, rows)) return false;
            try ep.admit(.{ .x = x, .routed = routed, .shared = G.span(o.shared) }, rows, o.hidden, o.elem);
            var r = ep.Runner(Dev(@TypeOf(kernels))){ .dev = .{ .o = o, .k = kernels }, .m = .on };
            defer o.failed = r.failed;
            try r.step(rows);
            return true;
        }

        fn Dev(comptime K: type) type {
            return struct {
                o: *Self,
                k: K,
                fn lane(d: @This(), l: ep.Lane) G.Stream {
                    return if (l == .main) d.o.main else d.o.side;
                }
                fn signal(d: @This(), s: ep.Signal) G.Event {
                    return if (s == .fork) d.o.fork else d.o.join;
                }
                pub fn launch(d: @This(), l: ep.Lane, w: ep.Work, rows: usize) !void {
                    try d.k.launch(w, d.lane(l), rows, G.span(d.o.shared));
                }
                pub fn record(d: @This(), l: ep.Lane, s: ep.Signal) !void {
                    try G.record(d.signal(s), d.lane(l));
                }
                pub fn wait(d: @This(), l: ep.Lane, s: ep.Signal) !void {
                    try G.wait(d.lane(l), d.signal(s));
                }
            };
        }
    };
}
