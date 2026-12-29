//! Piecewise CUDA graph capture and replay across SSD routed-expert ensure boundaries.
const std = @import("std");
const cuda = @import("cuda");
const gc = cuda.graph_cache;
const calls = @import("block_calls.zig");
const run = @import("run.zig");

pub const Error = error{
    SsdBoundaryInsideBranch,
    MissingGlueCallback,
};

/// True for decode SSD glue steps that synchronize and refresh fixed device pointer tables between GPU segments.
pub fn isSsdBoundary(c: *const calls.Call) bool {
    if (!c.glue) return false;
    return std.mem.eql(u8, c.name, "glue.ssd_ensure") or std.mem.eql(u8, c.name, "glue.ssd_ensure_release");
}

pub const Segment = struct {
    start: usize,
    end: usize,
};

pub const Plan = struct {
    allocator: std.mem.Allocator,
    segments: []Segment,
    glues: []usize,

    pub fn deinit(self: *Plan) void {
        self.allocator.free(self.segments);
        self.allocator.free(self.glues);
        self.* = undefined;
    }
};

/// Partitions `cs` into pure-GPU segments separated by `glue.ssd_ensure*` host-bridge boundaries.
pub fn planSegments(allocator: std.mem.Allocator, cs: []const calls.Call) !Plan {
    var segs: std.ArrayList(Segment) = .empty;
    errdefer segs.deinit(allocator);
    var glues: std.ArrayList(usize) = .empty;
    errdefer glues.deinit(allocator);

    var branch_open = false;
    var seg_start: usize = 0;
    for (cs, 0..) |*c, i| {
        if (c.join) branch_open = false;
        if (c.fork) branch_open = true;
        if (isSsdBoundary(c)) {
            if (branch_open) return error.SsdBoundaryInsideBranch;
            try segs.append(allocator, .{ .start = seg_start, .end = i });
            try glues.append(allocator, i);
            seg_start = i + 1;
        }
    }
    try segs.append(allocator, .{ .start = seg_start, .end = cs.len });
    return .{
        .allocator = allocator,
        .segments = try segs.toOwnedSlice(allocator),
        .glues = try glues.toOwnedSlice(allocator),
    };
}

pub const Stats = struct {
    captured_windows: u64 = 0,
    captured_segments: u64 = 0,
    replayed_windows: u64 = 0,
    replayed_segments: u64 = 0,
    glue_runs: u64 = 0,
};

/// Piecewise graph engine for `cuda.graph_cache.Cache(Key)` with zero re-capture across evictions.
pub fn EngineFor(comptime Backend: type) type {
    return struct {
        const Self = @This();

        pub const Held = struct {
            allocator: std.mem.Allocator,
            execs: []?Backend.Exec,
            glues: []usize, // indices in the current window, never pointers into an evictable program
            non_empty: u64,
        };

        gpa: std.mem.Allocator,
        backend: Backend,
        current: []const calls.Call = &.{},
        span: [2]usize = .{ 0, 0 },
        stats: Stats = .{},

        pub fn init(gpa: std.mem.Allocator, backend: Backend) Self {
            return .{ .gpa = gpa, .backend = backend };
        }

        pub fn engine(self: *Self) gc.Engine {
            return .{
                .ctx = self,
                .capture = capture,
                .launch = launch,
                .free = free,
                .wait = wait,
            };
        }

        fn destroyHeld(self: *Self, held: *Held) void {
            for (held.execs) |maybe_ex| {
                if (maybe_ex) |ex| self.backend.freeExec(ex);
            }
            held.allocator.free(held.execs);
            held.allocator.free(held.glues);
            held.allocator.destroy(held);
        }

        fn capture(ctx: *anyopaque, stream: cuda.Stream, body: gc.Body) anyerror!*anyopaque {
            _ = body;
            const self: *Self = @ptrCast(@alignCast(ctx));
            const slice = self.current[self.span[0]..self.span[1]];
            var plan = try planSegments(self.gpa, slice);
            defer plan.deinit();

            const held = try self.gpa.create(Held);
            errdefer self.gpa.destroy(held);
            const execs = try self.gpa.alloc(?Backend.Exec, plan.segments.len);
            errdefer self.gpa.free(execs);
            @memset(execs, null);
            errdefer for (execs) |maybe_ex| {
                if (maybe_ex) |ex| self.backend.freeExec(ex);
            };
            const glues = try self.gpa.dupe(usize, plan.glues);
            errdefer self.gpa.free(glues);

            const last_taps = run.lastTaps(slice);
            var non_empty: u64 = 0;
            for (plan.segments, 0..) |seg, i| {
                if (seg.start == seg.end) continue;
                const seg_has_taps = if (last_taps) |lt| (lt >= seg.start and lt < seg.end) else false;
                try self.backend.beginCapture(stream);
                self.backend.runSegment(self.span[0] + seg.start, seg.start == 0 and self.span[0] > 0, slice[seg.start..seg.end], seg_has_taps) catch |err| {
                    self.backend.abortCapture(stream);
                    return err;
                };
                execs[i] = try self.backend.endAndInstantiate(stream);
                non_empty += 1;
            }

            held.* = .{
                .allocator = self.gpa,
                .execs = execs,
                .glues = glues,
                .non_empty = non_empty,
            };
            self.stats.captured_windows += 1;
            self.stats.captured_segments += non_empty;
            return held;
        }

        fn launch(ctx: *anyopaque, raw_exec: *anyopaque, stream: cuda.Stream) anyerror!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const held: *Held = @ptrCast(@alignCast(raw_exec));
            for (held.execs, 0..) |maybe_ex, i| {
                if (maybe_ex) |ex| try self.backend.launchExec(ex, stream);
                if (i < held.glues.len) {
                    try self.backend.runGlue(&self.current[self.span[0] + held.glues[i]]);
                    self.stats.glue_runs += 1;
                }
            }
            self.stats.replayed_windows += 1;
            self.stats.replayed_segments += held.non_empty;
        }

        fn free(ctx: *anyopaque, raw_exec: *anyopaque) void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            const held: *Held = @ptrCast(@alignCast(raw_exec));
            self.destroyHeld(held);
        }

        fn wait(ctx: *anyopaque, stream: cuda.Stream) anyerror!void {
            const self: *Self = @ptrCast(@alignCast(ctx));
            return self.backend.waitStream(stream);
        }
    };
}

/// Real CUDA driver backend for piecewise SSD graph capture and replay.
pub const CudaBackend = struct {
    pub const Exec = cuda.graph.Exec;

    d: *const cuda.Driver,
    r: *run.Runner,

    pub fn beginCapture(_: *CudaBackend, stream: cuda.Stream) !void {
        try cuda.graph.beginCapture(stream, .thread_local);
    }

    pub fn abortCapture(_: *CudaBackend, stream: cuda.Stream) void {
        if (cuda.graph.endCapture(stream)) |g| {
            var gg = g;
            gg.deinit();
        } else |_| {}
    }

    pub fn endAndInstantiate(_: *CudaBackend, stream: cuda.Stream) !Exec {
        var g = try cuda.graph.endCapture(stream);
        defer g.deinit();
        var ex = try g.instantiate();
        errdefer ex.deinit();
        try ex.upload(stream);
        return ex;
    }

    pub fn runSegment(self: *CudaBackend, abs_start: usize, skip_split_edge: bool, seg_calls: []const calls.Call, seg_has_taps: bool) !void {
        const r = self.r;
        const prev_base = r.mark_base;
        const prev_armed = if (r.taps_mark) |m| m.armed else false;
        defer {
            r.mark_base = prev_base;
            if (r.taps_mark) |*m| m.armed = prev_armed;
        }
        r.mark_base = @intCast(abs_start);
        if (r.marks) |m| {
            const first = if (skip_split_edge) r.mark_base + 1 else r.mark_base;
            m.next = 0;
            while (m.next < m.p.n and m.p.at[m.next] < first) m.next += 1;
        }
        if (r.taps_mark) |*m| m.armed = prev_armed and seg_has_taps;
        try r.window(seg_calls);
    }

    pub fn launchExec(_: *CudaBackend, ex: Exec, stream: cuda.Stream) !void {
        try ex.launchOn(stream);
    }

    pub fn runGlue(self: *CudaBackend, c: *const calls.Call) !void {
        const g = self.r.glue orelse return error.MissingGlueCallback;
        try g.run(g.ctx, self.r, c);
    }

    pub fn freeExec(_: *CudaBackend, ex: Exec) void {
        var x = ex;
        x.deinit();
    }

    pub fn waitStream(_: *CudaBackend, stream: cuda.Stream) !void {
        try stream.synchronize();
    }
};

pub const CudaPiecewiseEngine = EngineFor(CudaBackend);
