//! Fixed-block Qwen4 proposals. TensorFold owns target draws and commits.
const std = @import("std");
const cfg = @import("config.zig");
const Ptr = *anyopaque;
const layers = [_]u32{ 19, 23, 27, 31, 35 };
const hidden = 2048;
const width = hidden * 2;
const mixed = layers.len * width;
const hc = 4 * width;
const chunk = 768;
const reach = 2047;
const staging = chunk * (mixed + hc);
const depth = 15;

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const config = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20)) catch return false;
    defer a.free(config);
    return isConfig(a, config);
}

fn isConfig(a: std.mem.Allocator, text: []const u8) bool {
    const doc = std.json.parseFromSlice(std.json.Value, a, text, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const tag = doc.value.object.get("model_type") orelse return false;
    return tag == .string and std.mem.eql(u8, tag.string, "aldrise_q4_dspark16");
}

pub fn compatible(c: anytype) bool {
    return c.hidden == hidden and c.streams == 4 and c.layers == 40 and c.vocab == 248320;
}

pub fn Serve(comptime Api: type, comptime E: type, comptime A: type, comptime L: type) type {
    const dr = L.drafter;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        e: *E,
        adapter: *A,
        buf: E.Storage.Buffer,
        lanes: []Lane,
        const Lane = struct {
            handle: Ptr,
            current: ?*L.Stream = null,
            end: ?usize = null,
            count: usize = 0,
            proposed: [depth]u32 = undefined,
        };
        pub fn reserve(streams: usize, rows: usize) usize {
            // Include allocation granularity for the lane's independent CUDA and BLAS workspaces.
            const lane_bytes = std.mem.alignForward(usize, Api.workspace_bytes, 8 << 20);
            return Api.weights_bytes + staging + 2 * width + streams * (lane_bytes + rows * (mixed + hc));
        }
        fn close(lanes: []Lane) void {
            // Forks borrow the first lane's weights and must go first.
            var n = lanes.len;
            while (n > 0) {
                n -= 1;
                Api.ds16_close(lanes[n].handle);
            }
        }
        pub fn init(a: std.mem.Allocator, e: *E, adapter: *A, dir: []const u8) !*Self {
            if (e.slots.len == 0 or !compatible(e.c)) return error.DSparkGeometry;
            try e.backend.enter();
            const d = try a.create(Self);
            errdefer a.destroy(d);
            const dev = try e.backend.allocate(staging + 2 * width);
            errdefer e.backend.release(dev);
            const z = try a.dupeSentinel(u8, dir, 0);
            defer a.free(z);
            const lanes = try a.alloc(Lane, e.slots.len);
            errdefer a.free(lanes);
            var n: usize = 0;
            errdefer close(lanes[0..n]);
            for (lanes) |*lane| {
                const handle = if (n == 0) Api.ds16_open(z.ptr, @ptrCast(e.backend.stream.handle)) else Api.ds16_fork(lanes[0].handle);
                lane.* = .{ .handle = handle orelse {
                    std.log.err("DSpark-16 startup failed: {s}", .{Api.ds16_error()});
                    return error.DSparkLoad;
                } };
                n += 1;
            }
            d.* = .{ .a = a, .e = e, .adapter = adapter, .buf = dev, .lanes = lanes };
            try d.embedding(248077, staging + width);
            try e.backend.drain();
            adapter.tap_readout = true;
            adapter.tap_reach = reach;
            return d;
        }
        pub fn deinitDrained(d: *Self) void {
            close(d.lanes);
            d.a.free(d.lanes);
            d.e.backend.release(d.buf);
            d.a.destroy(d);
        }
        fn embedding(d: *Self, id: u32, offset: usize) !void {
            var row: [hidden]u16 = undefined;
            var problem: cfg.Problem = .{};
            try d.e.model.weights.lookup(d.e.model.embedding, id, &row, &problem);
            try d.e.backend.write(d.buf, offset, std.mem.sliceAsBytes(&row));
        }
        fn check(rc: c_int) !void {
            if (rc != 0) {
                std.log.err("DSpark device failure {d}: {s}", .{ rc, Api.ds16_error() });
                return error.DSparkDevice;
            }
        }
        pub fn drafter(d: *Self) dr.Drafter {
            return .{ .kind = "DSpark-16", .ptr = d, .vtable = &vtable };
        }
        const vtable: dr.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release };
        fn of(p: Ptr) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn facts(_: Ptr) dr.Facts {
            // There is no shared cost table. Shared rounds verify copies instead of granting every lane a full block.
            return .{ .fixed_block = true, .shared_heads = false, .depth = depth, .step_ms = 0, .plain_guard = false, .prompt_reach = reach };
        }
        fn taps(_: Ptr) []const u32 {
            return &layers;
        }
        fn laneFor(d: *Self, s: *L.Stream) ?*Lane {
            for (d.lanes) |*lane| if (lane.current == s) return lane;
            return null;
        }
        fn open(p: Ptr, s: *L.Stream) !void {
            const d = of(p);
            if (d.laneFor(s) != null) return error.DSparkBusy;
            for (d.lanes) |*lane| if (lane.current == null) {
                lane.* = .{ .handle = lane.handle, .current = s };
                return;
            };
            return error.DSparkBusy;
        }
        fn absorb(p: Ptr, items: []const dr.Absorb) !void {
            const d = of(p);
            try d.e.backend.enter();
            for (items) |item| {
                const lane = d.laneFor(item.stream) orelse return error.DSparkSlot;
                if (item.rows != null) return error.DSparkRows;
                lane.count = 0;
                const slot = (try d.adapter.find(item.stream)).slot orelse return error.DSparkSlot;
                var start: usize = @intCast(item.start);
                const end = start + item.features.rows;
                if (lane.end == null or start > lane.end.?) {
                    try check(Api.ds16_reset(lane.handle, @intCast(start)));
                    lane.end = start;
                }
                start = @max(start, lane.end.?);
                while (start < end) {
                    const n: usize = @min(chunk, end - start);
                    try d.e.copyTaps(slot, start, n, d.buf, 0);
                    try d.e.copyReadout(slot, start, n, d.buf, chunk * mixed);
                    try check(Api.ds16_absorb(lane.handle, @intCast(start), @intCast(n), @ptrFromInt(d.buf.ptr), @ptrFromInt(d.buf.ptr + chunk * mixed)));
                    start += n;
                    lane.end = start;
                }
            }
        }
        fn hold(p: Ptr, items: []const dr.Hold) !void {
            const d = of(p);
            try d.e.backend.enter();
            for (items) |item| {
                const lane = d.laneFor(item.stream) orelse return error.DSparkSlot;
                lane.count = 0;
                if (item.depth == 0) continue;
                if (item.lanes != null or item.depth > depth) return error.DSparkHold;
                const anchor = lane.end orelse return error.DSparkContext;
                if (item.position != anchor + 1 or item.tokens.len < anchor) return error.DSparkPosition;
                var hist: [5]u32 = undefined;
                for (0..4) |i| hist[i] = if (anchor == 0) item.pending else item.tokens[anchor -| (4 - i)];
                hist[4] = item.pending;
                try d.embedding(item.pending, staging);
                try check(Api.ds16_propose(lane.handle, @intCast(anchor), @intCast(item.depth + 1), &hist, @ptrFromInt(d.buf.ptr + staging), @ptrFromInt(d.buf.ptr + staging + width), &lane.proposed));
                for (lane.proposed[0..item.depth]) |id| if (id >= d.e.c.vocab) return error.DSparkToken;
                lane.count = item.depth;
            }
        }
        fn held(p: Ptr, streams: []const *L.Stream, out: []const []u32) !void {
            const d = of(p);
            for (streams, out) |s, o| {
                const lane = d.laneFor(s) orelse return error.DSparkSlot;
                if (o.len > lane.count) return error.DSparkHeld;
                @memcpy(o, lane.proposed[0..o.len]);
            }
        }
        fn release(p: Ptr, s: *L.Stream) void {
            if (of(p).laneFor(s)) |lane| lane.* = .{ .handle = lane.handle };
        }
    };
}

test "Qwen4 DSpark-16: dispatch by exact model type and target geometry" {
    const t = std.testing;
    try t.expect(!isConfig(t.allocator, "not json"));
    try t.expect(!isConfig(t.allocator, "[]"));
    try t.expect(!isConfig(t.allocator, "{\"model_type\":null}"));
    try t.expect(!isConfig(t.allocator, "{\"model_type\":\"qwen4\",\"name\":\"aldrise_q4_dspark16\"}"));
    try t.expect(isConfig(t.allocator, "{\"model_type\":\"aldrise_q4_dspark16\"}"));
    try t.expect(compatible(.{ .hidden = 2048, .streams = 4, .layers = 40, .vocab = 248320 }));
    try t.expect(!compatible(.{ .hidden = 2048, .streams = 1, .layers = 40, .vocab = 248320 }));
}

test "Qwen4 DSpark-16: independent lanes, release and fresh position on reuse" {
    const t = std.testing;
    const Mock = struct {
        pub const Storage = struct {
            pub const Buffer = void;
        };
        pub const weights_bytes = 1024;
        pub const workspace_bytes = 56305280;
    };
    const L = @import("core").lanes;
    const S = Serve(Mock, Mock, Mock, L);
    var s: [3]L.Stream = undefined;
    var ls = [_]S.Lane{ .{ .handle = &s[0] }, .{ .handle = &s[1] } };
    var d: S = .{ .a = t.allocator, .e = undefined, .adapter = undefined, .buf = {}, .lanes = &ls };
    try t.expectEqual((56 << 20) + 32 * (mixed + hc), S.reserve(2, 32) - S.reserve(1, 32));
    const policy = S.facts(&d);
    try t.expect(policy.fixed_block and !policy.shared_heads and !policy.one_stream);
    try t.expectEqual(15, policy.depth);
    try S.open(&d, &s[0]);
    try S.open(&d, &s[1]);
    try t.expectError(error.DSparkBusy, S.open(&d, &s[0]));
    try t.expectError(error.DSparkBusy, S.open(&d, &s[2]));
    ls[0].end = 50;
    ls[1].end = 1;
    ls[0].proposed[0] = 12;
    ls[1].proposed[0] = 3;
    ls[0].count = 1;
    ls[1].count = 1;
    var out: [2]u32 = undefined;
    try S.held(&d, &.{ &s[1], &s[0] }, &.{ out[0..1], out[1..] });
    try t.expectEqualSlices(u32, &.{ 3, 12 }, &out);
    S.release(&d, &s[0]);
    try S.open(&d, &s[2]);
    try t.expect(ls[0].end == null and ls[1].end == 1);
    try t.expectError(error.DSparkSlot, S.held(&d, &.{&s[0]}, &.{out[0..1]}));
    try t.expectError(error.DSparkHeld, S.held(&d, &.{&s[2]}, &.{out[0..1]}));
}
