//! ERNIE 5.5 on the lane core at one rank: lanes.Backend over model.zig, a stream a launch, a window of copied drafts.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const model = @import("model.zig");
const halves = @import("halves.zig");
const sampled = @import("sampled.zig");
const snap = @import("snap.zig");
const prompt_rows = @import("prompt_rows.zig");
const tp = @import("tp.zig");

const be = lanes.backend;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
pub const ring = 1024;

/// A stream's lane: its model state, the positions it holds, its last row's logits and its sampling rule.
pub const Lane = struct {
    st: model.Stream,
    len: u64 = 0,
    verified: usize = 0, // the last verify window's rows, until keep rolls it back
    fill: ?usize = 0, // the prompt rows fed while its pass runs; null once the prompt is in
    last: DeviceBuffer, // fp32 [vocab]: the last fed row's MultiMax logits
    sampling: ?lanes.Sampling = null, // a temperature above 0; null: greedy
    tap: ?DeviceBuffer = null, // with a drafter's taps: a window's rows (the last verify's, or the prompt's last)
    held: struct { start: u64 = 0, rows: u64 = 0 } = .{}, // the positions `tap` holds
    id: u64 = 0, // the other rank's stream for it
};

pub const Ernie = struct {
    gpa: std.mem.Allocator,
    m: *model.Model,
    max_streams: u32,
    parallel: usize = 1,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    host: []f32, // fp32 [sampled.limit, vocab], reused between groups
    picks: DeviceBuffer, // i32 [2][window_rows]: a greedy draw's picks, their faults
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    fed: ?*Stream = null, // the stream whose prompt rows the model's taps hold (none after a verify)
    link: ?*tp.Session = null, // rank 0 of two: each model call's op, sent first, the other rank replays
    words: std.ArrayList(i64) = .empty,
    opened: u64 = 0, // lanes opened: a lane's id
    kept: u64 = 0, // states kept: a kept state's id
    costs: [model.window_rows]lanes.config.Cost = undefined, // a verify window's ms by its rows (measure)
    timed: usize = 0,
    halves: bool = false, // both ranks can split verify heads
    greedy_ms: f64 = 0, // a greedy 1-row window's ms on the halves (measure)
    prompt_bufs: ?prompt_rows.Buffers = null, // prompt_logprobs' head passes, made at the first that asks

    pub fn init(gpa: std.mem.Allocator, m: *model.Model, max_streams: u32) !Ernie {
        const on = m.halves != null and try @import("sys").environment.read(bool, "TF_ERNIE55_HEAD_HALVES", true);
        var picks = try DeviceBuffer.alloc(m.d, 2 * model.window_rows * 4);
        errdefer picks.free();
        const host = try gpa.alloc(f32, sampled.limit * m.w.config.vocab);
        return .{ .gpa = gpa, .m = m, .max_streams = max_streams, .host = host, .picks = picks, .halves = on };
    }

    pub fn deinit(x: *Ernie) void {
        var it = x.lanes.iterator();
        while (it.next()) |e| x.drop(e.value_ptr);
        x.lanes.deinit(x.gpa);
        x.words.deinit(x.gpa);
        if (x.prompt_bufs) |*b| b.free(x.gpa);
        x.gpa.free(x.host);
        x.picks.free();
        x.* = undefined;
    }

    pub fn backend(x: *Ernie) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{ .prefill = prefill, .prefill_step = prefillStep, .cancel_prefill = cancelPrefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .prompt_rows = true, .reports_fill = true, .prepare_features = prepareFeatures, .features = features, .prefill_features = prefillFeatures };

    /// The round loop's facts: no draft head, windows of the lane core's copies, each stream its own round.
    pub fn facts(x: *const Ernie) lanes.Model {
        return .{ .exact_width = @intCast(x.m.heads()), .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = false, .max_streams = x.max_streams, .window_costs = x.costs[0..x.timed] };
    }

    /// Each window's ms by its rows after a prompt chunk on a throwaway stream (and the other rank's).
    pub fn measure(x: *Ernie, io: std.Io) !void {
        const n = x.m.heads();
        const p = x.m.rows;
        const ids = try x.gpa.alloc(u32, p + n);
        defer x.gpa.free(ids);
        for (ids, 0..) |*t, i| t.* = @intCast(i * 7919 % x.m.w.config.vocab);
        var o = try x.openStream(p + n, .price);
        defer x.close(&o.st, o.id);
        try x.tell(.{ .feed = .{ .id = o.id, .ids = ids[0..p] } });
        try x.m.feed(&o.st, ids[0..p]);
        var ms: [3][model.window_rows]f64 = undefined;
        const windows: Windows = .{ .x = x, .io = io, .id = o.id, .st = &o.st, .p = p, .ids = ids[p..] };
        try lanes.cost_rule.steadyWindows(windows, ms[0][0..n], ms[1][0..n], ms[2][0..n]);
        for (x.costs[0..n], ms[0][0..n], 1..) |*c, m, w| c.* = .{ .width = @intCast(w), .ms = m };
        x.timed = n;
        if (x.halves) for (0..2) |_| {
            x.greedy_ms = try x.timeWindow(io, o.id, &o.st, p, ids[p..][0..1], true);
        };
    }

    /// Entry `i` is a window of i + 1 rows (cost_rule's timer shape).
    const Windows = struct {
        x: *Ernie,
        io: std.Io,
        id: u64,
        st: *model.Stream,
        p: usize,
        ids: []const u32,
        pub fn time(w: Windows, i: usize) !f64 {
            return w.x.timeWindow(w.io, w.id, w.st, w.p, w.ids[0 .. i + 1], false);
        }
    };

    /// A window's ms on a stream `p` positions long, then the stream back to them.
    fn timeWindow(x: *Ernie, io: std.Io, id: u64, st: *model.Stream, p: usize, ids: []const u32, greedy: bool) !f64 {
        try x.m.waiter.synchronize(x.m.s);
        const t0 = std.Io.Clock.awake.now(io);
        try x.feedVerify(id, st, ids, greedy);
        try x.m.waiter.synchronize(x.m.s);
        const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
        try x.tell(.{ .rewind = .{ .id = id, .len = p } });
        try x.m.rewind(st, p);
        return ms;
    }

    /// Greedy halves return picks. Other windows return full logits even when the projection is split.
    fn feedVerify(x: *Ernie, id: u64, st: *model.Stream, ids: []const u32, greedy: bool) !void {
        if (greedy) {
            try x.tell(.{ .greedy = .{ .id = id, .ids = ids } });
            try halves.feed(x.m, st, ids);
        } else {
            try x.tell(.{ .window = .{ .id = id, .ids = ids } });
            try x.m.feedWindow(st, ids);
        }
    }

    /// A model stream of `cap` positions here and on the other rank, and its id; a refusal on either is both ranks'.
    pub fn openStream(x: *Ernie, cap: usize, purpose: tp.Purpose) !struct { st: model.Stream, id: u64 } {
        x.opened += 1;
        const o: tp.Open = .{ .id = x.opened, .cap = cap, .purpose = purpose };
        try x.tell(.{ .open = o });
        var st = o.start(x.m);
        if (!try x.agree(if (st) |_| true else |_| false)) {
            if (st) |*v| x.m.close(v) else |e| return e;
            return error.LaneMemory;
        }
        return .{ .st = st catch unreachable, .id = x.opened };
    }

    fn self(ptr: *anyopaque) *Ernie {
        return @ptrCast(@alignCast(ptr));
    }

    /// `c` to the other rank, when there is one (it replays it as this rank runs it).
    pub fn tell(x: *Ernie, c: tp.Call) !void {
        const link = x.link orelse return;
        try tp.encode(x.gpa, c, &x.words);
        try link.send(x.words.items);
    }

    /// Whether `ok` on both ranks (this one's alone).
    pub fn agree(x: *Ernie, ok: bool) !bool {
        const link = x.link orelse return ok;
        return link.agree(x.m.s, ok);
    }

    pub fn close(x: *Ernie, st: *model.Stream, id: u64) void {
        x.tell(.{ .close = .{ .id = id } }) catch {};
        x.m.close(st);
    }

    fn drop(x: *Ernie, l: *Lane) void {
        x.close(&l.st, l.id);
        l.last.free();
        if (l.tap) |*t| t.free();
    }

    /// The model's last logits into the lane's own row (the model's are overwritten by the next stream's feed).
    fn keepLast(x: *Ernie, l: *Lane) !void {
        const v: usize = x.m.w.config.vocab;
        const p: cuda.abi.Memcpy2D = .{ .src = x.m.logits, .src_pitch = v * 4, .dst = l.last.ptr, .dst_pitch = v * 4, .width = v * 4, .height = 1 };
        try x.m.d.check(x.m.d.api.cuMemcpy2DAsync_v2(&p, x.m.s.handle), "cuMemcpy2DAsync");
    }

    /// Tokens of `out.len` rows from `position` on, one sync: greedy on the device, sampled from fp32 rows on the host.
    fn drawRows(x: *Ernie, l: *const Lane, logits: u64, position: u64, out: []u32) !void {
        const n = out.len;
        const w = model.window_rows;
        if (n == 0 or n > w) return error.ChainWindows;
        const v: usize = x.m.w.config.vocab;
        if (l.sampling == null) try x.m.k.head.draw(x.m.s, .{ .logits = logits, .vocab = v, .rows = n, .out = x.picks.ptr, .fault = x.picks.ptr + w * 4 });
        try x.m.waiter.synchronize(x.m.s);
        try x.m.checkPeer();
        if (l.sampling) |sampling| {
            // cc-defer: draw ERNIE's FP32 logits on the host until sample.cu's BF16-only GPU sampler supports them.
            const src: DeviceBuffer = .{ .d = x.m.d, .ptr = logits, .len = n * v * 4, .borrowed = true };
            return sampled.read(x.gpa, src, x.host, sampling, position, out);
        }
        var got: [2][w]i32 = undefined;
        try x.picks.download(0, std.mem.asBytes(&got));
        for (got[1][0..n]) |f| if (f != 0) return error.NonFiniteLogits;
        for (out, got[0][0..n]) |*t, g| t.* = @bitCast(g);
    }

    /// One fp32 row's token: its first largest, or sample.cu's keyed draw at `position` (lanes.gpu_full) on that row.
    pub fn draw(gpa: std.mem.Allocator, row: []f32, sampling: ?lanes.Sampling, position: u64) !u32 {
        for (row) |*f| {
            if (!std.math.isFinite(f.*)) return error.NonFiniteLogits;
            if (f.* == 0) f.* = 0; // -0 as +0: the draw orders by sign bit, the first largest does not
        }
        const s = sampling orelse {
            var token: u32 = 0;
            for (row, 0..) |f, i| if (f > row[token]) {
                token = @intCast(i);
            };
            return token;
        };
        return lanes.gpu_full.draw(gpa, row, s, @intCast(position), null);
    }

    /// A greedy window's tokens from its halves' tops, picks and faults (halves.zig), one sync.
    fn readHalves(x: *Ernie, out: []u32) !void {
        const w = model.window_rows;
        if (out.len == 0 or out.len > w) return error.ChainWindows;
        try x.m.waiter.synchronize(x.m.s);
        try x.m.checkPeer();
        var got: [2][halves.words][w]u32 = undefined;
        try (DeviceBuffer{ .d = x.m.d, .ptr = x.m.hp, .len = @sizeOf(@TypeOf(got)), .borrowed = true }).download(0, std.mem.asBytes(&got));
        const vh: usize = x.m.w.config.vocab / 2;
        for (out, 0..) |*t, r| t.* = try halves.pick(.{ @bitCast(got[0][0][r]), @bitCast(got[1][0][r]) }, .{ got[0][1][r], got[1][1][r] }, .{ got[0][2][r], got[1][2][r] }, vh);
    }

    /// The positions a stream opens for: its prompt and reply, and a verify window's drafts past them.
    pub fn positions(prompt: usize, max_new: usize) usize {
        return prompt + max_new + model.window_rows - 1;
    }

    /// A stream's lane, its state and its rule, before any prompt row: from a kept state when it restores.
    fn opening(x: *Ernie, s: *Stream) !*Lane {
        if (x.lanes.contains(s)) return error.StreamOpen;
        if (x.lanes.count() >= x.max_streams) return error.NoFreeSlot;
        s.cached = 0;
        const cap = positions(s.prompt_len, s.max_new);
        if (cap > x.m.store.positions) return error.PromptTooLong;
        // on a pool, those positions' pages (LaneMemory when they are not free yet)
        const o = try x.openStream(cap, .serve);
        var l: Lane = .{ .st = o.st, .last = undefined, .id = o.id };
        errdefer x.close(&l.st, l.id);
        l.last = try DeviceBuffer.alloc(x.m.d, @as(usize, x.m.w.config.vocab) * 4);
        errdefer l.last.free();
        if (s.sampling) |t| if (t.temperature > 0) {
            l.sampling = t;
        };
        if (x.m.taps) |t| l.tap = try DeviceBuffer.alloc(x.m.d, model.window_rows * t.rowBytes());
        errdefer if (l.tap) |*t| t.free();
        try x.lanes.put(x.gpa, s, l);
        errdefer _ = x.lanes.remove(s);
        const lp = x.lanes.getPtr(s).?;
        s.prompt_rows.clearRetainingCapacity();
        // a prompt_logprobs pass reads every row from 0
        if (s.prompt_logprobs == null) if (s.reuse.saved) |p| try x.restoreKept(s, lp, @ptrCast(@alignCast(p)));
        s.fill_at.store(@intCast(lp.fill.?), .monotonic);
        return lp;
    }

    /// The prompt's first `k.at` rows from a kept state (a prefix short of the whole prompt), else from 0.
    fn restoreKept(x: *Ernie, s: *Stream, l: *Lane, k: *const snap.Saved) !void {
        if (k.at != s.reuse.at or k.at >= s.prompt().len) {
            s.reuse_failed = true;
            return;
        }
        try x.tell(.{ .restore = .{ .id = l.id, .sid = k.id } });
        const got = snap.restore(x.gpa, x.m, &l.st, k);
        // either rank's failed restore: both prefill the prompt from 0
        if (!try x.agree(if (got) |_| true else |_| false)) {
            l.st.len = 0;
            s.reuse_failed = true;
            if (got) |_| {} else |e| s.reuse_error = e;
            return;
        }
        l.fill = k.at;
        s.cached = @intCast(k.at);
    }

    /// The stream's first `at` positions on the host, for a later prompt that starts with them (dropKept frees).
    pub fn save(x: *Ernie, s: *Stream, at: usize) !*snap.Saved {
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        x.kept += 1;
        try x.tell(.{ .save = .{ .id = l.id, .at = at, .sid = x.kept } });
        const k = snap.save(x.gpa, x.m, &l.st, at);
        // a state either rank could not keep is neither's
        if (!try x.agree(if (k) |_| true else |_| false)) {
            snap.drop(x.gpa, k catch |e| return e);
            return error.PeerNotKept;
        }
        const got = k catch unreachable;
        got.id = x.kept;
        return got;
    }

    /// A kept state gone, here and on the other rank.
    pub fn dropKept(x: *Ernie, k: *snap.Saved) void {
        if (k.id != 0) x.tell(.{ .drop = .{ .sid = k.id } }) catch {};
        snap.drop(x.gpa, k);
    }

    /// The prompt's next rows, `max_rows` at most (0: the model's chunk); true once its last row is in.
    fn chunk(x: *Ernie, s: *Stream, l: *Lane, max_rows: u32) !bool {
        const p = s.prompt();
        const at = l.fill orelse return true;
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(at));
            return error.Cancelled;
        }
        const step: usize = if (max_rows == 0) x.m.rows else max_rows;
        // with a drafter's taps, a step is one call: the model holds its rows' taps until the next call
        var end = @min(p.len, at + if (x.m.taps != null) @min(step, x.m.rows) else step);
        for (s.reuse.marks) |mk| if (mk > at and mk < end) {
            end = mk; // the pass cuts a chunk at each mark
            break;
        };
        var pass: prompt_rows.Pass = undefined;
        if (s.prompt_logprobs) |k| {
            if (x.prompt_bufs == null) x.prompt_bufs = try prompt_rows.Buffers.make(x.gpa, x.m);
            pass = .{ .gpa = x.gpa, .prompt = p, .k = k, .out = &s.prompt_rows, .bufs = &x.prompt_bufs.? };
            x.m.prompt = &pass;
        }
        defer x.m.prompt = null;
        try x.tell(.{ .feed = .{ .id = l.id, .ids = p[at..end] } });
        try x.m.feed(&l.st, p[at..end]);
        x.fed = s;
        s.fill_at.store(@intCast(end), .monotonic);
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            try x.m.waiter.synchronize(x.m.s);
            hk.at(hk.ptr, s, @intCast(end));
        };
        if (end < p.len) {
            l.fill = end;
            return false;
        }
        try x.keepLast(l);
        try x.holdTaps(l, p.len - 1, p.len - 1, 1); // the prompt's last row: the drafter asks for it at the first draft
        l.len = p.len;
        l.fill = null;
        return true;
    }

    /// Store n tap rows at the lane's absolute start, even when the model uses a batch offset.
    fn holdTaps(x: *Ernie, l: *Lane, at: u64, start: u64, n: usize) !void {
        const t = x.m.taps orelse return;
        const src = t.row(@intCast(at)) orelse return error.RowsNotHeld;
        const w = n * t.rowBytes();
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = w, .dst = l.tap.?.ptr, .dst_pitch = w, .width = w, .height = 1 };
        try x.m.d.check(x.m.d.api.cuMemcpy2DAsync_v2(&p, x.m.s.handle), "cuMemcpy2DAsync");
        l.held = .{ .start = start, .rows = n };
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer release(x, s);
        while (!try x.chunk(s, l, 0)) {}
    }

    const beside_decode_rows: u32 = 1024;

    fn decodingBeside(x: *const Ernie, s: *const Stream) bool {
        var it = x.lanes.iterator();
        while (it.next()) |entry| {
            const other = entry.key_ptr.*;
            if (other == s or entry.value_ptr.fill != null) continue;
            if (!other.finished and !other.paused and !other.promptOnly()) return true;
        }
        return false;
    }

    /// A split prompt yields sooner to live decoders. Zero leaves the cut to the model.
    fn stepRows(x: *const Ernie, s: *const Stream, max_rows: u32) u32 {
        if (!x.m.split or x.m.rows <= beside_decode_rows or x.lanes.count() < 2) return max_rows;
        if (max_rows != 0 and max_rows <= beside_decode_rows) return max_rows;
        return if (x.decodingBeside(s)) beside_decode_rows else max_rows;
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer release(x, s);
        return x.chunk(s, l, x.stepRows(s, max_rows));
    }

    /// A cancelled pass keeps its rows so far; no prompt work runs.
    fn cancelPrefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const l = self(ptr).lanes.getPtr(s) orelse return;
        if (l.fill) |at| s.keepInterruptedPrefill(@intCast(at));
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        var t: [1]u32 = undefined;
        try x.drawRows(l, l.last.ptr, position, &t);
        const h = x.next;
        x.drawn[@intCast(h % ring)] = t[0];
        x.next += 1;
        return h;
    }

    /// Reached only when the engine pipelines tokens on the device (gpu_tokens), which this backend does not claim.
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.Unsupported;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        return x.drawn[@intCast(h % ring)];
    }

    pub fn validate(x: *Ernie, w: be.Window, o: be.Verified) !*Lane {
        const n = w.rows();
        if (w.held != 0 or w.parents != null or w.masks.len != 0 or n > x.m.heads()) return error.ChainWindows;
        if (w.positions.len != n or o.sampled.len != n or o.drafts.len != n - 1) return error.ChainWindows;
        const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
        for (w.positions, 0..) |p, r| if (p != l.len + r + 1) return error.PositionMismatch;
        return l;
    }

    pub fn finish(x: *Ernie, l: *Lane, w: be.Window, o: be.Verified, greedy: bool, tap_at: usize) !void {
        const n = w.rows();
        try x.holdTaps(l, tap_at, l.len, n);
        l.len += n;
        l.verified = n;
        @memcpy(o.drafts, w.tokens);
        if (greedy) try x.readHalves(o.sampled) else try x.drawRows(l, x.m.logits, w.positions[0], o.sampled);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        if (windows.len != out.len) return error.ChainWindows;
        if (windows.len > 1 and x.parallel > 1) return @import("batch_serve.zig").shared(x, windows, out);
        var ids: [model.window_rows]u32 = undefined;
        for (windows, out) |w, o| {
            const l = try x.validate(w, o);
            ids[0] = w.pending;
            @memcpy(ids[1..w.rows()], w.tokens);
            const greedy = x.halves and l.sampling == null;
            try x.feedVerify(l.id, &l.st, ids[0..w.rows()], greedy);
            x.fed = null;
            try x.finish(l, w, o, greedy, l.len);
        }
    }

    /// Each window back to its kept prefix: the stream's rows past it are fed again by the next window.
    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        if (windows.len != paths.len) return error.ChainWindows;
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.verified) return error.ChainWindows;
            for (path, 0..) |p, i| if (p != i) return error.ChainWindows;
        }
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream).?;
            // the kept rows' taps stay
            if (l.held.start == l.len - l.verified) l.held.rows = @min(l.held.rows, path.len);
            l.len -= l.verified - path.len;
            try x.tell(.{ .rewind = .{ .id = l.id, .len = l.len } });
            try x.m.rewind(&l.st, @intCast(l.len));
            l.verified = 0;
        }
    }

    /// A drafter's taps from here on (model.tap), before any stream opens: each lane then holds a window of them.
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        if (x.m.taps != null) return x.m.tap(taps);
        if (x.lanes.count() > 0) return error.StreamsOpen;
        // the other rank taps its own rows of a split prompt chunk
        try x.tell(.{ .taps = taps });
        const got = x.m.tap(taps);
        if (!try x.agree(if (got) |_| true else |_| false)) return if (got) |_| error.TapsNotPrepared else |e| e;
    }

    /// Taps of rows [start, start + count): the lane's window, else the model's of this stream's last prompt call.
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const x = self(ptr);
        const t = x.m.taps orelse return error.TapsNotPrepared;
        if (!t.same(taps)) return error.TapsNotPrepared;
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const rb = t.rowBytes();
        const view: be.Features = .{ .buffer = 0, .rows = count, .row_bytes = @intCast(rb), .space = .device, .dtype = .bf16 };
        if (count == 0) return error.RowsNotHeld;
        if (start >= l.held.start and start + count <= l.held.start + l.held.rows) {
            var v = view;
            v.buffer, v.offset = .{ l.tap.?.ptr, (start - l.held.start) * rb };
            return v;
        }
        if (x.fed == s) if (t.row(@intCast(start))) |row| if (start + count <= t.start + t.rows) {
            var v = view;
            v.buffer = row;
            return v;
        };
        return error.RowsNotHeld;
    }

    /// The prompt's pass, a call a chunk, each chunk's taps to `sink` as the call makes them.
    fn prefillFeatures(ptr: *anyopaque, s: *Stream, taps: []const u32, sink: be.FeatureSink) anyerror!void {
        const x = self(ptr);
        const t = x.m.taps orelse return error.TapsNotPrepared;
        if (!t.same(taps)) return error.TapsNotPrepared;
        const l = try x.opening(s);
        errdefer release(x, s);
        while (true) {
            const at = l.fill.?;
            const done = try x.chunk(s, l, 0);
            const end = if (done) s.prompt().len else l.fill.?;
            try sink.take(sink.ptr, s, try features(x, s, taps, at, @intCast(end - at)), at);
            if (done) return;
        }
    }

    /// No draft head is loaded: absorbing is a no-op, and a request for drafts is refused by name.
    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const x = self(ptr);
        if (x.lanes.fetchRemove(s)) |e| {
            var l = e.value;
            x.drop(&l);
        }
    }
};

test "split prefill: limit only beside another runnable decoder, and honor smaller limits" {
    const t = std.testing;
    const gpa = t.allocator;
    var m: model.Model = undefined;
    m.rows = 2048;
    m.split = true;
    var x: Ernie = .{ .gpa = gpa, .m = &m, .max_streams = 3, .host = &.{}, .picks = undefined };
    defer x.lanes.deinit(gpa);
    var prompt = try Stream.init(gpa, .{ .id = "prompt", .prompt = &.{1}, .max_new = 2 });
    defer prompt.deinit(gpa);
    var other = try Stream.init(gpa, .{ .id = "other", .prompt = &.{2}, .max_new = 2 });
    defer other.deinit(gpa);
    var third = try Stream.init(gpa, .{ .id = "third", .prompt = &.{3}, .max_new = 2 });
    defer third.deinit(gpa);
    const filling: Lane = .{ .st = undefined, .last = undefined };
    try x.lanes.put(gpa, &prompt, filling);
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    try x.lanes.put(gpa, &other, filling);
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    x.lanes.getPtr(&other).?.fill = null;
    for ([_]u32{ 0, 512, 1024, 2048 }, [_]u32{ 1024, 512, 1024, 1024 }) |requested, expected| {
        try t.expectEqual(expected, x.stepRows(&prompt, requested));
        try t.expectEqual(requested, x.stepRows(&other, requested));
    }
    other.paused = true;
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    other.paused = false;
    try t.expectEqual(1024, x.stepRows(&prompt, 0));
    m.split = false;
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    m.split = true;
    m.rows = 1024;
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    m.rows = 2048;
    other.finished = true;
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    try x.lanes.put(gpa, &third, filling);
    x.lanes.getPtr(&third).?.fill = null;
    try t.expectEqual(1024, x.stepRows(&prompt, 0));
    const readout: lanes.readout.Spec = .{
        .question_spans = &.{},
        .question_types = &.{},
        .option_spans = &.{},
        .option_question = &.{},
        .logits = &.{},
    };
    third.readout = &readout;
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    third.readout = null;
    try t.expectEqual(1024, x.stepRows(&prompt, 0));
    try t.expect(x.lanes.remove(&third));
    try t.expectEqual(0, x.stepRows(&prompt, 0));
    try t.expect(x.lanes.remove(&other));
    try t.expectEqual(0, x.stepRows(&prompt, 0));
}
