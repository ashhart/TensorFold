//! ERNIE 5.5 on the lane core at one rank: lanes.Backend over model.zig, a stream a launch, a window of copied drafts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const model = @import("model.zig");
const snap = @import("snap.zig");

const be = lanes.backend;
const Stream = lanes.Stream;
const DeviceBuffer = cuda.DeviceBuffer;

/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
pub const ring = 1024;

/// A stream's lane: its model state, the positions it holds, its last row's logits and its sampling rule.
const Lane = struct {
    st: model.Stream,
    len: u64 = 0,
    verified: usize = 0, // the last verify window's rows, until keep rolls it back
    fill: ?usize = 0, // the prompt rows fed while its pass runs; null once the prompt is in
    last: DeviceBuffer, // fp32 [vocab]: the last fed row's MultiMax logits
    rule: ?DeviceBuffer = null, // cuda.sample.Rule; null: greedy
    tap: ?DeviceBuffer = null, // with a drafter's taps: a window's rows (the last verify's, or the prompt's last)
    held: struct { start: u64 = 0, rows: u64 = 0 } = .{}, // the positions `tap` holds
};

pub const Ernie = struct {
    gpa: std.mem.Allocator,
    m: *model.Model,
    max_streams: u32,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    sample: cuda.Module,
    draws: cuda.sample.Draws,
    logits16: DeviceBuffer, // bf16 [vocab]: a sampled draw's logits
    meta: DeviceBuffer, // i32 [4]: a draw's position minus one
    tok: DeviceBuffer, // u32: a sampled draw's token
    host: []f32, // fp32 [vocab]: a draw's logits on the host
    host16: []u16,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    fed: ?*Stream = null, // the stream whose prompt rows the model's taps hold (none after a verify)

    pub fn init(gpa: std.mem.Allocator, m: *model.Model, max_streams: u32) !Ernie {
        const v: usize = m.w.config.vocab;
        var mod = try cuda.Module.load(m.d, cuda.kernels.sample);
        errdefer mod.unload();
        var logits16 = try DeviceBuffer.alloc(m.d, v * 2);
        errdefer logits16.free();
        var meta = try DeviceBuffer.alloc(m.d, 16);
        errdefer meta.free();
        var tok = try DeviceBuffer.alloc(m.d, 4);
        errdefer tok.free();
        const host = try gpa.alloc(f32, v);
        errdefer gpa.free(host);
        return .{ .gpa = gpa, .m = m, .max_streams = max_streams, .sample = mod, .draws = try cuda.sample.Draws.resolve(mod), .logits16 = logits16, .meta = meta, .tok = tok, .host = host, .host16 = try gpa.alloc(u16, v) };
    }

    pub fn deinit(x: *Ernie) void {
        var it = x.lanes.iterator();
        while (it.next()) |e| x.drop(e.value_ptr);
        x.lanes.deinit(x.gpa);
        x.logits16.free();
        x.meta.free();
        x.tok.free();
        x.gpa.free(x.host);
        x.gpa.free(x.host16);
        x.sample.unload();
        x.* = undefined;
    }

    pub fn backend(x: *Ernie) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{ .prefill = prefill, .prefill_step = prefillStep, .cancel_prefill = cancelPrefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .reports_fill = true, .prepare_features = prepareFeatures, .features = features, .prefill_features = prefillFeatures };

    /// The round loop's facts: no draft head, windows of the lane core's copies, each stream its own round.
    pub fn facts(x: *const Ernie) lanes.Model {
        return .{ .exact_width = @intCast(x.m.heads()), .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = false, .max_streams = x.max_streams };
    }

    fn self(ptr: *anyopaque) *Ernie {
        return @ptrCast(@alignCast(ptr));
    }

    fn drop(x: *Ernie, l: *Lane) void {
        x.m.close(&l.st);
        l.last.free();
        if (l.rule) |*r| r.free();
        if (l.tap) |*t| t.free();
    }

    /// The model's last logits into the lane's own row (the model's are overwritten by the next stream's feed).
    fn keepLast(x: *Ernie, l: *Lane) !void {
        const v: usize = x.m.w.config.vocab;
        const p: cuda.abi.Memcpy2D = .{ .src = x.m.logits, .src_pitch = v * 4, .dst = l.last.ptr, .dst_pitch = v * 4, .width = v * 4, .height = 1 };
        try x.m.d.check(x.m.d.api.cuMemcpy2DAsync_v2(&p, x.m.s.handle), "cuMemcpy2DAsync");
    }

    /// A token from `logits` at `position` into the ring: the argmax when greedy, else sample.cu's keyed draw.
    fn drawAt(x: *Ernie, l: *const Lane, logits: DeviceBuffer, position: u64) !u64 {
        // cc-defer: a draw reads the logits back (argmax, bf16 on the host); on the device when a 201,216 vocab costs
        try x.m.s.synchronize();
        try logits.download(0, std.mem.sliceAsBytes(x.host));
        for (x.host) |f| if (!std.math.isFinite(f)) return error.NonFiniteLogits;
        var token: u32 = 0;
        if (l.rule) |rule| {
            for (x.host16, x.host) |*h, f| h.* = core.bf16_round.bits(f);
            try x.logits16.upload(0, std.mem.sliceAsBytes(x.host16));
            const meta = [4]i32{ @intCast(position - 1), 0, 0, 0 };
            try x.meta.upload(0, std.mem.asBytes(&meta));
            try x.draws.draw(x.m.s, x.logits16.ptr, x.host.len, rule.ptr, x.meta.ptr, 0, x.tok.ptr, 1, null, null);
            try x.m.s.synchronize();
            try x.tok.download(0, std.mem.asBytes(&token));
        } else {
            for (x.host, 0..) |f, i| if (f > x.host[token]) {
                token = @intCast(i);
            };
        }
        const h = x.next;
        x.drawn[@intCast(h % ring)] = token;
        x.next += 1;
        return h;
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
        var l: Lane = .{ .st = try x.m.openFor(cap), .last = undefined };
        errdefer x.m.close(&l.st);
        l.last = try DeviceBuffer.alloc(x.m.d, @as(usize, x.m.w.config.vocab) * 4);
        errdefer l.last.free();
        if (cuda.sample.ruleFor(s.sampling)) |r| l.rule = try DeviceBuffer.fromHost(x.m.d, std.mem.asBytes(&r));
        errdefer if (l.rule) |*r| r.free();
        if (x.m.taps) |t| l.tap = try DeviceBuffer.alloc(x.m.d, model.window_rows * t.rowBytes());
        errdefer if (l.tap) |*t| t.free();
        try x.lanes.put(x.gpa, s, l);
        const lp = x.lanes.getPtr(s).?;
        if (s.reuse.saved) |p| x.restoreKept(s, lp, @ptrCast(@alignCast(p)));
        s.fill_at.store(@intCast(lp.fill.?), .monotonic);
        return lp;
    }

    /// The prompt's first `k.at` rows from a kept state (a prefix short of the whole prompt), else from 0.
    fn restoreKept(x: *Ernie, s: *Stream, l: *Lane, k: *const snap.Saved) void {
        if (k.at != s.reuse.at or k.at >= s.prompt().len) {
            s.reuse_failed = true;
            return;
        }
        snap.restore(x.gpa, x.m, &l.st, k) catch |e| {
            s.reuse_failed = true;
            s.reuse_error = e;
            return;
        };
        l.fill = k.at;
        s.cached = @intCast(k.at);
    }

    /// The stream's first `at` positions on the host, for a later prompt that starts with them (snap.drop frees).
    pub fn save(x: *Ernie, s: *Stream, at: usize) !*snap.Saved {
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        return snap.save(x.gpa, x.m, &l.st, at);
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
        try x.m.feed(&l.st, p[at..end]);
        x.fed = s;
        s.fill_at.store(@intCast(end), .monotonic);
        if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) {
            try x.m.s.synchronize();
            hk.at(hk.ptr, s, @intCast(end));
        };
        if (end < p.len) {
            l.fill = end;
            return false;
        }
        try x.keepLast(l);
        try x.holdTaps(l, p.len - 1, 1); // the prompt's last row: the drafter asks for it at the first draft
        l.len = p.len;
        l.fill = null;
        return true;
    }

    /// The model's taps of positions [start, start + n) into the lane's rows (the next call overwrites the model's).
    fn holdTaps(x: *Ernie, l: *Lane, start: u64, n: usize) !void {
        const t = x.m.taps orelse return;
        const src = t.row(@intCast(start)) orelse return error.RowsNotHeld;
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

    fn prefillStep(ptr: *anyopaque, s: *Stream, max_rows: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer release(x, s);
        return x.chunk(s, l, max_rows);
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
        return x.drawAt(l, l.last, position);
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

    /// Each window's rows in one call, each drawn at its position; all stay until keep (skipped when all land).
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const v: usize = x.m.w.config.vocab;
        var ids: [model.window_rows]u32 = undefined;
        for (windows, out) |w, o| {
            const n = w.rows();
            if (w.held != 0 or w.parents != null or w.masks.len != 0 or n > x.m.heads()) return error.ChainWindows;
            if (w.positions.len != n or o.sampled.len != n or o.drafts.len != n - 1) return error.ChainWindows;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            for (w.positions, 0..) |p, r| if (p != l.len + r + 1) return error.PositionMismatch;
            ids[0] = w.pending;
            @memcpy(ids[1..n], w.tokens);
            try x.m.feedWindow(&l.st, ids[0..n]);
            x.fed = null;
            try x.holdTaps(l, l.len, n);
            l.len += n;
            l.verified = n;
            @memcpy(o.drafts, w.tokens);
            for (o.sampled, w.positions, 0..) |*t, p, r| {
                const row: DeviceBuffer = .{ .d = x.m.d, .ptr = x.m.logits + r * v * 4, .len = v * 4, .borrowed = true };
                t.* = x.drawn[@intCast(try x.drawAt(l, row, p) % ring)];
            }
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
            try x.m.rewind(&l.st, @intCast(l.len));
            l.verified = 0;
        }
    }

    /// A drafter's taps from here on (model.tap), before any stream opens: each lane then holds a window of them.
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        if (x.m.taps == null and x.lanes.count() > 0) return error.StreamsOpen;
        try x.m.tap(taps);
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
