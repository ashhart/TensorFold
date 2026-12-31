//! Prompt-start global Engram pre-issuer: hashes & issues chunks 2+ ahead from t=0 on a background thread.
const std = @import("std");
const host = @import("dsv41");
const forward = @import("forward.zig");
const pe = @import("prompt_engram.zig");
const eng_st = @import("engram_safetensors.zig");
const vrows = @import("vision_rows.zig");

const Config = host.config.Config;

/// Most chunks pre-issued ahead of the chunk being encoded (bounds ring and cache pressure).
pub const lookahead_chunks: u32 = 3;

pub const PreIssuer = struct {
    c: *const Config,
    lookup: forward.Lookup,
    hist: []const u32,
    images: ?*const vrows.Rows,
    chunk: u32,
    upto: u32,
    ix: []i64 = &.{},
    cursor: u32 = 0,
    want_chunks: std.atomic.Value(u32) = .init(0),
    issued_to: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    mutex: std.c.pthread_mutex_t = .{},
    cond: std.c.pthread_cond_t = .{},
    ticket: u64 = 0,
    thread: ?std.Thread = null,

    pub fn init(c: *const Config, lookup: ?forward.Lookup, hist: []const u32, images: ?*const vrows.Rows, chunk: u32, start_a: u32, upto: u32) PreIssuer {
        return .{
            .c = c,
            .lookup = lookup orelse undefined,
            .hist = hist,
            .images = images,
            .chunk = chunk,
            .upto = upto,
            .cursor = start_a,
            .issued_to = .init(start_a),
        };
    }

    pub fn start(self: *PreIssuer, lookup: ?forward.Lookup, initial_end: u32) void {
        const l = lookup orelse return;
        if (l.source == null or self.c.engram_layers.len == 0) return;
        if (self.cursor >= self.upto or (self.upto - self.cursor) < 1024) return;
        const per = @as(usize, self.chunk) * self.c.engram_layers.len * self.c.hashCols();
        // Scratch for 1 output index set + 1 hash scratch set (matches pe.hashRows set=0 layout).
        self.ix = std.heap.page_allocator.alloc(i64, 3 * per) catch return;
        self.lookup = l;
        self.cursor = initial_end;
        self.issued_to.store(initial_end, .release);
        self.ticket = if (eng_st.SafetensorsRows.asSelf(l.source)) |sr| sr.beginTicket() else 0;
        self.want_chunks.store(lookahead_chunks, .release);
        self.thread = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, run, .{self}) catch {
            if (self.ticket != 0) if (eng_st.SafetensorsRows.asSelf(l.source)) |sr| sr.endTicket(self.ticket);
            self.ticket = 0;
            std.heap.page_allocator.free(self.ix);
            self.ix = &.{};
            return;
        };
    }

    /// Slides the pre-issue window forward by one more chunk as the encoder advances.
    pub fn allowMore(self: *PreIssuer, chunks_ahead: u32) void {
        if (self.thread == null) return;
        _ = std.c.pthread_mutex_lock(&self.mutex);
        const cur = self.want_chunks.load(.monotonic);
        if (chunks_ahead > cur) {
            self.want_chunks.store(chunks_ahead, .release);
            _ = std.c.pthread_cond_signal(&self.cond);
        }
        _ = std.c.pthread_mutex_unlock(&self.mutex);
    }

    /// Waits until the pre-issuer has issued up to at least `pos` (strict FIFO ordering before `rows()`).
    pub fn waitIssued(self: *PreIssuer, pos: u32) bool {
        if (self.thread == null) return false;
        if (self.issued_to.load(.acquire) >= pos) return true;
        _ = std.c.pthread_mutex_lock(&self.mutex);
        while (!self.stop.load(.acquire) and self.issued_to.load(.acquire) < pos and self.cursor < self.upto) {
            _ = std.c.pthread_cond_wait(&self.cond, &self.mutex);
        }
        const ok = self.issued_to.load(.acquire) >= pos;
        _ = std.c.pthread_mutex_unlock(&self.mutex);
        return ok;
    }

    pub fn deinit(self: *PreIssuer) void {
        if (self.thread) |th| {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            self.stop.store(true, .release);
            _ = std.c.pthread_cond_broadcast(&self.cond);
            _ = std.c.pthread_mutex_unlock(&self.mutex);
            th.join();
            self.thread = null;
        }
        if (self.ticket != 0) {
            if (eng_st.SafetensorsRows.asSelf(self.lookup.source)) |sr| sr.endTicket(self.ticket);
            self.ticket = 0;
        }
        if (self.ix.len > 0) {
            std.heap.page_allocator.free(self.ix);
            self.ix = &.{};
        }
    }

    /// The end of the chunk starting at `a`, as `Prompt.chunkEnd` cuts it.
    fn nextEnd(self: *const PreIssuer, a: u32) ?u32 {
        const step: u32 = if (a == 0 and self.upto <= 40960 and self.chunk > 8192) 8192 else self.chunk;
        var b = @min(self.upto, a + step);
        if (self.images) |im| b = im.chunkEnd(a, b) catch return null;
        if (b > self.upto or b <= a) return null;
        return b;
    }

    fn run(self: *PreIssuer) void {
        var done_chunks: u32 = 0;
        const L = self.c.engram_layers.len;
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.mutex);
            while (!self.stop.load(.acquire) and (done_chunks >= self.want_chunks.load(.acquire) or self.cursor >= self.upto)) {
                if (self.cursor >= self.upto) {
                    _ = std.c.pthread_cond_broadcast(&self.cond);
                    _ = std.c.pthread_mutex_unlock(&self.mutex);
                    return;
                }
                _ = std.c.pthread_cond_wait(&self.cond, &self.mutex);
            }
            if (self.stop.load(.acquire)) {
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                return;
            }
            const a = self.cursor;
            _ = std.c.pthread_mutex_unlock(&self.mutex);
            const b = self.nextEnd(a) orelse {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                self.cursor = self.upto;
                _ = std.c.pthread_cond_broadcast(&self.cond);
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                return;
            };
            pe.hashRows(self.ix, self.chunk, self.c, self.lookup, self.hist, a, b, 0) catch {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                self.cursor = self.upto;
                _ = std.c.pthread_cond_broadcast(&self.cond);
                _ = std.c.pthread_mutex_unlock(&self.mutex);
                return;
            };
            for (0..L) |li| {
                if (self.ticket != 0) if (eng_st.SafetensorsRows.asSelf(self.lookup.source)) |sr| {
                    if (pe.hostIndex(self.lookup, self.c, li)) |hl| {
                        sr.issueWithTicket(self.ticket, hl, pe.ixOf(self.ix, self.chunk, self.c, 0, hl, b - a)) catch {};
                        continue;
                    }
                };
                pe.issue(self.ix, self.chunk, self.c, self.lookup, 0, li, 0, b - a);
            }
            done_chunks += 1;
            _ = std.c.pthread_mutex_lock(&self.mutex);
            self.cursor = b;
            self.issued_to.store(b, .release);
            _ = std.c.pthread_cond_broadcast(&self.cond);
            _ = std.c.pthread_mutex_unlock(&self.mutex);
        }
    }
};

const Rec = struct {
    mutex: std.c.pthread_mutex_t = .{},
    ids: [2]std.ArrayList(i64) = .{ .empty, .empty },
    calls: [2]u32 = .{ 0, 0 },

    fn issue(ctx: *anyopaque, hl: usize, idx: []const i64) anyerror!void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        _ = std.c.pthread_mutex_lock(&r.mutex);
        defer _ = std.c.pthread_mutex_unlock(&r.mutex);
        r.calls[hl] += 1;
        try r.ids[hl].appendSlice(std.testing.allocator, idx);
    }
    fn rows(_: *anyopaque, _: usize, _: []const i64, _: usize, _: []u16) anyerror!void {
        return error.Unexpected;
    }
};

test "pre-issuer: issues each later chunk's Engram ids of every layer in order, within its lookahead" {
    const gpa = std.testing.allocator;
    const c: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }), .engram_max_ngram = 2, .engram_heads = 1 };
    const tmap = [_]u32{ 5, 9, 2, 7, 4, 1, 8, 3 };
    const h: host.engram_host.Host = .{ .layer_ids = &.{ 0, 3 }, .max_ngram = 2, .heads = 1, .token_map = &tmap, .pad_id = 0, .mult = @splat(@splat(7)), .primes = @splat(@splat(1_000_003)), .offsets = @splat(@splat(11)) };
    var rec: Rec = .{};
    defer for (&rec.ids) |*l| l.deinit(gpa);
    const lookup: forward.Lookup = .{ .a = gpa, .host = &h, .source = .{ .ptr = &rec, .vtable = &.{ .issue = Rec.issue, .rows = Rec.rows } } };
    var hist: [6000]u32 = undefined;
    for (&hist, 0..) |*tok, i| tok.* = @intCast((i * 5 + i / 7) % tmap.len);
    const chunk: u32 = 1024;
    var pre = PreIssuer.init(&c, lookup, &hist, null, chunk, 0, hist.len);
    try std.testing.expectEqual(@as(?u32, chunk), pre.nextEnd(0));
    // Prompt.chunkEnd's cut: a cold first chunk of a prompt up to 40960 rows takes 8192 when chunks are longer
    const wide = PreIssuer.init(&c, lookup, &hist, null, 16384, 0, 30000);
    try std.testing.expectEqual(@as(?u32, 8192), wide.nextEnd(0));
    try std.testing.expectEqual(@as(?u32, 24576), wide.nextEnd(8192));
    try std.testing.expectEqual(@as(?u32, 30000), wide.nextEnd(24576));
    pre.start(lookup, chunk);
    try std.testing.expect(pre.thread != null);
    try std.testing.expect(pre.waitIssued(4 * chunk));
    // the lookahead holds it at three chunks past the first until the encoder allows more
    try std.testing.expectEqual(@as(u32, 4 * chunk), pre.issued_to.load(.acquire));
    pre.allowMore(16);
    try std.testing.expect(pre.waitIssued(hist.len));
    pre.deinit();
    try std.testing.expectEqual(@as(u32, 5), rec.calls[0]);
    // the ids match one direct hash pass of the rows after the first chunk, layer by layer
    const want = try gpa.alloc(i64, 3 * @as(usize, chunk) * 2);
    defer gpa.free(want);
    var at: u32 = chunk;
    var off: usize = 0;
    while (at < hist.len) {
        const b = @min(@as(u32, hist.len), at + chunk);
        try pe.hashRows(want, chunk, &c, lookup, &hist, at, b, 0);
        for (0..2) |hl| try std.testing.expectEqualSlices(i64, pe.ixOf(want, chunk, &c, 0, hl, b - at), rec.ids[hl].items[off..][0 .. b - at]);
        off += b - at;
        at = b;
    }
    try std.testing.expectEqual(hist.len - chunk, rec.ids[1].items.len);
}

test "pre-issuer: under 1024 rows left, or a lookup without a source, starts no thread" {
    const c: Config = .{ .engram_layers = host.config.Ids.of(&.{0}), .engram_max_ngram = 2, .engram_heads = 1 };
    const h: host.engram_host.Host = .{ .layer_ids = &.{0}, .max_ngram = 2, .heads = 1, .token_map = &.{}, .pad_id = 0 };
    var rec: Rec = .{};
    const with_src: forward.Lookup = .{ .a = std.testing.allocator, .host = &h, .source = .{ .ptr = &rec, .vtable = &.{ .issue = Rec.issue, .rows = Rec.rows } } };
    const hist: [3000]u32 = @splat(1);
    var short = PreIssuer.init(&c, with_src, &hist, null, 1024, 1000, 1500);
    short.start(with_src, 1024);
    try std.testing.expect(short.thread == null and !short.waitIssued(1500));
    short.deinit();
    var no_src = PreIssuer.init(&c, null, &hist, null, 1024, 0, 3000);
    no_src.start(.{ .a = std.testing.allocator, .host = &h, .source = null }, 1024);
    try std.testing.expect(no_src.thread == null);
    no_src.deinit();
    try std.testing.expectEqual(@as(u32, 0), rec.calls[0]);
}
