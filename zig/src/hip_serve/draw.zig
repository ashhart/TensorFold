//! Tokens from logits rows on the device: argmax per greedy row, top_k + MARGIN candidates per sampled row.

const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const sample = @import("sample.zig");

/// Most candidates a row downloads; wider requests (top_k 0, or past this) download the row and draw on the host.
pub const max_candidates = 512;
/// Most rows a screened decode round uploads per-row exact top-k thresholds for.
pub const max_screen_rows: usize = 32;

/// One row's draw: its sampling (null is greedy), the position that keys it, the grammar's allowed bits, a host copy.
pub const Request = struct {
    sampling: ?lanes.Sampling,
    position: u64,
    /// Structured output: only tokens whose bit is set (empty: every token).
    mask: []const u32 = &.{},
    /// The row's logits copied here (the prompt's last row, kept for a masked first draw).
    keep: ?[]u16 = null,
    /// FP32 host copy of the row's logits when the drawer serves FP32 logits.
    keep_f32: ?[]f32 = null,
    /// The checkpoint's multiplicative penalty over prompt and reply tokens, applied once per seen token in FP32.
    repetition: f32 = 1,
    /// A checkpoint-forced final EOS, after its ordinary score processors.
    forced: ?u32 = null,
    history: []const u32 = &.{},
    /// OpenAI penalties count reply tokens only; history may also contain prompt tokens.
    reply: []const u32 = &.{},
    penalties: lanes.sampling.Penalties = .{},

    /// Per-row top-k count exact `head_screen` certifies (1 greedy, `top_k` sampled), else null for full head.
    pub fn screenK(r: Request) ?u32 {
        if (whole(r)) return null;
        if (greedy(r.sampling)) return 1;
        const s = r.sampling.?;
        if (s.top_k == 0 or @as(usize, s.top_k) + sample.MARGIN > max_candidates) return null;
        return s.top_k;
    }

    /// Whether `draw` consumes this row purely via argmax rather than whole-row host logic or sampled top-k.
    pub fn isGreedy(r: Request) bool {
        return !whole(r) and greedy(r.sampling);
    }

    /// Whether this draw needs exact full-vocabulary logits beyond what exact `head_screen` certifies.
    pub fn needsFullLogits(r: Request) bool {
        return r.screenK() == null;
    }
};

/// Whether a row is drawn on the host from the whole row.
fn whole(r: Request) bool {
    return r.mask.len > 0 or r.keep != null or r.keep_f32 != null or r.repetition != 1 or r.penalties.active() or r.forced != null;
}

fn greedy(s: ?lanes.Sampling) bool {
    return if (s) |x| x.temperature <= 0.0 else true;
}

/// Candidates a sampled row asks for, or 0 when it takes the whole row.
fn candidates(s: lanes.Sampling, vocab: usize) usize {
    if (s.top_k == 0) return 0;
    const n = @min(vocab, @as(usize, s.top_k) + sample.MARGIN);
    return if (n > max_candidates) 0 else n;
}

fn view(comptime T: type, bytes: []u8) []T {
    return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(bytes)));
}

/// The same rows draw() submits to argmax; whole-row processors retain their host path.
pub fn needsArgmax(reqs: []const Request) bool {
    for (reqs) |r| if (r.isGreedy()) return true;
    return false;
}

pub const Drawer = struct {
    gpa: std.mem.Allocator,
    d: *const hip.Runtime,
    dtype: sample.Dtype,
    vocab: usize,
    rows: usize,
    /// Per row: the candidate count, the argmax, then (rows, stride) candidate ids and value patterns.
    host: hip.HostBuffer,
    dev: hip.DeviceBuffer,
    row: hip.HostBuffer,
    /// The next round needs full logits (head_screen.stageK); its screen is skipped.
    full_round: bool = false,
    /// Every row in the next screened round is greedy (`Request.isGreedy`), so pruned `y` writes can be skipped.
    greedy_round: bool = false,
    /// The current round computed exact certified argmax into `argmaxAt()`.
    screen_argmaxed: bool = false,

    /// Device bytes a drawer of `rows` rows holds: each row's argmax and its sampling candidates.
    pub fn deviceBytes(rows: usize) usize {
        return rows * (8 + max_candidates * 6);
    }

    /// Pinned bytes a drawer of rows and vocabulary holds while serving.
    pub fn hostBytes(rows: usize, vocab: usize) !usize {
        const scratch = try std.math.mul(usize, rows, 8 + max_candidates * 6);
        const row = try std.math.mul(usize, vocab, 2);
        const screen = try std.math.mul(usize, max_screen_rows, 4);
        return std.math.add(usize, try std.math.add(usize, scratch, row), screen);
    }

    pub fn init(gpa: std.mem.Allocator, d: *const hip.Runtime, dtype: sample.Dtype, vocab: usize, rows: usize) !Drawer {
        const bytes = deviceBytes(rows);
        const screen_off = std.mem.alignForward(usize, bytes, 4);
        var host = try hip.HostBuffer.alloc(d, screen_off + max_screen_rows * 4);
        errdefer host.freeOrExit();
        @memset(host.bytes[screen_off..][0 .. max_screen_rows * 4], 0);
        var dev = try hip.DeviceBuffer.alloc(d, bytes);
        errdefer dev.free();
        return .{ .gpa = gpa, .d = d, .dtype = dtype, .vocab = vocab, .rows = rows, .host = host, .dev = dev, .row = try hip.HostBuffer.alloc(d, vocab * dtype.byteSize()) };
    }

    pub fn deinit(w: *Drawer) void {
        w.row.freeOrExit();
        w.dev.free();
        w.host.freeOrExit();
    }

    /// Row r's offsets into the scratch of `stride` candidates a row, as byte counts: ks, argmax, ids, values.
    fn layout(w: *const Drawer, stride: usize) struct { arg: usize, ids: usize, vals: usize, total: usize } {
        const arg = w.rows * 4;
        const ids = arg + w.rows * 4;
        const vals = ids + w.rows * stride * 4;
        return .{ .arg = arg, .ids = ids, .vals = vals, .total = vals + w.rows * stride * 2 };
    }

    /// Pinned host slice of per-row exact top-k thresholds for `head_screen`.
    pub fn screenK(w: *Drawer, rows: usize) []i32 {
        const off = std.mem.alignForward(usize, deviceBytes(w.rows), 4);
        return view(i32, w.host.bytes[off..][0 .. max_screen_rows * 4])[0..@min(rows, max_screen_rows)];
    }

    /// Where the argmax of a logits block's first rows goes on the device (a graph can hold the launch).
    pub fn argmaxAt(w: *const Drawer) u64 {
        return w.dev.base() + w.layout(0).arg;
    }

    /// `out[r]` the token of row r of `logits` per `reqs[r]`, stream synchronized; `argmaxed`: argmax is at `argmaxAt`.
    pub fn draw(w: *Drawer, o: hip.ops.Ops, stream: hip.Stream, logits: hip.ops.Tensor, reqs: []const Request, out: []u32, argmaxed: bool) !void {
        const rows = reqs.len;
        if (rows > w.rows) return error.WindowTooWide;
        const f32_logits = logits.kind == .f32;
        const ks = w.host.slice(i32)[0..rows];
        var stride: usize = 0;
        var any_greedy = false;
        for (reqs, ks) |r, *k| {
            k.* = 0;
            if (whole(r)) continue;
            if (greedy(r.sampling)) {
                any_greedy = true;
            } else if (!f32_logits) {
                const n = candidates(r.sampling.?, w.vocab);
                k.* = @intCast(n);
                stride = @max(stride, n);
            }
        }
        const at = w.layout(stride);
        const base = w.dev.base();
        if (any_greedy and !argmaxed and !f32_logits) try o.argmaxRows(logits, rows, w.vocab, base + at.arg);
        if (stride > 0) {
            try hip.raw.upload(w.dev, 0, std.mem.sliceAsBytes(ks), stream.handle);
            try o.topkRows(logits, rows, w.vocab, base, stride, base + at.ids, base + at.vals);
        }
        const host = w.host.bytes;
        const gpu_argmax = any_greedy and (argmaxed or !f32_logits);
        if (gpu_argmax) try hip.raw.download(w.dev, at.arg, host[at.arg..][0 .. rows * 4], stream.handle);
        if (stride > 0) try hip.raw.download(w.dev, at.ids, host[at.ids..at.total], stream.handle);
        try stream.synchronize();
        const arg = view(i32, host[at.arg..][0 .. rows * 4]);
        for (reqs, 0..) |r, i| {
            if (whole(r)) {
                out[i] = try w.drawWhole(stream, logits, i, r);
                continue;
            }
            if (greedy(r.sampling)) {
                if (gpu_argmax) {
                    out[i] = @intCast(arg[i]);
                } else {
                    const row = try w.downloadF32(stream, logits, i);
                    out[i] = try sample.drawWide(w.gpa, row, null, r.position);
                }
                continue;
            }
            const s = r.sampling.?;
            const n: usize = @intCast(ks[i]);
            if (n == 0) {
                if (f32_logits) {
                    const row = try w.downloadF32(stream, logits, i);
                    out[i] = try sample.drawWide(w.gpa, row, s, r.position);
                } else {
                    const bytes = w.vocab * 2;
                    try hip.runtime.check(w.d.api.hipMemcpyDtoHAsync(w.row.bytes.ptr, @ptrFromInt(logits.ptr + i * bytes), bytes, stream.handle));
                    try stream.synchronize();
                    out[i] = try sample.draw(w.gpa, w.row.slice(u16)[0..w.vocab], w.dtype, s, r.position);
                }
                continue;
            }
            const ids = view(i32, host[at.ids + i * stride * 4 ..][0 .. n * 4]);
            const vals = view(u16, host[at.vals + i * stride * 2 ..][0 .. n * 2]);
            var values: [max_candidates]f64 = undefined;
            var wide: [max_candidates]u64 = undefined;
            for (0..n) |j| {
                values[j] = sample.widen(vals, w.dtype, j);
                wide[j] = @intCast(ids[j]);
            }
            out[i] = @intCast(try lanes.sampling.choose(w.gpa, values[0..n], wide[0..n], r.position, s));
        }
    }

    fn downloadF32(w: *Drawer, stream: hip.Stream, logits: hip.ops.Tensor, i: usize) ![]f32 {
        const bytes = w.vocab * 4;
        if (w.row.bytes.len < bytes) return error.BadShape;
        try hip.runtime.check(w.d.api.hipMemcpyDtoHAsync(w.row.bytes.ptr, @ptrFromInt(logits.ptr + i * bytes), bytes, stream.handle));
        try stream.synchronize();
        return w.row.slice(f32)[0..w.vocab];
    }

    /// Row `i` downloaded whole: kept if asked, masked if asked, then drawn as an unmasked whole row is.
    fn drawWhole(w: *Drawer, stream: hip.Stream, logits: hip.ops.Tensor, i: usize, r: Request) !u32 {
        if (logits.kind == .f32) {
            const row = try w.downloadF32(stream, logits, i);
            if (r.keep_f32) |k| @memcpy(k, row);
            return w.drawHostF32(row, r);
        }
        const bytes = w.vocab * 2;
        try hip.runtime.check(w.d.api.hipMemcpyDtoHAsync(w.row.bytes.ptr, @ptrFromInt(logits.ptr + i * bytes), bytes, stream.handle));
        try stream.synchronize();
        const row = w.row.slice(u16)[0..w.vocab];
        if (r.keep) |k| @memcpy(k, row);
        return w.drawHost(row, r);
    }

    /// A host FP32 row's token per `r`: its mask and processors applied in place, then greedy or the keyed draw.
    pub fn drawHostF32(w: *const Drawer, row: []f32, r: Request) !u32 {
        if (r.forced) |id| {
            if (id >= row.len) return error.BadForcedToken;
            if (r.mask.len > 0 and (id / 32 >= r.mask.len or (r.mask[id / 32] >> @intCast(id % 32)) & 1 == 0)) return error.NoAllowedToken;
            return id;
        }
        if (r.mask.len > 0) sample.maskF32(row, r.mask);
        if (r.repetition != 1 or r.penalties.active()) try process(w.gpa, row, r);
        return sample.drawWide(w.gpa, row, r.sampling, r.position);
    }

    /// A host row's token per `r`: its mask applied in place, then greedy or the keyed draw.
    pub fn drawHost(w: *const Drawer, row: []u16, r: Request) !u32 {
        if (r.forced) |id| {
            if (id >= row.len) return error.BadForcedToken;
            if (r.mask.len > 0 and (id / 32 >= r.mask.len or (r.mask[id / 32] >> @intCast(id % 32)) & 1 == 0)) return error.NoAllowedToken;
            return id;
        }
        if (r.mask.len > 0) sample.mask(row, w.dtype, r.mask);
        if (r.repetition == 1 and !r.penalties.active()) return sample.draw(w.gpa, row, w.dtype, r.sampling, r.position);
        const values = try w.gpa.alloc(f32, row.len);
        defer w.gpa.free(values);
        for (values, 0..) |*v, i| v.* = sample.widen(row, w.dtype, i);
        try process(w.gpa, values, r);
        return sample.drawWide(w.gpa, values, r.sampling, r.position);
    }
};

/// HF repetition processing widens raw scores before FP32 multiply/divide; it must not round back to BF16.
pub fn process(a: std.mem.Allocator, values: []f32, r: Request) !void {
    try lanes.repetition.apply(a, values, r.repetition, r.history);
    if (!r.penalties.active() or r.reply.len == 0) return;

    const counts = try a.alloc(u32, values.len);
    defer a.free(counts);
    @memset(counts, 0);
    for (r.reply) |id| {
        if (id >= values.len) return error.BadHistoryToken;
        counts[id] += 1;
    }
    if (r.reply.len <= values.len / 16) {
        applySparse(values, counts, r.reply, r.penalties);
        return;
    }
    for (values, counts) |*v, count| if (count != 0) {
        v.* -= r.penalties.of(count);
    };
}

/// Consume each touched ID's total once, on the first visit.
noinline fn applySparse(values: []f32, counts: []u32, reply: []const u32, penalties: lanes.sampling.Penalties) void {
    for (reply) |id| {
        const count = counts[id];
        if (count == 0) continue;
        values[id] -= penalties.of(count);
        counts[id] = 0;
    }
}

test "repetition keeps FP32 ranking and counts prompt tokens once, OpenAI penalties count only reply tokens" {
    var values = [_]f32{ 1.5, 1.3671875, -2, 4 };
    try process(std.testing.allocator, &values, .{ .sampling = null, .position = 0, .repetition = 1.1, .history = &.{ 0, 0, 2 }, .reply = &.{ 3, 3 }, .penalties = .{ .presence = 1, .frequency = 0.5 } });
    try std.testing.expectEqual(@as(f32, 1.5) / @as(f32, 1.1), values[0]);
    try std.testing.expectEqual(@as(f32, -2) * @as(f32, 1.1), values[2]);
    try std.testing.expectEqual(@as(f32, 2), values[3]);
    try std.testing.expectEqual(@as(u32, 1), try sample.drawWide(std.testing.allocator, values[0..2], null, 0));
    try std.testing.expectError(error.BadHistoryToken, process(std.testing.allocator, &values, .{ .sampling = null, .position = 0, .repetition = 1.1, .history = &.{4} }));
}

test "reply penalties: sparse and dense paths match the per-token formula bit for bit" {
    var initial: [64]f32 = @splat(-0.0);
    initial[0] = -1.375;
    initial[63] = 2.25;
    const history = [_]u32{ 63, 0, 63, 1, 1 };
    const penalties: lanes.sampling.Penalties = .{ .presence = 0.3, .frequency = -0.17 };
    // Four elements use the sparse path; five use the dense path.
    for ([_][]const u32{ history[0..4], &history }) |reply| {
        var want = initial;
        for (&want, 0..) |*value, id| {
            var count: u32 = 0;
            for (reply) |seen| {
                if (seen == id) count += 1;
            }
            if (count != 0) value.* -= penalties.of(count);
        }
        var got = initial;
        try process(std.testing.allocator, &got, .{ .sampling = null, .position = 0, .reply = reply, .penalties = penalties });
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&got));
    }
}

test "reply penalties: the first draw needs no count allocation" {
    var values = [_]f32{ -0.0, 1.5 };
    const want = values;
    try process(std.testing.failing_allocator, &values, .{ .sampling = null, .position = 0, .penalties = .{ .presence = 1 } });
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want), std.mem.asBytes(&values));
}

test "Request.screenK certifies greedy and bounded top_k draws and falls back for masks, penalties and top_k 0" {
    const greedy_req: Request = .{ .sampling = null, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 1), greedy_req.screenK());
    try std.testing.expect(greedy_req.isGreedy());
    try std.testing.expect(!greedy_req.needsFullLogits());
    const zero_temp: Request = .{ .sampling = .{ .seed = 1, .temperature = 0.0, .top_k = 1 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 1), zero_temp.screenK());
    try std.testing.expect(zero_temp.isGreedy());
    const neg_temp: Request = .{ .sampling = .{ .seed = 1, .temperature = -0.5, .top_k = 1 }, .position = 0 };
    try std.testing.expect(neg_temp.isGreedy());
    const sampled_k1: Request = .{ .sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 1 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 1), sampled_k1.screenK());
    try std.testing.expect(!sampled_k1.isGreedy());
    const nan_temp: Request = .{ .sampling = .{ .seed = 1, .temperature = std.math.nan(f64), .top_k = 1 }, .position = 0 };
    try std.testing.expect(!nan_temp.isGreedy());
    const topk_req: Request = .{ .sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 20 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, 20), topk_req.screenK());
    try std.testing.expect(!topk_req.isGreedy());
    const wide_req: Request = .{ .sampling = .{ .seed = 1, .temperature = 0.7, .top_k = 0 }, .position = 0 };
    try std.testing.expectEqual(@as(?u32, null), wide_req.screenK());
    try std.testing.expect(wide_req.needsFullLogits());
    const masked_req: Request = .{ .sampling = null, .position = 0, .mask = &.{1} };
    try std.testing.expectEqual(@as(?u32, null), masked_req.screenK());
    try std.testing.expect(!masked_req.isGreedy());
    const pen_req: Request = .{ .sampling = null, .position = 0, .repetition = 1.1 };
    try std.testing.expectEqual(@as(?u32, null), pen_req.screenK());
    try std.testing.expect(!pen_req.isGreedy());
}

test "drawer pinned-host plan counts candidate scratch and one logits row" {
    try std.testing.expectEqual(@as(usize, 698240), try Drawer.hostBytes(128, 151936));
    try std.testing.expectError(error.Overflow, Drawer.hostBytes(std.math.maxInt(usize), 1));
}
