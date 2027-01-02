//! prompt_logprobs at rank 0, which holds the whole head: a prompt's rows through it and MultiMax, words on the host.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const multimax = @import("multimax.zig");

const Row = lanes.LogprobRow;
const DeviceBuffer = cuda.DeviceBuffer;

/// Rows a head pass multiplies, always all (qmmf plans by rows, so chunk cuts move no bits): 8 passes a 2,048 chunk.
pub const batch = 256;

/// One stream's prompt pass from 0: its prompt, the alternatives it asked for, where its rows go.
pub const Pass = struct {
    gpa: std.mem.Allocator,
    prompt: []const u32,
    k: u8,
    out: *std.ArrayList(Row),
    bufs: *Buffers,

    /// The rows of positions [p0, p0 + n) in `res` (the call's last streams) that score a prompt token, in order.
    pub fn rows(p: *const Pass, m: anytype, res: u64, p0: usize, n: usize) !void {
        const c = &m.w.config;
        const hidden: usize = c.hidden;
        const wide = hidden * c.hc.streams;
        const v: usize = c.vocab;
        const eps: f32 = @floatCast(c.eps);
        const b = p.bufs;
        var r: usize = 0;
        while (r < n) : (r += batch) {
            const q = scored(p.prompt.len, p0 + r, @min(batch, n - r));
            if (q == 0) return;
            try m.k.mhc.head(m.s, res + r * wide * 2, m.w.fold_fnw, m.fold_scale, m.w.fold_base, b.row.ptr, .{ .rows = q }, eps, @floatCast(c.hc.eps));
            try m.k.norms.rms(m.s, b.row.ptr, .bf16, m.w.norm, b.rown.ptr, .bf16, q, hidden, eps);
            try m.k.lane.matmulOut(m.s, b.rown.ptr, hidden, batch, m.w.head, b.logits.ptr, .f32, b.part.ptr);
            try m.k.head.apply(m.s, b.logits.ptr, q * v, multimax.Coeffs.fromBf16(m.w.ranges, m.w.ts));
            try m.waiter.synchronize(m.s);
            try b.logits.download(0, std.mem.sliceAsBytes(b.host[0 .. q * v]));
            try words(p.gpa, p.out, b.host[0 .. q * v], v, p.prompt, p0 + r, p.k);
        }
    }
};

/// The words of `host`'s rows, `v` logits each, for the rows from position `at`: each scores the next prompt token.
pub fn words(gpa: std.mem.Allocator, out: *std.ArrayList(Row), host: []const f32, v: usize, prompt: []const u32, at: usize, k: u8) !void {
    // cc-defer: one host thread a row (lanes.logprob's fp64 normalizer); threads when long prompts wait on it
    for (0..host.len / v) |i| try out.append(gpa, try row(host[i * v ..][0..v], prompt[at + i + 1], k));
}

/// The head pass's rows, made at the first prompt_logprobs request and kept: on the device, and the logits on the host.
pub const Buffers = struct {
    row: DeviceBuffer,
    rown: DeviceBuffer,
    logits: DeviceBuffer,
    part: DeviceBuffer,
    host: []f32,

    pub fn make(gpa: std.mem.Allocator, m: anytype) !Buffers {
        const c = &m.w.config;
        const hidden: usize = c.hidden;
        const v: usize = c.vocab;
        var row_ = try DeviceBuffer.alloc(m.d, batch * hidden * 2);
        errdefer row_.free();
        var rown = try DeviceBuffer.alloc(m.d, batch * hidden * 2);
        errdefer rown.free();
        try rown.fill8(0, null); // a short pass's rows past its own stay finite
        var logits = try DeviceBuffer.alloc(m.d, batch * v * 4);
        errdefer logits.free();
        var part = try DeviceBuffer.alloc(m.d, @max(m.k.lane.partBytes(batch, m.w.head), 4));
        errdefer part.free();
        return .{ .row = row_, .rown = rown, .logits = logits, .part = part, .host = try gpa.alloc(f32, batch * v) };
    }

    pub fn free(b: *Buffers, gpa: std.mem.Allocator) void {
        gpa.free(b.host);
        b.part.free();
        b.logits.free();
        b.rown.free();
        b.row.free();
    }
};

/// Of `count` rows from position `at`, those that score a prompt token (the last row scores the reply's first).
pub fn scored(prompt_len: usize, at: usize, count: usize) usize {
    return if (at + 1 >= prompt_len) 0 else @min(count, prompt_len - 1 - at);
}

/// An fp32 MultiMax row's words for `pick`: lanes.logprob's f32Row, and vLLM's rank (every token at or above it).
pub fn row(l: []const f32, pick: u32, k: u8) !Row {
    if (pick >= l.len) return error.TokenOutOfVocab; // a chunk's last row scores the next chunk's unchecked token
    var above: u32 = 0;
    for (l) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteLogits;
        above += @intFromBool(x >= l[pick]);
    }
    var r = lanes.logprob.f32Row(l, pick, k);
    r.rank = above;
    return r;
}
