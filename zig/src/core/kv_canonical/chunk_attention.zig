//! Causal attention over a canonical KV cache: monolithic, chunked and prefix-resumed prefill give the same bits.
const std = @import("std");
const kv = @import("kv_canonical.zig");

const StoredDtype = kv.StoredDtype;
const Error = kv.Error;

/// standard: rows are (key, value). mla: rows are (latent, rope key); the latent is also the value.
pub const Kind = enum { standard, mla };

pub const Config = struct {
    kind: Kind = .standard,
    /// The key row's format (standard) or the latent row's (mla).
    dtype: StoredDtype,
    /// The value row's format (standard) or the rope key row's (mla).
    aux_dtype: StoredDtype,
    dim: usize,
    aux_dim: usize,
    scale: f32,
    read: kv.ReadMode = .canonical,

    /// Query width: the key width (standard), or latent then rope parts (mla).
    pub fn queryDim(c: Config) Error!usize {
        if (c.dim == 0 or c.aux_dim == 0) return error.InvalidShape;
        return if (c.kind == .standard) c.dim else kv.sizeAdd(c.dim, c.aux_dim);
    }

    /// Output width: the value width (standard), or the latent width (mla).
    pub fn outDim(c: Config) usize {
        return if (c.kind == .standard) c.aux_dim else c.dim;
    }

    fn auxError(c: Config) Error {
        return if (c.kind == .standard) error.NonFiniteValue else error.NonFiniteKey;
    }
};

/// The stored rows of one sequence: `first` holds keys or latents, `aux` holds values or rope keys.
pub const Cache = struct {
    first: kv.RowStore,
    aux: kv.RowStore,

    pub fn init(gpa: std.mem.Allocator, c: Config, capacity: usize) Error!Cache {
        _ = try c.queryDim();
        _ = try kv.sliceLen(u16, try kv.sizeMul(capacity, c.dim));
        _ = try kv.sliceLen(u16, try kv.sizeMul(capacity, c.aux_dim));
        var first = try kv.RowStore.init(gpa, c.dtype, c.dim, capacity);
        errdefer first.deinit(gpa);
        return .{ .first = first, .aux = try kv.RowStore.init(gpa, c.aux_dtype, c.aux_dim, capacity) };
    }

    /// A cache resumed from a prefix: its rows are the prefix's stored bits, refused if any is not canonical.
    pub fn initResumed(gpa: std.mem.Allocator, c: Config, capacity: usize, p: Prefix) Error!Cache {
        if (p.rows > capacity) return error.InvalidShape;
        const first_len = try kv.sizeMul(p.rows, c.dim);
        const aux_len = try kv.sizeMul(p.rows, c.aux_dim);
        if (p.first.len != first_len or p.aux.len != aux_len) return error.InvalidShape;
        var cache = try init(gpa, c, capacity);
        errdefer cache.deinit(gpa);
        try cache.first.appendStored(p.first, error.NonFiniteKey);
        try cache.aux.appendStored(p.aux, c.auxError());
        return cache;
    }

    pub fn deinit(self: *Cache, gpa: std.mem.Allocator) void {
        self.first.deinit(gpa);
        self.aux.deinit(gpa);
        self.* = undefined;
    }

    pub fn rows(self: *const Cache) usize {
        return self.first.rows;
    }

    /// Copy the first `n` rows' stored bits, as a prefix cache keeps them.
    pub fn snapshot(self: *const Cache, gpa: std.mem.Allocator, n: usize) Error!Prefix {
        if (n > self.rows()) return error.InvalidShape;
        const first = try gpa.dupe(u16, self.first.prefix(n));
        errdefer gpa.free(first);
        return .{ .rows = n, .first = first, .aux = try gpa.dupe(u16, self.aux.prefix(n)) };
    }

    fn truncate(self: *Cache, n: usize) void {
        self.first.truncate(n);
        self.aux.truncate(n);
    }
};

/// A prefix cache entry: stored bits only, never fp32 intermediates.
pub const Prefix = struct {
    rows: usize,
    first: []u16,
    aux: []u16,

    pub fn deinit(self: *Prefix, gpa: std.mem.Allocator) void {
        gpa.free(self.first);
        gpa.free(self.aux);
        self.* = undefined;
    }
};

/// A whole sequence's fp32 projections: queries, first rows and aux rows, row-major.
pub const Inputs = struct {
    tokens: usize,
    q: []const f32,
    first: []const f32,
    aux: []const f32,
};

/// Scores (the causal lower triangle, row t at tri(t)) and outputs, for every token.
pub const Outputs = struct {
    scores: []f32,
    out: []f32,

    pub fn init(gpa: std.mem.Allocator, c: Config, tokens: usize) Error!Outputs {
        _ = try c.queryDim();
        const score_len = try kv.sliceLen(f32, try tri(tokens));
        const out_len = try kv.sliceLen(f32, try kv.sizeMul(tokens, c.outDim()));
        const scores = try gpa.alloc(f32, score_len);
        errdefer gpa.free(scores);
        return .{ .scores = scores, .out = try gpa.alloc(f32, out_len) };
    }

    pub fn deinit(self: *Outputs, gpa: std.mem.Allocator) void {
        gpa.free(self.scores);
        gpa.free(self.out);
        self.* = undefined;
    }
};

/// Where row t's scores start in the lower triangle.
pub fn tri(t: usize) Error!usize {
    const a = if (t & 1 == 0) t / 2 else t;
    const b = if (t & 1 == 0) try kv.sizeAdd(t, 1) else t / 2 + 1;
    return kv.sizeMul(a, b);
}

fn scratchLen(c: Config, end: usize) Error!usize {
    const first_end = try kv.sizeAdd(end, c.dim);
    const aux_end = try kv.sizeAdd(first_end, c.aux_dim);
    return kv.sliceLen(f32, try kv.sizeAdd(aux_end, c.outDim()));
}

/// Prefill cache.rows() up to `end` in chunks: each chunk is stored first, then every read goes through the cache.
pub fn run(
    gpa: std.mem.Allocator,
    c: Config,
    cache: *Cache,
    in: Inputs,
    end: usize,
    chunk: usize,
    o: Outputs,
) Error!void {
    const begin = cache.rows();
    try validate(c, cache, in, .{ begin, end }, chunk, o);
    const buf = try gpa.alloc(f32, try scratchLen(c, end));
    defer gpa.free(buf);
    const scratch: Scratch = .{
        .p = buf[0..end],
        .first = buf[end..][0..c.dim],
        .aux = buf[end + c.dim ..][0..c.aux_dim],
        .acc = buf[end + c.dim + c.aux_dim ..][0..c.outDim()],
    };
    errdefer cache.truncate(begin);
    var c0 = begin;
    while (c0 < end) {
        const c1 = c0 + @min(chunk, end - c0);
        for (c0..c1) |t| {
            cache.first.appendChecked(in.first[t * c.dim ..][0..c.dim]);
            cache.aux.appendChecked(in.aux[t * c.aux_dim ..][0..c.aux_dim]);
        }
        for (c0..c1) |t| try attend(c, cache, in, c0, t, scratch, o);
        c0 = c1;
    }
}

/// Run a whole sequence in one cache, as a fresh prefill does.
pub fn prefill(gpa: std.mem.Allocator, c: Config, in: Inputs, chunk: usize, o: Outputs) Error!void {
    try validateShape(c, in, .{ 0, in.tokens }, chunk, o);
    var cache = try Cache.init(gpa, c, in.tokens);
    defer cache.deinit(gpa);
    try run(gpa, c, &cache, in, in.tokens, chunk, o);
}

/// Prefill [0, split), keep its stored prefix, then resume a new cache from that prefix for [split, tokens).
pub fn prefillResumed(
    gpa: std.mem.Allocator,
    c: Config,
    in: Inputs,
    split: usize,
    chunks: [2]usize,
    o: Outputs,
) Error!void {
    if (split > in.tokens) return error.InvalidShape;
    try validateShape(c, in, .{ 0, split }, chunks[0], o);
    try validateShape(c, in, .{ split, in.tokens }, chunks[1], o);
    var p = blk: {
        var first = try Cache.init(gpa, c, in.tokens);
        defer first.deinit(gpa);
        try run(gpa, c, &first, in, split, chunks[0], o);
        break :blk try first.snapshot(gpa, split);
    };
    defer p.deinit(gpa);
    var resumed = try Cache.initResumed(gpa, c, in.tokens, p);
    defer resumed.deinit(gpa);
    try run(gpa, c, &resumed, in, in.tokens, chunks[1], o);
}

const Scratch = struct { p: []f32, first: []f32, aux: []f32, acc: []f32 };

fn validateShape(c: Config, in: Inputs, span: [2]usize, chunk: usize, o: Outputs) Error!void {
    const begin, const end = span;
    if (chunk == 0) return error.InvalidChunkSize;
    if (end < begin or end > in.tokens) return error.InvalidShape;
    const qd = try c.queryDim();
    const q_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, qd));
    const first_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, c.dim));
    const aux_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, c.aux_dim));
    const score_len = try kv.sliceLen(f32, try tri(end));
    const out_len = try kv.sliceLen(f32, try kv.sizeMul(end, c.outDim()));
    _ = try scratchLen(c, end);
    if (in.q.len != q_len or in.first.len != first_len or in.aux.len != aux_len) return error.InvalidShape;
    if (o.scores.len < score_len or o.out.len < out_len) return error.InvalidShape;
}

fn validate(c: Config, cache: *const Cache, in: Inputs, span: [2]usize, chunk: usize, o: Outputs) Error!void {
    const begin, const end = span;
    try validateShape(c, in, span, chunk, o);
    if (end > cache.first.capacity or end > cache.aux.capacity or cache.aux.rows != begin) return error.InvalidShape;
    if (cache.first.dtype != c.dtype or cache.aux.dtype != c.aux_dtype) return error.InvalidShape;
    if (cache.first.width != c.dim or cache.aux.width != c.aux_dim) return error.InvalidShape;
    if (!std.math.isFinite(c.scale)) return error.NonFiniteScale;
    const qd = try c.queryDim();
    for (begin..end) |t| {
        try kv.checkFinite(in.q[t * qd ..][0..qd], error.NonFiniteQuery);
        try kv.checkRow(c.dtype, in.first[t * c.dim ..][0..c.dim], error.NonFiniteKey);
        try kv.checkRow(c.aux_dtype, in.aux[t * c.aux_dim ..][0..c.aux_dim], c.auxError());
    }
}

/// Fill position j's first and aux rows: from the cache, or (negative control only) raw when j is in this chunk.
fn readRows(c: Config, cache: *const Cache, in: Inputs, c0: usize, j: usize, first: []f32, aux: []f32) void {
    if (c.read == .raw_same_chunk and j >= c0) {
        @memcpy(first, in.first[j * c.dim ..][0..c.dim]);
        @memcpy(aux, in.aux[j * c.aux_dim ..][0..c.aux_dim]);
        return;
    }
    cache.first.read(j, first);
    cache.aux.read(j, aux);
}

/// One fixed-order dot product: index 0 first, no reassociation.
pub fn dot(a: []const f32, b: []const f32) f32 {
    var s: f32 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn score(c: Config, q: []const f32, first: []const f32, aux: []const f32) f32 {
    const s = dot(q[0..c.dim], first);
    if (c.kind == .standard) return s * c.scale;
    return (s + dot(q[c.dim..], aux)) * c.scale;
}

fn attend(c: Config, cache: *const Cache, in: Inputs, c0: usize, t: usize, scratch: Scratch, o: Outputs) !void {
    const p = scratch.p[0 .. t + 1];
    const first = scratch.first;
    const aux = scratch.aux;
    const acc = scratch.acc;
    const qd = try c.queryDim();
    const q = in.q[t * qd ..][0..qd];
    var m = -std.math.inf(f32);
    for (p, 0..) |*pj, j| {
        readRows(c, cache, in, c0, j, first, aux);
        const s = score(c, q, first, aux);
        if (!std.math.isFinite(s)) return error.NonFiniteScore;
        o.scores[(try tri(t)) + j] = s;
        pj.* = s;
        m = @max(m, s);
    }
    var sum: f32 = 0;
    for (p) |*pj| {
        pj.* = @exp(pj.* - m);
        sum += pj.*;
    }
    @memset(acc, 0);
    for (p, 0..) |pj, j| {
        readRows(c, cache, in, c0, j, first, aux);
        const v = if (c.kind == .standard) aux else first;
        for (acc, v) |*a, x| a.* += pj * x;
    }
    const out = o.out[t * c.outDim() ..][0..c.outDim()];
    for (out, acc) |*y, a| {
        y.* = a / sum;
        if (!std.math.isFinite(y.*)) return error.NonFiniteValue;
    }
}
