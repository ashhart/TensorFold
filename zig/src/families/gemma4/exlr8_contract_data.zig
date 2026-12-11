//! Specification-built row weights and trained Gemma activation steps, with exact FP32/BF16 baselines.
const std = @import("std");
const core = @import("core");
const ex = core.exlr8;
const bf = @import("bf16_round");
const li = @import("exlr8_contract_math.zig");
pub const Kind = enum { lookup, embed, inputs, geglu };
pub const Data = struct {
    arena: std.heap.ArenaAllocator,
    kind: Kind,
    rows: usize,
    cols: usize,
    ids: []u32,
    p: []u16,
    t: []f32,
    norm: []u16,
    extra: []u16,
    bytes: []const u8 = &.{},
    job: ex.job.DenseJob = undefined,
    expected: []f32,
    pub fn init(a: std.mem.Allocator, kind: Kind, rows: usize, seed: u64, nonfinite: bool, stress: bool) !Data {
        var d: Data = .{ .arena = .init(a), .kind = kind, .rows = rows, .cols = width(kind), .ids = undefined, .p = undefined, .t = undefined, .norm = undefined, .extra = undefined, .expected = undefined };
        errdefer d.arena.deinit();
        const al = d.arena.allocator();
        d.ids = try al.alloc(u32, rows);
        for (d.ids, 0..) |*id, i| id.* = @intCast((i * 2) % 3);
        d.p = try al.alloc(u16, if (kind == .embed) 3 * 2560 else rows * d.cols);
        d.t = try al.alloc(f32, if (kind == .geglu) rows * 10752 else rows * d.cols);
        d.norm = try al.alloc(u16, 256);
        d.extra = try al.alloc(u16, d.t.len);
        d.expected = try al.alloc(f32, rows * d.cols);
        var random = std.Random.DefaultPrng.init(seed);
        const rng = random.random();
        for (d.p, 0..) |*v, i| v.* = bf.bits(if (stress) @as(f32, @floatFromInt(@as(i32, @intCast(i % 129)) - 64)) * 1024 else (rng.float(f32) * 2 - 1) * 4);
        for (d.t, 0..) |*v, i| v.* = if (stress) 0 else (rng.float(f32) * 2 - 1) * 0.1 + @as(f32, @floatFromInt(i % 42)) * 0.00003125;
        for (d.t, d.extra) |v, *h| h.* = bf.bits(v);
        @memset(d.norm, 0x3f80);
        if (nonfinite and kind != .lookup) d.p[0] = 0x7fc0;
        if (kind == .lookup) try d.rowTable(al, nonfinite);
        try d.baseline();
        return d;
    }
    pub fn width(kind: Kind) usize {
        return switch (kind) {
            .lookup, .inputs => 10752,
            .embed => 2560,
            .geglu => 256,
        };
    }
    fn rowTable(d: *Data, a: std.mem.Allocator, nonfinite: bool) !void {
        const n = 3;
        const k = 10752;
        const codes = try a.alloc(u8, n * k / 2);
        for (codes, 0..) |*v, i| v.* = @truncate(i *% 37 ^ (i >> 6) ^ (i >> 13));
        const su = try a.alloc(f16, k);
        @memset(su, 1);
        const sv = try a.alloc(f16, n);
        @memset(sv, 1);
        if (nonfinite) sv[0] = std.math.nan(f16);
        const m: ex.dense.Matrix = .{ .record = .{ .format = .row_trellis, .out = n, .in = k, .k = 4, .side = .output, .channels = 1, .rotation = 0, .solve = 1 }, .book = .pmcgx, .source_file = false, .base_verified = true, .checksum = null, .data = .{
            .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 2, 1, 1, 1 }, .bytes = codes },
            .{ .dtype = .f16, .rank = 1, .shape = .{ k, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(su) },
            .{ .dtype = .f16, .rank = 1, .shape = .{ n, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sv) },
        } };
        var pack = ex.pack.Pack.init(a);
        defer pack.deinit();
        const row = (try pack.linear(m, .{ 0, n }, .{ 0, k })).rows;
        d.job = pack.dense_jobs.items[row.job];
        d.bytes = try a.dupe(u8, pack.bytes.items);
        const weights = try a.alloc(f32, n * k);
        try m.rows(0, n, weights);
        for (d.ids, 0..) |id, r| @memcpy(d.expected[r * k ..][0..k], weights[id * k ..][0..k]);
    }
    pub fn embedScale() f32 {
        return li.scalar(@sqrt(@as(f64, 2560)));
    }
    pub fn tokenScale() f32 {
        return li.scalar(16);
    }
    pub fn projectionScale() f32 {
        return li.scalar(1.0 / @sqrt(@as(f64, 2560)));
    }
    pub fn mixScale() f32 {
        return li.scalar(std.math.sqrt1_2);
    }
    fn baseline(d: *Data) !void {
        switch (d.kind) {
            .lookup => {},
            .embed => for (d.expected, 0..) |*v, i| {
                v.* = li.rn(bf.value(d.p[d.ids[i / 2560] * 2560 + i % 2560]) * li.scalar(@sqrt(@as(f64, 2560))));
            },
            .geglu => for (d.expected, 0..) |*v, i| {
                v.* = li.rn(li.gelu(bf.value(d.p[i])) * bf.value(d.extra[(i / 256) * 10752 + 41 * 256 + i % 256]));
            },
            .inputs => {
                var norm: [256]f32 = @splat(1);
                var row: [256]f32 = undefined;
                for (0..d.rows * 42) |part| {
                    const at = part * 256;
                    for (&row, d.p[at..][0..256]) |*v, p| v.* = li.rn(bf.value(p) * projectionScale());
                    li.rms(&row, &norm, &row);
                    for (d.expected[at..][0..256], row, d.t[at..][0..256]) |*v, y, t| v.* = li.rn(li.rn(y + li.rn(t * tokenScale())) * mixScale());
                }
            },
        }
    }
    pub fn terms(d: Data, index: usize, out: *[128]f64) !void {
        const t = try ex.codec.Trellis.init(8, .pmcgx);
        const o = d.ids[index / d.cols];
        const i = index % d.cols;
        const at = d.job.w + o * (10752 / 256) * t.tileBytes() + i / 256 * t.tileBytes();
        const tile = d.bytes[at..][0..t.tileBytes()];
        for (out, 0..) |*v, k| {
            const p = (i % 256 / 128) * 128 + k;
            const raw = t.book.value(t.state(tile, p), p & 1 != 0);
            v.* = @as(f64, if (@popCount(k & (i % 128)) & 1 == 0) ex.codec.had_f32 else -ex.codec.had_f32) * @as(f64, raw);
        }
    }
    pub fn deinit(d: *Data) void {
        d.arena.deinit();
    }
};
