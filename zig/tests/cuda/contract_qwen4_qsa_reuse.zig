//! CUDA contract for exact Qwen4 MTP QSA reuse, including the fresh fallback and admitted long contexts.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const common = @import("qwen4").family.qsa_reuse_contract;
const check = @import("check.zig");

const Backend = struct {
    pub const name = "cuda";
    pub const Rig = @import("contract_rig.zig").Rig;
    pub const served: []const core.contract.spec.Shape = &.{
        .{ .rows = 1, .n = 513, .k = 0 },
        .{ .rows = 1, .n = 513, .k = 3 },
        .{ .rows = 1, .n = 514, .k = 1 }, // all tied at the cutoff
        .{ .rows = 1, .n = 515, .k = 2 }, // reversed physical page order
        .{ .rows = 1, .n = 4096, .k = 0 },
        .{ .rows = 1, .n = 16384, .k = 0 },
        .{ .rows = 1, .n = 32768, .k = 0 },
        .{ .rows = 1, .n = 65536, .k = 0 },
        .{ .rows = 1, .n = 262144, .k = 0 },
    };
    fresh_scores: cuda.Function,
    reuse_guard: cuda.Function,
    reuse_scores: cuda.Function,
    fresh_select: cuda.Function,
    reuse_select: cuda.Function,
    query: u64 = 0,
    query_first: u64 = 0,
    query_last: u64 = 0,
    query_multi: u64 = 0,
    query_negative: u64 = 0,
    query_high: u64 = 0,
    query_low_double: u64 = 0,
    query_low_anchor: u64 = 0,
    query_zero: u64 = 0,
    nan_queries: [2]u64 = @splat(0),
    pooled: u64 = 0,
    reuse_pool: u64 = 0,
    approximate_pool: u64 = 0,
    pg: extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 } = .{},
    corrupt: bool = false,
    positions: [2]u64 = @splat(0),
    boundary_position: u64 = 0,
    boundary_ids: u64 = 0,
    boundary_meta: [2]u64 = @splat(0),
    boundary_trace: u64 = 0,
    prime_trace: u64 = 0,
    candidate_trace: u64 = 0,
    fallback_trace: u64 = 0,
    next_trace: u64 = 0,
    approximate_prime_trace: u64 = 0,
    approximate_reuse_trace: u64 = 0,
    fresh_score_data: u64 = 0,
    prime_score_data: u64 = 0,
    hit_score_sentinel: u64 = 0,
    fresh_ids: u64 = 0,
    fresh_hit_ids: u64 = 0,
    fresh_hit_meta: [2]u64 = @splat(0),
    prime_ids: u64 = 0,
    fresh_meta: [2]u64 = @splat(0),
    prime_meta: [2]u64 = @splat(0),
    candidate_meta: [2]u64 = @splat(0),
    next_position: u64 = 0,
    next_fresh_scores: u64 = 0,
    next_reuse_scores: u64 = 0,
    next_fresh_ids: u64 = 0,
    next_reuse_ids: u64 = 0,
    next_fresh_meta: [2]u64 = @splat(0),
    next_reuse_meta: [2]u64 = @splat(0),
    anchor_query: u64 = 0,
    anchor_ids: u64 = 0,
    hits: u64 = 0,
    approximate_anchor_query: u64 = 0,
    approximate_anchor_ids: u64 = 0,
    approximate_hit: u64 = 0,
    approximate_prime_ids: u64 = 0,
    approximate_prime_meta: [2]u64 = @splat(0),
    approximate_fresh_scores: u64 = 0,
    approximate_fresh_ids: u64 = 0,
    approximate_fresh_meta: [2]u64 = @splat(0),
    approximate_reuse_ids: u64 = 0,
    approximate_reuse_meta: [2]u64 = @splat(0),
    candidate_ids: u64 = 0,
    fallback_fresh_scores: u64 = 0,
    fallback_reuse_scores: u64 = 0,
    fallback_fresh_ids: u64 = 0,
    fallback_reuse_ids: u64 = 0,
    fallback_fresh_meta: [2]u64 = @splat(0),
    fallback_reuse_meta: [2]u64 = @splat(0),

    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        b.query = try r.input(std.mem.sliceAsBytes(f.query));
        b.query_first = try r.input(std.mem.sliceAsBytes(f.query_first));
        b.query_last = try r.input(std.mem.sliceAsBytes(f.query_last));
        b.query_multi = try r.input(std.mem.sliceAsBytes(f.query_multi));
        const negative: [common.query_count]u16 = @splat(0xbf80);
        b.query_negative = try r.input(std.mem.asBytes(&negative));
        const high: [common.query_count]u16 = @splat(0x4000);
        b.query_high = try r.input(std.mem.asBytes(&high));
        const low: [common.query_count]u16 = @splat(core.contract.spec.toBf16(1.0e-10));
        const low_double: [common.query_count]u16 = @splat(core.contract.spec.toBf16(2.0e-10));
        const zero_query: [common.query_count]u16 = @splat(0);
        b.query_low_anchor = try r.input(std.mem.asBytes(&low));
        b.query_low_double = try r.input(std.mem.asBytes(&low_double));
        b.query_zero = try r.input(std.mem.asBytes(&zero_query));
        for (&b.nan_queries, 0..) |*addr, i| {
            var q: [common.query_count]u16 = @splat(0x3f80);
            q[17] = @intCast(0x7fc1 + i);
            addr.* = try r.input(std.mem.asBytes(&q));
        }
        b.pooled = try r.input(std.mem.sliceAsBytes(f.pooled));
        b.reuse_pool = b.pooled;
        const approximate_pool = try r.gpu.gpa.alloc(u16, f.extra_complete * 128);
        defer r.gpu.gpa.free(approximate_pool);
        for (0..f.extra_complete) |block| @memset(approximate_pool[block * 128 ..][0..128], if (block < common.top) 0x3f80 else 0xbf80);
        b.approximate_pool = try r.input(std.mem.sliceAsBytes(approximate_pool));
        b.pg = .{};
        if (f.complete == 515) {
            const per = 64;
            const stride = per * 128;
            var pages: [9]i32 = undefined;
            const physical = try r.gpu.gpa.alloc(u16, pages.len * stride);
            defer r.gpu.gpa.free(physical);
            @memset(physical, 0x7fc1);
            for (&pages, 0..) |*page, i| page.* = @intCast(pages.len - i - 1);
            for (0..f.extra_complete) |i| {
                const at = (pages.len - i / per - 1) * stride + i % per * 128;
                @memcpy(physical[at..][0..128], f.pooled[i * 128 ..][0..128]);
            }
            b.reuse_pool = try r.input(std.mem.sliceAsBytes(physical));
            b.pg = .{ .pt = try r.input(std.mem.asBytes(&pages)), .ps = stride, .ptok = per * common.ratio };
        }
        const ends = [_]i32{
            @intCast(f.complete * common.ratio + f.tail),
            @intCast(f.complete * common.ratio + f.hit_tail),
        };
        for (ends, 0..) |end, i| {
            const position = end - 1;
            b.positions[i] = try r.input(std.mem.asBytes(&position));
        }
        const next_end: i32 = @intCast(f.extra_complete * common.ratio + f.tail);
        const next_position = next_end - 1;
        b.next_position = try r.input(std.mem.asBytes(&next_position));
        const boundary_position: i32 = @intCast(common.top * common.ratio - 1);
        b.boundary_position = try r.input(std.mem.asBytes(&boundary_position));

        const score_bytes = f.score_stride * @sizeOf(f32);
        const ids_bytes = common.id_width * @sizeOf(i32);
        b.fresh_score_data = try r.scratch(score_bytes);
        b.prime_score_data = try r.scratch(score_bytes);
        b.fresh_ids = try r.scratch(ids_bytes);
        b.fresh_hit_ids = try r.scratch(ids_bytes);
        for (&b.fresh_hit_meta) |*ptr| ptr.* = try r.scratch(@sizeOf(i32));
        b.prime_ids = try r.scratch(ids_bytes);
        b.fresh_meta[0] = try r.scratch(@sizeOf(i32));
        b.fresh_meta[1] = try r.scratch(@sizeOf(i32));
        b.prime_meta[0] = try r.scratch(@sizeOf(i32));
        b.prime_meta[1] = try r.scratch(@sizeOf(i32));
        b.candidate_meta[0] = try r.scratch(@sizeOf(i32));
        b.candidate_meta[1] = try r.scratch(@sizeOf(i32));
        b.boundary_ids = try r.scratch(ids_bytes);
        b.boundary_meta[0] = try r.scratch(@sizeOf(i32));
        b.boundary_meta[1] = try r.scratch(@sizeOf(i32));
        b.boundary_trace = try r.scratch(@sizeOf(i32));
        b.prime_trace = try r.scratch(@sizeOf(i32));
        b.candidate_trace = try r.scratch(@sizeOf(i32));
        b.fallback_trace = try r.scratch(@sizeOf(i32));
        b.next_trace = try r.scratch(@sizeOf(i32));
        b.approximate_prime_trace = try r.scratch(@sizeOf(i32));
        b.approximate_reuse_trace = try r.scratch(@sizeOf(i32));
        b.next_fresh_scores = try r.scratch(score_bytes);
        b.next_reuse_scores = try r.scratch(score_bytes);
        b.next_fresh_ids = try r.scratch(ids_bytes);
        b.next_reuse_ids = try r.scratch(ids_bytes);
        b.next_fresh_meta[0] = try r.scratch(@sizeOf(i32));
        b.next_fresh_meta[1] = try r.scratch(@sizeOf(i32));
        b.next_reuse_meta[0] = try r.scratch(@sizeOf(i32));
        b.next_reuse_meta[1] = try r.scratch(@sizeOf(i32));
        b.anchor_query = try r.scratch(common.query_count * @sizeOf(u16));
        b.anchor_ids = try r.scratch(common.top * common.ratio * @sizeOf(i32));
        b.hits = try r.scratch(12 * @sizeOf(i32));
        b.approximate_anchor_query = try r.scratch(common.query_count * @sizeOf(u16));
        b.approximate_anchor_ids = try r.scratch(common.top * common.ratio * @sizeOf(i32));
        b.approximate_hit = try r.scratch(@sizeOf(i32));
        b.approximate_prime_ids = try r.scratch(ids_bytes);
        b.approximate_prime_meta[0] = try r.scratch(@sizeOf(i32));
        b.approximate_prime_meta[1] = try r.scratch(@sizeOf(i32));
        b.approximate_fresh_scores = try r.scratch(score_bytes);
        b.approximate_fresh_ids = try r.scratch(ids_bytes);
        b.approximate_fresh_meta[0] = try r.scratch(@sizeOf(i32));
        b.approximate_fresh_meta[1] = try r.scratch(@sizeOf(i32));
        b.approximate_reuse_ids = try r.scratch(ids_bytes);
        b.approximate_reuse_meta[0] = try r.scratch(@sizeOf(i32));
        b.approximate_reuse_meta[1] = try r.scratch(@sizeOf(i32));
        const sentinel = try r.gpu.gpa.alloc(u8, score_bytes);
        defer r.gpu.gpa.free(sentinel);
        @memset(sentinel, 0xff);
        b.hit_score_sentinel = try r.input(sentinel);
        b.candidate_ids = try r.output(ids_bytes);
        b.fallback_fresh_scores = try r.scratch(score_bytes);
        b.fallback_reuse_scores = try r.scratch(score_bytes);
        b.fallback_fresh_ids = try r.scratch(ids_bytes);
        b.fallback_reuse_ids = try r.scratch(ids_bytes);
        b.fallback_fresh_meta[0] = try r.scratch(@sizeOf(i32));
        b.fallback_fresh_meta[1] = try r.scratch(@sizeOf(i32));
        b.fallback_reuse_meta[0] = try r.scratch(@sizeOf(i32));
        b.fallback_reuse_meta[1] = try r.scratch(@sizeOf(i32));
    }

    fn zero(b: *@This(), r: *Rig, f: common.Fixture) !void {
        const score_bytes = f.score_stride * @sizeOf(f32);
        const ids_bytes = common.id_width * @sizeOf(i32);
        const anchor_query_bytes: usize = common.query_count * @sizeOf(u16);
        const anchor_ids_bytes: usize = common.top * common.ratio * @sizeOf(i32);
        for ([_]u64{ b.fresh_score_data, b.prime_score_data, b.fresh_ids, b.prime_ids, b.anchor_query, b.anchor_ids, b.fallback_fresh_scores, b.fallback_reuse_scores, b.fallback_fresh_ids, b.fallback_reuse_ids, b.next_fresh_scores, b.next_reuse_scores, b.next_fresh_ids, b.next_reuse_ids, b.approximate_anchor_query, b.approximate_anchor_ids, b.approximate_hit, b.approximate_prime_ids, b.approximate_fresh_scores, b.approximate_fresh_ids, b.approximate_reuse_ids, b.boundary_ids }) |ptr| {
            const len: usize = if (ptr == b.fresh_score_data or ptr == b.prime_score_data or ptr == b.fallback_fresh_scores or ptr == b.fallback_reuse_scores or ptr == b.next_fresh_scores or ptr == b.next_reuse_scores or ptr == b.approximate_fresh_scores) score_bytes else if (ptr == b.anchor_query or ptr == b.approximate_anchor_query) anchor_query_bytes else if (ptr == b.anchor_ids or ptr == b.approximate_anchor_ids) anchor_ids_bytes else if (ptr == b.approximate_hit) @sizeOf(i32) else ids_bytes;
            try r.zero(ptr, len);
        }
        for (b.fresh_meta ++ b.prime_meta ++ b.candidate_meta ++ b.boundary_meta ++ b.fallback_fresh_meta ++ b.fallback_reuse_meta ++ b.next_fresh_meta ++ b.next_reuse_meta ++ b.approximate_prime_meta ++ b.approximate_fresh_meta ++ b.approximate_reuse_meta) |ptr| try r.zero(ptr, @sizeOf(i32));
        for ([_]u64{ b.boundary_trace, b.prime_trace, b.candidate_trace, b.fallback_trace, b.next_trace, b.approximate_prime_trace, b.approximate_reuse_trace }) |ptr| try r.zero(ptr, @sizeOf(i32));
        const hits: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = b.hits, .len = 12 * @sizeOf(i32) };
        try hits.fill8(0xff, r.s.handle);
    }

    fn launchFreshScores(b: *const @This(), r: *Rig, f: common.Fixture, query: u64, pos: u64, scores: u64) !void {
        return b.launchFreshScoresOn(r, f, query, b.pooled, pos, scores);
    }
    fn launchFreshScoresOn(b: *const @This(), r: *Rig, f: common.Fixture, query: u64, pooled: u64, pos: u64, scores: u64) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ query, pooled, pos, scores }) |ptr| args.add(ptr);
        for ([_]usize{ f.score_stride, common.ratio, common.top, 1 }) |n| args.add(@as(c_int, @intCast(n)));
        try cuda.launch.launch(b.fresh_scores, .{ .grid = .{ .x = 1, .y = @intCast((f.score_stride + 255) / 256) }, .block = .{ .x = 256 } }, r.s, &args);
    }
    fn launchReuseScores(b: *const @This(), r: *Rig, f: common.Fixture, query: u64, pos: u64, scores: u64, hit: u64, allow: bool) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ query, b.reuse_pool, pos, scores, hit }) |ptr| args.add(ptr);
        args.add(@as(c_int, @intCast(f.score_stride)));
        args.add(@as(c_int, @intFromBool(allow)));
        args.add(b.pg);
        try cuda.launch.launch(b.reuse_scores, .{ .grid = .{ .x = 1, .y = @intCast((f.score_stride + 255) / 256) }, .block = .{ .x = 256 } }, r.s, &args);
    }
    fn launchGuard(b: *const @This(), r: *Rig, query: u64, hit: u64, allow: bool, mode: c_int) !void {
        return b.launchGuardAgainst(r, query, b.anchor_query, hit, allow, mode);
    }
    fn launchGuardAgainst(b: *const @This(), r: *Rig, query: u64, saved: u64, hit: u64, allow: bool, mode: c_int) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ query, saved, hit }) |ptr| args.add(ptr);
        args.add(@as(c_int, common.query_count));
        args.add(@as(c_int, @intFromBool(allow)));
        args.add(mode);
        try cuda.launch.launch(b.reuse_guard, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, r.s, &args);
    }
    fn launchFreshSelect(b: *const @This(), r: *Rig, f: common.Fixture, pos: u64, scores: u64, ids: u64, meta: [2]u64) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ scores, pos, ids, meta[0], meta[1] }) |ptr| args.add(ptr);
        for ([_]usize{ f.score_stride, common.id_width, common.top, common.ratio }) |n| args.add(@as(c_int, @intCast(n)));
        try cuda.launch.launch(b.fresh_select, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, r.s, &args);
    }
    fn launchReuseSelect(b: *const @This(), r: *Rig, f: common.Fixture, query: u64, pos: u64, scores: u64, ids: u64, meta: [2]u64, hit: u64, allow: bool, trace_hit: u64) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ scores, query, pos, ids, meta[0], meta[1], b.anchor_ids, b.anchor_query, hit }) |ptr| args.add(ptr);
        for ([_]usize{ f.score_stride, common.id_width, common.top, common.ratio, common.query_count }) |n| args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intFromBool(allow)));
        args.add(trace_hit);
        try cuda.launch.launch(b.reuse_select, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, r.s, &args);
    }

    pub fn launch(b: *@This(), r: *Rig, f: common.Fixture) !void {
        try b.zero(r, f);
        const fresh: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = b.fresh_hit_ids, .len = common.id_width * @sizeOf(i32) };
        try fresh.fill8(0xff, r.s.handle);
        try b.launchFreshScores(r, f, b.query, b.positions[1], b.fresh_score_data);
        try b.launchFreshSelect(r, f, b.positions[1], b.fresh_score_data, b.fresh_hit_ids, b.fresh_hit_meta);
        try b.launchFreshScores(r, f, b.query, b.positions[0], b.fresh_score_data);
        try b.launchFreshSelect(r, f, b.positions[0], b.fresh_score_data, b.fresh_ids, b.fresh_meta);

        try b.launchReuseScores(r, f, b.query, b.positions[0], b.prime_score_data, b.prime_meta[1], false);
        try b.launchReuseSelect(r, f, b.query, b.positions[0], b.prime_score_data, b.prime_ids, b.prime_meta, b.prime_meta[1], false, b.prime_trace);

        // A real bad anchor must fail the ordering gate even if the count and sparse flag are valid.
        if (b.corrupt) try r.zero(b.anchor_ids + @sizeOf(i32), @sizeOf(i32));
        // Exact reuse keeps the query bits and completed pool count fixed while the causal tail grows.
        try b.launchGuard(r, b.query, b.candidate_meta[1], true, 0);
        try b.launchReuseScores(r, f, b.query, b.positions[1], b.hit_score_sentinel, b.candidate_meta[1], true);
        try b.launchReuseSelect(r, f, b.query, b.positions[1], b.hit_score_sentinel, b.candidate_ids, b.candidate_meta, b.candidate_meta[1], true, b.candidate_trace);

        // A hit cannot reuse a pooled set when the pool has only the top blocks; the trace must stay zero.
        try b.launchReuseSelect(r, f, b.query, b.boundary_position, b.hit_score_sentinel, b.boundary_ids, b.boundary_meta, b.candidate_meta[1], true, b.boundary_trace);

        try b.launchGuard(r, b.query_first, b.hits, true, 0);
        try b.launchGuard(r, b.query_last, b.hits + @sizeOf(i32), true, 0);
        try b.launchGuard(r, b.query_multi, b.hits + 2 * @sizeOf(i32), true, 0);
        try b.launchGuard(r, b.query, b.hits + 3 * @sizeOf(i32), false, 0);
        // Equal classes with distinct NaN payloads are different selector inputs.
        var nan_guard: cuda.Args = .{};
        for ([_]u64{ b.nan_queries[0], b.nan_queries[1], b.hits + 4 * @sizeOf(i32) }) |ptr| nan_guard.add(ptr);
        nan_guard.add(@as(c_int, common.query_count));
        nan_guard.add(@as(c_int, 1));
        nan_guard.add(@as(c_int, 0));
        try cuda.launch.launch(b.reuse_guard, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, r.s, &nan_guard);
        try b.launchGuard(r, b.query_first, b.hits + 5 * @sizeOf(i32), true, 1);
        try b.launchGuard(r, b.query_first, b.hits + 6 * @sizeOf(i32), true, 2);
        try b.launchGuard(r, b.query_high, b.hits + 7 * @sizeOf(i32), true, 2);
        try b.launchGuardAgainst(r, b.query_low_double, b.query_low_anchor, b.hits + 8 * @sizeOf(i32), true, 2);
        try b.launchGuardAgainst(r, b.query_zero, b.query_zero, b.hits + 9 * @sizeOf(i32), true, 2);
        try b.launchGuardAgainst(r, b.nan_queries[0], b.query, b.hits + 10 * @sizeOf(i32), true, 2);
        try b.launchGuardAgainst(r, b.query, b.query_zero, b.hits + 11 * @sizeOf(i32), true, 2);

        // Exercise the real query-mismatch fallback on short fixtures; the long fixtures focus on anchor capacity.
        if (f.complete <= 4096) {
            const fallback_hit = b.fallback_reuse_meta[1];
            try b.launchGuard(r, b.query_first, fallback_hit, true, 0);
            try b.launchFreshScores(r, f, b.query_first, b.positions[0], b.fallback_fresh_scores);
            try b.launchFreshSelect(r, f, b.positions[0], b.fallback_fresh_scores, b.fallback_fresh_ids, b.fallback_fresh_meta);
            try b.launchReuseScores(r, f, b.query_first, b.positions[0], b.fallback_reuse_scores, fallback_hit, true);
            try b.launchReuseSelect(r, f, b.query_first, b.positions[0], b.fallback_reuse_scores, b.fallback_reuse_ids, b.fallback_reuse_meta, fallback_hit, true, b.fallback_trace);
        }
        if (f.extra_complete != f.complete) {
            try b.launchFreshScores(r, f, b.query, b.next_position, b.next_fresh_scores);
            try b.launchFreshSelect(r, f, b.next_position, b.next_fresh_scores, b.next_fresh_ids, b.next_fresh_meta);
            try b.launchReuseScores(r, f, b.query, b.next_position, b.next_reuse_scores, b.next_reuse_meta[1], false);
            try b.launchReuseSelect(r, f, b.query, b.next_position, b.next_reuse_scores, b.next_reuse_ids, b.next_reuse_meta, b.next_reuse_meta[1], false, b.next_trace);
        }

        // Distinct query/pool signs force a changed fresh top-512 set for approximate step-zero reuse.
        var approximate = b.*;
        approximate.reuse_pool = b.approximate_pool;
        approximate.pg = .{};
        approximate.anchor_query = b.approximate_anchor_query;
        approximate.anchor_ids = b.approximate_anchor_ids;
        try approximate.launchReuseScores(r, f, b.query, b.positions[0], b.approximate_fresh_scores, b.approximate_hit, false);
        try approximate.launchReuseSelect(r, f, b.query, b.positions[0], b.approximate_fresh_scores, b.approximate_prime_ids, b.approximate_prime_meta, b.approximate_hit, false, b.approximate_prime_trace);
        try approximate.launchFreshScoresOn(r, f, b.query_negative, b.approximate_pool, b.positions[1], b.approximate_fresh_scores);
        try approximate.launchFreshSelect(r, f, b.positions[1], b.approximate_fresh_scores, b.approximate_fresh_ids, b.approximate_fresh_meta);
        try approximate.launchGuard(r, b.query_negative, b.approximate_hit, true, 1);
        try approximate.launchReuseScores(r, f, b.query_negative, b.positions[1], b.hit_score_sentinel, b.approximate_hit, true);
        try approximate.launchReuseSelect(r, f, b.query_negative, b.positions[1], b.hit_score_sentinel, b.approximate_reuse_ids, b.approximate_reuse_meta, b.approximate_hit, true, b.approximate_reuse_trace);
        try r.s.synchronize();
    }

    fn readI32(r: *Rig, ptr: u64) !i32 {
        const raw = try r.bytes(ptr, @sizeOf(i32));
        var out: i32 = undefined;
        @memcpy(std.mem.asBytes(&out), raw);
        return out;
    }
    fn same(r: *Rig, a: u64, b: u64, bytes: usize) !bool {
        const expected = try r.gpu.gpa.alloc(u8, bytes);
        defer r.gpu.gpa.free(expected);
        const got = try r.gpu.gpa.alloc(u8, bytes);
        defer r.gpu.gpa.free(got);
        @memcpy(expected, try r.bytes(a, bytes));
        @memcpy(got, try r.bytes(b, bytes));
        return std.mem.eql(u8, expected, got);
    }
    pub fn approximateOverlapBlocks(b: *const @This(), r: *Rig, _: common.Fixture) !usize {
        const bytes = common.top * common.ratio * @sizeOf(i32);
        const anchor_ids = try r.bytes(b.approximate_anchor_ids, bytes);
        const fresh_ids = try r.bytes(b.approximate_fresh_ids, bytes);
        var overlap: usize = 0;
        for (0..common.top) |i| {
            var anchor_id: i32 = undefined;
            const anchor_at = i * common.ratio * @sizeOf(i32);
            @memcpy(std.mem.asBytes(&anchor_id), anchor_ids[anchor_at..][0..@sizeOf(i32)]);
            const anchor = @divTrunc(anchor_id, common.ratio);
            for (0..common.top) |j| {
                var fresh_id: i32 = undefined;
                const fresh_at = j * common.ratio * @sizeOf(i32);
                @memcpy(std.mem.asBytes(&fresh_id), fresh_ids[fresh_at..][0..@sizeOf(i32)]);
                const fresh = @divTrunc(fresh_id, common.ratio);
                if (anchor == fresh) {
                    overlap += 1;
                    break;
                }
            }
        }
        return overlap;
    }
    pub fn scoreChecks(b: *const @This(), r: *Rig, f: common.Fixture) !bool {
        const selected_bytes = f.initial_valid_ids * @sizeOf(i32);
        const pooled_ids_bytes = common.top * common.ratio * @sizeOf(i32);
        const score_bytes = f.complete * @sizeOf(f32);
        if (!try same(r, b.fresh_score_data, b.prime_score_data, score_bytes)) return false;
        if (!try same(r, b.fresh_ids, b.prime_ids, selected_bytes)) return false;
        if (!b.corrupt and !try same(r, b.fresh_ids, b.candidate_ids, pooled_ids_bytes)) return false;
        if (try readI32(r, b.fresh_hit_meta[0]) != @as(i32, @intCast(f.valid_ids))) return false;
        if (try readI32(r, b.fresh_hit_meta[1]) != 1) return false;
        if (try readI32(r, b.fresh_meta[0]) != @as(i32, @intCast(f.initial_valid_ids))) return false;
        if (try readI32(r, b.fresh_meta[1]) != 1) return false;
        if (try readI32(r, b.prime_meta[0]) != @as(i32, @intCast(f.initial_valid_ids))) return false;
        if (try readI32(r, b.prime_meta[1]) != 1) return false;
        if (try readI32(r, b.candidate_meta[0]) != @as(i32, @intCast(f.valid_ids))) return false;
        if (try readI32(r, b.candidate_meta[1]) != 1) return false;
        if (try readI32(r, b.prime_trace) != 0 or try readI32(r, b.candidate_trace) != 1) return false;
        if (try readI32(r, b.boundary_trace) != 0) return false;
        if (try readI32(r, b.boundary_meta[0]) != @as(i32, @intCast(common.top * common.ratio))) return false;
        if (try readI32(r, b.boundary_meta[1]) != 0) return false;

        if (try readI32(r, b.approximate_prime_meta[0]) != @as(i32, @intCast(f.initial_valid_ids))) return false;
        if (try readI32(r, b.approximate_prime_meta[1]) != 1) return false;
        if (try readI32(r, b.approximate_fresh_meta[0]) != @as(i32, @intCast(f.valid_ids))) return false;
        if (try readI32(r, b.approximate_reuse_meta[0]) != @as(i32, @intCast(f.valid_ids))) return false;
        if (try readI32(r, b.approximate_fresh_meta[1]) != 1 or try readI32(r, b.approximate_reuse_meta[1]) != 1) return false;
        if (try readI32(r, b.approximate_hit) != 1) return false;
        if (try readI32(r, b.approximate_prime_trace) != 0 or try readI32(r, b.approximate_reuse_trace) != 1) return false;
        if (!try same(r, b.approximate_anchor_ids, b.approximate_reuse_ids, pooled_ids_bytes)) return false;
        const approximate_tail_bytes = f.hit_tail * @sizeOf(i32);
        if (!try same(r, b.approximate_fresh_ids + pooled_ids_bytes, b.approximate_reuse_ids + pooled_ids_bytes, approximate_tail_bytes)) return false;
        const overlap = try b.approximateOverlapBlocks(r, f);
        const expected_overlap = if (f.complete < 2 * common.top) 2 * common.top - f.complete else 0;
        if (overlap != expected_overlap) return false;

        const raw_hits = try r.bytes(b.hits, 12 * @sizeOf(i32));
        var hits: [12]i32 = undefined;
        @memcpy(std.mem.sliceAsBytes(&hits), raw_hits);
        const expected_hits = [_]i32{ 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0 };
        if (!std.mem.eql(i32, &expected_hits, &hits)) return false;

        if (f.extra_complete != f.complete) {
            if (!try same(r, b.next_fresh_ids, b.anchor_ids, pooled_ids_bytes)) return false;
            if (!try same(r, b.query, b.anchor_query, common.query_count * @sizeOf(u16))) return false;
        } else if (f.complete <= 4096) {
            if (!try same(r, b.fallback_fresh_ids, b.anchor_ids, pooled_ids_bytes)) return false;
            if (!try same(r, b.query_first, b.anchor_query, common.query_count * @sizeOf(u16))) return false;
        } else {
            if (!try same(r, b.fresh_ids, b.anchor_ids, pooled_ids_bytes)) return false;
            if (!try same(r, b.query, b.anchor_query, common.query_count * @sizeOf(u16))) return false;
        }

        const sentinel = try r.bytes(b.hit_score_sentinel, f.score_stride * @sizeOf(f32));
        for (sentinel) |byte| if (byte != 0xff) return false;

        if (f.complete <= 4096) {
            const fallback_bytes = f.complete * @sizeOf(f32);
            if (!try same(r, b.fallback_fresh_scores, b.fallback_reuse_scores, fallback_bytes)) return false;
            if (!try same(r, b.fallback_fresh_ids, b.fallback_reuse_ids, selected_bytes)) return false;
            if (try readI32(r, b.fallback_fresh_meta[0]) != @as(i32, @intCast(f.initial_valid_ids))) return false;
            if (try readI32(r, b.fallback_reuse_meta[0]) != @as(i32, @intCast(f.initial_valid_ids))) return false;
            if (try readI32(r, b.fallback_reuse_meta[1]) != 1) return false;
            if (try readI32(r, b.fallback_trace) != 0) return false;
        }
        if (f.extra_complete != f.complete) {
            const next_score_bytes = f.extra_complete * @sizeOf(f32);
            const next_ids_bytes = f.next_valid_ids * @sizeOf(i32);
            if (!try same(r, b.next_fresh_scores, b.next_reuse_scores, next_score_bytes)) return false;
            if (!try same(r, b.next_fresh_ids, b.next_reuse_ids, next_ids_bytes)) return false;
            if (try readI32(r, b.next_fresh_meta[0]) != @as(i32, @intCast(f.next_valid_ids))) return false;
            if (try readI32(r, b.next_reuse_meta[0]) != @as(i32, @intCast(f.next_valid_ids))) return false;
            if (try readI32(r, b.next_reuse_meta[1]) != 1) return false;
            if (try readI32(r, b.next_trace) != 0) return false;
            const expected_next = try r.bytes(b.next_reuse_ids, next_ids_bytes);
            if (!std.mem.eql(u8, expected_next, std.mem.sliceAsBytes(f.want_next[0..f.next_valid_ids]))) return false;
        }
        return true;
    }
};

pub const Case = common.Case(core.contract, Backend);
pub const Suite = struct {
    attention: cuda.Module,
    batch: cuda.Module,
    case: Case,
    control: Case = undefined,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        return createImages(a, gpu, stream, cuda.kernels.flashnext_attn, cuda.kernels.flashnext_batch_qwen4, out);
    }
    pub fn createImages(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, attention_image: []const u8, batch_image: []const u8, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        var attention = try cuda.Module.load(gpu.d, attention_image);
        errdefer attention.unload();
        var batch = try cuda.Module.load(gpu.d, batch_image);
        errdefer batch.unload();
        const score = try attention.function("_ZN8qsa_tile6scoresILi8ELi4EEEvPK13__nv_bfloat16S3_PKiPfiiii");
        const guard = try batch.function("fn_qsa_reuse_guard");
        const reuse_score = try batch.function("fn_qsa_scores_reuse");
        const select = try batch.function("fn_qsa_select");
        const reuse_select = try batch.function("fn_qsa_select_reuse");
        if (try score.attribute(.max_threads_per_block) < 256 or
            try guard.attribute(.max_threads_per_block) < 256 or
            try reuse_score.attribute(.max_threads_per_block) < 256 or
            try select.attribute(.max_threads_per_block) < 1024 or
            try reuse_select.attribute(.max_threads_per_block) < 1024) return error.Qwen4AttentionThreads;
        s.* = .{
            .attention = attention,
            .batch = batch,
            .stream = stream,
            .case = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{
                .fresh_scores = score,
                .reuse_guard = guard,
                .reuse_scores = reuse_score,
                .fresh_select = select,
                .reuse_select = reuse_select,
            } },
            .control = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{
                .fresh_scores = score,
                .reuse_guard = guard,
                .reuse_scores = reuse_score,
                .fresh_select = select,
                .reuse_select = reuse_select,
                .corrupt = true,
            } },
        };
        try out.ensureUnusedCapacity(a, 2);
        out.appendAssumeCapacity(s.case.kernel());
        out.appendAssumeCapacity(s.control.kernel());
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        s.case.deinit();
        s.control.deinit();
        s.batch.unload();
        s.attention.unload();
        a.destroy(s);
    }
};

test "Qwen4 MTP QSA replacement binds the fresh kernel and checks all-tied ordering" {
    var c: Case = undefined;
    c.backend.corrupt = false;
    const k = c.kernel();
    try std.testing.expect(k.spec.replaces != null and k.vt.replaced != null);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const f = try common.Fixture.make(arena.allocator(), .{ .rows = 1, .n = 514, .k = 1 }, .random, 6545);
    for (f.want[0 .. common.top * common.ratio], 0..) |id, i| try std.testing.expectEqual(@as(i32, @intCast(i)), id);
    try std.testing.expectEqual(@as(i32, 514 * common.ratio), f.want[common.top * common.ratio]);
    try std.testing.expectEqual(@as(i32, -1), f.want[f.valid_ids]);
}
