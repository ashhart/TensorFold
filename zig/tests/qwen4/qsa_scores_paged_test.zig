//! Qwen4's CUDA fn_qsa_scores and its paged twin on the CPU instrument: the same logical rows give the same bytes.
const std = @import("std");
const ct = @import("core").contract;
const common = @import("../../src/families/qwen4/qsa_scores_contract.zig");
const layout = @import("../../src/families/qwen4/qsa_paged_layout.zig");
const a = std.testing.allocator;
extern fn tf_q4_cuda_qsa_scores_cpu([*]const u16, [*]const u16, [*]const i32, [*]f32, c_int, c_int, c_int, c_int, c_int, c_int) void;
extern fn tf_q4_cuda_qsa_scores_paged_cpu([*]const u16, [*]const u16, [*]const i32, [*]f32, c_int, c_int, c_int, c_int, [*]const i32, i64, c_int, c_int, c_int) void;
/// Qwen4's index geometry as the contract launches it: rows past 128 pooled blocks, four heads (the twin holds eight).
const top = 128;

fn plain(heads: c_int, query: []const u16, pooled: []const u16, pos0: []const i32, out: []f32, blocks: usize, gx: usize) void {
    tf_q4_cuda_qsa_scores_cpu(query.ptr, pooled.ptr, pos0.ptr, out.ptr, @intCast(blocks), heads, layout.ratio, top, @intCast(gx), @intCast((blocks + 63) / 64));
}

fn paged(heads: c_int, query: []const u16, p: layout.Pages, pos0: []const i32, out: []f32, blocks: usize, gx: usize) void {
    tf_q4_cuda_qsa_scores_paged_cpu(query.ptr, p.pool[layout.lead..].ptr, pos0.ptr, out.ptr, @intCast(blocks), heads, layout.ratio, top, p.table.ptr, layout.page_elems, layout.ptok, @intCast(gx), @intCast((blocks + 63) / 64));
}

/// The device suite's per-row launches on the host: the twin on reversed pages, byte-equal to fn_qsa_scores.
const Backend = struct {
    pub const name = "host CUDA paged";
    pub const Rig = @import("contract_rig.zig").HostRig;
    pub const served: []const ct.spec.Shape = &.{ .{ .rows = 1, .n = 129, .k = 128 }, .{ .rows = 8, .n = 513, .k = 128 }, .{ .rows = 1, .n = 4097, .k = 128 } };
    query: []const u16 = undefined,
    pages: layout.Pages = undefined,
    pooled: []const u16 = undefined,
    positions: []const i32 = undefined,
    plain: []f32 = undefined,
    output: []f32 = undefined,
    mapping: layout.Mapping = .reversed,
    /// The device's routing witness on the same rig: distinct positive data, two tables over one pool.
    route: struct {
        query: []const u16 = undefined,
        pages: layout.Pages = undefined,
        wrong: layout.Pages = undefined,
        pooled: []const u16 = undefined,
        pos: []const i32 = undefined,
        zero: []const i32 = undefined,
        correct: []f32 = undefined,
        redirected: []f32 = undefined,
        flat: []f32 = undefined,
        silent: []f32 = undefined,
    } = .{},
    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture, control: common.Control) !void {
        if (control != .production) return error.Qwen4ExistingKernelControl;
        const p = try layout.scatter(a, f.pooled, f.blocks, b.mapping);
        defer p.deinit(a);
        b.query = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(f.query), f.query.len * 2)));
        b.pages.pool = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(p.pool), p.pool.len * 2)));
        b.pages.table = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(p.table), p.table.len * 4)));
        b.pooled = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(f.pooled), f.pooled.len * 2)));
        const positions = try a.alloc(i32, f.rows);
        defer a.free(positions);
        @memset(positions, @intCast(f.blocks * 8 - 1));
        b.positions = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(positions), positions.len * 4)));
        b.plain = @alignCast(std.mem.bytesAsSlice(f32, try r.add(null, f.rows * f.blocks * 4)));
        // the witness's data, independent of the gate's fill: positive queries over a distinct positive value a row
        const queries = try a.alloc(u16, 4 * 128);
        defer a.free(queries);
        @memset(queries, ct.spec.toBf16(1));
        const distinct = try a.alloc(u16, f.blocks * 128);
        defer a.free(distinct);
        for (distinct, 0..) |*v, i| v.* = ct.spec.toBf16(@floatFromInt(1 + @mod(i / 128, 200)));
        const rt = try layout.scatter(a, distinct, f.blocks, .reversed);
        defer rt.deinit(a);
        const rw = try layout.scatter(a, distinct, f.blocks, .wrong);
        defer rw.deinit(a);
        b.route.query = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(queries), queries.len * 2)));
        b.route.pages.pool = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(rt.pool), rt.pool.len * 2)));
        b.route.pages.table = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(rt.table), rt.table.len * 4)));
        b.route.wrong.pool = b.route.pages.pool;
        b.route.wrong.table = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(rw.table), rw.table.len * 4)));
        b.route.pooled = @alignCast(std.mem.bytesAsSlice(u16, try r.add(std.mem.sliceAsBytes(distinct), distinct.len * 2)));
        // one row at the last position reads every page; position zero is past all work and stores nothing
        const full = [_]i32{@intCast(f.blocks * 8 - 1)};
        const empty = [_]i32{0};
        b.route.pos = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(&full), 4)));
        b.route.zero = @alignCast(std.mem.bytesAsSlice(i32, try r.add(std.mem.sliceAsBytes(&empty), 4)));
        for ([_]*[]f32{ &b.route.correct, &b.route.redirected, &b.route.flat, &b.route.silent }) |x| x.* = @alignCast(std.mem.bytesAsSlice(f32, try r.add(null, (f.blocks + 64) * 4)));
        // added last: the rig hands its last slot to the gates as the output
        b.output = @alignCast(std.mem.bytesAsSlice(f32, try r.add(null, f.rows * f.blocks * 4)));
    }
    pub fn launch(b: *@This(), _: *Rig, f: common.Fixture, _: u32) !void {
        for (0..f.rows) |row| {
            const q = b.query[row * 4 * 128 ..];
            paged(4, q, b.pages, b.positions[row..], b.output[row * f.blocks ..], f.blocks, 1);
            plain(4, q, b.pooled, b.positions[row..], b.plain[row * f.blocks ..], f.blocks, 1);
        }
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(b.output), std.mem.sliceAsBytes(b.plain))) return error.Qwen4PagedBytesDiffer;
        try b.witness(f);
    }
    /// The device's wrong-page witness: equal pages may read equal bytes, so only this page-distinct cell differs.
    fn witness(b: *@This(), f: common.Fixture) !void {
        for ([_][]f32{ b.route.correct, b.route.redirected, b.route.flat, b.route.silent }) |x| @memset(std.mem.sliceAsBytes(x), 0xff);
        // one row at the last position, every page read, so every page's score is stored exactly once
        paged(4, b.route.query, b.route.pages, b.route.pos, b.route.correct, f.blocks, 1);
        plain(4, b.route.query, b.route.pooled, b.route.pos, b.route.flat, f.blocks, 1);
        paged(4, b.route.query, b.route.wrong, b.route.pos, b.route.redirected, f.blocks, 1);
        // the same wrong table at position zero: the twin stores nothing there, so its poison stays unchanged
        paged(4, b.route.query, b.route.wrong, b.route.zero, b.route.silent, f.blocks, 1);
        // the correct map is still exactly the flat kernel on the same data, poison tails included
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(b.route.correct), std.mem.sliceAsBytes(b.route.flat))) return error.Qwen4RouteCorrectNotFlat;
        // a table naming the wrong page must change the stored scores: the twin really reads through the table
        if (std.mem.eql(u8, std.mem.sliceAsBytes(b.route.correct[0..f.blocks]), std.mem.sliceAsBytes(b.route.redirected[0..f.blocks]))) return error.Qwen4PagedWrongPagePassed;
        // the redirected first page holds the second page's own scores, byte for byte: written, then rerouted
        for (0..layout.per) |i| if (!std.mem.eql(u8, std.mem.sliceAsBytes(b.route.correct[layout.per + i ..][0..1]), std.mem.sliceAsBytes(b.route.redirected[i..][0..1]))) return error.Qwen4RouteRedirectNotRerouted;
        // the no-work cell stays poison under the wrong table: unchanged bytes cannot stand in for the difference
        for (b.route.silent) |v| if (@as(u32, @bitCast(v)) != 0xffffffff) return error.Qwen4RouteWroteWithoutWork;
    }
};

test "Qwen4 QSA scores: the CUDA paged twin passes the independent gates, byte-equal to fn_qsa_scores each launch" {
    const Case = common.Case(ct, Backend);
    const g = ct.gates;
    const old = g.quiet;
    g.quiet = true;
    defer g.quiet = old;
    var good: Case = .{ .a = a, .rig = .{}, .backend = .{} };
    defer good.deinit();
    for ([_]g.Gate{ .nonfinite, .repeat, .shapes, .sums }) |gate| try std.testing.expectEqual(g.Verdict.pass, try g.one(a, gate, good.kernel(), 0x367));
    // a page table that names the wrong page: the twin reads another page's rows, and the byte oracle stops it
    var wrong: Case = .{ .a = a, .rig = .{}, .backend = .{ .mapping = .wrong } };
    defer wrong.deinit();
    try std.testing.expectError(error.Qwen4PagedBytesDiffer, g.one(a, .shapes, wrong.kernel(), 0x367));
}

test "Qwen4 QSA scores: batched rows from one POS0 cross the early return and the last block alike in both kernels" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const m = arena.allocator();
    // rows from POS0 = blocks * 8 - rows: the first rows end at or before TOP (no store), the last at `blocks`
    for ([_][3]usize{ .{ 128, 129, 4 }, .{ 3, 129, 1 }, .{ 8, 513, 8 }, .{ 8, 513, 4 }, .{ 2, 4097, 4 } }) |shape| {
        const rows, const blocks, const h = shape;
        const f = try common.Fixture.make(m, rows, blocks, .random, 0x367 + rows);
        // a query of `h` heads a row: the first rows * h * 128 elements of a fixture with enough four-head rows
        const query = (try common.Fixture.make(m, (rows * h + 3) / 4, blocks, .random, 0x763 + rows)).query[0 .. rows * h * 128];
        const pos0 = [_]i32{@intCast(blocks * 8 - rows)};
        const tail = 64; // past the last row: untouched by either kernel
        const want = try m.alloc(f32, rows * blocks + tail);
        @memset(std.mem.sliceAsBytes(want), 0xff);
        plain(@intCast(h), query, f.pooled, &pos0, want, blocks, rows);
        var stored: usize = 0;
        var skipped: usize = 0;
        for (0..rows) |r| {
            const complete = (blocks * 8 - rows + r + 1) / layout.ratio;
            for (want[r * blocks ..][0..blocks], 0..) |v, b| {
                const untouched = @as(u32, @bitCast(v)) == 0xffffffff;
                try std.testing.expectEqual(complete <= top or b >= complete, untouched);
                stored += @intFromBool(!untouched);
                skipped += @intFromBool(untouched and complete <= top);
            }
        }
        try std.testing.expect(stored > 0);
        if ((blocks * 8 - rows + 1) / layout.ratio <= top) try std.testing.expect(skipped > 0);
        for (want[rows * blocks ..]) |v| try std.testing.expectEqual(@as(u32, 0xffffffff), @as(u32, @bitCast(v)));
        for ([_]layout.Mapping{ .contiguous, .reversed, .wrong }) |mapping| {
            const p = try layout.scatter(m, f.pooled, blocks, mapping);
            const got = try m.alloc(f32, want.len);
            @memset(std.mem.sliceAsBytes(got), 0xff);
            paged(@intCast(h), query, p, &pos0, got, blocks, rows);
            const same = std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            // the wrong table changes a row only where some stored score read the first page
            try std.testing.expectEqual(mapping != .wrong, same);
        }
        // the device's positive regression: identical stress rows read equal bytes through the wrong table
        const stress = try common.Fixture.make(m, rows, blocks, .stress, 0x367);
        const swant = try m.alloc(f32, rows * blocks + tail);
        @memset(std.mem.sliceAsBytes(swant), 0xff);
        plain(@intCast(h), query, stress.pooled, &pos0, swant, blocks, rows);
        const sp = try layout.scatter(m, stress.pooled, blocks, .wrong);
        const sgot = try m.alloc(f32, rows * blocks + tail);
        @memset(std.mem.sliceAsBytes(sgot), 0xff);
        paged(@intCast(h), query, sp, &pos0, sgot, blocks, rows);
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(swant), std.mem.sliceAsBytes(sgot)));
    }
}
