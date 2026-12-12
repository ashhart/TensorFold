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
    }
}
