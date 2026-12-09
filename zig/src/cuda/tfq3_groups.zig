//! TFQ3 routed experts grouped by expert on the shared router's items: an item's weights decode once for its rows.
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const grouped = @import("grouped.zig");
const tfq3 = @import("tfq3.zig");

const Function = module.Function;
const Stream = stream_.Stream;

/// Rows an item of the wide form takes, and of the narrow form.
pub const wide_rows: usize = 16;
pub const narrow_rows: usize = 8;
/// Passes of at most this many rows keep the per-pair kernels, as the dense prompt tile does.
pub const max_per_pair_rows: usize = 16;

/// Rows an item takes: the wide form once a pass brings each expert 16 rows on average; a row's bytes match.
pub fn tile(routed: usize, experts: usize) usize {
    return if (routed >= experts * 16) wide_rows else narrow_rows;
}

/// Items a plan's buffer holds for `pairs` routed pairs, whichever form a route over it takes.
pub fn planItems(pairs: usize, experts: usize) usize {
    return (pairs + narrow_rows - 1) / narrow_rows + experts + 1;
}

/// A grouped kernel's dynamic shared bytes: two fp32 slices [rows][128] and each of `matrices` sums [rows][256][2].
pub fn sharedBytes(rows: usize, matrices: usize) u32 {
    return @intCast(rows * (2 * 128 * 4 + matrices * 256 * 8));
}

/// One pass: bf16 `x` rows, int32 `picks` (slots past `top_k` hold ids past the experts), `act` bf16/fp16 scratch.
pub const Pass = struct {
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    /// At least `top_k * inter` halves a row of a slice; a smaller buffer splits the pass.
    act: u64,
    act_elems: usize,
    ey: u64,
    out_slot_stride: u32,
    rows: usize,
    top_k: u32,
    lim: f32,
    act_mode: u32,
    out_f32: bool,
};

pub const Experts = struct {
    gu: [2]Function, // items of narrow_rows and of wide_rows
    down: [2]Function,

    pub fn resolve(k: *const tfq3.Kernels) !Experts {
        const e: Experts = .{
            .gu = .{ try k.mod_moe.function("tf_tfq3_moe_gu_swiglu_grouped8"), try k.mod_moe.function("tf_tfq3_moe_gu_swiglu_grouped16") },
            .down = .{ try k.mod_moe.function("tf_tfq3_moe_down_grouped8"), try k.mod_moe.function("tf_tfq3_moe_down_grouped16") },
        };
        try e.gu[1].allowDynamicShared(sharedBytes(wide_rows, 2));
        return e;
    }

    /// Each routed pair's row of `ey`, grouped by expert in `plan`'s buffers; skipped slots stay as they were.
    pub fn run(e: Experts, k: *const tfq3.Kernels, stream: Stream, router: grouped.Router, plan: grouped.Plan, l: tfq3.MoeLayer, p: Pass) !void {
        if (p.rows == 0 or p.top_k == 0 or p.pick_stride < p.top_k or l.has_tfq4 or l.dims % 128 != 0 or l.inter % 128 != 0 or p.x_stride < l.dims) return error.Tfq3Shape;
        const xrot = k.xrot orelse return error.Tfq3ScratchNotReserved;
        const cap: usize = @min(k.xrot_elems / l.dims, p.act_elems / (@as(usize, p.top_k) * l.inter));
        if (cap == 0) return error.Tfq3ScratchNotReserved;
        const out_elem: usize = if (p.out_f32) 4 else 2;
        var done: usize = 0;
        while (done < p.rows) {
            const take: usize = @min(p.rows - done, cap);
            const x_off = p.x + done * p.x_stride * 2;
            const picks_off = p.picks + done * @as(usize, p.pick_stride) * 4;
            const ey_off = p.ey + done * @as(usize, p.out_slot_stride) * l.dims * out_elem;
            {
                var a: launch_.Args = .{};
                a.add(x_off);
                a.add(xrot.ptr);
                a.add(l.dims);
                a.add(@as(u32, @intCast(p.x_stride)));
                try launch_.launch(k.fwht_x, .{ .grid = .{ .x = l.dims >> 7, .y = @intCast(take) }, .block = .{ .x = 32 } }, stream, &a);
            }
            const pairs = take * p.pick_stride;
            const rows_an_item = tile(take * p.top_k, l.experts);
            try router.route(stream, picks_off, pairs, l.experts, rows_an_item, plan);
            const form: usize = @intFromBool(rows_an_item == wide_rows);
            const items: u32 = @intCast(grouped.maxItems(pairs, l.experts, rows_an_item));
            {
                var a: launch_.Args = .{};
                for ([_]u64{ l.weights, l.scales, l.metas, l.tables, xrot.ptr, plan.items, plan.counts, plan.members, p.act }) |v| a.add(v);
                for ([_]u32{ l.dims, l.inter, p.top_k, p.pick_stride }) |v| a.add(v);
                a.add(p.lim);
                a.add(p.act_mode);
                try launch_.launch(e.gu[form], .{ .grid = .{ .x = l.inter / 128, .y = items }, .block = .{ .x = 256 }, .shared = sharedBytes(rows_an_item, 2) }, stream, &a);
            }
            {
                var a: launch_.Args = .{};
                for ([_]u64{ l.weights, l.scales, l.metas, l.tables, p.act, plan.items, plan.counts, plan.members, ey_off }) |v| a.add(v);
                for ([_]u32{ l.dims, l.inter, p.top_k, p.pick_stride, p.out_slot_stride }) |v| a.add(v);
                a.add(@as(u32, @intFromBool(p.out_f32)));
                try launch_.launch(e.down[form], .{ .grid = .{ .x = l.dims >> 7, .y = items }, .block = .{ .x = 256 }, .shared = sharedBytes(rows_an_item, 1) }, stream, &a);
            }
            done += take;
        }
    }
};

test "an item takes 16 rows once each expert has 16 on average, and the wide down tile fits without opting in" {
    const std = @import("std");
    try std.testing.expectEqual(narrow_rows, tile(819 * 10, 512));
    try std.testing.expectEqual(wide_rows, tile(820 * 10, 512));
    try std.testing.expectEqual(@as(u32, 81_920), sharedBytes(wide_rows, 2));
    try std.testing.expectEqual(@as(u32, 49_152), sharedBytes(wide_rows, 1));
}

test "a plan's item buffer holds the router's most at both item sizes, at every scratch size a pass can have" {
    const std = @import("std");
    var pairs: usize = 1;
    while (pairs <= 3072 * 11) : (pairs += 1) for ([_]usize{ narrow_rows, wide_rows }) |rows| try std.testing.expect(grouped.maxItems(pairs, 513, rows) <= planItems(pairs, 513));
}
