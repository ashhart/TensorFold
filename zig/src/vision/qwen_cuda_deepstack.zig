//! Qwen3-VL DeepStack merger weights, parameterized M-RoPE config parsing, and DeepStack execution helpers.
const std = @import("std");
const core = @import("core");

const vl = core.qwen_vl;
pub const max_taps = vl.Config.max_deepstack;
const merge = 2;
const grid_side = 48;

/// Device addresses for one DeepStack post-merge MLP.
pub const DeepMerger = struct {
    norm_w: u64 = 0,
    norm_b: u64 = 0,
    fc1_w: u64 = 0,
    fc1_b: u64 = 0,
    fc2_w: u64 = 0,
    fc2_b: u64 = 0,
};

pub const RopeParsed = struct {
    video: ?u32,
    section: [3]u32,
};

/// Parse `video_token_id` and `rope_parameters` (`mrope_interleaved = true` and `mrope_section` in `allowed`).
pub fn parseTextRope(gpa: std.mem.Allocator, config_json: []const u8, allowed: []const [3]i64) !RopeParsed {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch
        return error.UnsupportedQwenVision;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedQwenVision;
    const root = parsed.value.object;
    var video: ?u32 = null;
    if (root.get("video_token_id")) |v| {
        if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.UnsupportedQwenVision;
        video = @intCast(v.integer);
    }
    const tc = root.get("text_config");
    const text = if (tc != null and tc.? == .object) tc.?.object else root;
    const rope = text.get("rope_parameters") orelse text.get("rope_scaling") orelse return error.UnsupportedQwenVision;
    if (rope != .object) return error.UnsupportedQwenVision;
    const inter = rope.object.get("mrope_interleaved") orelse return error.UnsupportedQwenVision;
    const sec = rope.object.get("mrope_section") orelse return error.UnsupportedQwenVision;
    if (inter != .bool or !inter.bool or sec != .array or sec.array.items.len != 3) return error.UnsupportedQwenVision;
    for (allowed) |want| {
        var ok = true;
        for (sec.array.items, want) |x, w| {
            if (x != .integer or x.integer != w) {
                ok = false;
                break;
            }
        }
        if (ok) return .{
            .video = video,
            .section = .{ @intCast(want[0]), @intCast(want[1]), @intCast(want[2]) },
        };
    }
    return error.UnsupportedQwenVision;
}

fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

/// Aligned device bytes required for count DeepStack mergers.
pub fn weightBytes(merged: usize, out_hidden: usize, count: usize) usize {
    const one = 2 * aligned(merged * 2) +
        aligned(merged * merged * 2) + aligned(merged * 2) +
        aligned(out_hidden * merged * 2) + aligned(out_hidden * 2);
    return count * one;
}

/// Load `deepstack_merger_list.{0..count}` from `r` into `sink.deep_mergers[0..count]`.
pub fn loadMergers(r: anytype, gpa: std.mem.Allocator, sink: anytype, merged: usize, out_hidden: usize, count: usize) !void {
    for (sink.deep_mergers[0..count], 0..) |*dm, j| {
        var nb: [96]u8 = undefined;
        dm.norm_w = try r.get(sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.norm.weight", .{j}), &.{merged});
        dm.norm_b = try r.get(sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.norm.bias", .{j}), &.{merged});
        dm.fc1_w = try r.linear(gpa, sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.linear_fc1.weight", .{j}), .{ merged, merged });
        dm.fc1_b = try r.get(sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.linear_fc1.bias", .{j}), &.{merged});
        dm.fc2_w = try r.linear(gpa, sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.linear_fc2.weight", .{j}), .{ out_hidden, merged });
        dm.fc2_b = try r.get(sink, try std.fmt.bufPrint(&nb, "deepstack_merger_list.{d}.linear_fc2.bias", .{j}), &.{out_hidden});
    }
}

/// Run one DeepStack post-spatial-merge merger over `m4` merged rows of `x` into `out` [m4, out_hidden] bf16.
pub fn runMerger(
    t: anytype,
    mm: anytype,
    dm: DeepMerger,
    x: u64,
    h: u64,
    acc: u64,
    mid: u64,
    ws: u64,
    ws_len: usize,
    m4: usize,
    merged: usize,
    out_hidden: usize,
    eps: f32,
    out: u64,
) !void {
    try t.go(t.f.layernorm, m4, 1, 256, .{ x, dm.norm_w, dm.norm_b, h, @as(c_int, @intCast(merged)), eps });
    try mm.run(m4, merged, merged, h, dm.fc1_w, acc, ws, ws_len, t.s);
    try t.go(t.f.bias_gelu, m4, 1, 256, .{ acc, dm.fc1_b, mid, @as(c_int, @intCast(merged)), @as(c_int, 0) });
    try mm.run(m4, out_hidden, merged, mid, dm.fc2_w, acc, ws, ws_len, t.s);
    try t.go(t.f.bias_cast, m4, 1, 256, .{ acc, dm.fc2_b, out, @as(c_int, @intCast(out_hidden)) });
}

/// One image's patches in merge order: each one's (row, column) for the rotary and 4 bilinear taps into the 48x48 grid.
pub fn positions(g: anytype, hw: []i32, idx: []i32, wts: []f32) void {
    const bw = g.w / merge;
    const n = @as(usize, g.h) * g.w;
    for (0..n) |i| {
        const in_col: u32 = @intCast(i % merge);
        const in_row: u32 = @intCast((i / merge) % merge);
        const block_col: u32 = @intCast((i / (merge * merge)) % bw);
        const block_row: u32 = @intCast(i / (merge * merge * bw));
        const r = block_row * merge + in_row;
        const c = block_col * merge + in_col;
        hw[i * 2] = @intCast(r);
        hw[i * 2 + 1] = @intCast(c);
        const ht = taps(r, g.h);
        const wt = taps(c, g.w);
        for (0..2) |a| for (0..2) |b| {
            idx[i * 4 + a * 2 + b] = ht.i[a] * grid_side + wt.i[b];
            wts[i * 4 + a * 2 + b] = ht.w[a] * wt.w[b];
        };
    }
}

const Taps = struct { i: [2]i32, w: [2]f32 };

fn taps(index: u32, size: u32) Taps {
    const side_m1: f32 = grid_side - 1;
    const denom: f32 = @floatFromInt(@max(size, 2) - 1);
    const src = @as(f32, @floatFromInt(index)) * side_m1 / denom;
    const fl = @floor(src);
    var out: Taps = undefined;
    for (0..2) |o| {
        const raw: i32 = @as(i32, @intFromFloat(fl)) + @as(i32, @intCast(o));
        out.i[o] = std.math.clamp(raw, 0, grid_side - 1);
        const dist = @abs(src - fl - @as(f32, @floatFromInt(o)));
        out.w[o] = @max(1.0 - dist, 0.0);
    }
    return out;
}

test "bilinear taps match align_corners resampling at the ends and middle" {
    const a = taps(0, 10);
    try std.testing.expectEqual(@as(i32, 0), a.i[0]);
    try std.testing.expectEqual(@as(f32, 1), a.w[0]);
    const m = taps(5, 11);
    try std.testing.expectEqual(@as(i32, 23), m.i[0]);
    try std.testing.expectEqual(@as(i32, 24), m.i[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m.w[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m.w[1], 1e-6);
    const b = taps(9, 10);
    try std.testing.expectEqual(@as(i32, 47), b.i[0]);
    try std.testing.expectEqual(@as(f32, 1), b.w[0]);
}

test "DeepStack M-RoPE parser accepts [24, 20, 20] and [11, 11, 10] and rejects mismatched sections" {
    const a = std.testing.allocator;
    const qwen3_vl_json =
        \\{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[24,20,20]}},
        \\"video_token_id":151656}
    ;
    const got = try parseTextRope(a, qwen3_vl_json, &.{ .{ 11, 11, 10 }, .{ 24, 20, 20 } });
    try std.testing.expectEqual(@as(?u32, 151656), got.video);
    try std.testing.expectEqual([3]u32{ 24, 20, 20 }, got.section);
    try std.testing.expectError(error.UnsupportedQwenVision, parseTextRope(a, qwen3_vl_json, &.{.{ 11, 11, 10 }}));
    const qwen35_json =
        \\{"text_config":{"rope_scaling":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
        \\"video_token_id":151656}
    ;
    const got35 = try parseTextRope(a, qwen35_json, &.{ .{ 11, 11, 10 }, .{ 24, 20, 20 } });
    try std.testing.expectEqual([3]u32{ 11, 11, 10 }, got35.section);
    try std.testing.expectEqual(@as(usize, 0), weightBytes(4096, 2560, 0));
    try std.testing.expectEqual(@as(usize, 3) * weightBytes(4096, 2560, 1), weightBytes(4096, 2560, 3));
}
