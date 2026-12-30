//! Opt-in Thor (sm_110) bit-exact speculative dead-row MoE masking: admission, horizon cap, and host oracle.
const std = @import("std");
const sys = @import("sys");

pub const flag = "TF_THOR_VL1_MASK";
pub const symbol: [:0]const u8 = "tf_thor_vl1_mask_picks";
pub const capability: u32 = 110;
pub const threads: u32 = 256;
pub const max_rows: usize = 1024;
pub const max_grid_x: u32 = std.math.maxInt(i32);
pub const max_tau: f32 = 0.99;

/// True only when TF_THOR_VL1_MASK=1 is opted in and device/geometry satisfy fail-closed bounds.
pub fn requested(cap: u32, rows: usize, top_k: usize, slots: usize) !bool {
    return try sys.environment.read(bool, flag, false) and admits(cap, rows, top_k, slots);
}

/// Admits only Jetson AGX Thor (sm_110) with bounded rows, c_int slots, and a representable grid.
pub fn admits(cap: u32, rows: usize, top_k: usize, slots: usize) bool {
    if (cap != capability or rows == 0 or rows > max_rows) return false;
    if (top_k == 0 or slots < top_k or slots > std.math.maxInt(i32)) return false;
    _ = std.math.mul(usize, rows, slots) catch return false;
    _ = gridBlocks(rows, top_k) catch return false;
    return true;
}

/// Grid X blocks for `rows * top_k` masked pick elements at 256 threads per CTA.
pub fn gridBlocks(rows: usize, top_k: usize) !u32 {
    if (rows == 0 or top_k == 0 or rows > max_rows or top_k > std.math.maxInt(i32)) {
        return error.InvalidShape;
    }
    const total = std.math.mul(usize, rows, top_k) catch return error.InvalidShape;
    const blocks = 1 + (total - 1) / threads;
    if (blocks > max_grid_x) return error.InvalidShape;
    return @intCast(blocks);
}

fn parseOneTau(raw: []const u8) f32 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) {
        return 0.0;
    }
    const v = std.fmt.parseFloat(f32, t) catch return 0.0;
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return @min(v, max_tau);
}

/// Parses scalar `"0.08"` or batch-tiered `"tau_small,tau_med,tau_large"` thresholds (`B<=8`, `9..32`, `>32`).
pub fn tauForBatch(raw: ?[]const u8, batch_lanes: usize) f32 {
    const s = raw orelse return 0.0;
    if (std.mem.indexOfScalar(u8, s, ',') == null) return parseOneTau(s);
    var it = std.mem.splitScalar(u8, s, ',');
    const t_small = parseOneTau(it.next() orelse "");
    const t_med = parseOneTau(it.next() orelse "");
    const t_large = parseOneTau(it.next() orelse "");
    if (batch_lanes <= 8) return t_small;
    if (batch_lanes <= 32) return t_med;
    return t_large;
}

/// Longest draft prefix `k_eff` whose cumulative confidence product stays at or above `tau`.
pub fn computeKCap(confs: []const f32, tau: f32) u32 {
    if (tau <= 0.0 or confs.len == 0) return @intCast(confs.len);
    var cum: f32 = 1.0;
    var k: u32 = 0;
    for (confs) |c| {
        const clamped = if (std.math.isFinite(c)) std.math.clamp(c, 0.0, 1.0) else 0.0;
        cum *= clamped;
        if (cum < tau) break;
        k += 1;
    }
    return k;
}

/// Bit-exact host oracle for `tf_thor_vl1_mask_picks`: dead rows zero `[0..top_k)`, leaving extra slots intact.
pub fn referenceMaskPicks(picks: []i32, wts: []f32, alive: []const u8, rows: usize, top_k: usize, slots: usize) !void {
    if (rows == 0 or rows > max_rows or top_k == 0 or slots < top_k) return error.InvalidShape;
    const total = std.math.mul(usize, rows, slots) catch return error.InvalidShape;
    if (picks.len < total or wts.len < total or alive.len < rows) return error.BufferTooSmall;
    for (0..rows) |r| {
        if (alive[r] == 0) {
            const base = r * slots;
            for (0..top_k) |k| {
                picks[base + k] = -1;
                wts[base + k] = 0.0;
            }
        }
    }
}

test "Thor VL1 mask: TF_THOR_VL1_MASK defaults OFF and admits only sm_110 within bounds" {
    const t = std.testing;
    _ = sys.env.unsetenv(flag);
    try t.expect(!try requested(capability, 40, 8, 9));
    try t.expect(admits(capability, 40, 8, 9));
    for ([_]u32{ 70, 80, 86, 89, 120, 121 }) |sm| try t.expect(!admits(sm, 40, 8, 9));
    try t.expect(!admits(capability, 0, 8, 9));
    try t.expect(!admits(capability, max_rows + 1, 8, 9));
    try t.expect(!admits(capability, 40, 0, 9));
    try t.expect(!admits(capability, 40, 10, 9));
    try t.expect(!admits(capability, 1, std.math.maxInt(usize), std.math.maxInt(usize)));
    try t.expect(!admits(capability, 1, 1, @as(usize, std.math.maxInt(i32)) + 1));
    try t.expect(!admits(capability, max_rows, 536_870_912, 536_870_912));
    try t.expect(admits(capability, max_rows, 536_870_911, std.math.maxInt(i32)));
    _ = sys.env.setenv(flag, "1", 1);
    defer _ = sys.env.unsetenv(flag);
    try t.expect(try requested(capability, 40, 8, 9));
    try t.expect(!try requested(120, 40, 8, 9));
}

test "Thor VL1 mask: gridBlocks uses overflow-free ceiling and rejects unrepresentable grids" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 1), try gridBlocks(1, 1));
    try t.expectEqual(@as(u32, 1), try gridBlocks(1, threads));
    try t.expectEqual(@as(u32, 2), try gridBlocks(1, threads + 1));
    try t.expectEqual(@as(u32, 8_388_608), try gridBlocks(1, std.math.maxInt(i32)));
    try t.expectEqual(@as(u32, 2_147_483_644), try gridBlocks(max_rows, 536_870_911));
    try t.expectError(error.InvalidShape, gridBlocks(0, 8));
    try t.expectError(error.InvalidShape, gridBlocks(8, 0));
    try t.expectError(error.InvalidShape, gridBlocks(max_rows + 1, 1));
    try t.expectError(error.InvalidShape, gridBlocks(1, @as(usize, std.math.maxInt(i32)) + 1));
    try t.expectError(error.InvalidShape, gridBlocks(1, std.math.maxInt(usize)));
    try t.expectError(error.InvalidShape, gridBlocks(std.math.maxInt(usize), 1));
    try t.expectError(error.InvalidShape, gridBlocks(max_rows, 536_870_912));
}

test "Thor VL1 mask: batch-tiered tau parser and cumulative confidence horizon cap" {
    const t = std.testing;
    try t.expectEqual(@as(f32, 0.0), tauForBatch(null, 8));
    try t.expectApproxEqAbs(@as(f32, 0.25), tauForBatch("0.25", 32), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.08), tauForBatch("0.08,0.10,0.12", 8), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.10), tauForBatch("0.08,0.10,0.12", 32), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.12), tauForBatch("0.08,0.10,0.12", 64), 1e-6);
    try t.expectEqual(@as(u32, 4), computeKCap(&.{ 0.9, 0.9, 0.9, 0.9 }, 0.25));
    try t.expectEqual(@as(u32, 2), computeKCap(&.{ 0.8, 0.5, 0.5, 0.9 }, 0.25));
    try t.expectEqual(@as(u32, 0), computeKCap(&.{ 0.1, 0.9 }, 0.25));
    try t.expectEqual(@as(u32, 0), computeKCap(&.{ std.math.nan(f32), 0.9 }, 0.25));
}

test "Thor VL1 mask: reference masks dead rows and preserves exceptional bit patterns on live and trailing slots" {
    const t = std.testing;
    const nan_live: f32 = @bitCast(@as(u32, 0x7fc1_2345));
    const nan_dead: f32 = @bitCast(@as(u32, 0x7fc2_3456));
    const nan_trail: f32 = @bitCast(@as(u32, 0x7fc3_4567));
    const pos_inf: f32 = std.math.inf(f32);
    const neg_inf: f32 = -std.math.inf(f32);
    const neg_zero: f32 = -0.0;
    var picks = [_]i32{ 1, 2, 3, 4, 99, 5, 6, 7, 8, 88 };
    var wts = [_]f32{ nan_live, pos_inf, neg_inf, neg_zero, nan_trail, nan_dead, pos_inf, neg_inf, neg_zero, neg_zero };
    const alive = [_]u8{ 1, 0 };
    try referenceMaskPicks(&picks, &wts, &alive, 2, 4, 5);
    try t.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 99, -1, -1, -1, -1, 88 }, &picks);
    const want_bits = [_]u32{
        0x7fc1_2345, @bitCast(pos_inf), @bitCast(neg_inf), @bitCast(neg_zero), 0x7fc3_4567,
        0,           0,                 0,                 0,                  @bitCast(neg_zero),
    };
    for (wts, want_bits) |got, want| try t.expectEqual(want, @as(u32, @bitCast(got)));
    try t.expectError(error.InvalidShape, referenceMaskPicks(&picks, &wts, &alive, 2, 6, 5));
    try t.expectError(error.BufferTooSmall, referenceMaskPicks(picks[0..6], &wts, &alive, 2, 4, 5));
}
