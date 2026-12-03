//! Inkling 2's device memory counted before the first allocation: a load that cannot fit is refused by name.
const std = @import("std");
const ink = @import("inkling2.zig");
const kink2 = @import("kernels_inkling2.zig");
const os = @import("os.zig");

/// What the load is short of: the bytes it counts, the device-local heap less the reserve, the driver's free bytes.
pub const Shortfall = struct { need: u64, heap: u64, reserve: u64, free: ?u64 = null };

/// The device-local bytes left to the driver and the desktop (VULKAN_TF_VRAM_RESERVE_MIB, default 1024; 0: none).
pub fn reserveBytes() u64 {
    const raw = os.getEnv("VULKAN_TF_VRAM_RESERVE_MIB") orelse return 1024 << 20;
    const mib = std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10) catch return 1024 << 20;
    return mib << 20;
}

/// The prefill scratch the load always makes at `rows` rows a chunk (the pipelines' optional buffers left out).
pub fn scratchBytes(rows: usize) u64 {
    const h: usize = ink.HIDDEN_SIZE;
    const kv: usize = ink.KV_DIM;
    const qd: usize = ink.Q_DIM;
    var n: usize = 5 * rows * h * 4 + rows * 4 * h * 4; // p, partial, prelude, both banks; blocks
    n += kink2.LOOP_MSG_COUNT * rows * 2 * 4 + 3 * rows * (2 * h) * 4 + 3 * rows * ink.GATE_RANK * 4 + 2 * 3 * rows * h * 4;
    n += rows * ink.QGRS_STRIDE * 4 + 2 * rows * kv * 4 + 2 * rows * kv * 4 + 2 * rows * ink.DYN_CONV_DIM * 4;
    n += rows * qd * 2 + rows * ink.REL_DIM * 2 + rows * qd * 4 + rows * h * 4;
    n += @as(usize, ink.ATTN_SPLIT_MAX_ROWS) * ink.NUM_HEADS * ink.ATTN_MAX_SPLITS * kink2.ATTN_SPLIT_STRIDE * 4;
    n += rows * ink.NUM_EXPERTS * 4 + 2 * rows * ink.TOP_K * 4 + rows * ink.TOP_K * ink.FFN_INTERMEDIATE * 4;
    // x_f16_buf (three align256 strides of 2H halves, inkling2.zig initEx), argmax vals and idxs, conv_hist
    n += 3 * align256(rows * (2 * h) * 2) + 2 * rows * kink2.ARGMAX_STAGE0_GROUPS * 4 + ink.NUM_VISITS * ink.CONV_VISIT_STRIDE;
    return n;
}

/// The KV the load makes: each local visit at `local_ring` rows, each global one at `global_ring` (none when paged).
pub fn kvBytes(local_ring: u32, global_ring: u32, paged: bool) u64 {
    var n: u64 = 0;
    for (0..ink.NUM_VISITS) |vi| {
        const global = ink.visitSchedule(vi).is_global;
        if (global and paged) continue;
        const ring: usize = if (global) global_ring else local_ring;
        n += 2 * align256(@as(usize, ink.NUM_KV_HEADS) * ring * ink.HEAD_DIM * 2);
    }
    return n;
}

/// The scratch and KV a load at `max_context` (0: 8192) and `rows` a prefill chunk makes beside its weights.
pub fn extraFor(max_context: u32, rows: u32) u64 {
    const eff: u32 = if (max_context == 0) 8192 else max_context;
    const paged = if (os.getEnv("VULKAN_TF_INK2_PAGED_KV")) |v| std.mem.eql(u8, v, "1") else false;
    return scratchBytes(rows) + kvBytes(@min(eff, ink.SWA_WINDOW + rows), @min(eff, ink.INITIAL_GLOBAL_RING), paged);
}

/// VramShortfall, named on stderr, when the packed weights (`specs`) and `extra` do not fit (check's room).
pub fn refuse(specs: anytype, extra: u64, heap: u64, free: ?u64, tfq3: bool) error{VramShortfall}!void {
    var need: u64 = extra;
    for (specs) |s| need += s.byte_len;
    const s = check(need, heap, reserveBytes(), free) orelse return;
    var buf: [512]u8 = undefined;
    std.debug.print("vulkan_tf: {s}\n", .{message(&buf, s, if (tfq3) "TFQ3" else "QK4")});
    return error.VramShortfall;
}

/// The last warm pack cache slab that could not be placed in device memory (0: none since the loader cleared it).
pub var unplaced_bytes: usize = 0;

/// A warm pack cache slab of `bytes` the device could not place: noted for the loader, the cache dropped.
pub fn unplaced(cache: anytype, bytes: usize) ?@typeInfo(@TypeOf(cache)).pointer.child {
    unplaced_bytes = bytes;
    cache.deinit();
    return null;
}

/// Null when `need` fits the heap less the reserve and the driver's `free` bytes (whichever are known); else why not.
pub fn check(need: u64, heap: u64, reserve: u64, free: ?u64) ?Shortfall {
    var room: ?u64 = if (heap == 0) null else heap -| reserve;
    if (free) |f| room = if (room) |r| @min(r, f) else f;
    if (need <= room orelse return null) return null;
    return .{ .need = need, .heap = heap, .reserve = reserve, .free = free };
}

/// The refusal: what the load needs against what the device holds, and the settings that change either.
pub fn message(buf: []u8, s: Shortfall, format: []const u8) []const u8 {
    const gib = struct {
        fn of(n: u64) f64 {
            return @as(f64, @floatFromInt(n)) / (1 << 30);
        }
    }.of;
    if (s.free) |f| return std.fmt.bufPrint(buf, "Inkling 2 {s} needs {d:.2} GiB of device-local memory (weights, prefill scratch and KV), but the driver reports {d:.2} GiB free of the device's {d:.2} GiB ({d:.2} GiB left to the driver by VULKAN_TF_VRAM_RESERVE_MIB); use TFQ3 weights or a smaller --max-context", .{ format, gib(s.need), gib(f), gib(s.heap), gib(s.reserve) }) catch "Inkling 2 does not fit this device's free memory";
    return std.fmt.bufPrint(buf, "Inkling 2 {s} needs {d:.2} GiB of device-local memory (weights, prefill scratch and KV), but the device has {d:.2} GiB, {d:.2} GiB of it left to the driver (VULKAN_TF_VRAM_RESERVE_MIB); use TFQ3 weights or a smaller --max-context", .{ format, gib(s.need), gib(s.heap), gib(s.reserve) }) catch "Inkling 2 does not fit this device's memory";
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

test "a load past the heap less the reserve is refused, and one within it is not" {
    try std.testing.expect(check(10 << 30, 16 << 30, 1 << 30, null) == null);
    try std.testing.expect(check(15 << 30, 16 << 30, 1 << 30, null) == null); // exactly the room left
    const s = check((15 << 30) + 1, 16 << 30, 1 << 30, null).?;
    try std.testing.expectEqual(@as(u64, (15 << 30) + 1), s.need);
    try std.testing.expect(check(15 << 30, 0, 1 << 30, null) == null); // no heap size known: nothing to compare
    var buf: [512]u8 = undefined;
    const text = message(&buf, s, "QK4");
    try std.testing.expect(std.mem.indexOf(u8, text, "needs 15.00 GiB") != null); // 1 byte past 15 GiB
    try std.testing.expect(std.mem.indexOf(u8, text, "has 16.00 GiB") != null);
}

test "Inkling 2's QK4 pack does not fit a 15.92 GiB card at the default context, and its TFQ3 pack does" {
    const heap: u64 = 16304 << 20; // an RX 9070 XT's device-local heap
    const extra = extraFor(8192, ink.MAX_PREFILL_CHUNK);
    var need: [2]u64 = .{ extra, extra };
    for ([_]bool{ false, true }, &need) |tfq3, *n| for (ink.buildPackSpecs(ink.DEFAULT_VOCAB, tfq3)) |s| {
        n.* += s.byte_len;
    };
    try std.testing.expect(check(need[0], heap, 1 << 30, null) != null);
    try std.testing.expect(check(need[1], heap, 1 << 30, null) == null);
    try std.testing.expectError(error.VramShortfall, refuse(&ink.buildPackSpecs(ink.DEFAULT_VOCAB, false), extra, heap, null, false));
    try refuse(&ink.buildPackSpecs(ink.DEFAULT_VOCAB, true), extra, heap, null, true);
    std.debug.print("QK4 {d} MiB, TFQ3 {d} MiB, scratch+KV {d} MiB\n", .{ need[0] >> 20, need[1] >> 20, extra >> 20 });
}

test "the scratch count is initEx's always-made buffers in allocation order, x_f16's three strides included" {
    const rows: usize = ink.MAX_PREFILL_CHUNK;
    const h: usize = ink.HIDDEN_SIZE;
    const kv: usize = ink.KV_DIM;
    const qd: usize = ink.Q_DIM;
    const x_f16 = 3 * align256(rows * (2 * h) * 2); // the term a review read as unmatched: x_f16_buf
    const sizes = [_]usize{
        rows * h * 4, // p
        rows * h * 4, // partial
        rows * h * 4, // prelude
        rows * h * 4, // bank0
        rows * h * 4, // bank1
        rows * 4 * h * 4, // blocks
        kink2.LOOP_MSG_COUNT * rows * 2 * 4, // msg_weights
        3 * rows * (2 * h) * 4, // hm_norm
        3 * rows * ink.GATE_RANK * 4, // zeta
        3 * rows * h * 4, // ar
        3 * rows * h * 4, // norm
        rows * ink.QGRS_STRIDE * 4, // qgrs
        2 * rows * kv * 4, // kv_raw
        rows * kv * 4, // k_conv
        rows * kv * 4, // v_conv
        rows * ink.DYN_CONV_DIM * 4, // k_dyn_proj
        rows * ink.DYN_CONV_DIM * 4, // v_dyn_proj
        rows * qd * 2, // q_f16
        rows * ink.REL_DIM * 2, // r_f16
        // attn_split
        @as(usize, ink.ATTN_SPLIT_MAX_ROWS) * ink.NUM_HEADS * ink.ATTN_MAX_SPLITS * kink2.ATTN_SPLIT_STRIDE * 4,
        rows * qd * 4, // attn_out
        rows * h * 4, // attn_dense
        rows * ink.NUM_EXPERTS * 4, // router_logits
        rows * ink.TOP_K * 4, // route_ids
        rows * ink.TOP_K * 4, // route_weights
        rows * ink.TOP_K * ink.FFN_INTERMEDIATE * 4, // moe_act
        x_f16, // x_f16
        rows * kink2.ARGMAX_STAGE0_GROUPS * 4, // argmax_vals
        rows * kink2.ARGMAX_STAGE0_GROUPS * 4, // argmax_idxs
        ink.NUM_VISITS * ink.CONV_VISIT_STRIDE, // conv_hist
    };
    var sum: u64 = 0;
    for (sizes) |n| sum += n;
    try std.testing.expectEqual(sum, scratchBytes(rows));
    try std.testing.expect(x_f16 > 50 << 20); // left out, the pre-flight would undercount by this much
}

test "a warm pack cache slab the device cannot place is noted for the loader and the cache dropped" {
    const Cache = struct {
        dropped: bool = false,
        fn deinit(c: *@This()) void {
            c.dropped = true;
        }
    };
    var cache: Cache = .{};
    unplaced_bytes = 0;
    try std.testing.expect(unplaced(&cache, 1 << 30) == null);
    try std.testing.expect(cache.dropped);
    try std.testing.expectEqual(@as(usize, 1 << 30), unplaced_bytes);
    unplaced_bytes = 0;
}

test "the driver's free bytes bound the room when it reports them, and the heap less the reserve still does" {
    try std.testing.expect(check(10 << 30, 16 << 30, 1 << 30, 12 << 30) == null); // fits both
    const s = check(10 << 30, 16 << 30, 1 << 30, 9 << 30).?; // within the heap less the reserve, not the free
    try std.testing.expectEqual(@as(?u64, 9 << 30), s.free);
    var buf: [512]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, message(&buf, s, "QK4"), "driver reports 9.00 GiB free") != null);
    try std.testing.expect(check(15 << 30, 16 << 30, 1 << 30, 20 << 30) == null); // more free than the heap: heap rules
    try std.testing.expect(check((15 << 30) + 1, 16 << 30, 1 << 30, 20 << 30) != null);
    try std.testing.expect(check(10 << 30, 0, 1 << 30, 9 << 30) != null); // no heap size: the driver figure alone
}
