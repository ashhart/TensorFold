//! Opt-in register-lean routed EXL3 slots for DeepSeek V4.1 on Apple10+ (TF_DSV41_EXL3_REGLEAN): choice and audit.
const std = @import("std");
const dispatch = @import("exl3_proj").exl3_fast.dispatch;

/// Whether the lean slot kernels load: asked for, on an Apple10 (M5) or newer GPU; unasked never reads the device.
pub fn chosen(asked: bool, device: anytype) bool {
    if (!asked) return false;
    return dispatch.isApple10OrNewer(std.mem.span(device.name()), device.generation());
}

/// A slot pass's specialization: matrices at once, rows at once, and whether it holds the 16-entry map table.
pub const Pass = struct { nw: u32, rp: u32, maps: bool };

/// The default kernels' widest passes (tf_dsv41_x3_up / _down at 4 rows) and the lean kernels' (2 rows, no table).
pub const default_up: Pass = .{ .nw = 2, .rp = 4, .maps = true };
pub const default_down: Pass = .{ .nw = 1, .rp = 4, .maps = true };
pub const lean_up: Pass = .{ .nw = 2, .rp = 2, .maps = false };
pub const lean_down: Pass = .{ .nw = 1, .rp = 2, .maps = false };

/// 32-bit words of the arrays a pass declares live across its K loop: a floor under its registers, not a count of them.
pub fn heldWords(p: Pass) u32 {
    const sums = 3 * p.nw * p.rp;
    const pointers = 2 * p.nw + 2 * p.nw + 2 * p.nw;
    const per_matrix = p.nw + if (p.maps) 16 * p.nw else p.nw;
    return sums + pointers + per_matrix + p.rp;
}

test "dsv41 exl3 reglean: the lean passes hold under half the default's widest pass" {
    try std.testing.expectEqual(@as(u32, 74), heldWords(default_up));
    try std.testing.expectEqual(@as(u32, 39), heldWords(default_down));
    try std.testing.expectEqual(@as(u32, 30), heldWords(lean_up));
    try std.testing.expectEqual(@as(u32, 16), heldWords(lean_down));
    try std.testing.expect(2 * heldWords(lean_up) < heldWords(default_up));
}

/// A device that names itself and counts the times it was asked.
const Fake = struct {
    label: [*:0]const u8,
    gen: u32,
    asked: *u32,

    pub fn name(f: Fake) [*:0]const u8 {
        f.asked.* += 1;
        return f.label;
    }

    pub fn generation(f: Fake) u32 {
        f.asked.* += 1;
        return f.gen;
    }
};

test "dsv41 exl3 reglean: asked for and Apple10+ only, and unasked never reads the device" {
    var n: u32 = 0;
    try std.testing.expect(!chosen(false, Fake{ .label = "Apple M5 Max", .gen = 17, .asked = &n }));
    try std.testing.expectEqual(@as(u32, 0), n);
    try std.testing.expect(chosen(true, Fake{ .label = "Apple M5 Max", .gen = 17, .asked = &n }));
    try std.testing.expect(n > 0);
    try std.testing.expect(chosen(true, Fake{ .label = "Apple M6 Pro", .gen = 0, .asked = &n }));
    try std.testing.expect(chosen(true, Fake{ .label = "", .gen = 18, .asked = &n }));
    try std.testing.expect(!chosen(true, Fake{ .label = "Apple M4 Max", .gen = 16, .asked = &n }));
    try std.testing.expect(!chosen(true, Fake{ .label = "Apple M3 Ultra", .gen = 0, .asked = &n }));
    try std.testing.expect(!chosen(true, Fake{ .label = "Apple M1", .gen = 0, .asked = &n }));
    try std.testing.expect(!chosen(true, Fake{ .label = "", .gen = 0, .asked = &n }));
}
