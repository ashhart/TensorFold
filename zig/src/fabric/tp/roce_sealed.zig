//! --encrypt-link's side of the RoCE proxy: the key, the wire region, sealing a send slot and opening the peer's.
const std = @import("std");
const builtin = @import("builtin");
const roce = @import("roce.zig");
const link_seal = @import("link_seal.zig");
const guard = @import("roce_guard.zig");
const Bootstrap = @import("bootstrap.zig").Bootstrap;
const auth = @import("sys").rank_auth;
const Roce = roce.Roce;

// All the NIC sees: flags [2][2 HCAs] and recv [2][cell] (the peer writes them), then send [2][cell] (read only).
const recv_off = 4096;

/// The wire region for plain slots of `slot` bytes.
pub fn wireLayout(slot: usize) guard.Layout {
    const cell = std.mem.alignForward(usize, link_seal.headLen(slot) + slot, 4096);
    const send = recv_off + 2 * cell;
    return .{ .send = send, .recv = recv_off, .flags = 0, .slot = cell, .len = send + 2 * cell };
}

/// The key for this start: each rank's fresh random half, over the sealed control link. A collective.
pub fn agreeKey(r: *Roce, b: *Bootstrap, slot: usize) !void {
    if (!b.secret.keyed) return error.Unsupported; // the halves would cross in cleartext
    if (link_seal.headLen(slot) + slot > guard.max_write) return error.WriteTooLarge;
    var mine = try auth.key.nonce();
    var blobs: [2][]const u8 = undefined;
    var buf: [2 * link_seal.half_len]u8 = undefined;
    defer std.crypto.secureZero(u8, &mine);
    defer std.crypto.secureZero(u8, &buf);
    const all = try b.allGather(&mine, &buf, &blobs);
    var halves: [2][link_seal.half_len]u8 = undefined;
    defer std.crypto.secureZero(u8, std.mem.asBytes(&halves));
    for (&halves, all[0..2]) |*h, blob| {
        if (blob.len != h.len) return error.Protocol;
        @memcpy(h, blob);
    }
    var keys = link_seal.derive(@intCast(r.me), &halves);
    defer std.crypto.secureZero(u8, std.mem.asBytes(&keys));
    const s = try std.heap.page_allocator.create(link_seal.Sealer);
    errdefer std.heap.page_allocator.destroy(s);
    try s.init(keys, slot, link_seal.default_helpers);
    r.seal = s;
}

pub fn close(r: *Roce) void {
    const s = r.seal orelse return;
    s.deinit();
    std.heap.page_allocator.destroy(s);
    r.seal = null;
}

/// The send slot's `padded` bytes sealed into the wire region; returns the bytes to post.
pub fn sealSlot(r: *Roce, s: *link_seal.Sealer, slot: u32, padded: u32) link_seal.Error!u32 {
    const lay = wireLayout(r.slot_bytes);
    const plain = r.region[roce.send_off + slot * r.slot_bytes ..][0..padded];
    return @intCast(try s.seal(plain, r.sealed[lay.send + slot * lay.slot ..][0..lay.slot]));
}

/// The peer's next slot once every stripe landed: opened into the GPU's receive slot, and only then its flags set.
pub fn receive(r: *Roce, s: *link_seal.Sealer) link_seal.Error!bool {
    const seq = r.rx_seq +% 1;
    const slot: usize = seq & 1;
    const hcas = r.wire.hcas();
    for (0..hcas) |h| if (flagAt(r.sealed, 0, slot, h).load(.acquire) != seq) return false;
    // the NIC's writes before its flag are read after it (libibverbs' barrier from a device)
    if (comptime builtin.cpu.arch == .aarch64) asm volatile ("dmb oshld" ::: .{ .memory = true });
    const lay = wireLayout(r.slot_bytes);
    const out = r.region[roce.send_off + 2 * r.slot_bytes + slot * r.slot_bytes ..][0..r.slot_bytes];
    _ = try s.open(r.sealed[lay.recv + slot * lay.slot ..][0..lay.slot], out);
    for (0..hcas) |h| flagAt(r.region, roce.flag_off, slot, h).store(seq, .release);
    r.rx_seq = seq;
    return true;
}

fn flagAt(region: []u8, base: usize, slot: usize, h: usize) *std.atomic.Value(u32) {
    return @ptrCast(@alignCast(region[base + (slot * 2 + h) * roce.flag_stride ..].ptr));
}
