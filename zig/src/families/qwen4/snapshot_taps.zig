//! Opt-in DFlash2 rows in Qwen4 prompt snapshots: a restored stream's drafter re-reads the taps a cold pass made.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Positions a snapshot at `at` keeps: a drafter's whole reach before any later prompt end (`span` rows).
pub fn rows(at: usize, span: usize) usize {
    return @min(at, span);
}

/// Whether prompt rows [filled, end) reach a kept mark's drafter rows, so their taps must be kept.
pub fn nearMark(marks: []const u32, filled: usize, end: usize, span: usize) bool {
    if (span == 0) return false;
    for (marks) |m| if (m > filled and @as(usize, m) -| span < end) return true;
    return false;
}

/// A drafted snapshot's key: the model's key, the drafter's identity and the tap ring's manifest; none match another.
pub fn key(model: [32]u8, drafter: [32]u8, manifest: [32]u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update("qwen4-dflash2-snapshot-v1\x00");
    h.update(&model);
    h.update(&drafter);
    h.update(&manifest);
    return h.finalResult();
}

/// The drafter's geometry and its checkpoint bytes, hashed: another draft or config never shares a key.
pub fn identity(config: anytype, weights: []const u8) [32]u8 {
    var h = Sha256.init(.{});
    h.update("qwen4-dflash2-drafter-v1\x00");
    const shape = [_]u64{ config.span(), config.block, config.layers, config.hidden };
    for (shape) |v| word(&h, v);
    for ([_]u64{ config.kvWidth(), config.tapWidth() }) |v| word(&h, v);
    for (config.tapIds()) |tap| word(&h, tap);
    word(&h, weights.len);
    h.update(weights);
    return h.finalResult();
}

fn word(h: *Sha256, v: u64) void {
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
}

/// TF_QWEN4_DFLASH_SNAPSHOT, read once at startup on Metal; other backends and the unset default keep it off.
pub fn configure(comptime kind: anytype, adapter: anytype, config: anytype, weights: []const u8) !void {
    if (comptime kind != .metal) return;
    if (try @import("sys").environment.read(bool, "TF_QWEN4_DFLASH_SNAPSHOT", false)) enable(adapter, config, weights);
}

/// TF_QWEN4_DFLASH_SNAPSHOT=1: snapshots keep the drafter's rows and their key binds the drafter and the ring.
pub fn enable(adapter: anytype, config: anytype, weights: []const u8) void {
    const span: usize = config.span();
    const R = @TypeOf(adapter.*).SnapRows;
    adapter.snap_span = span;
    adapter.key = key(adapter.key, identity(config, weights), R.manifest(adapter.e, span, config.tapIds()));
}

pub fn Rows(comptime E: type) type {
    const B = E.Storage;
    const Taps = @import("snapshot.zig").Snapshot(B).Taps;
    return struct {
        /// Bytes the rows a snapshot at `at` keeps charge: their device buffer and its metadata; 0 when off (`span` 0).
        pub fn bytes(e: *const E, at: usize, span: usize) !u64 {
            if (span == 0) return 0;
            const device = try B.allocationBytes(try std.math.mul(usize, rows(at, span), E.tapRowBytes(e.tap_count, e.c.hidden)));
            return std.math.add(u64, device, @sizeOf(?Taps));
        }
        /// The ring the rows return to: backend, span, ring rows, row width and the tapped layers.
        pub fn manifest(e: *const E, span: usize, taps: []const u32) [32]u8 {
            var h = Sha256.init(.{});
            h.update("qwen4-dflash2-taps-v1\x00");
            h.update(@tagName(E.Gpu.kind));
            for ([_]u64{ span, e.featureRows(), e.c.hidden, taps.len }) |v| word(&h, v);
            for (taps) |tap| word(&h, tap);
            return h.finalResult();
        }
        fn kept(e: *const E) bool {
            return e.features and e.tap_count > 0 and !e.tap_readout;
        }
        /// Refused, before any device work, unless rows [at - n, at) all came from forwards that kept their taps.
        pub fn check(e: *const E, slot: *const E.Slot, valid_from: usize, at: usize, span: usize) !void {
            const n = rows(at, span);
            if (!kept(e) or n == 0 or at - n < valid_from) return error.Qwen4SnapshotTaps;
            _ = e.featureRow(slot, at - n) catch return error.Qwen4SnapshotTaps;
            _ = e.featureRow(slot, at - 1) catch return error.Qwen4SnapshotTaps;
        }
        /// The rows' buffer, owned and charged by `snap` from here on; no copy is queued yet.
        pub fn reserve(e: *E, at: usize, span: usize, snap: anytype) !void {
            if (snap.taps != null) return error.Qwen4SnapshotTaps;
            const n = rows(at, span);
            const charged = try bytes(e, at, span);
            snap.taps = .{ .buffer = try e.backend.allocate(n * e.featureRowBytes()), .first = at - n, .rows = n };
            snap.charged += charged;
        }
        pub fn fill(e: *E, slot: *const E.Slot, snap: anytype) !void {
            const x = snap.taps orelse return error.Qwen4SnapshotTaps;
            try e.copyTaps(slot, x.first, x.rows, x.buffer, 0);
        }
        /// Checks before any copy: a refused restore leaves the slot as leased.
        pub fn admit(e: *const E, slot: *const E.Slot, taps: ?Taps, at: usize) !Taps {
            const x = taps orelse return error.Qwen4SnapshotTaps;
            if (!kept(e) or slot.rows == null or x.rows == 0) return error.Qwen4SnapshotTaps;
            if (x.first + x.rows != at or x.rows > e.featureRows()) return error.Qwen4SnapshotTaps;
            return x;
        }
        /// The kept rows back into the slot's ring at their positions, as the forwards that made them left them.
        pub fn restore(e: *E, slot: *E.Slot, x: Taps, at: usize) !void {
            const ring = e.featureRows();
            const row = e.c.hidden * 2;
            for (0..x.rows) |i| for (0..e.tap_count) |k| {
                const to = k * ring * row + ((x.first + i) % ring) * row;
                try e.backend.copy(slot.rows.?, to, x.buffer, (i * e.tap_count + k) * row, row);
            };
            slot.rows_end = at;
        }
    };
}
