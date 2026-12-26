//! Inkling 2's stream state on the Intel GPU: a pool of slots, a stream or a saved prompt each (see State).
const std = @import("std");
const shape_ = @import("xpu_state_shape.zig");
const snapshot = @import("xpu_snapshot.zig");

pub const Shape = shape_.Shape;
pub const max_slots = shape_.max_slots;
pub const convs = shape_.convs;
pub const conv_inputs = shape_.conv_inputs;
pub const walk = snapshot.walk;
pub const snapshotBytes = snapshot.bytes;

// The device check (tests/xpu/inkling2_state_check.zig) builds a Mini shape from these.
pub const config = @import("config.zig");
pub const plan = @import("plan.zig");
pub const fixtures = @import("config_test.zig");

/// A saved prompt: the slot that holds it and the position it was taken at.
pub const Snap = struct { slot: u32, at: u32 };

/// Dev: Context, Stream, Memory; alloc/addr/free as in xpu_weights.zig; copy, zero, sync on addresses.
pub fn State(comptime Dev: type) type {
    return struct {
        const Self = @This();
        pub const Place = struct { ctx: *const Dev.Context, stream: Dev.Stream };

        gpa: std.mem.Allocator,
        place: Place,
        shape: Shape,
        nslots: u32,
        mem: []Dev.Memory, // K and V of each visit, the four conv states, the log
        made: usize = 0,
        pos: [max_slots]u32 = @splat(0),
        used: [max_slots]bool = @splat(false),

        fn kIndex(v: u32) usize {
            return 2 * @as(usize, v);
        }

        fn convIndex(s: *const Self, kind: u32) usize {
            return 2 * @as(usize, s.shape.n) + kind;
        }

        fn logIndex(s: *const Self) usize {
            return s.convIndex(convs);
        }

        pub fn init(gpa: std.mem.Allocator, place: Place, shape: Shape, nslots: u32) !Self {
            if (nslots == 0 or nslots > max_slots) return error.Inkling2StateSlots;
            const mem = try gpa.alloc(Dev.Memory, 2 * @as(usize, shape.n) + convs + 1);
            var s: Self = .{ .gpa = gpa, .place = place, .shape = shape, .nslots = nslots, .mem = mem };
            // zeroing is queued below: a stream that does not drain may still write the buffers, so they are kept
            errdefer if (Dev.sync(place.ctx, place.stream)) |_| s.deinit() else |_| {};
            for (0..shape.n) |v| for (0..2) |side| try s.take(kIndex(@intCast(v)) + side, nslots * shape.ringBytes(@intCast(v)));
            for (0..convs) |kind| try s.take(s.convIndex(@intCast(kind)), @as(u64, nslots) * shape.n * conv_inputs * shape.convWidth(@intCast(kind)) * 2);
            try s.take(s.logIndex(), @as(u64, nslots) * shape.logBytes());
            for (0..convs) |kind| try Dev.zero(place.ctx, place.stream, s.convBase(@intCast(kind)), @as(u64, nslots) * shape.n * conv_inputs * shape.convWidth(@intCast(kind)) * 2);
            return s;
        }

        fn take(s: *Self, i: usize, bytes: u64) !void {
            s.mem[i] = try Dev.alloc(s.place.ctx, @intCast(bytes));
            s.made = i + 1;
        }

        /// The process may exit instead: device memory goes with it. Frees what was allocated.
        pub fn deinit(s: *Self) void {
            for (s.mem[0..s.made]) |*m| Dev.free(s.place.ctx, m);
            s.gpa.free(s.mem);
            s.* = undefined;
        }

        /// Device address of visit v's K (side 0) or V (side 1) ring of `slot`.
        pub fn ring(s: *const Self, v: u32, side: u1, slot: u32) u64 {
            return Dev.addr(s.mem[kIndex(v) + side]) + @as(u64, slot) * s.shape.ringBytes(v);
        }

        /// The whole buffer of conv `kind`: [visit][slot][3][width] bf16, as xpu_glue.zig's convKeep takes it.
        pub fn convBase(s: *const Self, kind: u32) u64 {
            return Dev.addr(s.mem[s.convIndex(kind)]);
        }

        /// Where visit v's conv `kind` of `slot` starts.
        pub fn conv(s: *const Self, kind: u32, v: u32, slot: u32) u64 {
            const bytes = @as(u64, conv_inputs) * s.shape.convWidth(kind) * 2;
            return s.convBase(kind) + (@as(u64, v) * s.nslots + slot) * bytes;
        }

        /// The conv log of every slot (xpu_glue.zig's logOffset addresses it over `nslots` slots).
        pub fn log(s: *const Self) u64 {
            return Dev.addr(s.mem[s.logIndex()]);
        }

        /// Bytes allocated: what `nslots` slots of this shape take.
        pub fn total(s: *const Self) u64 {
            return @as(u64, s.nslots) * s.shape.slotBytes();
        }

        /// A free slot at position 0 with its conv states zero, or null when every slot is taken.
        pub fn acquire(s: *Self) !?u32 {
            for (s.used[0..s.nslots], 0..) |*u, i| if (!u.*) {
                u.* = true;
                try s.reset(@intCast(i));
                return @intCast(i);
            };
            return null;
        }

        pub fn release(s: *Self, slot: u32) void {
            s.used[slot] = false;
        }

        /// Position 0 again: the conv states are zero (the rings need no clearing).
        pub fn reset(s: *Self, slot: u32) !void {
            if (slot >= s.nslots) return error.Inkling2StateSlots;
            s.pos[slot] = 0;
            for (0..convs) |kind| for (0..s.shape.n) |v| {
                const n = @as(u64, conv_inputs) * s.shape.convWidth(@intCast(kind)) * 2;
                try Dev.zero(s.place.ctx, s.place.stream, s.conv(@intCast(kind), @intCast(v), slot), n);
            };
        }

        const Copier = struct {
            s: *const Self,
            from: u32,
            to: u32,
            pieces: u32 = 0,

            pub fn piece(c: *@This(), p: snapshot.Piece) !void {
                const src = c.s.ring(p.visit, p.side, c.from) + p.offset;
                const dst = c.s.ring(p.visit, p.side, c.to) + p.offset;
                try Dev.copy(c.s.place.ctx, c.s.place.stream, dst, src, p.len);
                c.pieces += 1;
            }
        };

        /// Slot `from` at `at` onto `to`: each key head's kept rows, then the conv states; returns the copies.
        pub fn copyKept(s: *Self, from: u32, to: u32, at: u32) !u32 {
            if (from >= s.nslots or to >= s.nslots or from == to) return error.Inkling2StateSlots;
            var c: Copier = .{ .s = s, .from = from, .to = to };
            _ = try walk(&s.shape, at, &c);
            var n = c.pieces;
            for (0..convs) |kind| for (0..s.shape.n) |v| {
                const n_ = @as(u64, conv_inputs) * s.shape.convWidth(@intCast(kind)) * 2;
                try Dev.copy(s.place.ctx, s.place.stream, s.conv(@intCast(kind), @intCast(v), to), s.conv(@intCast(kind), @intCast(v), from), n_);
                n += 1;
            };
            s.pos[to] = at;
            return n;
        }

        /// The state of `slot`, which has just reached `at`, into a free slot.
        pub fn save(s: *Self, slot: u32, at: u32) !Snap {
            if (s.pos[slot] != at) return error.Inkling2StatePosition;
            const to = (try s.acquire()) orelse return error.Inkling2StateNoSlot;
            errdefer s.release(to);
            _ = try s.copyKept(slot, to, at);
            return .{ .slot = to, .at = at };
        }

        /// A saved prompt back onto `slot`.
        pub fn restore(s: *Self, sn: Snap, slot: u32) !void {
            _ = try s.copyKept(sn.slot, slot, sn.at);
        }

        pub fn drop(s: *Self, sn: Snap) void {
            s.release(sn.slot);
        }

        pub fn sync(s: *const Self) !void {
            try Dev.sync(s.place.ctx, s.place.stream);
        }
    };
}
