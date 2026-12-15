//! The idle residency hold's Metal side: a weight set's buffers leave and rejoin its own residency set, never moving.
const std = @import("std");

pub fn SetsFor(comptime Metal: type) type {
    return struct {
        const Self = @This();

        /// One weight set: its own residency set and its buffers. The engine owns both; this only adds and removes.
        pub const Set = struct {
            residency: Metal.ResidencySet,
            buffers: []const Metal.Buffer,
        };

        /// Adds every buffer, commits and asks for residency; true once the set holds exactly its buffers' bytes.
        pub fn resident(_: Self, s: Set) bool {
            for (s.buffers, 0..) |b, i| for (s.buffers[0..i]) |prior| {
                if (std.meta.eql(prior, b)) return false; // a buffer named twice: refused untouched
            };
            var bytes: u64 = 0;
            for (s.buffers) |b| {
                s.residency.add(b);
                bytes +|= b.length();
            }
            s.residency.commit();
            s.residency.requestResidency();
            return s.residency.count() == s.buffers.len and s.residency.allocatedSize() >= bytes; // false: maybe partly
        }

        /// Removes every buffer and commits: the buffers, their bytes and GPU addresses stay; only residency ends.
        pub fn release(_: Self, s: Set) bool {
            for (s.buffers) |b| s.residency.remove(b);
            s.residency.commit();
            return s.residency.count() == 0;
        }

        /// A fingerprint of every buffer's GPU address and length, in order: a live encoder's addresses never move.
        pub fn layout(_: Self, s: Set) u64 {
            var h = std.hash.Wyhash.init(0x1d1e);
            for (s.buffers) |b| {
                h.update(std.mem.asBytes(&b.gpuAddress()));
                h.update(std.mem.asBytes(&@as(u64, b.length())));
            }
            return h.final();
        }
    };
}
