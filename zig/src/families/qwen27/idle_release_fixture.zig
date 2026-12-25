//! Fake purgeable buffers and byte-exact snapshot test helpers.
const std = @import("std");
const release = @import("idle_release.zig");

pub const Marks = struct {
    volatile_calls: usize = 0,
    nonvolatile_calls: usize = 0,
    discard: bool = true, // whether the OS discards the contents while volatile (the fake zeroes them)
    discarded: bool = false,
};

pub const Fake = struct {
    pub const Buffer = struct {
        bytes: []u8,
        marks: *Marks,
        reported_length: ?usize = null,

        pub fn contents(self: Buffer) [*]u8 {
            return self.bytes.ptr;
        }
        pub fn length(self: Buffer) usize {
            return self.reported_length orelse self.bytes.len;
        }
        pub fn makeVolatile(self: Buffer) void {
            if (self.marks.discard) @memset(self.bytes, 0);
            self.marks.discarded = self.marks.discard;
            self.marks.volatile_calls += 1;
        }
        // as Metal's setPurgeableState: NonVolatile, whose previous state is Empty after a discard
        pub fn makeNonVolatile(self: Buffer) bool {
            self.marks.nonvolatile_calls += 1;
            defer self.marks.discarded = false;
            return self.marks.discarded;
        }
    };
};

pub const Host = release.Owner(Fake);

pub fn idle(owner: *Host, now: i96) void {
    if (owner.snapshotDue(now)) owner.writeSnapshot(now);
    owner.idle(now);
}

pub fn fill(bytes: []u8, seed: u64) void {
    var x = seed;
    for (bytes) |*byte| {
        x = x *% 6_364_136_223_846_793_005 +% 1;
        byte.* = @truncate(x >> 24);
    }
}

pub fn requestWork(bytes: []const u8) [256]u32 {
    var state: u64 = 0x9e3779b97f4a7c15;
    for (bytes) |byte| state = (state ^ byte) *% 1_099_511_628_211;
    var tokens: [256]u32 = undefined;
    for (&tokens) |*token| {
        state = state *% 6_364_136_223_846_793_005 +% 1_442_695_040_888_963_407;
        token.* = @truncate((state >> 16) % 4096);
    }
    return tokens;
}

pub fn tempRoot(tmp: *std.testing.TmpDir, a: std.mem.Allocator) ![:0]u8 {
    return tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
}
