const std = @import("std");

pub const Validator = struct {
    bytes: [4]u8 = undefined,
    len: u3 = 0,
    need: u3 = 0,

    pub const Result = union(enum) { more, bad, complete: []const u8 };

    pub fn push(self: *Validator, b: u8) Result {
        if (self.len == 0) {
            self.need = std.unicode.utf8ByteSequenceLength(b) catch return .bad;
        } else if (b & 0xc0 != 0x80) return .bad;
        self.bytes[self.len] = b;
        self.len += 1;
        if (self.len != self.need) return .more;
        const word = self.bytes[0..self.len];
        if (!std.unicode.utf8ValidateSlice(word)) return .bad;
        self.len = 0;
        return .{ .complete = word };
    }
};
