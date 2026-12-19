//! Terminal reason reported by a stream.
pub const Reason = enum {
    none,
    stop,
    length,
    @"error",
    cancelled,
    pub fn name(r: Reason) []const u8 {
        return if (r == .none) "" else @tagName(r);
    }
};
