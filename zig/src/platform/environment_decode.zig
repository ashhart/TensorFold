//! Decode registry storage; only the signed OOM kind interprets a stored number as i64 bits.
pub fn number(comptime T: type, n: u64) T {
    return switch (@typeInfo(T)) {
        .optional => |o| number(o.child, n),
        .bool => n != 0,
        .float => @floatCast(@as(f64, @bitCast(n))),
        else => @intCast(n),
    };
}

pub fn score(comptime T: type, n: u64) T {
    return switch (@typeInfo(T)) {
        .optional => |o| score(o.child, n),
        .bool => n != 0,
        .float => @floatFromInt(@as(i64, @bitCast(n))),
        else => @intCast(@as(i64, @bitCast(n))),
    };
}
