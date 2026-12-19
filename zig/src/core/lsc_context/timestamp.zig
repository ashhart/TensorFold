//! Frozen per-session UTC timestamp binding and deterministic strftime formatting for prefix-cache stability.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const TimestampError = error{
    TimestampOutOfRange,
    UnsupportedFormatSpecifier,
    BufferTooSmall,
    OutOfMemory,
};

const min_epoch_sec: i64 = -62135596800;
const max_epoch_sec: i64 = 253402300799;

const short_weekdays = [_][]const u8{ "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" };
const full_weekdays = [_][]const u8{
    "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
};
const short_months = [_][]const u8{
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
};
const full_months = [_][]const u8{
    "January", "February", "March",     "April",   "May",      "June",
    "July",    "August",   "September", "October", "November", "December",
};
const days_before_month = [_]u16{ 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334 };

fn isLeapYear(year: u16) bool {
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0);
}

/// Immutable UTC calendar breakdown bound once per session so strftime_now never calls the live wall clock.
pub const FrozenTimestamp = struct {
    epoch_sec: i64,
    year: u16,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    weekday: u8,
    yearday: u16,

    /// Converts Unix epoch seconds in [0001-01-01T00:00:00Z, 9999-12-31T23:59:59Z] via integer calendar math.
    pub fn fromUnixSeconds(epoch_sec: i64) TimestampError!FrozenTimestamp {
        if (epoch_sec < min_epoch_sec or epoch_sec > max_epoch_sec) return error.TimestampOutOfRange;
        const days = @divFloor(epoch_sec, 86400);
        const sod: u32 = @intCast(@mod(epoch_sec, 86400));
        const hour: u8 = @intCast(sod / 3600);
        const minute: u8 = @intCast((sod % 3600) / 60);
        const second: u8 = @intCast(sod % 60);

        const z = days + 719468;
        const era = @divFloor(z, 146097);
        const doe: u64 = @intCast(z - era * 146097);
        const yoe: u64 = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        const y_raw: i64 = @as(i64, @intCast(yoe)) + era * 400;
        const doy_mar: u64 = doe - (365 * yoe + yoe / 4 - yoe / 100);
        const mp: u64 = (5 * doy_mar + 2) / 153;
        const day: u8 = @intCast(doy_mar - (153 * mp + 2) / 5 + 1);
        const month: u8 = @intCast(if (mp < 10) mp + 3 else mp - 9);
        const year: u16 = @intCast(y_raw + @as(i64, @intFromBool(month <= 2)));
        const weekday: u8 = @intCast(@mod(days + 4, 7));
        const leap_add: u16 = if (month > 2 and isLeapYear(year)) 1 else 0;
        const yearday: u16 = days_before_month[month - 1] + leap_add + day;

        return .{
            .epoch_sec = epoch_sec,
            .year = year,
            .month = month,
            .day = day,
            .hour = hour,
            .minute = minute,
            .second = second,
            .weekday = weekday,
            .yearday = yearday,
        };
    }

    pub fn iso8601Buf(self: FrozenTimestamp, buf: *[20]u8) []const u8 {
        return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
            self.year, self.month, self.day, self.hour, self.minute, self.second,
        }) catch unreachable;
    }

    /// Formats standard UTC strftime directives into `dst` without heap allocation or wall-clock calls.
    pub fn formatStrftimeBuf(self: FrozenTimestamp, fmt: []const u8, dst: []u8) TimestampError![]const u8 {
        var used: usize = 0;
        const Sink = struct {
            buf: []u8,
            pos: *usize,
            fn writeByte(s: @This(), b: u8) TimestampError!void {
                if (s.pos.* >= s.buf.len) return error.BufferTooSmall;
                s.buf[s.pos.*] = b;
                s.pos.* += 1;
            }
            fn writeSlice(s: @This(), slice: []const u8) TimestampError!void {
                if (slice.len > s.buf.len - s.pos.*) return error.BufferTooSmall;
                @memcpy(s.buf[s.pos.*..][0..slice.len], slice);
                s.pos.* += slice.len;
            }
        };
        try self.formatInto(fmt, Sink{ .buf = dst, .pos = &used });
        return dst[0..used];
    }

    /// Formats standard UTC strftime directives deterministically without locale or live wall-clock calls.
    pub fn formatStrftime(self: FrozenTimestamp, allocator: Allocator, fmt: []const u8) TimestampError![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        const Sink = struct {
            alloc: Allocator,
            list: *std.ArrayList(u8),
            fn writeByte(s: @This(), b: u8) TimestampError!void {
                try s.list.append(s.alloc, b);
            }
            fn writeSlice(s: @This(), slice: []const u8) TimestampError!void {
                try s.list.appendSlice(s.alloc, slice);
            }
        };
        try self.formatInto(fmt, Sink{ .alloc = allocator, .list = &out });
        return out.toOwnedSlice(allocator);
    }

    fn formatInto(self: FrozenTimestamp, fmt: []const u8, sink: anytype) TimestampError!void {
        var i: usize = 0;
        while (i < fmt.len) {
            if (fmt[i] != '%') {
                try sink.writeByte(fmt[i]);
                i += 1;
                continue;
            }
            if (i + 1 >= fmt.len) return error.UnsupportedFormatSpecifier;
            const spec = fmt[i + 1];
            i += 2;
            var tmp: [32]u8 = undefined;
            const piece: []const u8 = switch (spec) {
                '%' => "%",
                'Y' => std.fmt.bufPrint(&tmp, "{d:0>4}", .{self.year}) catch unreachable,
                'y' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.year % 100}) catch unreachable,
                'm' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.month}) catch unreachable,
                'd' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.day}) catch unreachable,
                'e' => std.fmt.bufPrint(&tmp, "{d: >2}", .{self.day}) catch unreachable,
                'H' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.hour}) catch unreachable,
                'I' => blk: {
                    const h12: u8 = if (self.hour % 12 == 0) 12 else self.hour % 12;
                    break :blk std.fmt.bufPrint(&tmp, "{d:0>2}", .{h12}) catch unreachable;
                },
                'M' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.minute}) catch unreachable,
                'S' => std.fmt.bufPrint(&tmp, "{d:0>2}", .{self.second}) catch unreachable,
                'p' => if (self.hour < 12) "AM" else "PM",
                'F' => std.fmt.bufPrint(&tmp, "{d:0>4}-{d:0>2}-{d:0>2}", .{
                    self.year, self.month, self.day,
                }) catch unreachable,
                'T' => std.fmt.bufPrint(&tmp, "{d:0>2}:{d:0>2}:{d:0>2}", .{
                    self.hour, self.minute, self.second,
                }) catch unreachable,
                'a' => short_weekdays[self.weekday],
                'A' => full_weekdays[self.weekday],
                'b' => short_months[self.month - 1],
                'B' => full_months[self.month - 1],
                'j' => std.fmt.bufPrint(&tmp, "{d:0>3}", .{self.yearday}) catch unreachable,
                'w' => std.fmt.bufPrint(&tmp, "{d}", .{self.weekday}) catch unreachable,
                'u' => std.fmt.bufPrint(&tmp, "{d}", .{if (self.weekday == 0) @as(u8, 7) else self.weekday}) catch unreachable,
                's' => std.fmt.bufPrint(&tmp, "{d}", .{self.epoch_sec}) catch unreachable,
                'z' => "+0000",
                'Z' => "UTC",
                else => return error.UnsupportedFormatSpecifier,
            };
            try sink.writeSlice(piece);
        }
    }
};

/// Per-session frozen clock pinning a single UTC instant so repeated template renders stay byte-identical.
pub const SessionClock = struct {
    frozen: FrozenTimestamp,
    render_calls: u64 = 0,

    pub fn bindUnixSeconds(epoch_sec: i64) TimestampError!SessionClock {
        return .{ .frozen = try FrozenTimestamp.fromUnixSeconds(epoch_sec) };
    }

    pub fn strftimeNow(self: *SessionClock, allocator: Allocator, fmt: []const u8) TimestampError![]u8 {
        self.render_calls += 1;
        return self.frozen.formatStrftime(allocator, fmt);
    }

    pub fn iso8601(self: *SessionClock, buf: *[20]u8) []const u8 {
        self.render_calls += 1;
        return self.frozen.iso8601Buf(buf);
    }
};
