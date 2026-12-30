//! A managed pull's optional stop hook also reaches its independent download workers.
const std = @import("std");

pub var active: std.atomic.Value(?*const fn () bool) = .init(null);

pub fn requested() bool {
    return if (active.load(.acquire)) |read| read() else false;
}

pub fn check(io: std.Io) error{Canceled}!void {
    if (requested()) return error.Canceled;
    try io.checkCancel();
}
