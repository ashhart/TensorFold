//! What a restart scan does with a file it cannot index: another format version stays on disk, damage is deleted.

const std = @import("std");
const linux = std.os.linux;

/// Counts the refusal; deletes the file unless its header names another format version, whose bytes stay unread.
pub fn refused(d: anytype, name: [:0]const u8, err: anyerror) void {
    if (err == error.UnsupportedSessionVersion) {
        d.stats.old_format += 1;
        return;
    }
    d.stats.bad += 1;
    _ = linux.unlinkat(d.dir.handle, name, 0);
}
