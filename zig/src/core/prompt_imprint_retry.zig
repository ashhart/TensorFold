//! Retry durability for learned directories whose first parent sync failed.
const std = @import("std");
const platform = @import("sys");

threadlocal var retry_paths: [8][1100]u8 = undefined;
threadlocal var retry_lengths: [8]usize = @splat(0);
threadlocal var retry_overflow = false;

/// Only failed parent syncs change later existing-directory opens; overflow conservatively syncs every path.
pub fn syncCreatedOrRetry(path: []const u8, created: bool) !void {
    if (!created and !syncPending(path)) return;
    platform.atomic_file.syncParent(path) catch {
        rememberRetry(path);
        return error.ImprintDir;
    };
    for (retry_lengths, 0..) |len, i| {
        if (len == path.len and std.mem.eql(u8, retry_paths[i][0..len], path)) retry_lengths[i] = 0;
    }
}

fn syncPending(path: []const u8) bool {
    if (retry_overflow) return true;
    for (retry_lengths, 0..) |len, i| {
        if (len == path.len and std.mem.eql(u8, retry_paths[i][0..len], path)) return true;
    }
    return false;
}

fn rememberRetry(path: []const u8) void {
    if (retry_overflow or syncPending(path)) return;
    for (retry_lengths, 0..) |len, i| if (len == 0) {
        if (path.len > retry_paths[i].len) {
            retry_overflow = true;
            return;
        }
        @memcpy(retry_paths[i][0..path.len], path);
        retry_lengths[i] = path.len;
        return;
    };
    retry_overflow = true;
}
