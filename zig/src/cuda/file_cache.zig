//! Native Linux/WSL2 page-cache eviction for uploaded CUDA weight shards.
const std = @import("std");
const builtin = @import("builtin");

/// Release kernel page-cache pages backing a read-only shard fd after GPU upload completes.
pub fn dropFd(fd: anytype) void {
    if (comptime builtin.os.tag == .linux) {
        if (fd < 0) return;
        _ = std.os.linux.fadvise(fd, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
    }
}

/// Release kernel page-cache pages backing an open `std.Io.File` right before closing it.
pub fn drop(file: std.Io.File) void {
    if (comptime builtin.os.tag == .linux) {
        dropFd(file.handle);
    }
}

test "cuda file_cache: dropFd ignores invalid descriptor safely" {
    dropFd(@as(i32, -1));
}
