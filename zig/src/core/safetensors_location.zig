//! On-disk byte ranges of safetensors tensors for zero-VA pread().
const std = @import("std");
const Io = std.Io;

/// A tensor's on-disk byte range inside an open safetensors file (for zero-VA pread()).
pub const Location = struct {
    file: Io.File,
    offset: u64,
    len: usize,
    extern "c" fn pread(c_int, *anyopaque, usize, i64) isize;
    pub fn readInto(self: Location, sub_offset: u64, dst: []u8) !void {
        if (comptime !@import("safetensors_lazy.zig").Views.supported) return error.LazyMapsUnsupported;
        if (sub_offset > self.len or dst.len > self.len - @as(usize, @intCast(sub_offset))) return error.BadSafetensors;
        var done: usize = 0;
        while (done < dst.len) {
            const n = pread(self.file.handle, dst.ptr + done, dst.len - done, @intCast(self.offset + sub_offset + done));
            if (n <= 0) return error.InputOutput;
            done += @intCast(n);
        }
    }
};
