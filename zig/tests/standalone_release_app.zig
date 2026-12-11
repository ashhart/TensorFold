//! Model-free entry fixture; the release wrapper must forward commands and own only its version output.
const std = @import("std");
pub fn main(init: std.process.Init) !u8 {
    var buffer: [128]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    try output.interface.writeAll("vulkan_tf serve MODEL\n");
    try output.interface.flush();
    return 0;
}
