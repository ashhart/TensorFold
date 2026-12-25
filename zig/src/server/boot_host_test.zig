//! Boot work a plain serve leaves out, checked without a GPU, a checkpoint or the server's other modules.
const std = @import("std");

test {
    _ = @import("startup.zig");
    _ = @import("hf_post_processor.zig");
}

test "main hands serve the tokenizer identity switchIdentity took, never one hashed on every boot" {
    const main = @embedFile("main.zig");
    try std.testing.expect(std.mem.indexOf(u8, main, ".text_identity = startup.switchIdentity(args.switching(), up.text,") != null);
}
