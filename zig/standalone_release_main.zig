//! Release identity wraps the existing engine entry without changing inference or serving dispatch.
const std = @import("std");
const options = @import("release_options");
pub const release_version = options.version;
const application = @import("application");
// The engines reach their Qwen4 root through @import("root"); the release entry wraps that root, so it forwards it.
pub const qwen4_ultra = if (@hasDecl(application, "qwen4_ultra")) application.qwen4_ultra else void;
pub const std_options: std.Options = if (@hasDecl(application, "std_options")) application.std_options else .{};
pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len > 1 and (std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "-V") or std.mem.eql(u8, args[1], "version"))) {
        var buffer: [256]u8 = undefined;
        var output = std.Io.File.stdout().writerStreaming(init.io, &buffer);
        try output.interface.print("TensorFold {s} {s}\n", .{ options.engine, release_version });
        try output.interface.flush();
        return 0;
    }
    return application.main(init);
}
