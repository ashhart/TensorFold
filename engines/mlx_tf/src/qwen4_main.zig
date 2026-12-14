//! The mlx_tf executable with Qwen4 on the native Metal engine: Qwen4 checkpoints serve there, the rest as before.
const std = @import("std");
const legacy = @import("main.zig");
pub const qwen4_ultra = @import("qwen4_ultra");

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 3) {
        const a = std.heap.smp_allocator;
        const serve = std.mem.eql(u8, args[1], "serve");
        if ((serve or std.mem.eql(u8, args[1], "generate")) and qwen4_ultra.matches(a, init.io, args[2])) {
            const ran = if (serve) @import("qwen4_serve.zig").run(a, init.io, args[2], args[3..]) else @import("qwen4_generate.zig").run(a, init.io, args[2], args[3..]);
            return ran catch |err| {
                std.debug.print("Qwen4 on mlx_tf: {s}\n", .{@errorName(err)});
                return 1;
            };
        }
    }
    return legacy.main(init);
}
