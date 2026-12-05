//! Opt-in entry for the ordinary standalone binary with the Qwen4 Ultra Vulkan runtime.
const std = @import("std");
const legacy = @import("main.zig");
pub const qwen4_ultra = @import("qwen4_ultra");

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 3) {
        const a = std.heap.c_allocator;
        const command = args[1];
        const generate = std.mem.eql(u8, command, "generate");
        const serve = std.mem.eql(u8, command, "serve");
        const benchmark = std.mem.eql(u8, command, "model-bench");
        const model = args[2];
        if ((generate or serve or benchmark) and qwen4_ultra.matches(a, init.io, model)) {
            if (generate) return @import("qwen4_generate.zig").run(a, init.io, model, args[3..]);
            if (serve) return @import("qwen4_serve.zig").run(a, init.io, model, args[3..]);
            @import("os.zig").writeStderr("Qwen4 Ultra Vulkan exposes generate and serve.\n");
            return 2;
        }
    }
    return legacy.main(init);
}
