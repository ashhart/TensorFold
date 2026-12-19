//! Standalone vulkan_tf binary entry point with NemoChonk and Myelin Day-0 auto-fallback dispatch.
const std = @import("std");
const day0_srv = @import("day0_server.zig");
const legacy = @import("main.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_cli = @import("nemochonk_cli.zig");
const nc_serve = @import("nemochonk_serve.zig");

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 3) {
        const a = std.heap.c_allocator;
        const cmd = args[1];
        const model = args[2];
        const is_gen = std.mem.eql(u8, cmd, "generate");
        const is_bench = std.mem.eql(u8, cmd, "model-bench");
        const is_serve = std.mem.eql(u8, cmd, "serve");
        if (is_gen or is_bench or is_serve) {
            if (nc_model.isNemochonkDir(a, model)) {
                if (is_gen) return nc_cli.cmdGenerate(a, model, args[3..]);
                if (is_bench) return nc_cli.cmdModelBench(a, model, args[3..]);
                return nc_serve.cmdServe(a, model, args[3..]);
            }
            if (day0_srv.shouldFallbackDay0(a, model)) {
                if (is_gen) return day0_srv.cmdGenerateDay0(a, model, args[3..]);
                if (is_bench) return day0_srv.cmdModelBenchDay0(a, model, args[3..]);
                return day0_srv.cmdServeDay0(a, model, args[3..]);
            }
        }
    }
    return legacy.main(init);
}
