//! Focused production-shape CUDA qualification for mapped LFM2-MoE embeddings and output heads.

const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const raw = @import("contract_affine_raw.zig");
const raw_contracts = @import("contract_affine_raw_runner.zig");

pub fn main(init: std.process.Init) !u8 {
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    raw.qualifyProduction(gpu) catch |err| {
        std.debug.print("FAIL lfm2-moe-host-offload: {t}\n", .{err});
        return 1;
    };
    raw_contracts.qualify(gpu) catch |err| {
        std.debug.print("FAIL lfm2-moe-host-offload: {t}\n", .{err});
        return 1;
    };
    return 0;
}
