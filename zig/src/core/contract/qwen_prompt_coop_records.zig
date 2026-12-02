//! prefill_attention_coop.cuh's launches (TF_QWEN_PROMPT_COOP): five-SM usage of the compiled images.
const reg = @import("registry.zig");
const sym = "_ZN25tf_prefill_attention_coop11coop_kernelILi{d}ELi{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi";
const fmt = @import("std").fmt.comptimePrint;
const U = [5]@import("limits.zig").Usage;

fn coop(comptime p: u32, comptime ch: u32, comptime paged: u32, comptime dynamic: u32, regs: [5]u32) reg.CudaRecord {
    const name = fmt("prompt coop P{d} C{d}, {s}", .{ p, ch, if (paged == 0) "whole window" else "pages" });
    var usage: U = undefined;
    for (&usage, regs) |*u, r| u.* = .{ .regs = r, .static = 0, .bound = 32 * p * ch };
    return .{ .launch = .{ .name = name, .symbol = fmt(sym, .{ p, ch, paged }), .image = "prefill_attention", .threads = 32 * p * ch, .dynamic = dynamic, .opt_in = true, .min_sm = 80 }, .usage = usage };
}

pub const records = [_]reg.CudaRecord{
    coop(4, 2, 0, 54784, .{ 135, 135, 128, 162, 162 }),
    coop(4, 2, 1, 54784, .{ 137, 137, 137, 160, 160 }),
    coop(4, 3, 0, 65792, .{ 128, 128, 128, 153, 153 }),
    coop(4, 3, 1, 65792, .{ 126, 126, 128, 147, 147 }),
    coop(2, 4, 0, 76288, .{ 193, 193, 184, 208, 208 }),
    coop(2, 4, 1, 76288, .{ 183, 183, 179, 206, 206 }),
    coop(2, 6, 0, 98048, .{ 166, 166, 168, 168, 168 }),
    coop(2, 6, 1, 98048, .{ 166, 166, 165, 168, 168 }),
};
