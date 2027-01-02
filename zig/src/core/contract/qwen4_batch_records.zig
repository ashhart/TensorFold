//! Batch launches measured with nvcc 13.2.86, in the registry's SM order.
const registry = @import("registry.zig");
const limits = @import("limits.zig");

fn entry(comptime image: []const u8, comptime symbol: [:0]const u8, threads: u32) registry.CudaRecord {
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .image = image, .symbol = symbol, .threads = threads, .min_sm = 80 },
        .usage = registry.none,
        .later_pending = true,
    };
}

pub const cuda = [_]registry.CudaRecord{
    entry("qwen4_gdn", "qwen4_gdn_lanes", 1024),
    entry("qwen4_ple", "qwen4_ple_lanes", 512),
    entry("qwen4_ple", "qwen4_ple_tails", 256),
};

fn measured(record: registry.CudaRecord, regs: [limits.sms.len]u32, shared: u32) registry.Override {
    var out: registry.Override = .{ .name = record.launch.name, .usage = undefined };
    for (&out.usage, regs) |*u, n| u.* = .{ .regs = n, .static = shared, .bound = record.launch.threads };
    return out;
}

fn attention(comptime name: []const u8) registry.CudaRecord {
    for (@import("flashnext_attn_lanes_pending.zig").records) |r| {
        if (@import("std").mem.eql(u8, r.launch.name, name)) return r;
    }
    @compileError("missing attention launch " ++ name);
}

pub const cuda_132 = [_]registry.Override{
    measured(cuda[0], .{ 62, 64, 64, 64, 64 }, 2060),
    measured(cuda[1], .{ 30, 32, 32, 27, 27 }, 0),
    measured(cuda[2], .{ 18, 16, 16, 20, 20 }, 0),
    // Scores, merge and select differ from the shared launch records on nvcc 13.2.
    measured(attention("flashnext_attn fn_qsa_scores_lanes"), .{ 225, 225, 225, 223, 223 }, 16384),
    measured(attention("flashnext_attn fn_attn_merge_lanes"), .{ 28, 30, 30, 36, 36 }, 0),
    measured(attention("flashnext_batch fn_qsa_select_lanes"), .{ 48, 52, 52, 64, 64 }, 1168),
};
