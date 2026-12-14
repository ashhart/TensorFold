//! TFQ3 prompt item kernels: launch geometry and nvcc 13.0.88 usage on sm_80/86/89/120/121.
const limits = @import("limits.zig");
const reg = @import("registry.zig");
const gate_up_shared = 78336; // tfq3p::kGuShared, cuda.tfq3.Prompt.gate_up_shared
const down_shared = 61952;

fn usage(regs: [limits.sms.len]u32) [limits.sms.len]limits.Usage {
    var out: [limits.sms.len]limits.Usage = undefined;
    for (&out, regs) |*u, r| u.* = .{ .regs = r, .static = 256, .bound = 256 };
    return out;
}

fn record(comptime symbol: []const u8, dynamic: u32, regs: [limits.sms.len]u32) reg.CudaRecord {
    return .{
        .launch = .{ .name = "tfq3 " ++ symbol, .symbol = symbol, .image = "tfq3_moe", .threads = 256, .dynamic = dynamic, .opt_in = true, .min_sm = 80 },
        .usage = usage(regs),
        .later_pending = true,
    };
}

pub const cuda = [_]reg.CudaRecord{
    record("tf_tfq3_moe_prompt_gu", gate_up_shared, .{ 227, 233, 233, 246, 246 }),
    record("tf_tfq3_moe_prompt_down", down_shared, .{ 225, 235, 235, 241, 241 }),
    record("tf_tfq3_moe_prompt_gu_reversed", gate_up_shared, .{ 227, 233, 233, 246, 246 }),
    record("tf_tfq3_moe_prompt_down_reversed", down_shared, .{ 225, 235, 235, 243, 243 }),
};
