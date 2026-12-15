//! SSD residency and route-trace admission before a device or checkpoint opens.
const std = @import("std");
const Open = @import("engine_api.zig").Open;

/// The model types the native Metal dispatcher serves as Qwen4, text-only aliases included.
pub const native_qwen4_types = [_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" };

pub fn refusal(o: Open, backend: []const u8) ?[]const u8 {
    if (o.ssd_experts_gib == null and !o.ple_on_ssd and o.fsr_trace == null) return null;
    if (std.mem.eql(u8, backend, "hip")) {
        if (o.ssd_experts_gib != null or o.ple_on_ssd)
            return "--ssd-experts and --ple-on-ssd require Flash Next (qwen4_exp) on Metal";
        if (!std.mem.eql(u8, o.model_type, "qwen3_5_moe"))
            return "--fsr-route-trace on HIP requires a qwen3_5_moe checkpoint";
        if (o.tp > 1) return "--fsr-route-trace on HIP requires one rank (--tp 1)";
        return null;
    }
    const native_qwen4 = for (native_qwen4_types) |t| {
        if (std.mem.eql(u8, o.model_type, t)) break true;
    } else false;
    if (std.mem.eql(u8, backend, "metal") and native_qwen4 and o.ple_on_ssd) {
        if (o.ssd_experts_gib != null or o.fsr_trace != null)
            return "--ssd-experts and --fsr-route-trace require Flash Next (qwen4_exp) on Metal";
        if (o.speed_up != null) return "--ple-on-ssd requires one Metal device; --speed-up is unsupported";
        return null;
    }
    if (!std.mem.eql(u8, backend, "metal") or !std.mem.eql(u8, o.model_type, "qwen4_exp"))
        return "--ssd-experts, --ple-on-ssd and --fsr-route-trace require Flash Next (qwen4_exp) on Metal";
    if (o.speed_up != null) return "FSR SSD residency requires one Metal device; --speed-up is unsupported";
    if (o.ssd_experts_gib) |g| if (!std.math.isFinite(g) or g <= 0 or g >= 0x1p33)
        return "--ssd-experts requires a positive finite GiB budget below 2^33";
    return null;
}
