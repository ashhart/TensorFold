//! Flash Next SSD residency and HIP qwen3_5_moe route-trace flag checks before a device or checkpoint opens.
const std = @import("std");
const Open = @import("engine_api.zig").Open;

fn isCudaGlmHorizon(o: Open, backend: []const u8) bool {
    return std.mem.eql(u8, backend, "cuda") and
        (std.mem.eql(u8, o.model_type, "glm5_next") or std.mem.eql(u8, o.model_type, "glm_moe_dsa"));
}

/// What `--horizon-kv` does not run beside yet: each named before a checkpoint opens.
fn horizon(o: Open, backend: []const u8) ?[]const u8 {
    if (o.horizon_kv == null) return if (o.horizon_window != null) "--horizon-window sizes --horizon-kv's window: give --horizon-kv a folder too" else null;
    if (isCudaGlmHorizon(o, backend)) {
        if (o.horizon_window != null) return "--horizon-window requires Qwen4-35B-A3B (qwen4_exp) on Metal";
        if (o.learn != null or o.spill != .off) return "--horizon-kv keeps its files while the server runs: serve it without the --learn flags, --prompt-cache-disk or --spill-gib";
        return null;
    }
    if (!std.mem.eql(u8, backend, "metal") or !std.mem.eql(u8, o.model_type, "qwen4_exp")) return "--horizon-kv requires Qwen4-35B-A3B (qwen4_exp) on Metal";
    if (o.horizon_window) |n| if (n < 12288 or n % 4 != 0) return "--horizon-window takes a multiple of 4 tokens, 12288 or more";
    if (o.speed_up != null) return "--horizon-kv runs on one Mac: serve it without --speed-up";
    if (o.drafts and o.drafter != null) return "--horizon-kv keeps no draft model's cache on SSD: serve it without --drafter";
    if (o.vision != null) return "--horizon-kv reads text conversations only: serve it without --vision";
    if (o.learn != null or o.spill != .off) return "--horizon-kv keeps its files while the server runs: serve it without the --learn flags, --prompt-cache-disk or --spill-gib";
    if (o.precog) return "--horizon-kv moves older rows out of the buffers a splice fills and a capture reads: serve it without --precog-dir";
    if (!o.lanes_fixed or o.lanes < 2) return "--horizon-kv serves through shared rounds: give --parallel 2 or more";
    return null;
}

pub fn refusal(o: Open, backend: []const u8) ?[]const u8 {
    if (horizon(o, backend)) |why| return why;
    if (o.ssd_experts_gib == null and !o.ple_on_ssd and o.fsr_trace == null) return null;
    if (std.mem.eql(u8, backend, "hip")) {
        if (o.ssd_experts_gib != null or o.ple_on_ssd)
            return "--ssd-experts and --ple-on-ssd require Flash Next (qwen4_exp) on Metal";
        if (!std.mem.eql(u8, o.model_type, "qwen3_5_moe"))
            return "--fsr-route-trace on HIP requires a qwen3_5_moe checkpoint";
        if (o.tp > 1) return "--fsr-route-trace on HIP requires one rank (--tp 1)";
        return null;
    }
    if (!std.mem.eql(u8, backend, "metal") or !std.mem.eql(u8, o.model_type, "qwen4_exp"))
        return "--ssd-experts, --ple-on-ssd and --fsr-route-trace require Flash Next (qwen4_exp) on Metal";
    if (o.speed_up != null) return "FSR SSD residency requires one Metal device; --speed-up is unsupported";
    if (o.ssd_experts_gib) |g| if (!std.math.isFinite(g) or g <= 0 or g >= 0x1p33)
        return "--ssd-experts requires a positive finite GiB budget below 2^33";
    return null;
}
