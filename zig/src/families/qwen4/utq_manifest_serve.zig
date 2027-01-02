//! Manifest-and-config Qwen4 `utq.v1` serving eligibility shared by native loaders and `tensorfold info`.

const std = @import("std");
const core = @import("core");
const utq = core.utq;
const env = @import("sys").environment;
const cfg = @import("config.zig");
const moe_geometry = @import("moe_geometry.zig");
const qsa = @import("cuda_attention.zig");
const utq_plan = @import("utq_plan.zig");

pub const config = cfg;
pub const tfq_release = @import("tfq_release.zig");
pub const Backend = enum { metal, cuda, vulkan };
/// True once the CUDA UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const cuda_utq_enabled = true;
/// True once the Metal UTQ serving backend is wired; prevents admitting UTQ without an active backend.
pub const metal_utq_enabled = true;
pub const ple_staging_limit_name = "TF_QWEN4_PLE_STAGING_BYTES";
pub const ple_staging_default_limit: usize = 8 << 20;
const ple_staging_min_limit: usize = 4096;
const ple_staging_max_limit: usize = 64 << 20;

/// The configured pinned buffer budget, before checking that one token row fits it.
pub fn pleStagingBytes() !usize {
    return try pleStagingBytesOf(try env.read(u64, ple_staging_limit_name, ple_staging_default_limit));
}

fn pleStagingBytesOf(value: u64) !usize {
    const bytes = std.math.cast(usize, value) orelse return error.Qwen4PleStagingRange;
    if (bytes < ple_staging_min_limit or bytes > ple_staging_max_limit) return error.Qwen4PleStagingRange;
    return bytes;
}

/// Single source of truth for CUDA BF16 PLE staging-row admission (`TF_QWEN4_PLE_STAGING_BYTES`).
pub fn pleStagingLimit(dim: usize, p: *cfg.Problem) !usize {
    const limit = pleStagingBytes() catch
        return p.reject(ple_staging_limit_name ++ " expects a whole byte count from 4096 to 67108864");
    if (dim > limit / @sizeOf(u16)) return p.reject(ple_staging_limit_name ++ " cannot fit one BF16 PLE token row");
    return limit;
}

test "Qwen4 PLE staging admission validates the configured byte cap boundaries" {
    try std.testing.expectEqual(ple_staging_min_limit, try pleStagingBytesOf(ple_staging_min_limit));
    try std.testing.expectEqual(ple_staging_default_limit, try pleStagingBytesOf(ple_staging_default_limit));
    try std.testing.expectEqual(ple_staging_max_limit, try pleStagingBytesOf(ple_staging_max_limit));
    try std.testing.expectError(error.Qwen4PleStagingRange, pleStagingBytesOf(ple_staging_min_limit - 1));
    try std.testing.expectError(error.Qwen4PleStagingRange, pleStagingBytesOf(ple_staging_max_limit + 1));
}

/// Single source of truth for Qwen4 native geometry admission shared by `native_admission.check` and `info`.
pub fn checkNativeGeometry(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !qsa.Geometry {
    if (c.quant.mode == .exl3 and backend != .cuda and backend != .metal) return p.reject("EXL3 backend");
    if (c.quant.mode == .utq and !((cuda_utq_enabled and backend == .cuda) or (metal_utq_enabled and backend == .metal))) return p.reject("UTQ backend");
    if (c.streams < 2 or c.streams > 8) return p.reject("hc_count");
    if (c.hidden == 0 or c.hidden % 256 != 0 or c.hidden > std.math.maxInt(i32) / (128 * c.streams)) return p.reject("hidden_size");
    if (c.key_dim != 128) return p.reject("linear_key_head_dim");
    if (c.value_dim != 128) return p.reject("linear_value_head_dim");
    if (c.conv != 4) return p.reject("linear_conv_kernel_dim");
    if (c.experts != 0) {
        try moe_geometry.routerGeometry(c);
        if (moe_geometry.requiresMetal4Exl3(c) and (backend != .metal or c.quant.mode != .exl3)) return p.reject(moe_geometry.metal4_moe_refusal);
    }
    const g = try qsa.Geometry.of(c, p);
    if (backend != .cuda and g.top > 512) return p.reject("indexer_budget");
    if (backend == .vulkan) {
        if (c.layers != 40 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or c.vocab != 248320 or c.experts != 256 or c.top_k != 8 or c.intermediate != 512)
            return p.reject("Vulkan Qwen4 Ultra layer geometry");
        if (g.heads != 16 or g.kv != 2 or g.index_heads != 4 or g.rotary != 64 or g.ratio != 4 or g.top != 512 or c.key_heads != 16 or c.value_heads != 32)
            return p.reject("Vulkan Qwen4 Ultra attention geometry");
        const vulkan_quant = c.quant.mode == .bf16 or
            (c.quant.mode == .modelopt and (c.quant.default.format == .bf16 or c.quant.default.format == .nvfp4));
        if (c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or c.ngram != 3 or c.ngram_parts != 128 or !vulkan_quant)
            return p.reject("Vulkan Qwen4 Ultra lexical and BF16/NVFP4 storage geometry");
    }
    if (g.top > std.math.maxInt(i32) / (2 * 1024)) return p.reject("indexer_budget");
    if (c.ple_count > 0) {
        const tail = std.math.mul(usize, c.ple_conv - 1, c.ngram) catch return p.reject("ple_conv_kernel_size");
        if (tail > std.math.maxInt(i32) / c.wide()) return p.reject("ple_conv_kernel_size");
        if (backend == .cuda) _ = try pleStagingLimit(c.ple_dim, p);
    }
    return g;
}

pub fn isMatchedModelType(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "qwen4_moe") or
        std.mem.eql(u8, model_type, "qwen4_moe_text") or
        std.mem.eql(u8, model_type, "qwen4_exp") or
        std.mem.eql(u8, model_type, "qwen4") or
        std.mem.eql(u8, model_type, "qwen4_text");
}

/// Returns true iff `dir` is a Qwen4 / Qwen4 MoE checkpoint declaring UTQ (`quant_method == "utq"`).
pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8, model_type: []const u8) bool {
    if (!isMatchedModelType(model_type)) return false;
    const cfg_path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(cfg_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20)) catch return false;
    defer a.free(bytes);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, bytes, &p) catch return false;
    defer c.deinit();
    return c.quant.mode == .utq;
}

/// Pure-CPU geometry check delegating directly to `checkNativeGeometry` for CUDA and Metal UTQ serving.
pub fn checkUtqGeometry(c: *const cfg.Config, backend: Backend, p: *cfg.Problem) !void {
    if (c.quant.mode != .utq) return p.reject("UTQ quant_method");
    if (c.experts == 0 or c.tie_embeddings) return p.reject("UTQ requires untied Qwen4 MoE weights");
    _ = try checkNativeGeometry(c, backend, p);
}

/// Evaluates manifest-and-config native UTQ serving eligibility without opening weight shards.
pub fn manifestServingStatus(a: std.mem.Allocator, io: std.Io, dir: []const u8, mi: *const utq.manifest_info.ManifestInfo) ![]const u8 {
    if (!mi.reader_version_supported or mi.unsupported_features.len > 0) {
        return "unsupported (manifest requires unsupported reader version or features)";
    }
    if (mi.packaging_mode != .complete) {
        return "unsupported (requires packaging_mode=complete)";
    }
    for (mi.required_features) |feat| {
        if (std.mem.eql(u8, feat, "embedding")) {
            return "unsupported (compressed embed_tokens not supported by native serving)";
        }
        if (std.mem.eql(u8, feat, "tied_weights")) {
            return "unsupported (requires untied Qwen4 MoE weights)";
        }
    }
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => return "unsupported (missing config.json; cannot verify native Qwen4 admission)",
        else => return "unsupported (config.json unreadable; cannot verify native Qwen4 admission)",
    };
    defer a.free(cfg_bytes);
    var doc = std.json.parseFromSlice(std.json.Value, a, cfg_bytes, .{}) catch {
        return "unsupported (invalid config.json)";
    };
    defer doc.deinit();
    if (doc.value != .object) return "unsupported (invalid config.json)";
    const model_type = if (doc.value.object.get("model_type")) |mt|
        if (mt == .string) mt.string else return "unsupported (config.json model_type is not a string)"
    else
        return "unsupported (config.json missing model_type)";
    if (!isMatchedModelType(model_type)) {
        return "unsupported (only Qwen4 MoE text checkpoints have native UTQ serving)";
    }
    var p: cfg.Problem = .{};
    var parsed = cfg.parse(a, cfg_bytes, &p) catch {
        return "unsupported (config.json refused by Qwen4 admission)";
    };
    defer parsed.deinit();
    if (parsed.quant.mode != .utq) {
        return "unsupported (config.json does not declare supported utq.v1 quantization)";
    }
    if (parsed.experts == 0 or parsed.tie_embeddings) {
        return "unsupported (native UTQ serving requires untied Qwen4 MoE)";
    }
    utq_plan.rejectCompetingMarkers(a, io, dir) catch {
        return "unsupported (competing packed quantization markers in directory)";
    };
    var cp: cfg.Problem = .{};
    const cuda_ok = if (checkUtqGeometry(&parsed, .cuda, &cp)) true else |_| false;
    var mp: cfg.Problem = .{};
    const metal_ok = if (checkUtqGeometry(&parsed, .metal, &mp)) true else |_| false;
    return if (cuda_ok and metal_ok)
        "supported (Qwen4 MoE text on CUDA and Metal; shard verification deferred to load/utq-inspect)"
    else if (cuda_ok)
        "supported (Qwen4 MoE text on CUDA; shard verification deferred to load/utq-inspect)"
    else if (metal_ok)
        "supported (Qwen4 MoE text on Metal; shard verification deferred to load/utq-inspect)"
    else
        "unsupported (Qwen4 geometry not admitted for native UTQ serving)";
}
