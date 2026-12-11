//! Refuse unqualified Thor (sm_110) product combinations before dispatching to a model loader.
const std = @import("std");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const refusals = @import("cuda_refusal.zig");

/// Refuse unqualified Thor product combinations before dispatching to a model loader.
pub fn startup(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    moss_image: bool,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !bool {
    if (targets.built_sm) |sm| {
        if (sm != 110) return false;
    } else {
        if (targets.sms.len < 2 or std.mem.indexOfScalar(u32, targets.sms, 110) == null) return false;
        // The MOSS-Image and LFM2 loaders open CUDA device 0 regardless of the default device.
        const fixed_device = moss_image or std.mem.eql(u8, o.model_type, "lfm2_vl");
        const selected = (try capability(a, if (fixed_device) 0 else o.device, problem)) orelse return true;
        if (selected != 110) return false;
    }
    return product(a, io, o, moss_image, problem);
}

fn isQwen4Moe(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "qwen4_exp") or
        std.mem.eql(u8, model_type, "qwen4_exp_text") or
        std.mem.eql(u8, model_type, "qwen4_moe") or
        std.mem.eql(u8, model_type, "qwen4_moe_text");
}

fn intEq(obj: std.json.ObjectMap, key: []const u8, want: i64) bool {
    const v = obj.get(key) orelse return false;
    return v == .integer and v.integer == want;
}

/// True when `dir/config.json` names the 35B Qwen4-35B-A3B geometry (hidden 2048, 256 experts, top-8, inter 512).
fn isQwen4Moe35B(a: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return false;
    defer a.free(bytes);
    const doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer doc.deinit();
    if (doc.value != .object) return false;
    const root = doc.value.object;
    const text = if (root.get("text_config")) |v| (if (v == .object) v.object else return false) else root;
    return intEq(text, "hidden_size", 2048) and
        intEq(text, "num_experts", 256) and
        intEq(text, "num_experts_per_tok", 8) and
        intEq(text, "moe_intermediate_size", 512);
}

/// Thor serves single-GPU exact Qwen3.8-27B (DFlash2) and Qwen4-35B-A3B text (plain, MTP or DFlash2).
pub fn product(a: std.mem.Allocator, io: std.Io, o: api.Open, moss_image: bool, problem: *[]const u8) !bool {
    const model = if (moss_image) "MOSS-Image" else o.model_type;
    if (isQwen4Moe(model)) {
        problem.* = if (o.tp != 1 or o.rank != 0)
            "sm_110 product: --tp and --rank must select one GPU"
        else if (o.vision != null)
            "sm_110 product: --vision is not qualified; serve text without --vision"
        else if (o.precision == .checkpoint)
            "sm_110 product: --precision checkpoint is not qualified; omit --precision or use full"
        else if (o.kv8)
            "sm_110 product: --kv-cache fp8 is not qualified; use bf16"
        else if (o.prompt_int8)
            "sm_110 product: --prompt-precision int8 is not qualified; use bf16"
        else if (o.slide)
            "sm_110 product: --slide is not qualified; omit it"
        else if (o.drafter != null and o.drafter_bits != 0 and o.drafter_bits != 4)
            "sm_110 product: --drafter-bits must be 0 or 4 for Qwen4-35B-A3B DFlash2"
        else if (!try isQwen4Moe35B(a, io, o.dir))
            "sm_110 product: use a 35B Qwen4-35B-A3B checkpoint (hidden 2048, 256 experts)"
        else
            return false;
        return true;
    }
    if (!std.mem.eql(u8, model, qwen35.native.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "sm_110 product: {s} is not qualified; serve Qwen3.8-27B or Qwen4-35B-A3B", .{model});
        return true;
    }
    problem.* = if (o.tp != 1 or o.rank != 0)
        "sm_110 product: --tp and --rank must select one GPU"
    else if (o.vision != null)
        "sm_110 product: --vision is not qualified; serve text without --vision"
    else if (o.precision == .full)
        "sm_110 product: --precision full is not qualified; use checkpoint precision"
    else if (o.mtp_drafts != null)
        "sm_110 product: --mtp-drafts is not qualified; use the DFlash2 drafter"
    else if (!o.drafts or o.drafter == null)
        "sm_110 product: use --drafter with a DFlash2 checkpoint and omit --no-drafts"
    else if (o.drafter_bits != 4)
        "sm_110 product: --drafter-bits must be 4 for the qualified DFlash2 path"
    else if (!(try qwen35.geometry.Geometry.read(a, io, o.dir)).sm110Product())
        "sm_110 product: use the Qwen3.8-27B MLX affine 4-bit/group-64 or NVIDIA ModelOpt NVFP4 checkpoint"
    else
        return false;
    return true;
}
