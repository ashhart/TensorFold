//! The CUDA engines whose own family module opens them, before the registration table is consulted.
const std = @import("std");
const api = @import("engine_api");
const refusals = @import("cuda_refusal.zig");
const Allocator = std.mem.Allocator;

/// `opened`: a family outside the table answered (null: refused, `problem` set); `not_mine`: the table decides.
pub const Answer = union(enum) { not_mine, opened: ?api.Opened };

/// UTQ and Flash Next share model types. Only the native UTQ host owns this draft depth.
pub fn backendRefusal(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    const qwen4 = @import("qwen4").family;
    if (o.mtp_drafts == null or !qwen4.utq_serve.matches(a, io, o.dir, o.model_type)) return refusals.backend(o);
    var common = o;
    common.mtp_drafts = null;
    return refusals.backend(common) orelse qwen4.native_host.refusal(o);
}

/// Whether `dir` is a Flash Next routed-EXL3 checkpoint (EXL3 routed experts on a non-EXL3 dense backbone).
fn isFlashNextRoutedExl3(a: Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch return false;
    defer a.free(text);
    const has = struct {
        fn any(haystack: []const u8, k0: []const u8, k1: []const u8) bool {
            return std.mem.indexOf(u8, haystack, k0) != null or std.mem.indexOf(u8, haystack, k1) != null;
        }
    }.any;
    const routed = has(text, "\"model.language_model.layers.0.mlp.experts.0.gate_proj.trellis\"", "\"language_model.model.layers.0.mlp.experts.0.gate_proj.trellis\"");
    const dense_out = has(text, "\"model.language_model.layers.0.linear_attn.out_proj.weight\"", "\"language_model.model.layers.0.linear_attn.out_proj.weight\"");
    const dense_shared = has(text, "\"model.language_model.layers.0.mlp.shared_expert.gate_proj.weight\"", "\"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight\"");
    return routed and dense_out and dense_shared;
}

/// Whether `o` routes to Flash Next's `qwen4_moe_native` backend (35B NVFP4 on a Volta target).
pub fn isFlashNextQwen4MoeOn(a: Allocator, io: std.Io, o: api.Open, on_volta: bool) bool {
    if (!on_volta) return false;
    if (!std.mem.eql(u8, o.model_type, "qwen4_exp") and !std.mem.eql(u8, o.model_type, "qwen4_exp_text")) return false;
    const qwen4 = @import("qwen4").family;
    return qwen4.safetensors_moe.dirFormat(a, io, o.dir, o.model_type) == .nvfp4;
}

/// Whether `o` routes to Flash Next's `qwen4_moe_native` backend using the build-time target SM.
pub fn isFlashNextQwen4Moe(a: Allocator, io: std.Io, o: api.Open) bool {
    return isFlashNextQwen4MoeOn(a, io, o, (@import("cuda").kernels.built_sm orelse 0) == 70);
}

/// Whether `o` routes to the Qwen4 CUDA engine given whether the opened device targets Volta (`on_volta`).
pub fn isQwen4On(a: Allocator, io: std.Io, o: api.Open, on_volta: bool) bool {
    const qwen4 = @import("qwen4").family;
    const tfp6 = std.mem.eql(u8, o.model_type, "qwen4_exp") and qwen4.cuda_tfq6_pack.marked(io, o.dir);
    const qwen4_exl3 = qwen4.exl3_checkpoint.matches(a, io, o.dir, o.model_type) and !isFlashNextRoutedExl3(a, io, o.dir);
    const qwen4_utq = qwen4.utq_serve.matches(a, io, o.dir, o.model_type);
    const tfq5 = qwen4.moe_quant.matches(a, io, o.dir, o.model_type);
    // a TFQ5 pack with MLX dense layers goes to Flash Next on a -Dflashnext-qwen4-moe build, which reads both
    const flashnext = tfq5 and @import("cuda").kernels.flashnext_qwen4_moe and qwen4.moe_quant.mlxDense(a, io, o.dir);
    const sf = qwen4.safetensors_moe.dirFormat(a, io, o.dir, o.model_type);
    const safetensors = sf != .none and !((@import("cuda").kernels.flashnext_qwen4_moe or on_volta) and sf == .nvfp4);
    return std.mem.eql(u8, o.model_type, "qwen4") or std.mem.eql(u8, o.model_type, "qwen4_text") or
        tfp6 or qwen4_exl3 or qwen4_utq or (tfq5 and !flashnext) or qwen4.exlr8_release.matches(io, o.dir, o.model_type) or safetensors;
}

/// Whether `o` routes to the Qwen4 CUDA engine (dense Qwen4 or a supported 35B qwen4_moe checkpoint).
pub fn isQwen4(a: Allocator, io: std.Io, o: api.Open) bool {
    return isQwen4On(a, io, o, (@import("cuda").kernels.built_sm orelse 0) == 70);
}

/// Whether `special` opens `o` outside the CUDA registry table given `on_volta`.
pub fn isSpecialOn(a: Allocator, io: std.Io, o: api.Open, on_volta: bool) bool {
    return std.mem.eql(u8, o.model_type, "fish_omni") or std.mem.eql(u8, o.model_type, "zonos3") or
        isQwen4On(a, io, o, on_volta) or std.mem.eql(u8, o.model_type, @import("lfm2.zig").family.model_type) or
        @import("nemotron_decision.zig").claims(a, io, o);
}

/// `isSpecial` using `targets` and a capability probe, matching runtime `isVolta` on multi-SM builds.
pub fn isSpecialWith(
    a: Allocator,
    io: std.Io,
    o: api.Open,
    targets: refusals.Targets,
    capability: *const fn (Allocator, ?u32, *[]const u8) anyerror!?u32,
) bool {
    var problem: []const u8 = "";
    const on_volta = (@import("cuda_sm70_refusal.zig").isVolta(a, o, false, targets, capability, &problem) catch false) orelse false;
    return isSpecialOn(a, io, o, on_volta);
}

/// Whether `special` opens `o` outside the CUDA registry table (so registry default-spill must not apply).
pub fn isSpecial(a: Allocator, io: std.Io, o: api.Open) bool {
    const cuda = @import("cuda");
    const targets: refusals.Targets = .{ .built_sm = cuda.kernels.built_sm, .sms = cuda.kernels.target_sms, .with_kernels = cuda.kernels.available };
    const probe = struct {
        fn get(_: Allocator, flag: ?u32, _: *[]const u8) !?u32 {
            const environment = @import("sys").environment;
            const ord = environment.device(flag, environment.rawText("TF_CUDA_DEVICE")) catch return null;
            const dev = std.math.cast(c_int, ord) orelse return null;
            var driver = cuda.Driver.open() catch return null;
            defer driver.close();
            return driver.capability(dev) catch null;
        }
    }.get;
    return isSpecialWith(a, io, o, targets, probe);
}

/// Drama's, ZONOS3's, Qwen4's and LFM2's own engines by model type, using `on_volta` for Volta routing.
pub fn specialOn(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, on_volta: bool, problem: *[]const u8) !Answer {
    if (o.vision != null and (std.mem.eql(u8, o.model_type, "minicpmo") or @import("checkpoint_config").minicpmo.isMiniCpmODir(io, o.dir))) {
        problem.* = @import("checkpoint_config").minicpmo.multimodalRefusal();
        return .{ .opened = null };
    }
    if (@import("checkpoint_config").minicpmo.cudaUnquantizedRefusalForDir(io, o.dir)) |why| {
        problem.* = why;
        return .{ .opened = null };
    }
    if (std.mem.eql(u8, o.model_type, "fish_omni")) return .{ .opened = try @import("drama_open.zig").open(a, gpa, io, o, problem) };
    if (std.mem.eql(u8, o.model_type, "zonos3")) return .{ .opened = try @import("zonos_open.zig").open(a, gpa, io, o, problem) };
    if (isQwen4On(gpa, io, o, on_volta))
        return .{ .opened = try @import("qwen4_cuda.zig").open(a, gpa, io, o, problem) };
    if (@import("nemotron_decision.zig").claims(a, io, o)) return .{ .opened = try @import("nemotron_decision.zig").open(a, gpa, io, o, problem) };
    const lfm2 = @import("lfm2.zig");
    if (!std.mem.eql(u8, o.model_type, lfm2.family.model_type)) return .not_mine;
    if (refusals.lfm2(o)) |why| {
        problem.* = why;
        return .{ .opened = null };
    }
    return .{ .opened = try lfm2.open(a, gpa, io, o, problem) };
}

/// Drama's, ZONOS3's, Qwen4's and LFM2's own engines by model type, and the types known and not served yet.
pub fn special(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !Answer {
    return specialOn(a, gpa, io, o, (@import("cuda").kernels.built_sm orelse 0) == 70, problem);
}

/// A family that names its `ranks` (--tp) opens only at them; another family of its model_type takes the rest.
pub fn ranked(comptime F: type, o: api.Open) bool {
    return !@hasDecl(F, "ranks") or o.tp == F.ranks;
}

test {
    _ = @import("nemotron_decision.zig");
}

test "a family that names its ranks opens only at them; one that names none at any" {
    const Two = struct {
        pub const ranks: u32 = 2;
    };
    const Any = struct {};
    try std.testing.expect(ranked(Two, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(!ranked(Two, .{ .dir = "d", .model_type = "m" }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m", .tp = 2 }));
    try std.testing.expect(ranked(Any, .{ .dir = "d", .model_type = "m" }));
}

/// Whether `model_type` is one of the families above, which `special` opens before the registration table decides.
pub fn specialType(model_type: []const u8) bool {
    const lfm2 = @import("lfm2.zig");
    return std.mem.eql(u8, model_type, "fish_omni") or std.mem.eql(u8, model_type, "zonos3") or
        std.mem.eql(u8, model_type, "qwen4") or std.mem.eql(u8, model_type, "qwen4_text") or
        std.mem.eql(u8, model_type, lfm2.family.model_type);
}

test "isSpecial claims qwen4_exp TFQ6 and EXLR8 packs without claiming plain qwen4_exp" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try std.testing.expect(!isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "x" });
    try std.testing.expect(isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.deleteFile(io, "moe_L00.tffp6");
    try std.testing.expect(!isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.createDirPath(io, "dense");
    try tmp.dir.writeFile(io, .{ .sub_path = "dense/exlr8-vocab.safetensors", .data = "x" });
    try std.testing.expect(isSpecial(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
}

test "isQwen4 leaves routed-EXL3 dense-backbone checkpoints to flashnext while keeping full-EXL3 on qwen4" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}}" });
    // Config-only or full-EXL3 (.trellis dense backbone) still routes to qwen4.
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.0.gate_proj.trellis\":\"s0\",\"model.language_model.layers.0.linear_attn.out_proj.trellis\":\"s0\"}}" });
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    // Routed-EXL3 with non-EXL3 dense/shared .weight tensors falls through to flashnext.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"model.language_model.layers.0.mlp.experts.0.gate_proj.trellis\":\"s0\",\"model.language_model.layers.0.linear_attn.out_proj.weight\":\"s0\",\"model.language_model.layers.0.mlp.shared_expert.gate_proj.weight\":\"s0\"}}" });
    try std.testing.expect(!isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
}

test "isQwen4 routes 35B TFQ5 and TFQ6 packs while Flash Next TP2 remains outside the Qwen4 factory" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const body35 = "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_experts\":256,\"num_experts_per_tok\":8,\"moe_intermediate_size\":512}";
    const config35 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\"}," ++ body35 ++ "}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config35 });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "fixture" });
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.deleteFile(io, "moe_L00.tffp5");
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "fixture" });
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));

    try tmp.dir.deleteFile(io, "moe_L00.tffp6");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}," ++ body35 ++ "}" });
    const flashnext_tp2: api.Open = .{ .dir = dir, .model_type = "qwen4_exp", .tp = 2 };
    try std.testing.expect(!isQwen4(std.testing.allocator, io, flashnext_tp2));
    var why: []const u8 = "";
    const answer = try special(std.testing.allocator, std.testing.allocator, io, flashnext_tp2, &why);
    try std.testing.expect(answer == .not_mine);
}

test "isQwen4 routes 35B qwen4_moe NVFP4, Block-FP8 and BF16 without claiming 125B flashnext or MLX" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir);
    const body35 = "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_experts\":256,\"num_experts_per_tok\":8,\"moe_intermediate_size\":512}";
    // Official BF16 (both wrapped qwen4_moe and text-only qwen4_moe_text).
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ body35 ++ "}" });
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp_text" }));
    // Block-FP8 [128, 128].
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}," ++ body35 ++ "}" });
    try std.testing.expect(isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    // ModelOpt MIXED_PRECISION NVFP4 routes to qwen4 on non-Volta builds (any --tp) and to flashnext on Volta.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{\"model.language_model.layers.0.mlp.experts\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}}}," ++ body35 ++ "}" });
    for ([_]u32{ 1, 2, 4 }) |tp| {
        const open_req: api.Open = .{ .dir = dir, .model_type = "qwen4_exp", .tp = tp };
        try std.testing.expectEqual(!@import("cuda").kernels.flashnext_qwen4_moe, isQwen4On(std.testing.allocator, io, open_req, false));
        try std.testing.expectEqual(!@import("cuda").kernels.flashnext_qwen4_moe, isSpecialOn(std.testing.allocator, io, open_req, false));
        try std.testing.expect(!isFlashNextQwen4MoeOn(std.testing.allocator, io, open_req, false));
        try std.testing.expect(!isQwen4On(std.testing.allocator, io, open_req, true));
        try std.testing.expect(!isSpecialOn(std.testing.allocator, io, open_req, true));
        try std.testing.expect(isFlashNextQwen4MoeOn(std.testing.allocator, io, open_req, true));
    }
    // Multi-SM -Dsm=70,86 build: isSpecialWith follows runtime capability (V100 -> Flash Next, Ampere -> Qwen4).
    const mixed: refusals.Targets = .{ .built_sm = null, .sms = &.{ 70, 86 }, .with_kernels = true };
    const cap_fn = struct {
        fn get(_: Allocator, device: ?u32, _: *[]const u8) !?u32 {
            return if ((device orelse 0) == 1) @as(u32, 70) else @as(u32, 86);
        }
    }.get;
    try std.testing.expect(!isSpecialWith(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp", .device = 1 }, mixed, cap_fn));
    try std.testing.expectEqual(!@import("cuda").kernels.flashnext_qwen4_moe, isSpecialWith(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp", .device = 0 }, mixed, cap_fn));
    // 35B MLX affine stays on flashnext, not qwen4.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"bits\":4,\"group_size\":32,\"mode\":\"affine\"}," ++ body35 ++ "}" });
    try std.testing.expect(!isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    // 125B Flash Next (hidden 2560, 512 experts) stays on flashnext across BF16, FP8 and NVFP4.
    const body125 = "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2560,\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ body125 ++ "}" });
    try std.testing.expect(!isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}," ++ body125 ++ "}" });
    try std.testing.expect(!isQwen4(std.testing.allocator, io, .{ .dir = dir, .model_type = "qwen4_exp" }));
}

test "CUDA aliases: native Qwen4 UTQ owns --mtp-drafts while other packs keep their refusal" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const pack = @import("qwen4").family.expert_pool_fixture.config;
    const start = comptime std.mem.indexOf(u8, pack, "\"quantization_config\"").?;
    const utq = pack[0..start] ++
        \\"mtp_num_hidden_layers":1,"quantization_config":{"quant_method":"utq","format":"utq.v1"}}
    ;
    var o: api.Open = .{ .dir = dir, .model_type = "qwen4_exp", .mtp_drafts = 2 };
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = pack });
    try t.expectStringStartsWith(backendRefusal(t.allocator, t.io, o).?, "--mtp-drafts: this CUDA family");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = utq });
    try t.expect(backendRefusal(t.allocator, t.io, o) == null);
    o.mtp_drafts = 16;
    try t.expectStringStartsWith(backendRefusal(t.allocator, t.io, o).?, "Qwen4: --mtp-drafts");
    o.mtp_drafts = 2;
    o.vision = .{};
    try t.expectStringStartsWith(backendRefusal(t.allocator, t.io, o).?, "Qwen4: --vision");
}
