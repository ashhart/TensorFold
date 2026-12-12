//! Refuse unqualified Volta (sm_70) product combinations before dispatching to a model loader.
const std = @import("std");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const refusals = @import("cuda_refusal.zig");

/// Refuse unqualified sm_110 or sm_70 product combinations before dispatching to a model loader.
pub fn productStartup(
    a: std.mem.Allocator,
    io: std.Io,
    o: api.Open,
    moss_image: bool,
    targets: refusals.Targets,
    capability: *const fn (std.mem.Allocator, ?u32, *[]const u8) anyerror!?u32,
    problem: *[]const u8,
) !bool {
    if (try refusals.sm110Startup(a, io, o, moss_image, targets, capability, problem)) return true;
    return startup(a, io, o, moss_image, targets, capability, problem);
}

/// Check whether Volta product gating applies and refuse unqualified models, formats or multi-GPU runs.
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
        if (sm != 70) return false;
    } else {
        if (!targets.with_kernels) return false;
        if (targets.sms.len > 0 and std.mem.indexOfScalar(u32, targets.sms, 70) == null) return false;
        const fixed_device = moss_image or std.mem.eql(u8, o.model_type, "lfm2_vl");
        const selected = (try capability(a, if (fixed_device) 0 else o.device, problem)) orelse return true;
        if (selected != 70) return false;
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

fn strEq(obj: std.json.ObjectMap, key: []const u8, want: []const u8) bool {
    const v = obj.get(key) orelse return false;
    return v == .string and std.mem.eql(u8, v.string, want);
}

const Qwen4Kind = enum { none, qwen4_35b, flashnext_125b };

/// Classify `dir/config.json` as a 35B Qwen4-35B-A3B or 125B Qwen3.8-Flash-Next ModelOpt NVFP4 checkpoint.
fn qwen4Nvfp4Kind(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Qwen4Kind {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return .none;
    defer a.free(bytes);
    const doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return .none;
    defer doc.deinit();
    if (doc.value != .object) return .none;
    const root = doc.value.object;
    const text = if (root.get("text_config")) |v| (if (v == .object) v.object else return .none) else root;
    const kind: Qwen4Kind = if (intEq(text, "hidden_size", 2048) and intEq(text, "num_experts", 256) and
        intEq(text, "num_experts_per_tok", 8) and intEq(text, "moe_intermediate_size", 512))
        .qwen4_35b
    else if (intEq(text, "hidden_size", 2560) and intEq(text, "num_experts", 512) and
        intEq(text, "num_experts_per_tok", 10) and intEq(text, "moe_intermediate_size", 640))
        .flashnext_125b
    else
        return .none;
    const qv = root.get("quantization_config") orelse text.get("quantization_config") orelse return .none;
    if (qv != .object) return .none;
    const q = qv.object;
    if (!strEq(q, "quant_method", "modelopt") or !strEq(q, "quant_algo", "MIXED_PRECISION")) return .none;
    const qlv = q.get("quantized_layers") orelse return .none;
    if (qlv != .object) return .none;
    const ql = qlv.object;
    const ev = ql.get("model.language_model.layers.0.mlp.experts") orelse
        ql.get("language_model.model.layers.0.mlp.experts") orelse return .none;
    if (ev != .object) return .none;
    return if (strEq(ev.object, "quant_algo", "NVFP4") and intEq(ev.object, "group_size", 16)) kind else .none;
}

/// Volta serves single-GPU dense Qwen3.5 MLX affine-4, Qwen4-35B (--tp 1/2/4) and Flash Next 125B (--tp 4) NVFP4.
pub fn product(a: std.mem.Allocator, io: std.Io, o: api.Open, moss_image: bool, problem: *[]const u8) !bool {
    const model = if (moss_image) "MOSS-Image" else o.model_type;
    if (isQwen4Moe(model)) {
        if ((o.tp != 1 and o.tp != 2 and o.tp != 4) or o.rank >= o.tp) {
            problem.* = "sm_70 product: Qwen4/Flash Next on Volta serves --tp 1, --tp 2 or --tp 4 with --rank below --tp";
            return true;
        }
        problem.* = if (o.vision != null)
            "sm_70 product: --vision is not qualified; serve text without --vision"
        else if (o.precision == .full)
            "sm_70 product: --precision full is not qualified; use checkpoint precision"
        else if (o.slide)
            "sm_70 product: --slide is not qualified on Volta; omit it"
        else if (o.mtp_drafts != null or o.drafter != null)
            "sm_70 product: external --drafter and --mtp-drafts are not qualified for Qwen4/Flash Next on Volta; use the embedded MTP head or --no-drafts"
        else switch (try qwen4Nvfp4Kind(a, io, o.dir)) {
            .qwen4_35b => return false,
            .flashnext_125b => if (o.tp == 4)
                return false
            else
                "sm_70 product: Qwen3.8-Flash-Next 125B on Volta requires --tp 4 with --rank below 4",
            .none => "sm_70 product: use a Qwen4-35B-A3B or Qwen3.8-Flash-Next 125B ModelOpt NVFP4 checkpoint",
        };
        return true;
    }
    if (!std.mem.eql(u8, model, qwen35.native.model_type)) {
        problem.* = try std.fmt.allocPrint(a, "sm_70 product: {s} is not qualified; serve dense Qwen3.5 MLX affine 4-bit or Qwen4/Flash Next ModelOpt NVFP4 checkpoints", .{model});
        return true;
    }
    problem.* = if (o.tp != 1 or o.rank != 0)
        "sm_70 product: multi-GPU --tp and --rank are not qualified on Volta; serve on one GPU"
    else if (o.vision != null)
        "sm_70 product: --vision is not qualified; serve text without --vision"
    else if (o.precision == .full)
        "sm_70 product: --precision full is not qualified; use checkpoint precision"
    else if (o.mtp_drafts != null)
        "sm_70 product: --mtp-drafts is not qualified; serve plain or with a DFlash2 --drafter"
    else if (o.drafter != null and o.drafter_bits != 4)
        "sm_70 product: --drafter-bits must be 4 for the qualified DFlash2 path"
    else if (!@import("qwen35").sm70_modes.admitsGeometry(try qwen35.geometry.Geometry.read(a, io, o.dir)))
        "sm_70 product: use a dense Qwen3.5 MLX affine 4-bit/group-64 checkpoint (NVFP4, EXL3, TFQ and MoE need sm_80+)"
    else
        return false;
    return true;
}

test "sm_70 product: refuses other families, multi-GPU, vision, full precision and MTP drafts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, &problem));
    a.free(problem);
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .tp = 2 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "multi-GPU") != null);
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .precision = .full }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .mtp_drafts = 2 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .drafter = "df", .drafter_bits = 8 }, false, &problem));
}

test "sm_70 product: admits Qwen4-35B (--tp 1/2/4) and Flash Next 125B (--tp 4) NVFP4 with embedded MTP or --no-drafts" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const body35 = "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_experts\":256,\"num_experts_per_tok\":8,\"moe_intermediate_size\":512}";
    const nvfp4 = "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{\"model.language_model.layers.0.mlp.experts\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ nvfp4 ++ "," ++ body35 ++ "}" });
    var problem: []const u8 = "";
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false }, false, &problem));
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true }, false, &problem));
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 2, .rank = 1 }, false, &problem));
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true, .tp = 4, .rank = 3 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true, .drafter = "df" }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter") != null);
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true, .mtp_drafts = 4 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--mtp-drafts") != null);
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 3 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 4, .rank = 4 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .slide = true }, false, &problem));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ body35 ++ "}" });
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false }, false, &problem));
    const body125 = "\"text_config\":{\"model_type\":\"qwen4_exp_text\",\"hidden_size\":2560,\"num_experts\":512,\"num_experts_per_tok\":10,\"moe_intermediate_size\":640}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"," ++ nvfp4 ++ "," ++ body125 ++ "}" });
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 4, .rank = 3 }, false, &problem));
    try std.testing.expect(!try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true, .tp = 4, .rank = 0 }, false, &problem));
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 1 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 4") != null);
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = false, .tp = 2, .rank = 1 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 4") != null);
    try std.testing.expect(try product(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .drafts = true, .tp = 4, .drafter = "df" }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter") != null);
}

test "sm_70 startup: gates -Dgpu=sm_70, -Dsm=70, -Dsm=70,86 and prebuilt -Dfatbins; skips release multi-SM" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Fake = struct {
        var calls: usize = 0;
        var cap: u32 = 70;
        fn get(_: std.mem.Allocator, _: ?u32, _: *[]const u8) anyerror!?u32 {
            calls += 1;
            return cap;
        }
    };
    var problem: []const u8 = "";
    Fake.calls = 0;
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{}, .with_kernels = false }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{ 80, 86, 110, 120, 121 } }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 0), Fake.calls);
    try std.testing.expect(try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{70} }, Fake.get, &problem));
    a.free(problem);
    try std.testing.expectEqual(@as(usize, 1), Fake.calls);
    try std.testing.expect(try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{} }, Fake.get, &problem));
    a.free(problem);
    try std.testing.expectEqual(@as(usize, 2), Fake.calls);
    Fake.cap = 86;
    try std.testing.expect(!try startup(a, io, .{ .dir = "d", .model_type = "nemotron_h" }, false, .{ .built_sm = null, .sms = &.{ 70, 86 } }, Fake.get, &problem));
    try std.testing.expectEqual(@as(usize, 3), Fake.calls);
}
