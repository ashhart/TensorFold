//! model_index.json dispatch without a GPU: MOSS-Image opens, a registered video class and an unknown class refuse.
const std = @import("std");
const api = @import("engine_api");
const pipeline = @import("cuda_pipeline.zig");
const refusals = @import("cuda_refusal.zig");

fn noCapability(_: std.mem.Allocator, _: ?u32, _: *[]const u8) !?u32 {
    return null;
}

fn index(tmp: *std.testing.TmpDir, io: std.Io, a: std.mem.Allocator, text: []const u8) ![:0]u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = text });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

const targets: refusals.Targets = .{ .built_sm = null, .sms = &.{}, .with_kernels = false };
const open: api.Open = .{ .dir = ".", .model_type = "unknown" };

test "cuda pipeline dispatch: MOSS-Image's index opens its host, and no index stays a token family" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var moss = std.testing.tmpDir(.{});
    defer moss.cleanup();
    const dir = try index(&moss, io, a, "{\"_class_name\":\"MOSSImagePipeline\"}");
    const got = pipeline.detect(a, io, dir);
    try std.testing.expect(got.image_host == .moss_image and got.refusal == null);
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?pipeline.ImageHost, .moss_image), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, targets, noCapability, &problem));

    var none = std.testing.tmpDir(.{});
    defer none.cleanup();
    const token = try none.dir.realPathFileAlloc(io, ".", a);
    const empty = pipeline.detect(a, io, token);
    try std.testing.expect(empty.image_host == .none and empty.refusal == null);
    try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, .{ .dir = token, .model_type = "qwen3_5" }, targets, noCapability, &problem));
}

test "cuda pipeline dispatch: a registered video class and an unknown class refuse by name, never as a text model" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    for ([_]struct { []const u8, []const u8 }{
        .{ "{\"_class_name\":\"WanPipeline\"}", "WanPipeline" },
        .{ "{\"_class_name\":\"MadeUpPipeline\"}", "MadeUpPipeline" },
        .{ "{\"_class_name\":7}", "_class_name" },
    }) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try index(&tmp, io, a, case[0]);
        var problem: []const u8 = "";
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = open.model_type }, targets, noCapability, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, case[1]) != null);
        if (std.mem.eql(u8, case[1], "WanPipeline")) try std.testing.expect(std.mem.indexOf(u8, problem, "never opens as a text model") != null);
    }
}

test "cuda pipeline dispatch: Volta product refusal precedes image pipeline dispatch" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try index(&tmp, io, a, "{\"_class_name\":\"MOSSImagePipeline\"}");
    var problem: []const u8 = "";
    const volta: refusals.Targets = .{ .built_sm = 70, .sms = &.{70}, .with_kernels = true };
    try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, volta, noCapability, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "sm_70 product: MOSS-Image is not qualified") != null);
}

test "cuda pipeline dispatch: Volta refuses dense Qwen4 and admits plain Qwen4-35B NVFP4 at --tp 1/2/4" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const mixed: refusals.Targets = .{ .built_sm = null, .sms = &.{ 70, 86 }, .with_kernels = true };
    const volta: refusals.Targets = .{ .built_sm = 70, .sms = &.{70}, .with_kernels = true };
    const capability = struct {
        fn get(_: std.mem.Allocator, device: ?u32, _: *[]const u8) !?u32 {
            return if ((device orelse 0) == 1) @as(u32, 70) else @as(u32, 86);
        }
    }.get;
    for ([_][]const u8{ "qwen4", "qwen4_text" }) |model_type| {
        const on_volta: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1 };
        const on_ampere: api.Open = .{ .dir = dir, .model_type = model_type, .device = 0 };
        var problem: []const u8 = "";
        const expected = try std.fmt.allocPrint(a, "sm_70 product: {s} is not qualified", .{model_type});
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, on_volta, volta, noCapability, &problem));
        try std.testing.expectStringStartsWith(problem, expected);
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, on_volta, mixed, capability, &problem));
        try std.testing.expectStringStartsWith(problem, expected);
        problem = "";
        try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, on_ampere, mixed, capability, &problem));
        try std.testing.expectEqualStrings("", problem);
    }
    const body35 = "\"text_config\":{\"model_type\":\"qwen4_moe_text\",\"hidden_size\":2048,\"num_experts\":256,\"num_experts_per_tok\":8,\"moe_intermediate_size\":512}";
    const nvfp4 = "\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{\"model.language_model.layers.0.mlp.experts\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ nvfp4 ++ "," ++ body35 ++ "}" });
    for ([_][]const u8{ "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text" }) |model_type| {
        for ([_]u32{ 1, 2, 4 }) |world| {
            var problem: []const u8 = "";
            const plain: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1, .drafts = false, .tp = world, .rank = world - 1 };
            try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, plain, volta, noCapability, &problem));
            try std.testing.expectEqualStrings("", problem);
            try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, plain, mixed, capability, &problem));
            try std.testing.expectEqualStrings("", problem);
        }
        var problem: []const u8 = "";
        const drafted: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1, .drafts = true };
        try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, drafted, volta, noCapability, &problem));
        try std.testing.expectEqualStrings("", problem);
        const ext_draft: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1, .drafts = true, .drafter = "df" };
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, ext_draft, volta, noCapability, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter") != null);
        const tp3: api.Open = .{ .dir = dir, .model_type = model_type, .device = 1, .drafts = false, .tp = 3 };
        try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, tp3, mixed, capability, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, "--tp 1, --tp 2 or --tp 4") != null);
        problem = "";
        const on_ampere: api.Open = .{ .dir = dir, .model_type = model_type, .device = 0, .drafts = true, .tp = 2 };
        try std.testing.expectEqual(@as(?pipeline.ImageHost, .none), try pipeline.admit(a, io, on_ampere, mixed, capability, &problem));
        try std.testing.expectEqualStrings("", problem);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"," ++ body35 ++ "}" });
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "qwen4_exp", .device = 1, .drafts = false }, volta, noCapability, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "ModelOpt NVFP4") != null);
}

test "cuda pipeline dispatch: official LTX-2.5 split directory dispatches to ltx2 and refuses on Volta" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "text_encoders");
    try tmp.dir.createDirPath(io, "diffusion_models");
    try tmp.dir.writeFile(io, .{ .sub_path = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors", .data = "" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const got = pipeline.detect(a, io, dir);
    try std.testing.expect(got.image_host == .ltx2 and got.refusal == null);
    var problem: []const u8 = "";
    try std.testing.expectEqual(@as(?pipeline.ImageHost, .ltx2), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, targets, noCapability, &problem));
    const volta: refusals.Targets = .{ .built_sm = 70, .sms = &.{70}, .with_kernels = true };
    try std.testing.expectEqual(@as(?pipeline.ImageHost, null), try pipeline.admit(a, io, .{ .dir = dir, .model_type = "unknown" }, volta, noCapability, &problem));
}

test {
    _ = @import("ltx2_cuda_host.zig");
}

test "cuda pipeline dispatch: TF_FLASHNEXT_QSA_INT8 refuses capabilities 70 and 75 by name, admits 80" {
    const sm70 = @import("cuda_sm70_refusal.zig");
    const a = std.testing.allocator;
    const Env = struct {
        val: []const u8,
        pub fn get(self: @This(), k: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, k, "TF_FLASHNEXT_QSA_INT8")) self.val else null;
        }
    };
    const Fake = struct {
        var cap: u32 = 75;
        fn get(_: std.mem.Allocator, _: ?u32, _: *[]const u8) anyerror!?u32 {
            return cap;
        }
    };
    var problem: []const u8 = "";
    const fn_open: api.Open = .{ .dir = "d", .model_type = "qwen4_exp", .drafts = false };
    for ([_]u32{ 70, 75 }) |sm| {
        problem = "";
        try std.testing.expect(try sm70.qsaInt8StartupWith(a, Env{ .val = "1" }, fn_open, false, .{ .built_sm = sm, .sms = &.{sm} }, Fake.get, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, "TF_FLASHNEXT_QSA_INT8") != null);
        try std.testing.expect(!try sm70.qsaInt8StartupWith(a, Env{ .val = "0" }, fn_open, false, .{ .built_sm = sm, .sms = &.{sm} }, Fake.get, &problem));
    }
    try std.testing.expect(!try sm70.qsaInt8StartupWith(a, Env{ .val = "1" }, fn_open, false, .{ .built_sm = 80, .sms = &.{80} }, Fake.get, &problem));
    for ([_]u32{ 70, 75 }) |sm| {
        Fake.cap = sm;
        problem = "";
        try std.testing.expect(try sm70.qsaInt8StartupWith(a, Env{ .val = "1" }, fn_open, false, .{ .built_sm = null, .sms = &.{ 70, 75, 80 } }, Fake.get, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, "TF_FLASHNEXT_QSA_INT8") != null);
    }
    Fake.cap = 80;
    try std.testing.expect(!try sm70.qsaInt8StartupWith(a, Env{ .val = "1" }, fn_open, false, .{ .built_sm = null, .sms = &.{ 70, 75, 80 } }, Fake.get, &problem));
}
