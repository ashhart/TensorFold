//! The shared Diffusers pipeline registry's host tests: admission, tree checks, refusals, MOSS-Image's exact flags.
const std = @import("std");
const registry = @import("pipeline_registry.zig");

const Allocator = std.mem.Allocator;

/// A model_index.json naming `spec` with every required component as a valid diffusers pair.
fn indexFor(a: Allocator, spec: *const registry.Pipeline) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    try out.writer.print("{{\"_class_name\":\"{s}\",\"_diffusers_version\":\"0.38.0\"", .{spec.class_name});
    for (spec.components) |c| try out.writer.print(",\"{s}\":[\"pipeline_test\",\"{s}Component\"]", .{ c.name, c.name });
    try out.writer.writeAll("}");
    return out.written();
}

/// Writes `spec`'s complete checkpoint under `tmp`: model_index.json and every component's first marker.
fn fixture(tmp: *std.testing.TmpDir, io: std.Io, a: Allocator, spec: *const registry.Pipeline) ![:0]u8 {
    for (spec.components) |c| {
        try tmp.dir.createDirPath(io, c.name);
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ c.name, c.markers[0] }), .data = "{}" });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = try indexFor(a, spec) });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

fn componentPaths(a: Allocator, spec: *const registry.Pipeline) ![]const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    for (spec.components) |c| {
        try paths.append(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ c.name, c.markers[0] }));
    }
    return paths.items;
}

test "pipeline registry: MOSS-Image is native and every named video class is registered but not served" {
    const moss = registry.find("MOSSImagePipeline") orelse return error.NotRegistered;
    try std.testing.expect(registry.isMossImage(moss));
    try std.testing.expectEqual(registry.Kind.image, moss.kind);
    try std.testing.expect(moss.backend_ready);
    try std.testing.expect(std.mem.indexOf(u8, moss.backend_note, "CUDA") != null);
    for ([_][]const u8{ "WanPipeline", "WanImageToVideoPipeline", "LTXPipeline", "HunyuanVideoPipeline", "CogVideoXPipeline" }) |name| {
        const p = registry.find(name) orelse return error.NotRegistered;
        try std.testing.expectEqual(registry.Kind.video, p.kind);
        try std.testing.expect(!p.backend_ready);
        try std.testing.expect(std.mem.indexOf(u8, p.backend_note, "not served") != null);
    }
    try std.testing.expect(registry.find("QwenImage21Pipeline") == null);
    try std.testing.expect(registry.find("MOSSImagePipeline2") == null);
    try std.testing.expect(registry.find("") == null);
}

test "pipeline registry: every registered class admits its complete tree without a root config.json" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    for (&registry.pipelines) |*spec| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try fixture(&tmp, io, a, spec);
        var problem: []const u8 = "";
        const admitted = (try registry.admitDir(a, io, dir, &problem)) orelse return error.NotAdmitted;
        try std.testing.expectEqualStrings(spec.class_name, admitted.class_name);
        try std.testing.expectEqual(spec.kind, admitted.spec.kind);
        try std.testing.expectEqual(@as(usize, 0), problem.len);
    }
}

test "pipeline registry: a folder without model_index.json is not a pipeline, and one with a broken index is named" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\"}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    try std.testing.expect((try registry.admitDir(a, io, dir, &problem)) == null);
    try std.testing.expectEqual(@as(u8, 0), problem.len);
    try std.testing.expectEqual(registry.Detection.none, registry.detect(a, io, dir));

    try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = "{\"_class_name\": 4}" });
    try std.testing.expectError(error.IndexMissingClassName, registry.admitDir(a, io, dir, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "not a string") != null);
    const detected = registry.detect(a, io, dir);
    try std.testing.expect(std.mem.indexOf(u8, detected.broken, "not a string") != null);
}

test "pipeline registry: required, null, malformed, unknown, malformed-JSON and traversing entries are refused by name" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const base = "{\"_class_name\":\"MOSSImagePipeline\",\"transformer\":[\"pipeline_moss_image\",\"MOSSImageTransformer\"],\"text_encoder\":[\"transformers\",\"Qwen3_5Model\"],\"tokenizer\":[\"transformers\",\"Qwen2Tokenizer\"],\"vae\":[\"diffusers\",\"AutoencoderKLFlux2\"],\"scheduler\":[\"pipeline_moss_image\",\"MOSSImageScheduler\"]";
    const no_transformer = "{\"_class_name\":\"MOSSImagePipeline\",\"text_encoder\":[\"transformers\",\"Qwen3_5Model\"],\"tokenizer\":[\"transformers\",\"Qwen2Tokenizer\"],\"vae\":[\"diffusers\",\"AutoencoderKLFlux2\"],\"scheduler\":[\"pipeline_moss_image\",\"MOSSImageScheduler\"]";
    const cases = [_]struct { text: []const u8, want: anyerror, name: []const u8 }{
        .{ .text = "{\"_class_name\":\"MOSSImagePipeline\",\"text_encoder\":[\"a\",\"B\"],\"tokenizer\":[\"a\",\"B\"],\"vae\":[\"a\",\"B\"],\"scheduler\":[\"a\",\"B\"]}", .want = error.ComponentMissing, .name = "transformer" },
        .{ .text = no_transformer ++ ",\"transformer\":null}", .want = error.ComponentMissing, .name = "null" },
        .{ .text = no_transformer ++ ",\"transformer\":\"MOSSImageTransformer\"}", .want = error.ComponentNotPair, .name = "transformer" },
        .{ .text = base ++ ",\"../escape\":[\"diffusers\",\"X\"]}", .want = error.ComponentNameUnsafe, .name = "../escape" },
        .{ .text = base ++ ",\"foo/bar\":[\"diffusers\",\"X\"]}", .want = error.ComponentNameUnsafe, .name = "foo/bar" },
        .{ .text = base ++ ",\"a\\\\b\":[\"diffusers\",\"X\"]}", .want = error.ComponentNameUnsafe, .name = "a\\b" },
        .{ .text = base ++ ",\"\":[\"diffusers\",\"X\"]}", .want = error.ComponentNameUnsafe, .name = "<empty>" },
        .{ .text = "{\"_class_name\":\"WanPipeline\"}", .want = error.ComponentMissing, .name = "scheduler" },
        .{ .text = "{\"_class_name\":\"UnknownPipeline\"}", .want = error.IndexUnknownClassName, .name = "UnknownPipeline" },
        .{ .text = "[]", .want = error.IndexNotObject, .name = "JSON object" },
        .{ .text = "{", .want = error.IndexMalformed, .name = "JSON" },
        .{ .text = "{\"transformer\":[\"a\",\"B\"]}", .want = error.IndexMissingClassName, .name = "_class_name" },
    };
    for (cases) |case| {
        var problem: []const u8 = "";
        try std.testing.expectError(case.want, registry.admitText(a, case.text, &problem));
        if (std.mem.indexOf(u8, problem, case.name) == null) {
            std.debug.print("missing \"{s}\" in \"{s}\"\n", .{ case.name, problem });
            return error.MessageMissing;
        }
    }
}

test "pipeline registry: the disk tree must hold each component folder and marker, and stay inside the checkpoint" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const moss = registry.find("MOSSImagePipeline").?;

    var missing_file = std.testing.tmpDir(.{});
    defer missing_file.cleanup();
    const dir = try fixture(&missing_file, io, a, moss);
    try missing_file.dir.deleteFile(io, "vae/config.json");
    var problem: []const u8 = "";
    try std.testing.expectError(error.ComponentFileMissing, registry.admitDir(a, io, dir, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "vae") != null and std.mem.indexOf(u8, problem, "config.json") != null);

    var missing_dir = std.testing.tmpDir(.{});
    defer missing_dir.cleanup();
    const dir2 = try fixture(&missing_dir, io, a, moss);
    try missing_dir.dir.deleteTree(io, "scheduler");
    problem = "";
    try std.testing.expectError(error.ComponentMissing, registry.admitDir(a, io, dir2, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "scheduler") != null);

    var outside = std.testing.tmpDir(.{});
    defer outside.cleanup();
    try outside.dir.createDirPath(io, "transformer");
    try outside.dir.writeFile(io, .{ .sub_path = "transformer/config.json", .data = "{}" });
    const target = try outside.dir.realPathFileAlloc(io, "transformer", a);
    var linked = std.testing.tmpDir(.{});
    defer linked.cleanup();
    const dir3 = try fixture(&linked, io, a, moss);
    try linked.dir.deleteTree(io, "transformer");
    linked.dir.symLink(io, target, "transformer", .{ .is_directory = true }) catch |e| switch (e) {
        error.PermissionDenied, error.AccessDenied => return error.SkipZigTest, // Windows without the symlink privilege
        else => return e,
    };
    problem = "";
    try std.testing.expectError(error.ComponentOutsideRoot, registry.admitDir(a, io, dir3, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "outside the checkpoint") != null);
}

test "pipeline registry: the hub file list admits the same tree and names a missing component or marker" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const moss = registry.find("MOSSImagePipeline").?;
    const text = try indexFor(a, moss);

    const paths = try componentPaths(a, moss);
    var problem: []const u8 = "";
    const admitted = try registry.admitRemote(a, text, paths, &problem);
    try std.testing.expectEqualStrings("MOSSImagePipeline", admitted.class_name);

    var no_component: std.ArrayList([]const u8) = .empty;
    for (paths) |p| if (!std.mem.startsWith(u8, p, "vae/")) try no_component.append(a, p);
    try std.testing.expectError(error.ComponentMissing, registry.admitRemote(a, text, no_component.items, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "vae") != null);

    var no_marker: std.ArrayList([]const u8) = .empty;
    try no_marker.append(a, "transformer/weights.safetensors");
    for (paths) |p| if (!std.mem.eql(u8, p, "transformer/config.json") and p.len != 0 and !std.mem.eql(u8, p, "model_index.json")) try no_marker.append(a, p);
    try std.testing.expectError(error.ComponentFileMissing, registry.admitRemote(a, text, no_marker.items, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "transformer") != null);
}

test "pipeline registry: an oversized model_index.json is refused with its limit" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const file = try tmp.dir.createFile(io, "model_index.json", .{});
    try file.setLength(io, @intCast(registry.limit + 1));
    file.close(io);
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    try std.testing.expectError(error.IndexTooLarge, registry.admitDir(a, io, dir, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "over the 1048576-byte limit") != null);
}

test "pipeline registry: backend dispatch refuses a video class and an unknown class by name" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "model_index.json", .data = "{\"_class_name\":\"WanPipeline\"}" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const wan = registry.detect(a, io, dir).known;
    const why = try registry.notServed(a, wan);
    try std.testing.expect(std.mem.indexOf(u8, why, "WanPipeline") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "video") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "never opens as a text model") != null);
    const unknown = try registry.unknownClass(a, "MadeUpPipeline");
    try std.testing.expect(std.mem.indexOf(u8, unknown, "MadeUpPipeline") != null);
    try std.testing.expect(std.mem.indexOf(u8, unknown, "refusing to open it as a text model") != null);
}

/// The flags `mossImageRefusal` reads, shaped like engine_api.Open without importing the engine API.
const Flags = struct {
    drafter: ?[]const u8 = null,
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f32 = null,
    prompt_cache_gib: ?u32 = null,
    prompt_cache_over_cap: bool = false,
    keep: ?u32 = null,
    spill: Spill = .off,
    learn: ?[]const u8 = null,
    learn_conversations: bool = false,
    slide: bool = false,
    recall: bool = false,
    vision: ?u8 = null,
    tp: u32 = 1,
    rank: u32 = 0,
    record: ?[]const u8 = null,
    kv8: bool = false,
    prompt_int8: bool = false,
    context: ?i64 = null,
    max_frames: ?u32 = null,
    cfg_enabled: bool = false,
    cfg_batched: bool = false,
    lanes: u32 = 8,
    lanes_fixed: bool = false,
    segments: ?u32 = null,
    device: ?u32 = null,
    policy: []const u8 = "",
    speed_up: ?u8 = null,
    decode_share: ?u8 = null,
    loops: ?u32 = null,
    precision: ?u8 = null,
    rope_yarn: ?u8 = null,
    const Spill = enum { off, on };
};

test "pipeline registry: MOSS-Image's refusal sentences are the ones origin/main serves, word for word" {
    try std.testing.expect(registry.mossImageRefusal(Flags{}) == null);
    try std.testing.expect(registry.mossImageRefusal(Flags{ .prompt_cache_gib = 0, .keep = 0, .segments = 1, .device = 0 }) == null);
    try std.testing.expectEqualStrings(
        "--drafter loads a separate draft model, and MOSS-Image drafts no tokens: serve it without --drafter",
        registry.mossImageRefusal(Flags{ .drafter = "dir" }).?,
    );
    try std.testing.expectEqualStrings(
        "--context sizes a token family's window, and MOSS-Image takes a prompt's tokens from the request: serve it without --context",
        registry.mossImageRefusal(Flags{ .context = 8192 }).?,
    );
    try std.testing.expectEqualStrings(
        "--device: MOSS-Image's prompt encoder and image decoder load on CUDA device 0; serve it without --device or with 0",
        registry.mossImageRefusal(Flags{ .device = 1 }).?,
    );
    try std.testing.expectEqualStrings(
        "--vision loads a checkpoint's image tower, and MOSS-Image generates pictures and reads none of a request's: serve it without --vision",
        registry.mossImageRefusal(Flags{ .vision = 1 }).?,
    );
    const flags = [_]struct { Flags, []const u8 }{
        .{ .{ .mtp_drafts = 4 }, "--mtp-drafts" },
        .{ .{ .prompt_cache_gib = 4 }, "--prompt-cache-gib" },
        .{ .{ .keep = 8 }, "--checkpoint-slots" },
        .{ .{ .learn = "dir" }, "--learn" },
        .{ .{ .learn_conversations = true }, "--learn-conversations" },
        .{ .{ .slide = true }, "--slide" },
        .{ .{ .recall = true }, "--recall" },
        .{ .{ .tp = 2 }, "--tp" },
        .{ .{ .record = "dir" }, "--record" },
        .{ .{ .kv8 = true }, "--kv-cache" },
        .{ .{ .lanes = 4, .lanes_fixed = true }, "--parallel" },
        .{ .{ .segments = 4 }, "--segments" },
        .{ .{ .policy = "x" }, "--policy" },
    };
    for (flags) |case| try std.testing.expect(std.mem.indexOf(u8, registry.mossImageRefusal(case[0]).?, case[1]) != null);
}

test "pipeline registry: a video pipeline's shared flag refusal names the class and the first text flag" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const wan = registry.find("WanPipeline").?;
    try std.testing.expect((try registry.pipelineFlagRefusal(a, wan, Flags{})) == null);
    const why = (try registry.pipelineFlagRefusal(a, wan, Flags{ .drafter = "dir", .recall = true })).?;
    try std.testing.expect(std.mem.indexOf(u8, why, "WanPipeline") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "video") != null);
    try std.testing.expect(std.mem.indexOf(u8, why, "--drafter") != null);
}
