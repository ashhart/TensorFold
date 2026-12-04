//! The `info` command: one checkpoint's family, format, context, weights size and memory floor or startup budget.
const std = @import("std");
const info_qwen4 = @import("info_qwen4.zig");
const Allocator = std.mem.Allocator;
const hub = @import("hub.zig");
const core = @import("core");
const registry = core.pipeline_registry;
const checkpoint = if (@hasDecl(core, "checkpoint_host")) core.checkpoint_host else core.checkpoint;

pub const GiB: u64 = 1 << 30;

/// The same reserve the native residency and preflight bounds keep.
pub const runtime_margin = @import("sys").memory_policy.margin;

/// A start `info` prices: --context and --parallel as `serve` reads them.
pub const Start = struct { context: ?i64 = null, streams: u32 = 8, fixed: bool = false };

/// `[--context N] [--parallel N|auto]`; null on anything else.
pub fn parseStart(args: []const []const u8) ?Start {
    var s: Start = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        if (i + 1 == args.len) return null;
        const v = std.mem.trim(u8, args[i + 1], " ");
        if (std.mem.eql(u8, args[i], "--context")) {
            s.context = std.fmt.parseInt(i64, v, 10) catch return null;
        } else if (!std.mem.eql(u8, args[i], "--parallel")) {
            return null;
        } else if (std.ascii.eqlIgnoreCase(v, "auto")) {
            s.streams = 8;
            s.fixed = false;
        } else {
            const n = std.fmt.parseInt(i64, v, 10) catch return null;
            s.streams = @intCast(@max(1, @min(n, 4096)));
            s.fixed = true;
        }
    }
    return s;
}

/// Prints what a Zig family would serve from `model` (a directory or a cached repo id); returns the process exit code.
pub fn run(a: Allocator, io: std.Io, out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, model: []const u8) !u8 {
    return runStart(a, io, out, env, override, model, .{});
}

/// `run`, with `serve`'s startup charge priced at `start` where the engine has one.
pub fn runStart(a: Allocator, io: std.Io, out: *std.Io.Writer, env: ?*const std.process.Environ.Map, override: ?[]const u8, model: []const u8, start: Start) !u8 {
    const dir: []const u8 = blk: {
        if (hub.isDir(io, model)) break :blk model;
        const at = std.mem.indexOfScalar(u8, model, '@');
        const id = if (at) |i| model[0..i] else model;
        const revision = if (at) |i| model[i + 1 ..] else null;
        if (hub.isRepoIdLike(id) and (revision == null or hub.revisionOk(revision.?))) {
            const root = try hub.cacheDir(a, env, override);
            if (try hub.cachedSnapshotRev(a, io, root, id, revision)) |snapshot| break :blk snapshot;
            try out.print("{s} is not in the Hugging Face cache; run: tensorfold pull {s}\n", .{ model, model });
            return 1;
        }
        try out.print("{s} is neither a directory nor a Hugging Face repo id (owner/name[@revision])\n", .{model});
        return 1;
    };
    if (try pipelineInfo(a, io, out, model, dir)) |code| return code;
    var problem: []const u8 = "";
    const bytes = @import("checkpoint_config").read(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        try out.print("{s}: {s}\n", .{ model, problem });
        return 1;
    };
    defer if (bytes) |b| a.free(b);
    const model_type = hub.modelType(a, io, dir);
    if (std.mem.eql(u8, model_type, "qwen4_exp")) {
        if (bytes) |b| if (try info_qwen4.report(a, io, out, dir, b)) |code| return code;
    }
    const family = hub.family(model_type) orelse {
        try out.print("{s}: no registered Zig family serves model_type {s}; the 0.6 line may: tensorfold@0.6\n", .{ model, model_type });
        return 1;
    };
    const flash_metal = @import("builtin").os.tag == .macos and std.mem.eql(u8, model_type, "qwen4_exp");
    const on_disk = if (flash_metal) try @import("flashnext_memory").weightBytes(checkpoint, a, io, dir) else try hub.sizeOf(a, io, dir);
    // Qwen4 reads its PLE lookup tables from the mapped files: price only what it holds in GPU memory.
    const weights = if (flash_metal) on_disk else try @import("resident.zig").residentBytes(a, io, dir, model_type, on_disk);
    const details = hub.configDetails(a, io, dir);
    defer if (details.modelopt_formats) |formats| {
        for (formats) |format| a.free(format);
        a.free(formats);
    };
    const title = if (details.is_bolt) "Nemotron 3.5 Bolt" else family.title;
    try out.print("family: {s} ({s})\n", .{ title, family.model_type });
    if (hub.quantization(a, io, dir)) |q| {
        try out.print("format: {d}-bit, group {d}\n", .{ q.bits, q.group });
    } else if (details.modelopt_formats) |formats| {
        if (formats.len == 1) {
            try out.print("format: modelopt {s}\n", .{formats[0]});
        } else {
            try out.writeAll("format: modelopt mixed precision (");
            for (formats, 0..) |format, i| {
                if (i != 0) try out.writeAll(", ");
                try out.writeAll(format);
            }
            try out.writeAll(")\n");
        }
    } else {
        try out.print("format: full precision\n", .{});
    }
    if (hub.configInt(a, io, dir, "max_position_embeddings")) |context| {
        try out.print("context: {d}\n", .{context});
    }
    if (weights < on_disk) {
        try out.print("weights: {d:.2} GiB ({d} bytes) in GPU memory\n", .{ gib(weights), weights });
        try out.print("on disk: {d:.2} GiB ({d} bytes); its PLE lookup tables ({d} bytes) stay on disk, read in place\n", .{ gib(on_disk), on_disk, on_disk - weights });
    } else try out.print("weights: {d:.2} GiB ({d} bytes)\n", .{ @as(f64, @floatFromInt(weights)) / GiB, weights });
    if (flash_metal) {
        const memory = @import("flashnext_memory");
        const inventory = try memory.weights_plan.read(core.Checkpoint, core.quant.mlx, a, io, dir);
        const plan = try memory.budgetForShape(inventory.shape, inventory.has_mtp, weights, inventory.shape.defaultCapacity(), inventory, 0);
        try out.print("startup budget: {d:.2} GiB (conservative raw/packed text weights, both prompt planes/selectors, KV/state, keepalive and {d} GiB runtime reserve; trained window)\n", .{ @as(f64, @floatFromInt(plan.steady)) / GiB, runtime_margin >> 30 });
        try out.print("cold pack budget: {d:.2} GiB (source pages, one output phase and conversion scratch; skipped with a validated pack; vision and requested storage are additional at load)\n", .{@as(f64, @floatFromInt(plan.building)) / GiB});
    } else if (try qwen27(a, io, out, model_type, dir, weights, start)) |code| return code else try out.print("memory floor: {d:.2} GiB (weights plus a {d:.2} GiB runtime margin)\n", .{
        @as(f64, @floatFromInt(weights + runtime_margin)) / GiB,
        @as(f64, @floatFromInt(runtime_margin)) / GiB,
    });
    return 0;
}

/// Prints a registered Diffusers pipeline's class, modality, subcomponents and backend; null without model_index.json.
pub fn pipelineInfo(a: Allocator, io: std.Io, out: *std.Io.Writer, model: []const u8, dir: []const u8) !?u8 {
    var problem: []const u8 = "";
    const admitted = registry.admitDir(a, io, dir, &problem) catch |e| {
        if (e == error.OutOfMemory) return e;
        defer if (problem.len > 0) a.free(problem);
        try out.print("{s}: {s}\n", .{ model, problem });
        return 1;
    };
    const adm = admitted orelse return null;
    defer a.free(adm.class_name);
    try out.print("pipeline: {s} ({s}, Diffusers model_index.json)\n", .{ adm.class_name, @tagName(adm.spec.kind) });
    try out.writeAll("subcomponents: ");
    for (adm.spec.components, 0..) |c, i| {
        if (i != 0) try out.writeAll(", ");
        try out.writeAll(c.name);
    }
    try out.print("\nbackend: {s}\n", .{adm.spec.backend_note});
    return 0;
}

/// The Qwen3.8-27B-class startup lines from `serve`'s own charge; null where this build's engines have none.
fn qwen27(a: Allocator, io: std.Io, out: *std.Io.Writer, model_type: []const u8, dir: []const u8, weights: u64, s: Start) !?u8 {
    const engines = @import("native_engines");
    if (comptime !@hasDecl(engines, "qwen27Budget")) return null;
    var problem: []const u8 = "";
    const b = (engines.qwen27Budget(a, io, model_type, dir, weights, s.context, s.streams, s.fixed, &problem) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (err == error.ContextFull) {
            try out.writeAll("startup budget: not priced (--context is past this checkpoint's max_position_embeddings)\n");
            return 1;
        }
        // a checkpoint the engine can't price keeps the floor
        try out.print("startup budget: not priced ({s})\n", .{@errorName(err)});
        return null;
    }) orelse {
        if (problem.len == 0) return null;
        try out.print("startup budget: not priced ({s})\n", .{problem});
        return 1;
    };
    const charged = if (b.slots == 0) b.streams else b.slots;
    try out.print("startup budget: {d:.2} GiB at --context {d}: weights, {d} stream{s} of KV and state, {d}-row prompt scratch (no drafter or images)\n", .{ gib(b.total), b.context, charged, if (charged == 1) "" else "s", b.rows });
    const set = gib(b.working_set);
    const margin = gib(engines.qwen27_margin(b.working_set));
    const an = if (margin >= 8) "an" else "a"; // only the clamped 8.0 GiB margin starts with a vowel sound
    if (b.slots == b.streams) {
        try out.print("this Mac: fits beside its {d:.1} GiB Metal working set and {s} {d:.1} GiB margin\n", .{ set, an, margin });
    } else if (b.slots == 0) {
        try out.print("this Mac: not one stream fits its {d:.1} GiB Metal working set with {s} {d:.1} GiB margin; serve refuses: lower --context\n", .{ set, an, margin });
    } else if (s.fixed) {
        try out.print("this Mac: {d} of --parallel {d} fit its {d:.1} GiB Metal working set with {s} {d:.1} GiB margin; serve refuses: lower --parallel or --context\n", .{ b.slots, b.streams, set, an, margin });
    } else try out.print("this Mac: {d} of {d} streams fit its {d:.1} GiB Metal working set with {s} {d:.1} GiB margin; serve starts {d}\n", .{ b.slots, b.streams, set, an, margin, b.slots });
    return 0;
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / GiB;
}

test "info prints family, format, context, weights and floor for a cached checkpoint" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = std.testing.io;
    const root = try std.fmt.allocPrint(a, ".tf-info-test-{d}", .{std.Io.Clock.awake.now(io).toNanoseconds()});
    defer std.Io.Dir.cwd().deleteTree(io, root) catch {};
    const w = std.Io.Dir.cwd();
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1" }));
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/refs/main" }), .data = "rev1" });
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/config.json" }), .data = "{\"model_type\": \"qwen4_exp\", \"quantization\": {\"bits\": 6, \"group_size\": 32}, \"max_position_embeddings\": 65536}" });
    var weights: [8192]u8 = undefined;
    @memset(&weights, 'x');
    const header = "{\"language_model.fixture\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}";
    const model_bytes = try a.alloc(u8, 8 + header.len + weights.len);
    std.mem.writeInt(u64, model_bytes[0..8], header.len, .little);
    @memcpy(model_bytes[8..][0..header.len], header);
    @memcpy(model_bytes[8 + header.len ..], &weights);
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Flash/snapshots/rev1/model.safetensors" }), .data = model_bytes });

    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, "Org/Flash"));
    try std.testing.expect(has(out.written(), "family: Qwen3.8 Flash Next (qwen4_exp)"));
    try std.testing.expect(has(out.written(), "format: 6-bit, group 32"));
    try std.testing.expect(has(out.written(), "context: 65536"));
    try std.testing.expect(has(out.written(), try std.fmt.allocPrint(a, "weights: 0.00 GiB ({d} bytes)", .{model_bytes.len + (if (@import("builtin").os.tag == .macos) @as(usize, 0) else @as(usize, 108))})));
    if (@import("builtin").os.tag == .macos) {
        try std.testing.expect(has(out.written(), "startup budget:"));
        try std.testing.expect(has(out.written(), "conservative raw/packed text weights"));
        try std.testing.expect(has(out.written(), "cold pack budget:"));
        try std.testing.expect(has(out.written(), "skipped with a validated pack"));
        try std.testing.expect(has(out.written(), "both prompt planes/selectors, KV/state"));
    } else try std.testing.expect(has(out.written(), "memory floor: 2.00 GiB"));

    var refused: std.Io.Writer.Allocating = .init(a);
    try w.createDirPath(io, try std.fs.path.join(a, &.{ root, "models--Org--Draft/snapshots/rev2" }));
    try w.writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ root, "models--Org--Draft/snapshots/rev2/config.json" }), .data = "{\"model_type\": \"gemma3n\"}" });
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &refused.writer, null, root, "Org/Draft"));
    try std.testing.expect(has(refused.written(), "no registered Zig family serves model_type gemma3n"));
}

test "info names a Qwen4 pack's GPU-resident bytes and leaves other families' lines whole" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    if (hub.family("qwen4") == null or hub.family("qwen4_text") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const shard = @import("resident.zig").shard;
    const pre = "model.language_model.layers.1.ple.ple_embedding.";
    try shard(a, io, tmp.dir, "model-00001-of-00002.safetensors", &.{ .{ pre ++ "ngram_embedding.shard_0.weight", 4096 }, .{ pre ++ "ngram_embedding.shard_1.weight", 2048 } });
    try shard(a, io, tmp.dir, "model-00002-of-00002.safetensors", &.{ .{ "model.language_model.embed_tokens.weight", 512 }, .{ pre ++ "ngram_heads_offsets", 16 } });
    for ([_][]const u8{ "qwen4", "qwen4_text" }) |model_type| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{model_type}) });
        const total = try hub.sizeOf(a, io, dir);
        const held = total - 6144;
        var out: std.Io.Writer.Allocating = .init(a);
        try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(has(out.written(), try std.fmt.allocPrint(a, "weights: 0.00 GiB ({d} bytes) in GPU memory\n", .{held})));
        try std.testing.expect(has(out.written(), try std.fmt.allocPrint(a, "on disk: 0.00 GiB ({d} bytes); its PLE lookup tables (6144 bytes) stay on disk, read in place\n", .{total})));
        try std.testing.expect(has(out.written(), try std.fmt.allocPrint(a, "memory floor: {d:.2} GiB", .{gib(held + runtime_margin)})));
    }
    // Another family with the same tensor names keeps its whole snapshot and its one weights line.
    if (hub.family("nemotron_h") == null) return;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"nemotron_h\"}" });
    const total = try hub.sizeOf(a, io, dir);
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(has(out.written(), try std.fmt.allocPrint(a, "weights: 0.00 GiB ({d} bytes)\nmemory floor: {d:.2} GiB", .{ total, gib(total + runtime_margin) })));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "on disk:") == null);
}

/// Prices a weightless-but-valid MLX checkpoint whose text_config declares the given Flash Next geometry.
fn priceFlash(a: Allocator, io: std.Io, model_type: []const u8, text: []const u8) ![]const u8 {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const config = try std.fmt.allocPrint(a, "{{\"model_type\": \"{s}\", \"quantization\": {{\"bits\": 8, \"group_size\": 64}}, \"text_config\": {{{s}}}}}", .{ model_type, text });
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    var weights: [8192]u8 = undefined;
    @memset(&weights, 'x');
    const header = "{\"language_model.fixture\":{\"dtype\":\"U8\",\"shape\":[8192],\"data_offsets\":[0,8192]}}";
    const model_bytes = try a.alloc(u8, 8 + header.len + weights.len);
    std.mem.writeInt(u64, model_bytes[0..8], header.len, .little);
    @memcpy(model_bytes[8..][0..header.len], header);
    @memcpy(model_bytes[8 + header.len ..], &weights);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = model_bytes });
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
    return out.written();
}

test "info prints family and a smaller startup budget for the 35B shape than the 125B at equal weights" {
    if (@import("builtin").os.tag != .macos) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const small = try priceFlash(a, io, "qwen4_moe",
        \\"hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
        \\"linear_num_value_heads": 32, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
        \\"shared_expert_intermediate_size": 512, "hc_lowrank": 256
    );
    const large = try priceFlash(a, io, "qwen4_exp",
        \\"hidden_size": 2560, "num_hidden_layers": 48, "num_attention_heads": 24, "num_key_value_heads": 2,
        \\"linear_num_value_heads": 48, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
        \\"shared_expert_intermediate_size": 640, "hc_lowrank": 320
    );
    try std.testing.expect(has(small, "family: Qwen3.8 Flash Next (qwen4_exp)"));
    try std.testing.expect(has(small, "startup budget:"));
    try std.testing.expect(has(large, "startup budget:"));
    try std.testing.expect(gibOf(small) > 0);
    try std.testing.expect(gibOf(small) < gibOf(large));
}

test "hub revisions: info rejects invalid revisions and accepts named refs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const config = "{\"model_type\":\"nemotron_h\",\"max_position_embeddings\":1111}";
    try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha);
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/snapshots/" ++ sha ++ "/config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/snapshots/config.json", .data = config });
    try tmp.dir.createDirPath(io, "models--Org--Repo/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/refs/release-1.2_3", .data = sha ++ "\n" });
    var out: std.Io.Writer.Allocating = .init(a);
    for ([_][]const u8{ "", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a..b", "a@b" }) |revision| {
        out.clearRetainingCapacity();
        const model = try std.fmt.allocPrint(a, "Org/Repo@{s}", .{revision});
        try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, root, model));
        try std.testing.expect(has(out.written(), "neither a directory nor a Hugging Face repo id"));
    }
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, "Org/Repo@release-1.2_3"));
    try std.testing.expect(has(out.written(), "context: 1111\n"));
    const snapshot = try std.fs.path.join(a, &.{ root, "models--Org--Repo/snapshots/" ++ sha });
    const expected = try a.dupe(u8, out.written());
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, snapshot));
    try std.testing.expectEqualStrings(expected, out.written());
    try tmp.dir.createDirPath(io, "models/x@7b");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/x@7b/config.json", .data = config });
    const local = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/models/x@7b", .{tmp.sub_path});
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, root, local));
    try std.testing.expectEqualStrings(expected, out.written());
}

fn checkPinnedInfo(present: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const sha_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const sha_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    if (present) {
        try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha_a);
        try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/snapshots/" ++ sha_a ++ "/config.json", .data = "{\"model_type\":\"nemotron_h\",\"max_position_embeddings\":1111}" });
    }
    try tmp.dir.createDirPath(io, "models--Org--Repo/snapshots/" ++ sha_b);
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/snapshots/" ++ sha_b ++ "/config.json", .data = "{\"model_type\":\"nemotron_h\",\"max_position_embeddings\":2222}" });
    try tmp.dir.createDirPath(io, "models--Org--Repo/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "models--Org--Repo/refs/" ++ sha_a, .data = sha_b ++ "\n" });
    var out: std.Io.Writer.Allocating = .init(a);
    const code = try run(a, io, &out.writer, null, root, "Org/Repo@" ++ sha_a);
    try std.testing.expectEqual(@as(u8, if (present) 0 else 1), code);
    try std.testing.expect(has(out.written(), if (present) "context: 1111\n" else "is not in the Hugging Face cache"));
}

test "hub revisions: info uses the full SHA snapshot despite a conflicting ref" {
    try checkPinnedInfo(true);
}

test "hub revisions: info refuses a missing full SHA despite a conflicting ref" {
    try checkPinnedInfo(false);
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn runConfig(a: Allocator, io: std.Io, config: []const u8) ![]const u8 {
    if (hub.family("nemotron_h_omni") == null) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
    return out.toOwnedSlice();
}

test "info names Bolt and its sorted modelopt formats" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{
        \\  "model_type": "nemotron_h_omni",
        \\  "llm_config": {"model_type": "nemotron_h_puzzle"},
        \\  "quantization_config": {
        \\    "quant_algo": "MIXED_PRECISION",
        \\    "quantized_layers": {
        \\      "language_model.layers.0": {"quant_algo": "Q8_0"},
        \\      "language_model.layers.1": {"quant_algo": "IQ2_XXS"},
        \\      "language_model.layers.2": {"quant_algo": "W4A16_NVFP4"},
        \\      "language_model.lm_head": {"quant_algo": "Q8_0"}
        \\    },
        \\    "config_groups": {
        \\      "group_0": {"quant_algo": "Q8_0", "targets": ["*lm_head*"]},
        \\      "group_1": {"weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}, "targets": ["*mlp*"]},
        \\      "group_2": {"quant_algo": "IQ2_XXS", "targets": ["*experts*"]}
        \\    }
        \\  }
        \\}
    );
    try std.testing.expect(has(output, "family: Nemotron 3.5 Bolt (nemotron_h_omni)"));
    try std.testing.expect(has(output, "format: modelopt mixed precision (IQ2_XXS, Q8_0, W4A16_NVFP4)"));
}

test "info reads one modelopt algorithm without quantized layers" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":"NVFP4"}}
    );
    try std.testing.expect(has(output, "format: modelopt NVFP4"));
}

test "info treats an empty modelopt layer algorithm as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{"quant_algo":""}}}}
    );
    try std.testing.expect(has(output, "format: full precision"));
}

test "info treats an empty modelopt config algorithm as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":""}}
    );
    try std.testing.expect(has(output, "format: full precision"));
}

test "info treats malformed modelopt metadata as full precision" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    for ([_][]const u8{
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":[]}}
        ,
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quantized_layers":{"layer":{}}}}
        ,
        \\{"model_type":"nemotron_h_omni","quantization_config":{"quant_algo":4}}
        ,
    }) |config| {
        const output = try runConfig(a, io, config);
        try std.testing.expect(has(output, "format: full precision"));
    }
}

test "info keeps the Super VL title" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"nemotron_h_omni","llm_config":{"model_type":"nemotron_h"}}
    );
    try std.testing.expect(has(output, "family: Nemotron 3.5 Super VL (nemotron_h_omni)"));
    try std.testing.expect(has(output, "format: full precision"));
}

test "info keeps MLX format precedence over modelopt" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const output = try runConfig(arena.allocator(), std.testing.io,
        \\{"model_type":"nemotron_h_omni","quantization":{"bits":4,"group_size":64},"quantization_config":{"quant_algo":"NVFP4"}}
    );
    try std.testing.expect(has(output, "format: 4-bit, group 64"));
}

test "issue 934: info reads the same large config and reports an oversized config with its limit" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const bytes = try a.alloc(u8, 8_668_620);
    @memset(bytes, ' ');
    const prefix = "{\"model_type\":\"nemotron_h_omni\",\"max_position_embeddings\":65536}";
    @memcpy(bytes[0..prefix.len], prefix);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
    var out: std.Io.Writer.Allocating = .init(a);
    if (hub.family("nemotron_h_omni") != null) {
        try std.testing.expectEqual(@as(u8, 0), try run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(has(out.written(), "family: Nemotron 3.5 Super VL (nemotron_h_omni)"));
        try std.testing.expect(has(out.written(), "context: 65536"));
    } else { // a platform that serves no Super VL: the model type still came from the whole large config
        try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, null, dir));
        try std.testing.expect(has(out.written(), "serves model_type nemotron_h_omni"));
    }
    const file = try tmp.dir.createFile(io, "config.json", .{});
    try file.setLength(io, 67_108_865);
    file.close(io);
    out.clearRetainingCapacity();
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &out.writer, null, null, dir));
    try std.testing.expect(has(out.written(), "config.json is 67108865 bytes, over the 67108864-byte limit"));
}

test "info --context and --parallel parse as serve reads them" {
    const t = std.testing;
    try t.expectEqualDeep(Start{}, parseStart(&.{}).?);
    try t.expectEqualDeep(Start{ .context = 65536 }, parseStart(&.{ "--context", "65536" }).?);
    try t.expectEqualDeep(Start{ .context = 8192, .streams = 2, .fixed = true }, parseStart(&.{ "--parallel", "2", "--context", "8192" }).?);
    try t.expectEqualDeep(Start{ .streams = 1, .fixed = true }, parseStart(&.{ "--parallel", "0" }).?);
    try t.expectEqualDeep(Start{}, parseStart(&.{ "--parallel", "AUTO" }).?);
    for ([_][]const []const u8{ &.{"--context"}, &.{ "--context", "lots" }, &.{ "--parallel", "two" }, &.{ "--drafter", "x" } }) |bad| try t.expect(parseStart(bad) == null);
}

/// Prices the 27B's config at `start` with the working set capped at `cap_gib`.
fn price27(a: Allocator, io: std.Io, dir: []const u8, cap_gib: u64, start: Start) !struct { code: u8, text: []const u8 } {
    const env = @import("sys").env;
    const cap = try std.fmt.allocPrintSentinel(a, "{d}", .{cap_gib << 30}, 0);
    _ = env.setenv("TF_QWEN27_WORKING_SET_BYTES", cap, 1);
    defer _ = env.unsetenv("TF_QWEN27_WORKING_SET_BYTES");
    var out: std.Io.Writer.Allocating = .init(a);
    const code = try runStart(a, io, &out.writer, null, null, dir, start);
    return .{ .code = code, .text = out.written() };
}

test "info prices a Qwen3.8-27B start from serve's charge: context, streams and the Mac's working set" {
    if (comptime !@hasDecl(@import("native_engines"), "qwen27Budget")) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen3_5","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,"vocab_size":248320,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":0.000001,"partial_rotary_factor":0.25,"rope_theta":10000000,"full_attention_interval":4,"max_position_embeddings":262144,"eos_token_id":248046}
    });
    const small = try price27(a, io, dir, 4096, .{ .context = 8192, .streams = 1, .fixed = true });
    try std.testing.expectEqual(@as(u8, 0), small.code);
    try std.testing.expect(has(small.text, "startup budget: "));
    try std.testing.expect(has(small.text, " at --context 8192: weights, 1 stream of KV and state, "));
    try std.testing.expect(has(small.text, "this Mac: fits beside its "));
    try std.testing.expect(std.mem.indexOf(u8, small.text, "memory floor") == null);
    const big = try price27(a, io, dir, 4096, .{ .context = 262144, .streams = 1, .fixed = true });
    // 16 attention layers of 4x256 K and V at 262,144 tokens
    try std.testing.expect(gibOf(big.text) > gibOf(small.text) + 10);
    const two = try price27(a, io, dir, 4096, .{ .context = 8192, .streams = 2, .fixed = true });
    try std.testing.expect(has(two.text, "2 streams of KV and state"));
    try std.testing.expect(gibOf(two.text) > gibOf(small.text));
    const tight = try price27(a, io, dir, 2, .{ .context = 8192, .streams = 1, .fixed = true });
    try std.testing.expect(has(tight.text, "not one stream fits its 2.0 GiB Metal working set with a 1.0 GiB margin; serve refuses"));
    const auto = try price27(a, io, dir, 4096, .{ .context = 8192 });
    try std.testing.expect(has(auto.text, "8 streams of KV and state"));
    const past = try price27(a, io, dir, 4096, .{ .context = 300000 });
    try std.testing.expectEqual(@as(u8, 1), past.code);
    try std.testing.expect(has(past.text, "--context 300000 is outside this Qwen checkpoint's 1 to 262,144 tokens"));
    // a shape the engine refuses (16 query heads over 2 KV heads) keeps the floor
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen3_5","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,"vocab_size":248320,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":0.000001,"partial_rotary_factor":0.25,"rope_theta":10000000,"full_attention_interval":4,"max_position_embeddings":262144,"eos_token_id":248046}
    });
    const refused = try price27(a, io, dir, 4096, .{});
    try std.testing.expectEqual(@as(u8, 0), refused.code);
    try std.testing.expect(has(refused.text, "startup budget: not priced ("));
    try std.testing.expect(has(refused.text, "memory floor: "));
}

/// The GiB figure of a "startup budget: X GiB" line.
fn gibOf(text: []const u8) f64 {
    const at = (std.mem.indexOf(u8, text, "startup budget: ") orelse return 0) + "startup budget: ".len;
    const end = std.mem.indexOfScalarPos(u8, text, at, ' ') orelse return 0;
    return std.fmt.parseFloat(f64, text[at..end]) catch 0;
}

test "info prints family, nested context and stored weights for packed Qwen4 experts" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const config =
        \\{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":2,"max_position_embeddings":1048576}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"a":"model.safetensors","b":"model.safetensors","c":"ngram.safetensors"}}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "backbone" });
    try tmp.dir.writeFile(io, .{ .sub_path = "ngram.safetensors", .data = "ngram" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp5", .data = "TFP5\x05\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = "TFP5\x05\x00\x00\x00" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pw_v5_tables.bin", .data = "PWV5\x05\x00\x00\x00" });
    var output: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try run(a, io, &output.writer, null, null, dir));
    for ([_][]const u8{ "Qwen4 MoE (qwen4_moe)", "TFQ5 (2 TFP5 routed-expert shards)", "context: 1048576", "(37 bytes)", "startup budget: not priced" }) |line|
        try std.testing.expect(has(output.written(), line));

    try tmp.dir.deleteFile(io, "ngram.safetensors");
    var missing: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &missing.writer, null, null, dir));
    try std.testing.expect(has(missing.written(), "ngram.safetensors: FileNotFound"));

    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp5", .data = "TFP5" });
    var truncated: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &truncated.writer, null, null, dir));
    try std.testing.expect(has(truncated.written(), "moe_L01.tffp5: InvalidTfq5Header"));

    try tmp.dir.deleteFile(io, "moe_L01.tffp5");
    var incomplete: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 1), try run(a, io, &incomplete.writer, null, null, dir));
    try std.testing.expect(has(incomplete.written(), "moe_L01.tffp5"));
}
