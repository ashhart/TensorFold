//! Which engine a qwen3_5 checkpoint opens on Macs: the 27B's, or the pinned 2B's.
const std = @import("std");
const tf = @import("tensorfold");
const Allocator = std.mem.Allocator;

/// The 27B engine, unless the checkpoint has the pinned 2B's hidden size, or a tied head with `tied_on` false.
pub fn owns(a: Allocator, io: std.Io, dir: []const u8, tied_on: bool) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return true;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return true;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return true;
    if (doc != .object) return true;
    const text = if (doc.object.get("text_config")) |t| (if (t == .object) t else doc) else doc;
    var tied = false;
    for ([_]std.json.Value{ doc, text }) |o| {
        if (o.object.get("tie_word_embeddings")) |v| tied = tied or (v == .bool and v.bool);
        if (o.object.get("hidden_size")) |v| if (v == .integer and v.integer == tf.qwen35.config.hidden) return false;
    }
    return !tied or tied_on;
}

/// True for looped SenseNova checkpoints (`sensenova_loop`).
pub fn isSenseNova(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "sensenova_loop");
}

/// Whether `dir` opens on the Qwen3.8-27B-class engine: the 27B-class qwen3_5 checkpoints, and Qwen3.5-MoE.
pub fn ownsQwen27(a: Allocator, io: std.Io, t: []const u8, dir: []const u8) bool {
    return (std.mem.eql(u8, t, "qwen3_5") and owns(a, io, dir, @import("sys").environment.read(bool, "TF_QWEN27_TIED_HEAD", false) catch false)) or std.mem.eql(u8, t, "qwen3_5_moe");
}

/// The context a Qwen3.8-27B-class start serves (--context, else 32,768); null with `problem` set past 1 to 262,144.
pub fn qwen27Context(a: Allocator, context: ?i64, problem: *[]const u8) !?u32 {
    const n = context orelse 32768;
    if (n <= 0 or n > 262144) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this Qwen checkpoint's 1 to 262,144 tokens", .{n});
        return null;
    }
    return @intCast(n);
}

/// Validates and resolves `--context` for Qwen3.8-27B-class, Qwen3.5-MoE, or `sensenova_loop` (config/YaRN ceiling).
pub fn laneContext(a: Allocator, io: std.Io, sn: bool, dir: []const u8, rope_yarn: ?f64, context: ?i64, problem: *[]const u8) !?u32 {
    const n = context orelse 32768;
    if (!sn and rope_yarn == null) {
        if (n <= 0) return qwen27Context(a, context, problem);
        if (n <= 262144) return @intCast(n);
        const max_ctx = tf.qwen27.config.maxContext(a, io, dir, null) catch return qwen27Context(a, context, problem);
        if (n <= @as(i64, @intCast(max_ctx))) return @intCast(n);
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this Qwen checkpoint's 1 to {d} tokens", .{ n, max_ctx });
        return null;
    }
    if (n <= 0) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this {s} checkpoint's context window", .{ n, if (sn) "SenseNova" else "Qwen" });
        return null;
    }
    if (!try yarnContextOk(a, io, sn, dir, rope_yarn, n, problem)) return null;
    return @intCast(n);
}

/// Validates a `qwen27` or `sensenova_loop` context request against the checkpoint's resolved base or YaRN ceiling.
pub fn yarnContextOk(a: Allocator, io: std.Io, sn: bool, dir: []const u8, rope_yarn: ?f64, context: i64, problem: *[]const u8) !bool {
    const name = if (sn) "SenseNova" else "Qwen";
    const max_ctx: i64 = @intCast(tf.qwen27.config.maxContext(a, io, dir, rope_yarn) catch |err| {
        problem.* = switch (err) {
            error.UnsupportedRopeScaling, error.RopeYarnFactor, error.RopeYarnConflict => "--rope-yarn / rope_parameters: static YaRN (factor >= 1) requires valid factor and matching original_max_position_embeddings",
            else => try std.fmt.allocPrint(a, "the native {s} engine cannot load {s} ({s})", .{ name, dir, @errorName(err) }),
        };
        return false;
    });
    if (context <= max_ctx) return true;
    problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this {s} checkpoint's 1 to {d} tokens", .{ context, name, max_ctx });
    return false;
}

/// Alias kept for existing callers.
pub fn senseNovaContextOk(a: Allocator, io: std.Io, dir: []const u8, rope_yarn: ?f64, context: i64, problem: *[]const u8) !bool {
    return yarnContextOk(a, io, true, dir, rope_yarn, context, problem);
}

test "a qwen3_5 checkpoint opens the 27B engine unless it has the 2B's geometry or a tied head" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    try std.testing.expect(owns(a, io, dir, false)); // no config.json: the 27B's loader explains the refusal
    const cases = [_]struct { config: []const u8, big: bool }{
        .{ .config = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"tie_word_embeddings\":true}}", .big = false },
        .{ .config = "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":true,\"text_config\":{}}", .big = false },
        .{ .config = "{\"model_type\":\"qwen3_5\",\"tie_word_embeddings\":false,\"text_config\":{\"tie_word_embeddings\":false}}", .big = true },
        .{ .config = "{\"model_type\":\"qwen3_5\",\"hidden_size\":5120}", .big = true },
        .{ .config = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"tie_word_embeddings\":false,\"hidden_size\":4096}}", .big = true },
        .{ .config = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"tie_word_embeddings\":false,\"hidden_size\":2048}}", .big = false },
    };
    for (cases) |c| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = c.config });
        try std.testing.expectEqual(c.big, owns(a, io, dir, false));
    }
    // the switch moves a tied head of another size to the 27B engine; the 2B's hidden size stays with the 2B
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"tie_word_embeddings\":true,\"hidden_size\":4096}}" });
    try std.testing.expect(owns(a, io, dir, true));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5\",\"text_config\":{\"tie_word_embeddings\":true,\"hidden_size\":2048}}" });
    try std.testing.expect(!owns(a, io, dir, true));
}
