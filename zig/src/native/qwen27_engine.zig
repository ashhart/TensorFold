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

/// Validates and resolves `--context` for Qwen3.8-27B, Qwen3.5-MoE, or `sensenova_loop` checkpoints.
pub fn laneContext(a: Allocator, io: std.Io, sn: bool, dir: []const u8, rope_yarn: ?f64, context: ?i64, problem: *[]const u8) !?u32 {
    const n = context orelse 32768;
    if (!sn and rope_yarn == null) {
        if (n <= 0) return qwen27Context(a, context, problem);
        if (n <= 262144) return @intCast(n);
        const max_ctx = tf.qwen27.config.maxContext(a, io, dir, null) catch return qwen27Context(a, context, problem);
        const cap: i64 = @intCast(@min(max_ctx, std.math.maxInt(u32)));
        if (n <= cap) return @intCast(n);
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this Qwen checkpoint's 1 to {d} tokens", .{ n, cap });
        return null;
    }
    if (n <= 0) {
        problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this {s} checkpoint's context window", .{ n, if (sn) "SenseNova" else "Qwen" });
        return null;
    }
    if (!try yarnContextOk(a, io, sn, dir, rope_yarn, n, problem)) return null;
    return @intCast(n);
}

/// Validates a `qwen27` or `sensenova_loop` context against the checkpoint's base or YaRN ceiling.
pub fn yarnContextOk(a: Allocator, io: std.Io, sn: bool, dir: []const u8, rope_yarn: ?f64, context: i64, problem: *[]const u8) !bool {
    const name = if (sn) "SenseNova" else "Qwen";
    const max_ctx = tf.qwen27.config.maxContext(a, io, dir, rope_yarn) catch |err| {
        problem.* = switch (err) {
            error.UnsupportedRopeScaling, error.RopeYarnFactor, error.RopeYarnConflict => "--rope-yarn / rope_parameters: static YaRN (factor >= 1) requires 64 rotary dims and matching original_max_position_embeddings",
            else => try std.fmt.allocPrint(a, "the native {s} engine cannot load {s} ({s})", .{ name, dir, @errorName(err) }),
        };
        return false;
    };
    const cap: i64 = @intCast(@min(max_ctx, std.math.maxInt(u32)));
    if (context <= cap) return true;
    problem.* = try std.fmt.allocPrint(a, "--context {d} is outside this {s} checkpoint's 1 to {d} tokens", .{ context, name, cap });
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
    // Verify laneContext and yarnContextOk for base, --rope-yarn, embedded YaRN, and non-64 rope_dims.
    const moe_cfg =
        \\{"model_type":"qwen3_5_moe","eos_token_id":1,"tie_word_embeddings":false,"text_config":{"hidden_size":64,
        \\"shared_expert_intermediate_size":128,"moe_intermediate_size":128,"num_experts":8,"num_experts_per_tok":2,
        \\"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"vocab_size":97,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        \\"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,
        \\"partial_rotary_factor":0.25,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,
        \\"mrope_interleaved":true,"mrope_section":[11,11,10]}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = moe_cfg });
    var why: []const u8 = "";
    try std.testing.expectEqual(@as(?u32, null), try laneContext(a, io, false, dir, null, 300000, &why));
    try std.testing.expectEqualStrings("--context 300000 is outside this Qwen checkpoint's 1 to 262144 tokens", why);
    try std.testing.expectEqual(@as(?u32, 1048576), try laneContext(a, io, false, dir, 4.0, 1048576, &why));
    try std.testing.expectEqual(@as(?u32, null), try laneContext(a, io, false, dir, 4.0, 1048577, &why));
    try std.testing.expectEqualStrings("--context 1048577 is outside this Qwen checkpoint's 1 to 1048576 tokens", why);
    try std.testing.expectEqual(@as(?u32, null), try laneContext(a, io, false, dir, 0.5, 32768, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "64 rotary dims") != null);
    const emb_cfg =
        \\{"model_type":"qwen3_5_moe","eos_token_id":1,"tie_word_embeddings":false,"text_config":{"hidden_size":64,
        \\"shared_expert_intermediate_size":128,"moe_intermediate_size":128,"num_experts":8,"num_experts_per_tok":2,
        \\"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"vocab_size":97,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        \\"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"max_position_embeddings":524288,
        \\"partial_rotary_factor":0.25,"rope_parameters":{"rope_type":"yarn","factor":2.0,
        \\"original_max_position_embeddings":262144,"rope_theta":10000000,"partial_rotary_factor":0.25,
        \\"mrope_interleaved":true,"mrope_section":[11,11,10]}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = emb_cfg });
    try std.testing.expectEqual(@as(?u32, 524288), try laneContext(a, io, false, dir, null, 524288, &why));
    try std.testing.expectEqual(@as(?u32, null), try laneContext(a, io, false, dir, null, 524289, &why));
    const wide_rope_cfg =
        \\{"model_type":"qwen3_5_moe","eos_token_id":1,"tie_word_embeddings":false,"text_config":{"hidden_size":64,
        \\"shared_expert_intermediate_size":128,"moe_intermediate_size":128,"num_experts":8,"num_experts_per_tok":2,
        \\"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"vocab_size":97,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
        \\"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"max_position_embeddings":262144,
        \\"partial_rotary_factor":0.5,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.5,
        \\"mrope_interleaved":true,"mrope_section":[22,22,20]}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = wide_rope_cfg });
    try std.testing.expectEqual(@as(?u32, null), try laneContext(a, io, false, dir, 2.0, 32768, &why));
    try std.testing.expect(std.mem.indexOf(u8, why, "64 rotary dims") != null);
}
