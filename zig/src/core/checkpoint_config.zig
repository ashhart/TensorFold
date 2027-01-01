//! One bounded checkpoint-config reader for info, serve and benchmark metadata.
const std = @import("std");
pub const index = @import("checkpoint_names.zig");
pub const minicpmo = @import("minicpmo_config.zig");
pub const limit: usize = 64 << 20;

/// Missing is distinct from a failed read; diagnostics never replace an I/O error with a missing checkpoint.
pub fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) !?[]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = true }) catch |e| {
        if (e == error.FileNotFound) return null;
        const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch null;
        return failed(a, problem, if (st) |s| s.size else null, e);
    };
    defer file.close(io);
    const stat = file.stat(io) catch |e| return failed(a, problem, null, e);
    if (stat.kind != .file) return failed(a, problem, stat.size, error.ConfigNotFile);
    if (stat.size > limit) return failed(a, problem, stat.size, error.ConfigTooLarge);
    var reader = file.reader(io, &.{});
    const bytes = reader.interface.allocRemaining(a, .limited(limit + 1)) catch |e| {
        const size = if (file.stat(io)) |s| s.size else |_| stat.size;
        return failed(a, problem, size, if (e == error.ReadFailed) reader.err.? else if (e == error.StreamTooLong) error.ConfigTooLarge else e);
    };
    if (bytes.len > limit) {
        defer a.free(bytes);
        return failed(a, problem, bytes.len, error.ConfigTooLarge);
    }
    return bytes;
}

/// The model_type we dispatch on: transformers' qwen4_moe and Agnes 3.1 Pro are qwen4_exp renamed, same weight names.
pub fn canonicalModelType(model_type: []const u8) []const u8 {
    const renamed = [_][2][]const u8{
        .{ "qwen4_moe", "qwen4_exp" },
        .{ "qwen4_moe_text", "qwen4_exp_text" },
        .{ "qwen4_moe_vision", "qwen4_exp_vision" },
        .{ "agnes_pro", "qwen4_exp" },
        .{ "agnes_pro_text", "qwen4_exp_text" },
        .{ "agnes_pro_vision", "qwen4_exp_vision" },
    };
    for (renamed) |pair| if (std.mem.eql(u8, model_type, pair[0])) return pair[1];
    return model_type;
}

/// Canonical model_type for a config.json object (routes valid MiniCPM-o 5.5 text backbones to qwen3_5_moe).
pub fn canonicalModelTypeForObject(root: std.json.ObjectMap) []const u8 {
    if (minicpmo.routedModelType(root)) |routed| return routed;
    const t = root.get("model_type") orelse return "unknown";
    return if (t == .string) canonicalModelType(t.string) else "unknown";
}

/// True when `dir/params.json` identifies a Mistral 5 / NemoChonk checkpoint (no config.json required).
pub fn isMistralLarge5Dir(io: std.Io, dir: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/params.json", .{dir}) catch return false;
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, std.heap.page_allocator, .limited(2 * 1024 * 1024)) catch return false;
    defer std.heap.page_allocator.free(raw);
    return std.mem.indexOf(u8, raw, "\"hybrid_layer_pattern\"") != null and
        std.mem.indexOf(u8, raw, "\"gdp\"") != null;
}

/// Metadata callers that intentionally have an optional label still use the same file path and bound.
pub fn optional(a: std.mem.Allocator, io: std.Io, dir: []const u8) ?[]u8 {
    var problem: []const u8 = "";
    return read(a, io, dir, &problem) catch null;
}
fn failed(a: std.mem.Allocator, problem: *[]const u8, size: ?u64, cause: anyerror) anyerror {
    problem.* = if (cause == error.ConfigTooLarge and size != null)
        std.fmt.allocPrint(a, "config.json is {d} bytes, over the {d}-byte limit", .{ size.?, limit }) catch "config.json exceeds the read limit"
    else if (size) |n|
        std.fmt.allocPrint(a, "Cannot read config.json ({s}; size {d} bytes; limit {d} bytes)", .{ @errorName(cause), n, limit }) catch "Cannot read config.json"
    else
        std.fmt.allocPrint(a, "Cannot read config.json ({s}; size unknown; limit {d} bytes)", .{ @errorName(cause), limit }) catch "Cannot read config.json";
    return cause;
}

test "qwen4_moe: the official names map to qwen4_exp's and every other model_type passes through unchanged" {
    try std.testing.expectEqualStrings("qwen4_exp", canonicalModelType("qwen4_moe"));
    try std.testing.expectEqualStrings("qwen4_exp_text", canonicalModelType("qwen4_moe_text"));
    try std.testing.expectEqualStrings("qwen4_exp_vision", canonicalModelType("qwen4_moe_vision"));
    try std.testing.expectEqualStrings("qwen4_exp", canonicalModelType("agnes_pro"));
    try std.testing.expectEqualStrings("qwen4_exp_text", canonicalModelType("agnes_pro_text"));
    try std.testing.expectEqualStrings("qwen4_exp_vision", canonicalModelType("agnes_pro_vision"));
    const kept = [_][]const u8{ "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text", "qwen3_5_moe" };
    for (kept ++ [_][]const u8{ "qwen4_moe_draft", "Qwen4_moe", "" }) |t| {
        try std.testing.expectEqual(t.ptr, canonicalModelType(t).ptr);
    }
}

test "issue 934: the shared config bound includes exactly 64 MiB" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try tmp.dir.createFile(std.testing.io, "config.json", .{});
    try file.setLength(std.testing.io, limit);
    file.close(std.testing.io);
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    var problem: []const u8 = "";
    const bytes = (try read(a, std.testing.io, dir, &problem)).?;
    try std.testing.expectEqual(limit, bytes.len);
    try std.testing.expectEqualStrings("", problem);
}

test "minicpmo: canonicalModelTypeForObject routes validated MiniCPM-o 5.5 to qwen3_5_moe and keeps invalid ones unrouted" {
    const gpa = std.testing.allocator;
    const ok_json =
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","text_model_type":"qwen3_5_moe_text","version":"5.5",
        \\"mrope_mode":"canvas","init_vision":true,"init_audio":true,"hidden_size":2048,"num_hidden_layers":40,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"linear_conv_kernel_dim":4,
        \\"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_value_head_dim":128,
        \\"vocab_size":248168}
    ;
    const ok = try std.json.parseFromSlice(std.json.Value, gpa, ok_json, .{});
    defer ok.deinit();
    try std.testing.expectEqualStrings("qwen3_5_moe", canonicalModelTypeForObject(ok.value.object));

    const bad = try std.json.parseFromSlice(std.json.Value, gpa, "{\"model_type\":\"minicpmo\",\"text_model_type\":\"qwen2\"}", .{});
    defer bad.deinit();
    try std.testing.expectEqualStrings("minicpmo", canonicalModelTypeForObject(bad.value.object));
}

test {
    _ = minicpmo;
}
