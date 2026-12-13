//! Qwen3.8-27B startup budget pricing checks for `tensorfold info`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const info = @import("info.zig");
const Start = info.Start;
const runStart = info.runStart;
const has = info.has;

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
    try std.testing.expect(has(auto.text, "64 streams of KV and state"));
    const partial = try price27(a, io, dir, 16, .{ .context = 8192 });
    const fitted = fitted64Of(partial.text);
    try std.testing.expect(fitted >= 1 and fitted < 64);
    try std.testing.expect(has(partial.text, try std.fmt.allocPrint(a, "weights, {d} streams of KV and state", .{fitted})));
    try std.testing.expect(has(partial.text, try std.fmt.allocPrint(a, "this Mac: {d} of 64 streams fit its 16.0 GiB Metal working set with a 2.0 GiB margin; serve starts {d}", .{ fitted, fitted })));
    const explicit = try price27(a, io, dir, 16, .{ .context = 8192, .streams = 64, .fixed = true });
    try std.testing.expect(has(explicit.text, "weights, 64 streams of KV and state"));
    try std.testing.expect(has(explicit.text, "serve refuses"));
    try std.testing.expect(!has(explicit.text, "serve starts"));
    const past = try price27(a, io, dir, 4096, .{ .context = 300000 });
    try std.testing.expectEqual(@as(u8, 1), past.code);
    try std.testing.expect(has(past.text, "--context 300000 is outside this Qwen checkpoint's 1 to 262,144 tokens"));
    // a shape the engine refuses (20 query heads over 4 KV heads, a group of 5) keeps the floor
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"qwen3_5","hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,"vocab_size":248320,"num_attention_heads":20,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":0.000001,"partial_rotary_factor":0.25,"rope_theta":10000000,"full_attention_interval":4,"max_position_embeddings":262144,"eos_token_id":248046}
    });
    const refused = try price27(a, io, dir, 4096, .{});
    try std.testing.expectEqual(@as(u8, 0), refused.code);
    try std.testing.expect(has(refused.text, "startup budget: not priced ("));
    try std.testing.expect(has(refused.text, "memory floor: "));
}

/// The GiB figure of a "startup budget: X GiB" line.
pub fn gibOf(text: []const u8) f64 {
    const at = (std.mem.indexOf(u8, text, "startup budget: ") orelse return 0) + "startup budget: ".len;
    const end = std.mem.indexOfScalarPos(u8, text, at, ' ') orelse return 0;
    return std.fmt.parseFloat(f64, text[at..end]) catch 0;
}

/// The fitted automatic count from the real Qwen pricing output; zero if its partial-fit line is absent.
fn fitted64Of(text: []const u8) u32 {
    const prefix = "this Mac: ";
    const at = (std.mem.indexOf(u8, text, prefix) orelse return 0) + prefix.len;
    const suffix = " of 64 streams fit";
    const end = std.mem.indexOfPos(u8, text, at, suffix) orelse return 0;
    return std.fmt.parseInt(u32, text[at..end], 10) catch 0;
}
