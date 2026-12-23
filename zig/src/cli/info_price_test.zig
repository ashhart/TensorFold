//! Qwen3.8-27B startup budget pricing checks for `tensorfold info`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const info = @import("info.zig");
const Start = info.Start;
const runStart = info.runStart;
const has = info.has;
const engines = @import("native_engines");
const sys = @import("sys");
const cap_name = "TF_QWEN27_WORKING_SET_BYTES";

const Price = struct { code: u8, text: []const u8, charge: ?engines.Qwen27Budget };

/// Render the fixture and obtain the typed startup charge independently of the CLI text.
fn price27(a: Allocator, io: std.Io, dir: []const u8, cap_gib: ?u64, start: Start) !Price {
    const saved = if (sys.getenv(cap_name)) |value| try a.dupeSentinel(u8, value, 0) else null;
    defer if (saved) |value| {
        _ = sys.env.setenv(cap_name, value, 1);
    } else {
        _ = sys.env.unsetenv(cap_name);
    };
    const rc = if (cap_gib) |gib| set: {
        const value = try std.fmt.allocPrintSentinel(a, "{d}", .{gib * info.GiB}, 0);
        break :set sys.env.setenv(cap_name, value, 1);
    } else sys.env.unsetenv(cap_name);
    try std.testing.expectEqual(@as(c_int, 0), rc);
    var out: std.Io.Writer.Allocating = .init(a);
    const code = try runStart(a, io, &out.writer, null, null, dir, start);
    const weights = try @import("hub.zig").sizeOf(a, io, dir);
    var problem: []const u8 = "";
    const charge = engines.qwen27Budget(a, io, "qwen3_5", dir, weights, start.context, start.streams, start.fixed, &problem) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => null,
    };
    return .{ .code = code, .text = out.written(), .charge = charge };
}

fn expectAuto(a: Allocator, p: Price, set: usize) !void {
    try std.testing.expectEqual(@as(u8, 0), p.code);
    const b = p.charge orelse return error.MissingStartupCharge;
    try std.testing.expectEqual(set, b.working_set);
    try std.testing.expectEqual(@as(u32, 64), b.streams);
    const count = if (b.slots == 0) 64 else b.slots;
    try std.testing.expect(has(p.text, try std.fmt.allocPrint(a, "weights, {d} stream{s} of KV and state", .{ count, if (count == 1) "" else "s" })));
    const set_gib = @as(f64, @floatFromInt(set)) / info.GiB;
    const margin_gib = @as(f64, @floatFromInt(engines.qwen27_margin(set))) / info.GiB;
    const article = if (margin_gib >= 8) "an" else "a";
    const line = if (b.slots == 0)
        try std.fmt.allocPrint(a, "not one stream fits its {d:.1} GiB Metal working set with {s} {d:.1} GiB margin; serve refuses", .{ set_gib, article, margin_gib })
    else if (b.slots == 64)
        try std.fmt.allocPrint(a, "fits beside its {d:.1} GiB Metal working set and {s} {d:.1} GiB margin", .{ set_gib, article, margin_gib })
    else
        try std.fmt.allocPrint(a, "{d} of 64 streams fit its {d:.1} GiB Metal working set with {s} {d:.1} GiB margin; serve starts {d}", .{ b.slots, set_gib, article, margin_gib, b.slots });
    try std.testing.expect(has(p.text, line));
}

test "info prices a Qwen3.8-27B start from serve's charge: context, streams and the Mac's working set" {
    if (comptime !@hasDecl(engines, "qwen27Budget")) return error.SkipZigTest;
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
    const small_charge = small.charge orelse return error.MissingStartupCharge;
    try std.testing.expect(has(small.text, if (small_charge.slots == 1) "this Mac: fits beside its " else "serve refuses"));
    try std.testing.expect(std.mem.indexOf(u8, small.text, "memory floor") == null);
    const big = try price27(a, io, dir, 4096, .{ .context = 262144, .streams = 1, .fixed = true });
    // 16 attention layers of 4x256 K and V at 262,144 tokens
    try std.testing.expect(gibOf(big.text) > gibOf(small.text) + 10);
    const two = try price27(a, io, dir, 4096, .{ .context = 8192, .streams = 2, .fixed = true });
    try std.testing.expect(has(two.text, "2 streams of KV and state"));
    try std.testing.expect(gibOf(two.text) > gibOf(small.text));
    const tight = try price27(a, io, dir, 2, .{ .context = 8192, .streams = 1, .fixed = true });
    try std.testing.expect(has(tight.text, "not one stream fits its 2.0 GiB Metal working set with a 1.0 GiB margin; serve refuses"));
    const uncapped = try price27(a, io, dir, null, .{ .context = 8192 });
    const real = (uncapped.charge orelse return error.MissingStartupCharge).working_set;
    const auto = try price27(a, io, dir, 4096, .{ .context = 8192 });
    try expectAuto(a, auto, @min(real, 4096 * info.GiB));
    const partial = try price27(a, io, dir, 16, .{ .context = 8192 });
    const partial_set = @min(real, 16 * info.GiB);
    try expectAuto(a, partial, partial_set);
    const partial_charge = partial.charge orelse return error.MissingStartupCharge;
    try std.testing.expect(partial_charge.slots < 64);
    if (partial_set == 16 * info.GiB) {
        try std.testing.expect(partial_charge.slots > 0);
        try std.testing.expectEqual(2 * info.GiB, engines.qwen27_margin(partial_set));
    }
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
