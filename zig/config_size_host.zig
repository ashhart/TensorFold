//! Large checkpoint configs reach the real family and Day-0 readers without initializing a device.
const std = @import("std");
const nemo = @import("src/families/nemotron/config.zig");
const native = @import("src/families/nemotron/hip/native.zig");
const myelin_opts = @import("myelin_build_options");
const t = std.testing;

const day0 =
    \\{"architectures":["MistralForCausalLM"],"model_type":"mistral","hidden_size":4096,"intermediate_size":14336,
    \\"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":32768,
    \\"max_position_embeddings":32768,"rms_norm_eps":1e-5,"rope_theta":1000000,"hidden_act":"silu",
    \\"tie_word_embeddings":false,"torch_dtype":"bfloat16"}
;

fn writePadded(dir: std.Io.Dir, prefix: []const u8, size: usize) !void {
    const bytes = try t.allocator.alloc(u8, size);
    defer t.allocator.free(bytes);
    @memset(bytes, ' ');
    @memcpy(bytes[0..prefix.len], prefix);
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = bytes });
}

test "config size: Nemotron parser and native HIP facts admit large JSON and retain the upper bound" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{}}" });
    var why: nemo.Why = .{};
    const expected = try nemo.parse(a, nemo.lightning, &why);
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        try writePadded(tmp.dir, nemo.lightning, size);
        const parsed = try nemo.Config.read(a, t.io, dir);
        try t.expectEqual(expected.hidden, parsed.hidden);
        try t.expectEqual(expected.layers, parsed.layers);
        var problem: []const u8 = "";
        const facts = try native.factsOf(a, t.io, dir, &problem);
        try t.expectEqual(size, facts.config.len);
        const actual = try nemo.parse(a, facts.config, &why);
        try t.expectEqual(expected.hidden, actual.hidden);
        try t.expectEqual(expected.layers, actual.layers);
    }
    try writePadded(tmp.dir, nemo.lightning, (64 << 20) + 1);
    try t.expectError(error.StreamTooLong, nemo.Config.read(a, t.io, dir));
    var problem: []const u8 = "";
    try t.expectError(error.Refused, native.factsOf(a, t.io, dir, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "config.json") != null);
}

test "config size: actual CUDA Day0Model admission reads large valid JSON and refuses above 64 MiB" {
    if (comptime !myelin_opts.enabled) return error.SkipZigTest;
    const cuda = @import("tf_myelin_cuda").day0_model.Day0CudaModel;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var why: []const u8 = "";
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        try writePadded(tmp.dir, day0, size);
        const admitted = (try cuda.admitted(a, t.io, dir, &why)) orelse return error.LargeConfigRefused;
        try t.expectEqual(@as(u32, 4096), admitted.hidden);
        try t.expectEqual(@as(u32, 32), admitted.layers);
        try t.expectEqual(@as(u32, 128), admitted.head_dim);
    }
    try writePadded(tmp.dir, day0, (64 << 20) + 1);
    try t.expect(try cuda.admitted(a, t.io, dir, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "cannot read config.json") != null);
}
