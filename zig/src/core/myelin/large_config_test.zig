//! Actual Metal Day-0 admission keeps the checkpoint config size bound without opening a device.
const std = @import("std");
const metal = @import("day0_model.zig").Day0Model;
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

test "config size: actual Metal Day0Model admission reads large valid JSON and refuses above 64 MiB" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    var why: []const u8 = "";
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        try writePadded(tmp.dir, day0, size);
        const admitted = (try metal.admitted(a, t.io, dir, &why)) orelse return error.LargeConfigRefused;
        try t.expectEqual(@as(u32, 4096), admitted.hidden);
        try t.expectEqual(@as(u32, 32), admitted.layers);
        try t.expectEqual(@as(u32, 128), admitted.head_dim);
    }
    try writePadded(tmp.dir, day0, (64 << 20) + 1);
    try t.expect(try metal.admitted(a, t.io, dir, &why) == null);
    try t.expect(std.mem.indexOf(u8, why, "cannot read config.json") != null);
}
