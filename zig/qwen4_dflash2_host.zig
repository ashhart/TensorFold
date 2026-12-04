//! Offline binding check for the Qwen4 FP8 target and its published causal BF16 drafter.
const std = @import("std");
const st = @import("core").safetensors;
const geometry = @import("src/families/flashnext/xpu_shape.zig");
const config = @import("src/families/qwen27/dflash/config.zig");
const weights = @import("src/families/qwen27/dflash/weights.zig");

const embedding = "model.language_model.embed_tokens.weight";
const head = "lm_head.weight";

fn readTensor(ptr: *anyopaque, name: []const u8) !weights.Tensor {
    const file: *st.File = @ptrCast(@alignCast(ptr));
    return file.get(name) orelse error.MissingTensor;
}

fn openTensor(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, index: std.json.ObjectMap, name: []const u8) !st.File {
    const value = index.get(name) orelse return error.MissingTensor;
    if (value != .string or !st.index.plainName(value.string)) return error.BadIndex;
    const path = try std.fs.path.join(gpa, &.{ dir, value.string });
    return st.File.openPrefix(gpa, io, path, name);
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) {
        std.debug.print("usage: tf-qwen4-dflash2-inspect QWEN4_FP8_DIR DFLASH2_DIR\n", .{});
        return error.InvalidArguments;
    }

    const model = try geometry.read(a, io, args[1]);
    if (!model.fp8) return error.DraftForAnotherTarget;
    const config_path = try std.fs.path.join(a, &.{ args[2], "config.json" });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(1 << 20));
    const c = try config.parseQwen4(a, text, .{ .layers = @intCast(model.layers) });
    try c.bind(model.hidden, 248320, model.layers);

    const index_path = try std.fs.path.join(a, &.{ args[1], "model.safetensors.index.json" });
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, index_path, a, .limited(1 << 26));
    const index = try st.index.weightMap(try std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}));
    var embed_file = try openTensor(a, io, args[1], index, embedding);
    defer embed_file.close(io);
    var head_file = try openTensor(a, io, args[1], index, head);
    defer head_file.close(io);
    const embed = try readTensor(&embed_file, embedding);
    const output = try readTensor(&head_file, head);
    const dims = &.{ c.vocab, c.hidden };
    if (!embed.is(.bf16, dims) or !output.is(.bf16, dims)) return error.TargetBinding;

    const draft_path = try std.fs.path.join(a, &.{ args[2], "model.safetensors" });
    var draft = try st.File.open(a, io, draft_path);
    defer draft.close(io);
    var graph = try weights.load(a, .{
        .source = .{ .ptr = &draft, .getFn = readTensor },
        .names = draft.names.keys(),
    }, c, .{ .dense = embed });
    defer graph.deinit();
    const record = try std.json.Stringify.valueAlloc(a, .{
        .target_layers = c.target_layers,
        .target_taps = c.tapIds(),
        .fused_input_width = c.tapWidth(),
        .causal = c.causal,
        .block_rows = c.block,
        .query_heads = c.heads,
        .kv_heads = c.kv_heads,
        .tensor_count = draft.names.count(),
        .bf16_payload_bytes = try graph.nativeBytes(),
        .borrowed_target_bf16_embedding_and_head = true,
        .gpu = false,
    }, .{});
    const stdout = std.Io.File.stdout();
    try stdout.writeStreamingAll(io, record);
    try stdout.writeStreamingAll(io, "\n");
}
