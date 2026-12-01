//! A GLM-5.3 config and the pinned pack's folded headers for the host tests: `{L}` names unfold over layer spans.
const std = @import("std");
const st = @import("../../core/safetensors.zig");

/// The config.json keys the reader takes, at GLM-5.3's values: an indexer on layers 0-2 and every fourth from 6.
const kinds = blk: {
    var list: []const u8 = "";
    for (0..78) |i| {
        const full = i < 3 or (i >= 6 and (i - 6) % 4 == 0);
        list = list ++ (if (i > 0) "," else "") ++ (if (full) "\"full\"" else "\"shared\"");
    }
    break :blk list;
};
pub const config = keys ++ kinds ++ "]}";
const keys =
    \\{
    \\  "model_type": "glm_moe_dsa",
    \\  "hidden_size": 6144,
    \\  "num_hidden_layers": 78,
    \\  "vocab_size": 154880,
    \\  "rms_norm_eps": 1e-05,
    \\  "first_k_dense_replace": 3,
    \\  "intermediate_size": 12288,
    \\  "n_routed_experts": 256,
    \\  "n_shared_experts": 1,
    \\  "num_experts_per_tok": 8,
    \\  "n_group": 1,
    \\  "topk_group": 1,
    \\  "scoring_func": "sigmoid",
    \\  "moe_intermediate_size": 2048,
    \\  "routed_scaling_factor": 2.5,
    \\  "num_attention_heads": 64,
    \\  "qk_nope_head_dim": 192,
    \\  "qk_rope_head_dim": 64,
    \\  "v_head_dim": 256,
    \\  "q_lora_rank": 2048,
    \\  "kv_lora_rank": 512,
    \\  "index_n_heads": 32,
    \\  "index_head_dim": 128,
    \\  "index_topk": 2048,
    \\  "num_nextn_predict_layers": 0,
    \\  "max_position_embeddings": 1048576,
    \\  "eos_token_id": [154820, 154827, 154829],
    \\  "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
    \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    \\  "indexer_types": [
;
pub const header = @embedFile("fixtures/header_q4g64.txt");
/// The pack's and the MTP head's tensors and stored bytes, as the two repositories' shard headers give them.
pub const tensors = 3540;
pub const bytes = 423921722880;
pub const head_tensors = 59;
pub const head_bytes = 5600827392;

fn entry(dtype: st.DType, dims: []const u8) !st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = 0, .shape = @splat(1), .begin = 0, .end = dtype.size() };
    var it = std.mem.tokenizeScalar(u8, dims, 'x');
    while (it.next()) |d| : (e.rank += 1) {
        e.shape[e.rank] = try std.fmt.parseInt(usize, d, 10);
        e.end *= e.shape[e.rank];
    }
    return e;
}

/// The folded table as header entries (offsets from 0); the head line's count and bytes must match what unfolds.
pub fn unfold(arena: std.mem.Allocator) !st.Header {
    var out: st.Header = .empty;
    var total: u64 = 0;
    var lines = std.mem.tokenizeScalar(u8, header, '\n');
    var first = std.mem.tokenizeScalar(u8, lines.next() orelse return error.BadFixture, ' ');
    _ = first.next();
    const count = try std.fmt.parseInt(usize, first.next() orelse "", 10);
    const sum = try std.fmt.parseInt(u64, first.next() orelse "", 10);
    while (lines.next()) |line| {
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const pattern = f.next().?;
        const e = try entry(st.DType.parse(f.next() orelse "") orelse return error.BadFixture, f.next() orelse return error.BadFixture);
        var spans = std.mem.tokenizeScalar(u8, f.next() orelse {
            try out.putNoClobber(arena, pattern, e);
            total += e.end;
            continue;
        }, ',');
        while (spans.next()) |span| {
            const dash = std.mem.indexOfScalar(u8, span, '-');
            const lo = try std.fmt.parseInt(u32, if (dash) |d| span[0..d] else span, 10);
            const hi = if (dash) |d| try std.fmt.parseInt(u32, span[d + 1 ..], 10) else lo;
            for (lo..hi + 1) |l| {
                var b: [12]u8 = undefined;
                try out.putNoClobber(arena, try std.mem.replaceOwned(u8, arena, pattern, "{L}", try std.fmt.bufPrint(&b, "{d}", .{l})), e);
                total += e.end;
            }
        }
    }
    if (out.count() != count or total != sum) return error.BadFixture;
    return out;
}

/// `entries` without the names under `prefix`.
pub fn without(arena: std.mem.Allocator, entries: st.Header, prefix: []const u8) !st.Header {
    var out: st.Header = .empty;
    for (entries.keys(), entries.values()) |n, e| if (!std.mem.startsWith(u8, n, prefix)) try out.put(arena, n, e);
    return out;
}

/// `json` with the first `from` replaced by `to`; a fixture that lacks `from` is an error.
pub fn edit(a: std.mem.Allocator, json: []const u8, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, json, from) orelse return error.BadFixture;
    return std.mem.concat(a, u8, &.{ json[0..at], to, json[at + from.len ..] });
}
