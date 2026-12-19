//! An EXL3 checkpoint's admission on HIP before anything loads: one rank, the index's names, its bytes on the card.
const std = @import("std");
const config = @import("../config.zig");
const index = @import("../index.zig");
const plan = @import("plan.zig");
const kv_host = @import("kv_host.zig");
const tensors = @import("tensors.zig");

const prefix = tensors.transformers;

/// The device bytes the index declares, the host bytes of the n-gram tables, and the longest window that fits.
pub const Fit = struct { weights: u64, host: u64, most: u64, fits: bool, has_mtp: bool };

/// Each name an EXL3 Flash Next needs, checked in `map`: the first one missing is an error, named in `missing`.
fn names(a: std.mem.Allocator, map: std.json.ObjectMap, c: *const config.Config, missing: *[]const u8) !bool {
    const top = [_][]const u8{
        "model.language_model.embed_tokens.weight",
        "lm_head.trellis",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    };
    for (top) |n| try need(map, n, missing);
    var buf: [128]u8 = undefined;
    for (0..c.layers) |i| {
        const stem = try prefix.layerName(&buf, i);
        const mixer: []const u8 = switch (try c.kind(i)) {
            .linear_attention => tensors.linear.qkv ++ ".trellis",
            .sparse_attention => tensors.sparse.q ++ ".trellis",
        };
        const parts = [_][]const u8{
            tensors.hc.attn ++ "." ++ tensors.hc.norm,
            tensors.hc.mlp ++ "." ++ tensors.hc.norm,
            tensors.moe.gate ++ ".weight",
            tensors.moe.shared[2] ++ ".trellis",
            "mlp.experts.0.gate_proj.trellis",
            mixer,
        };
        for (parts) |p| try need(map, try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, p }), missing);
        const last = try std.fmt.allocPrint(a, "{s}.mlp.experts.{d}.down_proj.trellis", .{ stem, c.experts - 1 });
        try need(map, last, missing);
        if (c.ple[i]) try need(map, try std.fmt.allocPrint(a, "{s}.{s}.weight", .{ stem, tensors.ple.key }), missing);
    }
    const has_mtp = c.mtp.layers > 0 and index.hasMtp(map);
    if (has_mtp) {
        if (c.mtp.layers != 1 or c.mtp.kinds[0] != .sparse_attention) return error.UnsupportedExl3Mtp;
        const root = index.mtpRoot(map);
        const mtp_parts = [_][]const u8{
            tensors.mtp.fc_embedding ++ ".trellis",
            tensors.mtp.fc_hidden ++ ".trellis",
            tensors.mtp.layer0 ++ "." ++ tensors.sparse.q ++ ".trellis",
            tensors.mtp.layer0 ++ ".mlp.experts.0.gate_proj.trellis",
        };
        for (mtp_parts) |p| try need(map, try std.fmt.allocPrint(a, "{s}.{s}", .{ root, p }), missing);
    }
    return has_mtp;
}

fn need(map: std.json.ObjectMap, name: []const u8, missing: *[]const u8) !void {
    if (map.get(name) != null) return;
    missing.* = name;
    return error.MissingExl3Tensor;
}

/// Admits EXL3 `c` with the index text `index_json` at `window` positions in `room` bytes, on one rank of `world`.
pub fn admit(
    a: std.mem.Allocator,
    c: *const config.Config,
    index_json: []const u8,
    world: u32,
    window: u64,
    room: u64,
    scratch: u64,
    missing: *[]const u8,
) !Fit {
    return admitWithKv(a, c, index_json, world, window, room, scratch, false, missing);
}

/// `admit` with explicit `host_kv`: sparse KV counts against host RAM rather than device VRAM when true.
pub fn admitWithKv(
    a: std.mem.Allocator,
    c: *const config.Config,
    index_json: []const u8,
    world: u32,
    window: u64,
    room: u64,
    scratch: u64,
    host_kv: bool,
    missing: *[]const u8,
) !Fit {
    if (world != 1) return error.Exl3OneRank;
    if (c.ple_count != 1 or c.experts == 0 or c.topk == 0 or c.topk > 31) return error.InvalidFlashShape;
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, index_json, .{});
    if (doc != .object) return error.InvalidFlashIndex;
    const map = doc.object.get("weight_map") orelse return error.InvalidFlashIndex;
    if (map != .object) return error.InvalidFlashIndex;
    const has_mtp = try names(a, map.object, c, missing);
    const meta = doc.object.get("metadata") orelse return error.InvalidFlashIndex;
    const total = if (meta == .object) meta.object.get("total_size") else null;
    if (total == null or total.? != .integer or total.?.integer <= 0) return error.InvalidFlashIndex;
    const weights: u64 = @intCast(total.?.integer);
    // the tables as the source stores them: BF16 rows of ple_dim / heads values
    const tables_host = try plan.tableRows(c) * (c.ple_dim / try c.ngramHeadCount()) * 2 * c.ple_count;
    const token = try plan.tokenBytesForRank(c, 1, 0, 2, has_mtp);
    if (token == 0) return error.InvalidFlashShape;
    const stream = try plan.streamBytes(c, 1);
    if (host_kv) {
        const fits = kv_host.fitsVram(room, weights, scratch, stream);
        return .{ .weights = weights, .host = tables_host +| window *| token, .most = if (fits) window else 0, .fits = fits, .has_mtp = has_mtp };
    }
    const most = plan.Fit.window(room, weights, scratch, token, stream);
    return .{ .weights = weights, .host = tables_host, .most = most, .fits = most >= window, .has_mtp = has_mtp };
}

fn exl3Index(a: std.mem.Allocator, c: *const config.Config, drop: ?[]const u8, with_mtp: bool) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"metadata\": {\"total_size\": 20098006588}, \"weight_map\": {");
    const top = [_][]const u8{
        "model.language_model.embed_tokens.weight",
        "lm_head.trellis",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    };
    for (top) |n| try out.print(a, "\"{s}\": \"m.safetensors\",", .{n});
    var buf: [128]u8 = undefined;
    for (0..c.layers) |i| {
        const stem = try prefix.layerName(&buf, i);
        for ([_][]const u8{
            "attn_hyper_connection.hc_norm.weight", "mlp_hyper_connection.hc_norm.weight",
            "mlp.gate.weight",                      "mlp.shared_expert.down_proj.trellis",
            "mlp.experts.0.gate_proj.trellis",      "linear_attn.in_proj_qkv.trellis",
            "self_attn.q_proj.trellis",             "ple.key_proj.weight",
        }) |p| {
            const n = try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, p });
            if (drop) |d| if (std.mem.eql(u8, n, d)) continue;
            try out.print(a, "\"{s}\": \"m.safetensors\",", .{n});
        }
        try out.print(a, "\"{s}.mlp.experts.{d}.down_proj.trellis\": \"m.safetensors\",", .{ stem, c.experts - 1 });
    }
    if (with_mtp) {
        for ([_][]const u8{
            "mtp.fc_embedding.trellis",
            "mtp.fc_hidden.trellis",
            "mtp.layers.0.self_attn.q_proj.trellis",
            "mtp.layers.0.mlp.experts.0.gate_proj.trellis",
        }) |n| {
            if (drop) |d| if (std.mem.eql(u8, n, d)) continue;
            try out.print(a, "\"{s}\": \"m.safetensors\",", .{n});
        }
    }
    out.items[out.items.len - 1] = '}';
    try out.append(a, '}');
    return out.items;
}

test "an EXL3 checkpoint's fractional bits parse on HIP alone; another method stays refused" {
    const a = std.testing.allocator;
    const fixture = @embedFile("../fixtures/config.json");
    const affine_block = "\"group_size\": 32,\n        \"bits\": 6,\n        \"mode\": \"affine\"";
    const text = try std.mem.replaceOwned(
        u8,
        a,
        fixture,
        affine_block,
        "\"quant_method\": \"exl3\", \"bits\": 4.08, \"codebook\": \"mul1\"",
    );
    defer a.free(text);
    try std.testing.expect(!std.mem.eql(u8, text, fixture));
    try std.testing.expectError(error.UnsupportedAffineMode, config.parse(a, text));
    var c = try config.parseHip(a, text);
    defer c.deinit();
    try std.testing.expectEqual(config.QuantFormat.exl3, c.quant_format);
    var plain = try config.parseHip(a, fixture);
    defer plain.deinit();
    try std.testing.expectEqual(config.QuantFormat.mlx, plain.quant_format);
    const other = try std.mem.replaceOwned(u8, a, text, "\"exl3\"", "\"awq\"");
    defer a.free(other);
    try std.testing.expectError(error.UnsupportedAffineMode, config.parseHip(a, other));
}

test "EXL3 admission: 4.08 bpw fits a 32 GB card, accounts for MTP, and refuses --tp or a missing tensor" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const gib: u64 = 1 << 30;
    const idx = try exl3Index(a, &c, null, false);
    var missing: []const u8 = "";
    const v = try admit(a, &c, idx, 1, 4096, 29 * gib, 2 * gib, &missing);
    try std.testing.expect(v.fits and !v.has_mtp and v.weights == 20098006588 and v.host > 30 * gib);
    const with_mtp = try exl3Index(a, &c, null, true);
    const vm = try admit(a, &c, with_mtp, 1, 4096, 29 * gib, 2 * gib, &missing);
    try std.testing.expect(vm.fits and vm.has_mtp and vm.most < v.most);
    try std.testing.expect(!(try admit(a, &c, idx, 1, 4096, 20 * gib, 2 * gib, &missing)).fits);
    try std.testing.expectError(error.Exl3OneRank, admit(a, &c, idx, 2, 4096, 29 * gib, 2 * gib, &missing));
    const name = "model.language_model.layers.3.mlp.gate.weight";
    const gone = try exl3Index(a, &c, name, false);
    try std.testing.expectError(error.MissingExl3Tensor, admit(a, &c, gone, 1, 4096, 29 * gib, 2 * gib, &missing));
    try std.testing.expectEqualStrings(name, missing);
}
