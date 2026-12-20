//! Mistral 5 Megatron consolidated safetensors inventory, format detection (MXFP4 / EXL3-tiered), and validation.
const std = @import("std");
const cfg_mod = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const ExpertFormat = enum {
    mxfp4,
    exl3_tiered,
};

pub const Index = struct {
    a: Allocator,
    arena: std.heap.ArenaAllocator,
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !Index {
        const text = loadIndexText(io, a, dir) catch |err| return err;
        defer a.free(text);
        return parse(a, text);
    }

    pub fn loadIndexText(io: std.Io, a: Allocator, dir: []const u8) ![]u8 {
        for ([_][]const u8{ "model.safetensors.index.json", "consolidated.safetensors.index.json" }) |fname| {
            const path = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(path);
            if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20))) |text| {
                return text;
            } else |_| {}
        }
        return error.FileNotFound;
    }

    pub fn parse(a: Allocator, text: []const u8) !Index {
        var idx = Index{ .a = a, .arena = .init(a) };
        errdefer idx.deinit();
        const aa = idx.arena.allocator();
        const parsed = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadIndex;
        const wm = parsed.value.object.get("weight_map") orelse return error.BadIndex;
        if (wm != .object) return error.BadIndex;
        try idx.weight_map.ensureTotalCapacity(aa, @intCast(wm.object.count()));
        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) continue;
            const k = try aa.dupe(u8, e.key_ptr.*);
            const v = try aa.dupe(u8, e.value_ptr.string);
            idx.weight_map.putAssumeCapacity(k, v);
        }
        return idx;
    }

    pub fn deinit(self: *Index) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn has(self: *const Index, name: []const u8) bool {
        return self.weight_map.contains(name);
    }

    pub fn hasAnyLinear(self: *const Index, prefix: []const u8) bool {
        var buf: [160]u8 = undefined;
        const bf = std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}) catch return false;
        if (self.has(bf)) return true;
        const tr = std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}) catch return false;
        if (self.has(tr)) return true;
        const i8w = std.fmt.bufPrint(&buf, "{s}.int8_w32", .{prefix}) catch return false;
        return self.has(i8w);
    }

    /// Detects whether routed experts are stored in native MXFP4 or EXL3 half-bit trellis format.
    pub fn detectExpertFormat(self: *const Index, cfg: *const cfg_mod.Config) ExpertFormat {
        var buf: [128]u8 = undefined;
        for (cfg.layers) |l| {
            if (l.ffn == .moe) {
                for (0..cfg.moe.num_experts) |e| {
                    const tr = std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w1.trellis", .{ l.ckpt_index, e }) catch continue;
                    if (self.has(tr)) return .exl3_tiered;
                    const mx = std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w1.weight", .{ l.ckpt_index, e }) catch continue;
                    if (self.has(mx)) return .mxfp4;
                }
                return .mxfp4;
            }
        }
        return .mxfp4;
    }

    pub fn hasMtpWeights(self: *const Index) bool {
        return self.hasAnyLinear("mtp_linear") and self.has("mtp_norm.weight") and self.has("mtp_layers.0.attention_norm.weight");
    }

    pub fn hasVisionWeights(self: *const Index) bool {
        return self.has("vision_encoder.patch_conv.weight") and
            self.has("patch_merger.merging_layer.weight") and
            self.has("vision_language_adapter.w_in.weight");
    }

    /// Verifies that all required global and per-layer Megatron tensors exist in the index.
    pub fn validate(self: *const Index, cfg: *const cfg_mod.Config) !void {
        const has_emb = self.has("tok_embeddings.weight") or
            (self.has("tok_embeddings.qweight") and self.has("tok_embeddings.scale")) or
            (self.has("tok_embeddings.int8_w32") and self.has("tok_embeddings.int8_w32_scales"));
        if (!has_emb) return error.MissingTensor;
        for ([_][]const u8{ "norm.weight", "wide_residual_readout.read_logit" }) |name| {
            if (!self.has(name)) return error.MissingTensor;
        }
        if (!self.hasAnyLinear("output")) return error.MissingTensor;

        const fmt = self.detectExpertFormat(cfg);
        var buf: [160]u8 = undefined;
        for (cfg.layers) |l| {
            if (l.mixer) |mixer| {
                if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.attention_norm.weight", .{l.ckpt_index}))) return error.MissingTensor;
                if (!self.hasAnyLinear(try std.fmt.bufPrint(&buf, "layers.{d}.attention.wq", .{l.ckpt_index}))) return error.MissingTensor;
                if (mixer == .gdp) {
                    if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.attention.decay.A_log", .{l.ckpt_index}))) return error.MissingTensor;
                    if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.attention.decay.dt_bias", .{l.ckpt_index}))) return error.MissingTensor;
                } else if (mixer == .sparse_mqa and l.has_indexer) {
                    if (!self.hasAnyLinear(try std.fmt.bufPrint(&buf, "layers.{d}.attention.indexer.wq_b", .{l.ckpt_index}))) return error.MissingTensor;
                    if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.attention.indexer.wk.weight", .{l.ckpt_index}))) return error.MissingTensor;
                }
            }
            if (l.ffn) |ffn| {
                if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.ffn_norm.weight", .{l.ckpt_index}))) return error.MissingTensor;
                switch (ffn) {
                    .moe => {
                        if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.gate.weight", .{l.ckpt_index}))) return error.MissingTensor;
                        if (!self.hasAnyLinear(try std.fmt.bufPrint(&buf, "layers.{d}.shared_experts.w1", .{l.ckpt_index}))) return error.MissingTensor;
                        var found_expert = false;
                        for (0..cfg.moe.num_experts) |e| {
                            const key = switch (fmt) {
                                .mxfp4 => try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w1.weight", .{ l.ckpt_index, e }),
                                .exl3_tiered => try std.fmt.bufPrint(&buf, "layers.{d}.experts.{d}.w1.trellis", .{ l.ckpt_index, e }),
                            };
                            if (self.has(key)) {
                                found_expert = true;
                                break;
                            }
                        }
                        if (!found_expert) return error.MissingTensor;
                    },
                    .dense_ffn => {
                        if (!self.hasAnyLinear(try std.fmt.bufPrint(&buf, "layers.{d}.ffn.ffn.w1", .{l.ckpt_index}))) return error.MissingTensor;
                    },
                    else => {},
                }
            }
        }
    }

    /// Validates MTP3 checkpoint tensors when MTP is present and enabled.
    pub fn validateMtp(self: *const Index, cfg: *const cfg_mod.Config) !void {
        const mtp = cfg.mtp orelse return error.MtpNotConfigured;
        if (!self.hasAnyLinear("mtp_linear")) return error.MissingMtpTensor;
        if (!self.has("mtp_norm.weight")) return error.MissingMtpTensor;
        if (mtp.norm_strategy == .megatron) {
            if (!self.has("mtp_norm_e.weight") or !self.has("mtp_norm_h.weight")) return error.MissingMtpTensor;
        }
        if (!self.has("mtp_layers.0.attention_norm.weight")) return error.MissingMtpTensor;
        if (!self.hasAnyLinear("mtp_layers.0.attention.wq")) return error.MissingMtpTensor;
        if (!self.has("mtp_layers.0.attention.indexer.wk.weight")) return error.MissingMtpTensor;
        if (mtp.is_moe) {
            if (!self.has("mtp_layers.0.gate.weight")) return error.MissingMtpTensor;
            const has_mx = self.has("mtp_layers.0.experts.0.w1.weight");
            const has_x3 = self.has("mtp_layers.0.experts.0.w1.trellis");
            if (!has_mx and !has_x3) return error.MissingMtpTensor;
        }
    }
};

/// Computes EXL3 half-bit width K2 (2..16) from trellis uint32 word count and matrix [N, K] dims.
pub fn inferExl3K2(n_rows: usize, k_cols: usize, trellis_bytes: usize) !i32 {
    if (n_rows == 0 or k_cols == 0 or (n_rows % 16) != 0 or (k_cols % 16) != 0) return error.BadExl3Dims;
    if ((trellis_bytes % 4) != 0) return error.BadExl3Bytes;
    const tiles = (n_rows / 16) * (k_cols / 16);
    const words = trellis_bytes / 4;
    if (words == 0 or (words % (tiles * 4)) != 0) return error.BadExl3TileCount;
    const k2 = words / (tiles * 4);
    if (k2 < 2 or k2 > 16) return error.UnsupportedExl3K2;
    return @intCast(k2);
}

test "mistral5 weights: validates EXL3-tiered pack, MTP3, vision presence, and K2 inference" {
    const a = std.testing.allocator;
    // Verify K2 inference for Flash routed expert W1 [7168, 1536] at 1.5 bpw (K2=3) and 2.5 bpw (K2=5).
    const tiles: usize = (7168 / 16) * (1536 / 16);
    try std.testing.expectEqual(@as(i32, 3), try inferExl3K2(7168, 1536, tiles * 4 * 3 * 4));
    try std.testing.expectEqual(@as(i32, 5), try inferExl3K2(7168, 1536, tiles * 4 * 5 * 4));

    const cfg_json =
        \\{"dim":5632,"n_layers":4,"head_dim":256,"hidden_dim":22528,"n_heads":32,"n_kv_heads":1,
        \\"hybrid_layer_pattern":"M-*E",
        \\"dsa":{"topk":2048,"n_heads":8,"head_dim":128,"sharing":"off,off,full,off"},
        \\"mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true}}
    ;
    var cfg = try cfg_mod.Config.parse(a, cfg_json);
    defer cfg.deinit(a);

    const idx_json =
        \\{"weight_map":{
        \\"tok_embeddings.weight":"s1","norm.weight":"s1","output.weight":"s1","wide_residual_readout.read_logit":"s1",
        \\"layers.0.attention_norm.weight":"s1","layers.0.attention.wq.trellis":"s1","layers.0.attention.decay.A_log":"s1","layers.0.attention.decay.dt_bias":"s1",
        \\"layers.1.ffn_norm.weight":"s1","layers.1.ffn.ffn.w1.weight":"s1",
        \\"layers.2.attention_norm.weight":"s1","layers.2.attention.wq.weight":"s1","layers.2.attention.indexer.wq_b.weight":"s1","layers.2.attention.indexer.wk.weight":"s1",
        \\"layers.2.ffn_norm.weight":"s1","layers.2.gate.weight":"s1","layers.2.shared_experts.w1.weight":"s1","layers.2.experts.0.w1.trellis":"s1",
        \\"mtp_linear.weight":"s1","mtp_norm.weight":"s1","mtp_norm_e.weight":"s1","mtp_norm_h.weight":"s1",
        \\"mtp_layers.0.attention_norm.weight":"s1","mtp_layers.0.attention.wq.weight":"s1","mtp_layers.0.attention.indexer.wk.weight":"s1",
        \\"mtp_layers.0.gate.weight":"s1","mtp_layers.0.experts.0.w1.trellis":"s1",
        \\"vision_encoder.patch_conv.weight":"v1","patch_merger.merging_layer.weight":"v1","vision_language_adapter.w_in.weight":"v1"
        \\}}
    ;
    var idx = try Index.parse(a, idx_json);
    defer idx.deinit();

    try std.testing.expectEqual(ExpertFormat.exl3_tiered, idx.detectExpertFormat(&cfg));
    try idx.validate(&cfg);
    try idx.validateMtp(&cfg);
    try std.testing.expect(idx.hasMtpWeights());
    try std.testing.expect(idx.hasVisionWeights());
}
