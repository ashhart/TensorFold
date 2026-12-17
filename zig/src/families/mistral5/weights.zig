//! Mistral 5 Megatron-named consolidated safetensors inventory and tensor name helpers.
const std = @import("std");
const cfg_mod = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const Index = struct {
    a: Allocator,
    /// tensor_name -> shard filename (owned by arena)
    arena: std.heap.ArenaAllocator,
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn load(io: std.Io, a: Allocator, dir: []const u8) !Index {
        const path = try std.fs.path.join(a, &.{ dir, "consolidated.safetensors.index.json" });
        defer a.free(path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
        defer a.free(text);
        return parse(a, text);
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

    /// Verifies that all required global and per-layer Megatron tensors exist in the index.
    pub fn validate(self: *const Index, cfg: *const cfg_mod.Config) !void {
        for ([_][]const u8{
            "tok_embeddings.weight",
            "norm.weight",
            "output.weight",
            "wide_residual_readout.read_logit",
        }) |name| {
            if (!self.has(name)) return error.MissingTensor;
        }
        var buf: [128]u8 = undefined;
        for (cfg.layers) |l| {
            if (l.mixer) |mixer| {
                const norm = try std.fmt.bufPrint(&buf, "layers.{d}.attention_norm.weight", .{l.ckpt_index});
                if (!self.has(norm)) return error.MissingTensor;
                const wq = try std.fmt.bufPrint(&buf, "layers.{d}.attention.wq.weight", .{l.ckpt_index});
                if (!self.has(wq)) return error.MissingTensor;
                if (mixer == .gdp) {
                    const dec = try std.fmt.bufPrint(&buf, "layers.{d}.attention.decay.A_log", .{l.ckpt_index});
                    if (!self.has(dec)) return error.MissingTensor;
                } else if (mixer == .sparse_mqa) {
                    const idxw = try std.fmt.bufPrint(&buf, "layers.{d}.attention.indexer.wq_b.weight", .{l.ckpt_index});
                    if (!self.has(idxw)) return error.MissingTensor;
                }
            }
            if (l.ffn) |ffn| {
                const fn_name = try std.fmt.bufPrint(&buf, "layers.{d}.ffn_norm.weight", .{l.ckpt_index});
                if (!self.has(fn_name)) return error.MissingTensor;
                switch (ffn) {
                    .moe => {
                        if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.gate.weight", .{l.ckpt_index}))) return error.MissingTensor;
                        if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.experts.0.w1.weight", .{l.ckpt_index}))) return error.MissingTensor;
                        if (!self.has(try std.fmt.bufPrint(&buf, "layers.{d}.shared_experts.w1.weight", .{l.ckpt_index}))) return error.MissingTensor;
                    },
                    .dense_ffn => {
                        const w1 = try std.fmt.bufPrint(&buf, "layers.{d}.ffn.ffn.w1.weight", .{l.ckpt_index});
                        if (!self.has(w1)) return error.MissingTensor;
                    },
                    else => {},
                }
            }
        }
    }
};
