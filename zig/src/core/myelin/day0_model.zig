//! Zero-family-code Day-0 Universal Checkpoint Loader constructed directly from BlockGraph IR + safetensors.
const std = @import("std");
const mtl = @import("metal");
const st = @import("../safetensors.zig");
const bg = @import("block_graph.zig");
const dk = @import("day0_kernels.zig");
const dpk = @import("day0_prefill_kernels.zig");
const Allocator = std.mem.Allocator;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

pub const LayerWeights = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_w: Ref,
    k_w: Ref,
    v_w: Ref,
    o_w: Ref,
    q_b: ?Ref = null,
    k_b: ?Ref = null,
    v_b: ?Ref = null,
    gate_w: Ref,
    up_w: Ref,
    down_w: Ref,
};

pub const Day0Config = struct {
    hidden: u32,
    intermediate: u32,
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    max_pos: u32,
    eps: f32,
    rope_theta: f32,
    rope_factor: f32 = 0,
    rope_low_freq: f32 = 1.0,
    rope_high_freq: f32 = 4.0,
    rope_orig_max_pos: f32 = 8192.0,
    tie_embeddings: bool,
    has_qkv_bias: bool,
};

pub const Day0Model = struct {
    gpa: Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    cfg: Day0Config,
    graph: bg.BlockGraph,
    kernels: dk.Kernels,
    prefill_kernels: ?dpk.PrefillKernels = null,
    weight_bufs: std.ArrayList(mtl.Buffer) = .empty,
    embed: Ref,
    final_norm: Ref,
    lm_head: Ref,
    zero_bias: mtl.Buffer,
    layers: []LayerWeights,
    weight_bytes: u64 = 0,

    pub fn deinit(m: *Day0Model) void {
        if (m.prefill_kernels) |*pk| pk.deinit();
        m.kernels.deinit();
        m.zero_bias.deinit();
        for (m.weight_bufs.items) |b| b.deinit();
        m.weight_bufs.deinit(m.gpa);
        m.gpa.free(m.layers);
        m.queue.deinit();
        m.device.deinit();
        m.gpa.destroy(m);
    }

    /// Fast pre-check: can the Day-0 Universal GQA BF16 executor serve `dir` without a bespoke family?
    pub fn canServe(gpa: Allocator, io: std.Io, dir: []const u8) bool {
        const g = bg.buildFromCheckpoint(gpa, io, dir) catch return false;
        return g.layers > 0 and g.hidden >= 64 and g.heads > 0 and g.kv_heads > 0 and
            g.head_dim > 0 and g.head_dim <= 256 and g.head_dim % 2 == 0 and
            g.intermediate > 0 and g.vocab > 0 and g.experts == 0 and
            g.template_count == 1 and g.templates[0].mixer == .gqa and g.quant_bits == 16;
    }

    /// Auto-loads any standard HF BF16 GQA + RoPE + RMSNorm + SwiGLU checkpoint with zero family-specific code.
    pub fn load(gpa: Allocator, io: std.Io, dir: []const u8) !*Day0Model {
        const graph = try bg.buildFromCheckpoint(gpa, io, dir);
        if (graph.layers == 0 or graph.hidden < 64 or graph.heads == 0 or graph.kv_heads == 0 or graph.head_dim == 0 or graph.head_dim > 256)
            return error.UnsupportedDay0Model;
        if (graph.experts > 0 or graph.template_count != 1 or graph.templates[0].mixer != .gqa or graph.quant_bits != 16)
            return error.UnsupportedDay0Model;

        const cfg = try readDay0Config(gpa, io, dir, &graph);
        const device = try mtl.Device.init();
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        var kernels = try dk.Kernels.init(device);
        errdefer kernels.deinit();
        var prefill_kernels: ?dpk.PrefillKernels = if (device.tensorUnits()) dpk.PrefillKernels.init(device) catch null else null;
        errdefer if (prefill_kernels) |*pk| pk.deinit();

        const shard_paths = try collectShards(gpa, io, dir);
        defer {
            for (shard_paths) |p| gpa.free(p);
            gpa.free(shard_paths);
        }
        if (shard_paths.len == 0) return error.NoSafetensors;

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (bufs.items) |b| b.deinit();
            bufs.deinit(gpa);
        }
        var refs: std.StringHashMapUnmanaged(Ref) = .empty;
        defer {
            var it = refs.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            refs.deinit(gpa);
        }
        var total_bytes: u64 = 0;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

        for (shard_paths) |sp| {
            var sf = try st.File.open(gpa, io, sp);
            defer sf.close(io);
            var shard_bytes: usize = 0;
            var it = sf.names.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.dtype != .bf16) continue;
                shard_bytes = std.mem.alignForward(usize, shard_bytes, 64);
                shard_bytes += e.value_ptr.end - e.value_ptr.begin;
            }
            if (shard_bytes == 0) continue;
            const buf = try device.buffer(shard_bytes, opts);
            errdefer buf.deinit();
            try bufs.append(gpa, buf);
            total_bytes += shard_bytes;

            var cursor: usize = 0;
            var it2 = sf.names.iterator();
            while (it2.next()) |e| {
                if (e.value_ptr.dtype != .bf16) continue;
                cursor = std.mem.alignForward(usize, cursor, 64);
                const len = e.value_ptr.end - e.value_ptr.begin;
                const src = sf.map.memory[sf.data + e.value_ptr.begin .. sf.data + e.value_ptr.end];
                @memcpy(buf.contents()[cursor..][0..len], src);
                const kcopy = try gpa.dupe(u8, e.key_ptr.*);
                errdefer gpa.free(kcopy);
                try refs.put(gpa, kcopy, .{ .buf = buf, .off = cursor });
                cursor += len;
            }
        }

        const embed = refs.get("model.embed_tokens.weight") orelse return error.MissingDay0Weight;
        const final_norm = refs.get("model.norm.weight") orelse return error.MissingDay0Weight;
        const lm_head = refs.get("lm_head.weight") orelse if (cfg.tie_embeddings) embed else return error.MissingDay0Weight;

        const layers = try gpa.alloc(LayerWeights, cfg.layers);
        errdefer gpa.free(layers);
        var has_bias = false;
        var kbuf: [128]u8 = undefined;
        for (0..cfg.layers) |i| {
            const q_b = getLayer(&refs, &kbuf, i, "self_attn.q_proj.bias");
            const k_b = getLayer(&refs, &kbuf, i, "self_attn.k_proj.bias");
            const v_b = getLayer(&refs, &kbuf, i, "self_attn.v_proj.bias");
            if (q_b != null or k_b != null or v_b != null) has_bias = true;
            layers[i] = .{
                .in_norm = getLayer(&refs, &kbuf, i, "input_layernorm.weight") orelse return error.MissingDay0Weight,
                .post_norm = getLayer(&refs, &kbuf, i, "post_attention_layernorm.weight") orelse return error.MissingDay0Weight,
                .q_w = getLayer(&refs, &kbuf, i, "self_attn.q_proj.weight") orelse return error.MissingDay0Weight,
                .k_w = getLayer(&refs, &kbuf, i, "self_attn.k_proj.weight") orelse return error.MissingDay0Weight,
                .v_w = getLayer(&refs, &kbuf, i, "self_attn.v_proj.weight") orelse return error.MissingDay0Weight,
                .o_w = getLayer(&refs, &kbuf, i, "self_attn.o_proj.weight") orelse return error.MissingDay0Weight,
                .q_b = q_b,
                .k_b = k_b,
                .v_b = v_b,
                .gate_w = getLayer(&refs, &kbuf, i, "mlp.gate_proj.weight") orelse return error.MissingDay0Weight,
                .up_w = getLayer(&refs, &kbuf, i, "mlp.up_proj.weight") orelse return error.MissingDay0Weight,
                .down_w = getLayer(&refs, &kbuf, i, "mlp.down_proj.weight") orelse return error.MissingDay0Weight,
            };
        }

        const zb = try device.buffer(64, opts);
        errdefer zb.deinit();
        @memset(zb.contents()[0..64], 0);

        var final_cfg = cfg;
        final_cfg.has_qkv_bias = has_bias;

        const m = try gpa.create(Day0Model);
        m.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .cfg = final_cfg,
            .graph = graph,
            .kernels = kernels,
            .prefill_kernels = prefill_kernels,
            .weight_bufs = bufs,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .zero_bias = zb,
            .layers = layers,
            .weight_bytes = total_bytes,
        };
        return m;
    }
};

fn getLayer(refs: *const std.StringHashMapUnmanaged(Ref), buf: *[128]u8, i: usize, suffix: []const u8) ?Ref {
    const key = std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ i, suffix }) catch return null;
    return refs.get(key);
}

fn readDay0Config(gpa: Allocator, io: std.Io, dir: []const u8, g: *const bg.BlockGraph) !Day0Config {
    const path = try std.fmt.allocPrint(gpa, "{s}/config.json", .{dir});
    defer gpa.free(path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    const root = if (parsed.value == .object) parsed.value.object else return error.InvalidConfig;
    const obj = if (root.get("text_config")) |tc| (if (tc == .object) tc.object else root) else root;
    const max_pos = readU32(obj, "max_position_embeddings") orelse 32768;
    const eps = readF32(obj, "rms_norm_eps") orelse 1e-6;
    const theta = readF32(obj, "rope_theta") orelse 10000.0;
    var r_factor: f32 = 0;
    var r_low: f32 = 1.0;
    var r_high: f32 = 4.0;
    var r_orig: f32 = 8192.0;
    if (obj.get("rope_scaling")) |rs| if (rs == .object) {
        const rt_val = rs.object.get("rope_type") orelse rs.object.get("type");
        if (rt_val) |rv| if (rv == .string and std.mem.eql(u8, rv.string, "llama3")) {
            r_factor = readF32(rs.object, "factor") orelse 8.0;
            r_low = readF32(rs.object, "low_freq_factor") orelse 1.0;
            r_high = readF32(rs.object, "high_freq_factor") orelse 4.0;
            r_orig = readF32(rs.object, "original_max_position_embeddings") orelse 8192.0;
        };
    };
    const tie = if (obj.get("tie_word_embeddings")) |v| (v == .bool and v.bool) else if (root.get("tie_word_embeddings")) |v| (v == .bool and v.bool) else false;
    return .{
        .hidden = g.hidden,
        .intermediate = g.intermediate,
        .layers = g.layers,
        .heads = g.heads,
        .kv_heads = g.kv_heads,
        .head_dim = g.head_dim,
        .vocab = g.vocab,
        .max_pos = @min(max_pos, 32768),
        .eps = eps,
        .rope_theta = theta,
        .rope_factor = r_factor,
        .rope_low_freq = r_low,
        .rope_high_freq = r_high,
        .rope_orig_max_pos = r_orig,
        .tie_embeddings = tie,
        .has_qkv_bias = false,
    };
}

fn readU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n > 0) @intCast(n) else null,
        else => null,
    };
}

fn readF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn collectShards(gpa: Allocator, io: std.Io, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |p| gpa.free(p);
        out.deinit(gpa);
    }
    const idx_path = try std.fmt.allocPrint(gpa, "{s}/model.safetensors.index.json", .{dir});
    defer gpa.free(idx_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(16 * 1024 * 1024))) |raw| {
        defer gpa.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("weight_map")) |wm| if (wm == .object) {
                var seen: std.StringHashMapUnmanaged(void) = .empty;
                defer seen.deinit(gpa);
                var it = wm.object.iterator();
                while (it.next()) |e| {
                    if (e.value_ptr.* != .string) continue;
                    const fname = e.value_ptr.string;
                    if (seen.contains(fname)) continue;
                    try seen.put(gpa, fname, {});
                    try out.append(gpa, try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, fname }));
                }
            };
        }
        return out.toOwnedSlice(gpa);
    } else |_| {}

    const single = try std.fmt.allocPrint(gpa, "{s}/model.safetensors", .{dir});
    errdefer gpa.free(single);
    if (std.Io.Dir.cwd().openFile(io, single, .{})) |f| {
        f.close(io);
        try out.append(gpa, single);
    } else |_| {
        gpa.free(single);
    }
    return out.toOwnedSlice(gpa);
}
