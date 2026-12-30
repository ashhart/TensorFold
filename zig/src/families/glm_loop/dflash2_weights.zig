//! Zero-copy safetensors mmap loader and BF16 tensor validation for GLM-5.4 DFlash2 drafters.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const gl_cfg = @import("config.zig");
const wt = @import("weights.zig");
const cfg = @import("dflash2_config.zig");

const Ref = wt.Ref;

const Entry = struct {
    offset: usize,
    bytes: usize,
    dtype: st.DType,
    shape: [4]u32,
    rank: u8,
};

const ShardFile = struct {
    path: [:0]const u8,
    map: mtl.MappedFile,
    buffer: mtl.Buffer,
    entries: std.StringHashMapUnmanaged(Entry),
};

pub const ConvW = struct {
    base: Ref, // [2, conv, hidden] BF16
    proj: Ref, // [dyn, hidden] BF16
};

pub const LayerW = struct {
    in_norm: Ref, // [hidden] BF16
    post_norm: Ref, // [hidden] BF16
    q_norm: Ref, // [head_dim] BF16
    k_norm: Ref, // [head_dim] BF16
    q_proj: Ref, // [q_w, hidden] BF16
    k_proj: Ref, // [kv_w, hidden] BF16
    v_proj: Ref, // [kv_w, hidden] BF16
    o_proj: Ref, // [hidden, q_w] BF16
    gate_proj: Ref, // [inter, hidden] BF16
    up_proj: Ref, // [inter, hidden] BF16
    down_proj: Ref, // [hidden, inter] BF16
    attn_conv: ConvW,
    mlp_conv: ConvW,
};

pub const Weights = struct {
    fc: Ref, // [hidden, tap_count * hidden] BF16
    hidden_norm: Ref, // [hidden] BF16
    norm: Ref, // [hidden] BF16
    hproj: Ref, // [rank, hidden] BF16
    pred_cb: Ref, // [vocab, rank] BF16
    succ_cb: Ref, // [vocab, rank] BF16
    layers: [cfg.max_layers]LayerW = undefined,
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    config: cfg.Config,
    files: std.ArrayList(ShardFile) = .empty,
    inv_freq_buf: mtl.Buffer,
    weights: Weights,

    pub fn buffers(l: *const Loaded, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (l.files.items) |f| try out.append(a, f.buffer);
        try out.append(a, l.inv_freq_buf);
    }

    pub fn fixedBytes(l: *const Loaded) u64 {
        var total: u64 = l.inv_freq_buf.length();
        for (l.files.items) |f| total += f.map.size;
        return total;
    }

    pub fn deinit(l: *Loaded) void {
        l.inv_freq_buf.deinit();
        for (l.files.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        l.files.deinit(l.gpa);
        l.arena.deinit();
    }
};

fn parseHeader(a: std.mem.Allocator, bytes: []const u8) !std.StringHashMapUnmanaged(Entry) {
    if (bytes.len < 8) return error.BadSafetensors;
    const hlen = try st.headerSize(std.mem.readInt(u64, bytes[0..8], .little), bytes.len);
    const data = 8 + hlen;
    if (data % 8 != 0) return error.MisalignedShard;
    var hdr = try st.parseHeader(a, bytes[8..data], bytes.len - data);
    defer hdr.deinit(a);
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (hdr.keys(), hdr.values()) |key, val| {
        if (val.rank > 4) return error.BadSafetensors;
        var e = Entry{
            .offset = data + val.begin,
            .bytes = val.end - val.begin,
            .dtype = val.dtype,
            .shape = .{ 1, 1, 1, 1 },
            .rank = val.rank,
        };
        for (val.shape[0..val.rank], 0..) |dim, i| {
            e.shape[i] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
        }
        if (e.offset % 2 != 0) return error.MisalignedTensor;
        const slot = try out.getOrPut(a, try a.dupe(u8, key));
        if (slot.found_existing) return error.DuplicateTensor;
        slot.value_ptr.* = e;
    }
    return out;
}

fn openShardFiles(gpa: std.mem.Allocator, a: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8) !std.ArrayList(ShardFile) {
    var list: std.ArrayList(ShardFile) = .empty;
    errdefer {
        for (list.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        list.deinit(gpa);
    }

    var paths: std.ArrayList([:0]const u8) = .empty;
    defer paths.deinit(a);

    const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(st.index.max_bytes))) |idx_text| {
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, idx_text, .{});
        const wmap = try st.index.weightMap(parsed);
        var seen = std.StringHashMapUnmanaged(void){};
        for (wmap.values()) |v| {
            const gop = try seen.getOrPut(a, v.string);
            if (!gop.found_existing) try paths.append(a, try std.fs.path.joinZ(a, &.{ dir, v.string }));
        }
    } else |err| switch (err) {
        error.FileNotFound => try paths.append(a, try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" })),
        else => return err,
    }

    for (paths.items) |path| {
        const map = try mtl.MappedFile.open(path);
        errdefer map.deinit();
        const entries = try parseHeader(a, map.bytes[0..map.size]);
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared_untracked);
        errdefer buf.deinit();
        try list.append(gpa, .{ .path = path, .map = map, .buffer = buf, .entries = entries });
    }
    return list;
}

const Found = struct { ref: Ref, entry: Entry };

fn lookup(files: []const ShardFile, name: []const u8) ?Found {
    for (files) |f| {
        if (f.entries.get(name)) |e| {
            return .{ .ref = .{ .buf = f.buffer, .off = e.offset }, .entry = e };
        }
    }
    return null;
}

fn getBf16(files: []const ShardFile, name: []const u8, shape: []const u32) !Ref {
    const found = lookup(files, name) orelse blk: {
        var b: [192]u8 = undefined;
        const alt = try std.fmt.bufPrint(&b, "model.{s}", .{name});
        break :blk lookup(files, alt) orelse {
            std.log.err("glm_loop dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    };
    const e = found.entry;
    if (e.dtype != .bf16 or e.rank != shape.len) {
        std.log.err("glm_loop dflash2: dtype/rank mismatch for {s}", .{name});
        return error.TensorShape;
    }
    var expect_elems: usize = 1;
    for (shape, 0..) |dim, i| {
        if (e.shape[i] != dim) {
            std.log.err("glm_loop dflash2: shape mismatch for {s}", .{name});
            return error.TensorShape;
        }
        expect_elems = try std.math.mul(usize, expect_elems, dim);
    }
    const expect_bytes = try std.math.mul(usize, expect_elems, 2);
    if (e.bytes != expect_bytes) return error.TensorShape;
    return found.ref;
}

fn layerBf16(files: []const ShardFile, i: usize, suffix: []const u8, shape: []const u32) !Ref {
    var b: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&b, "layers.{d}.{s}", .{ i, suffix });
    return getBf16(files, name, shape);
}

pub fn buildInvFreqBuf(device: mtl.Device, head_dim: u32, theta: f64) !mtl.Buffer {
    const pairs = head_dim / 2;
    const buf = try device.buffer(@max(@as(usize, pairs) * 4, 256), mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    const s = buf.slice(f32, pairs);
    for (0..pairs) |i| {
        const exp = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
        s[i] = @floatCast(1.0 / std.math.pow(f64, theta, exp));
    }
    return buf;
}

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    target_cfg: *const gl_cfg.Config,
    dir: []const u8,
) !Loaded {
    const c = try cfg.loadFromDir(gpa, io, dir, target_cfg);
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    var files = try openShardFiles(gpa, a, io, device, dir);
    errdefer {
        for (files.items) |*f| {
            f.buffer.deinit();
            f.map.deinit();
        }
        files.deinit(gpa);
    }

    const fs = files.items;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const inter = c.intermediate;
    const dyn = c.dynWidth();

    var w: Weights = .{
        .fc = try getBf16(fs, "fc.weight", &.{ h, c.tapWidth() }),
        .hidden_norm = try getBf16(fs, "hidden_norm.weight", &.{h}),
        .norm = try getBf16(fs, "norm.weight", &.{h}),
        .hproj = try getBf16(fs, "candidate_selector.hidden_projection.weight", &.{ c.rank, h }),
        .pred_cb = try getBf16(fs, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }),
        .succ_cb = try getBf16(fs, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }),
    };

    for (0..c.layers) |i| {
        w.layers[i] = .{
            .in_norm = try layerBf16(fs, i, "input_layernorm.weight", &.{h}),
            .post_norm = try layerBf16(fs, i, "post_attention_layernorm.weight", &.{h}),
            .q_norm = try layerBf16(fs, i, "self_attn.q_norm.weight", &.{c.head_dim}),
            .k_norm = try layerBf16(fs, i, "self_attn.k_norm.weight", &.{c.head_dim}),
            .q_proj = try layerBf16(fs, i, "self_attn.q_proj.weight", &.{ qw, h }),
            .k_proj = try layerBf16(fs, i, "self_attn.k_proj.weight", &.{ kvw, h }),
            .v_proj = try layerBf16(fs, i, "self_attn.v_proj.weight", &.{ kvw, h }),
            .o_proj = try layerBf16(fs, i, "self_attn.o_proj.weight", &.{ h, qw }),
            .gate_proj = try layerBf16(fs, i, "mlp.gate_proj.weight", &.{ inter, h }),
            .up_proj = try layerBf16(fs, i, "mlp.up_proj.weight", &.{ inter, h }),
            .down_proj = try layerBf16(fs, i, "mlp.down_proj.weight", &.{ h, inter }),
            .attn_conv = .{
                .base = try layerBf16(fs, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }),
                .proj = try layerBf16(fs, i, "attention_conv.kernel_projection.weight", &.{ dyn, h }),
            },
            .mlp_conv = .{
                .base = try layerBf16(fs, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }),
                .proj = try layerBf16(fs, i, "mlp_conv.kernel_projection.weight", &.{ dyn, h }),
            },
        };
    }

    const inv_freq_buf = try buildInvFreqBuf(device, c.head_dim, c.theta);
    return .{
        .gpa = gpa,
        .arena = arena,
        .config = c,
        .files = files,
        .inv_freq_buf = inv_freq_buf,
        .weights = w,
    };
}
