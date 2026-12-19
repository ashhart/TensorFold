//! Zero-copy safetensors loader + Private/Untracked LBF11 (100% bit-exact) packer for NemoChonk DFlash2DraftModel.
const std = @import("std");
const mtl = @import("metal");
const st = @import("core_bridge").safetensors;
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const pack = @import("weights_pack.zig");
const lbf11_pack = @import("weights_lbf11.zig");
const cfg = @import("dflash2_config.zig");
const nc_cfg = @import("config.zig");

const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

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

pub const ConvWeights = struct {
    base: Ref, // [2, conv, hidden] BF16
    proj: DenseWeight, // [dyn, hidden] LBF11+BF16
    wave_esc: ?mtl.Buffer = null,
};

pub const LayerWeights = struct {
    in_norm: Ref, // [hidden] BF16
    post_norm: Ref, // [hidden] BF16
    q_norm: Ref, // [128] BF16
    k_norm: Ref, // [128] BF16
    qkv_fused: DenseWeight, // [q_w + 2*kv_w, hidden] LBF11+BF16
    qkv_we: ?mtl.Buffer = null,
    kv_fused: DenseWeight, // [2*kv_w, hidden] LBF11+BF16 (for fast single-GEMM absorb)
    o_proj: DenseWeight, // [hidden, q_w] LBF11+BF16
    o_we: ?mtl.Buffer = null,
    gate_up_fused: DenseWeight, // [2*ffn, hidden] LBF11+BF16
    down_proj: DenseWeight, // [hidden, ffn] LBF11+BF16
    down_we: ?mtl.Buffer = null,
    attn_conv: ConvWeights,
    mlp_conv: ConvWeights,
};

pub const Weights = struct {
    fc: DenseWeight, // [hidden, taps * hidden] LBF11+BF16
    hidden_norm: Ref, // [hidden] BF16
    norm: Ref, // [hidden] BF16
    hproj: DenseWeight, // [rank, hidden] LBF11+BF16
    pred_cb: Ref, // [vocab, rank] BF16 (Shared zero-copy mmap for GPU walk + CPU probs)
    succ_cb: Ref, // [vocab, rank] BF16 (Shared zero-copy mmap for GPU walk + CPU probs)
    layers: [cfg.max_layers]LayerWeights,
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    config: cfg.Config,
    files: std.ArrayList(ShardFile) = .empty,
    owned: pack.Owned,
    weights: Weights,

    pub fn buffers(l: *const Loaded, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (l.files.items) |f| try out.append(a, f.buffer);
        try out.appendSlice(a, l.owned.bufs.items);
    }

    pub fn fixedBytes(l: *const Loaded) u64 {
        var total = l.owned.bytes;
        for (l.files.items) |f| total += f.map.size;
        return total;
    }

    pub fn deinit(l: *Loaded) void {
        l.owned.deinit();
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
    const hdr = try st.parseHeader(a, bytes[8..data], bytes.len - data);
    var out: std.StringHashMapUnmanaged(Entry) = .empty;
    for (hdr.keys(), hdr.values()) |key, val| {
        if (val.rank > 3 or val.dtype != .bf16) continue;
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
        const slot = try out.getOrPut(a, key);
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
        const buf = try device.bufferNoCopy(map.bytes.ptr, map.bytes.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        errdefer buf.deinit();
        try list.append(gpa, .{ .path = path, .map = map, .buffer = buf, .entries = entries });
    }
    return list;
}

fn lookup(files: []const ShardFile, name: []const u8) ?store.Tensor {
    for (files) |f| {
        if (f.entries.get(name)) |e| {
            return .{
                .ref = .{ .buf = f.buffer, .off = e.offset },
                .dtype = .bf16,
                .shape = e.shape,
                .rank = e.rank,
            };
        }
    }
    return null;
}

fn get(files: []const ShardFile, name: []const u8, shape: []const u32) !store.Tensor {
    const t = lookup(files, name) orelse blk: {
        var b: [192]u8 = undefined;
        const alt = try std.fmt.bufPrint(&b, "model.{s}", .{name});
        break :blk lookup(files, alt) orelse {
            std.log.err("nemochonk dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    };
    t.expect(.bf16, shape) catch |err| {
        std.log.err("nemochonk dflash2: shape mismatch for {s}", .{name});
        return err;
    };
    return t;
}

fn layerGet(files: []const ShardFile, i: usize, suffix: []const u8, shape: []const u32) !store.Tensor {
    var b: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&b, "layers.{d}.{s}", .{ i, suffix });
    return get(files, name, shape);
}

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    target_cfg: *const nc_cfg.Config,
    dir: []const u8,
) !Loaded {
    const c = try cfg.loadFromDir(gpa, io, dir, target_cfg);
    var out = Loaded{
        .gpa = gpa,
        .arena = std.heap.ArenaAllocator.init(gpa),
        .config = c,
        .owned = .{ .gpa = gpa },
        .weights = undefined,
    };
    errdefer out.deinit();

    const a = out.arena.allocator();
    out.files = try openShardFiles(gpa, a, io, device, dir);
    const fs = out.files.items;

    var packer = pack.Packer{ .gpa = gpa, .device = device, .owned = &out.owned };
    defer packer.deinit();

    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();

    out.weights.fc = try packer.one(try get(fs, "fc.weight", &.{ h, c.tapWidth() }));
    out.weights.hidden_norm = try packer.copyPrivate(try get(fs, "hidden_norm.weight", &.{h}));
    out.weights.norm = try packer.copyPrivate(try get(fs, "norm.weight", &.{h}));
    out.weights.hproj = try packer.one(try get(fs, "candidate_selector.hidden_projection.weight", &.{ c.rank, h }));
    out.weights.pred_cb = (try get(fs, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank })).ref;
    out.weights.succ_cb = (try get(fs, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank })).ref;

    for (0..c.layers) |i| {
        const q = try layerGet(fs, i, "self_attn.q_proj.weight", &.{ qw, h });
        const kt = try layerGet(fs, i, "self_attn.k_proj.weight", &.{ kvw, h });
        const vt = try layerGet(fs, i, "self_attn.v_proj.weight", &.{ kvw, h });
        const gate = try layerGet(fs, i, "mlp.gate_proj.weight", &.{ c.ffn, h });
        const up = try layerGet(fs, i, "mlp.up_proj.weight", &.{ c.ffn, h });

        out.weights.layers[i] = .{
            .in_norm = try packer.copyPrivate(try layerGet(fs, i, "input_layernorm.weight", &.{h})),
            .post_norm = try packer.copyPrivate(try layerGet(fs, i, "post_attention_layernorm.weight", &.{h})),
            .q_norm = try packer.copyPrivate(try layerGet(fs, i, "self_attn.q_norm.weight", &.{cfg.head_dim})),
            .k_norm = try packer.copyPrivate(try layerGet(fs, i, "self_attn.k_norm.weight", &.{cfg.head_dim})),
            .qkv_fused = try packer.fused(&.{ q, kt, vt }, h),
            .kv_fused = try packer.fused(&.{ kt, vt }, h),
            .o_proj = try packer.one(try layerGet(fs, i, "self_attn.o_proj.weight", &.{ h, qw })),
            .gate_up_fused = try packer.fused(&.{ gate, up }, h),
            .down_proj = try packer.one(try layerGet(fs, i, "mlp.down_proj.weight", &.{ h, c.ffn })),
            .attn_conv = .{
                .base = try packer.copyPrivate(try layerGet(fs, i, "attention_conv.base_kernel", &.{ 2, c.conv, h })),
                .proj = try packer.one(try layerGet(fs, i, "attention_conv.kernel_projection.weight", &.{ c.dyn(), h })),
            },
            .mlp_conv = .{
                .base = try packer.copyPrivate(try layerGet(fs, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h })),
                .proj = try packer.one(try layerGet(fs, i, "mlp_conv.kernel_projection.weight", &.{ c.dyn(), h })),
            },
        };
    }

    // Flush Private|Untracked blits, then LBF11-pack absorb weights (fc + kv_fused; 5L block uses roofline BF16 u4).
    try packer.flushBlits(queue);

    var lbf_list: std.ArrayList(*DenseWeight) = .empty;
    defer lbf_list.deinit(gpa);
    try lbf_list.append(gpa, &out.weights.fc);
    try lbf_list.append(gpa, &out.weights.hproj);
    for (0..c.layers) |i| {
        const L = &out.weights.layers[i];
        try lbf_list.append(gpa, &L.kv_fused);
        try lbf_list.append(gpa, &L.qkv_fused);
        try lbf_list.append(gpa, &L.o_proj);
        try lbf_list.append(gpa, &L.gate_up_fused);
        try lbf_list.append(gpa, &L.down_proj);
        try lbf_list.append(gpa, &L.attn_conv.proj);
        try lbf_list.append(gpa, &L.mlp_conv.proj);
    }
    try lbf11_pack.packList(gpa, device, queue, k, &out.owned, lbf_list.items);
    return out;
}

pub fn buildWaveEsc(l: *Loaded, device: mtl.Device, queue: mtl.Queue, pipe: mtl.Pipeline) !void {
    const lbf_k = @import("kernels_lbf11.zig");
    const esc_stride: u32 = if (@hasField(lbf_k.Pipelines, "lmh_nax16_db32")) 4 else 1;
    const SkArgs = extern struct { K: u32, N: u32, rows: u32, x_stride: u32, y_stride: u32, k_splits: u32, e_base: u32, base_pair: u32, x_rows: u32 = 0, row_off: u32 = 0, row_esc_stride: u32 = 1, _pad: u32 = 0 };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const encOne = struct {
        fn go(dev: mtl.Device, owned: *pack.Owned, enc: mtl.ComputeEncoder, pl: mtl.Pipeline, w: *const DenseWeight, dst: *?mtl.Buffer) !void {
            const lw = w.lbf11 orelse return;
            const n_waves: u32 = ((w.K >> 3) + 31) >> 5;
            const buf = try owned.allocBuf(dev, @as(usize, w.N) * n_waves * 4);
            dst.* = buf;
            enc.setPipeline(pl);
            enc.setBuffer(lw.data.buf, lw.data.off, 0);
            enc.setBuffer(lw.row_esc.buf, lw.row_esc.off, 1);
            enc.setBuffer(buf, 0, 2);
            enc.setValue(SkArgs{ .K = w.K, .N = w.N, .rows = 0, .x_stride = 0, .y_stride = 0, .k_splits = 1, .e_base = lw.e_base, .base_pair = lw.base_pair, .row_esc_stride = esc_stride }, 3);
            enc.dispatchGroups(mtl.Size.of((w.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        }
    }.go;
    for (0..l.config.layers) |i| {
        const L = &l.weights.layers[i];
        try encOne(device, &l.owned, e, pipe, &L.qkv_fused, &L.qkv_we);
        try encOne(device, &l.owned, e, pipe, &L.o_proj, &L.o_we);
        try encOne(device, &l.owned, e, pipe, &L.down_proj, &L.down_we);
        try encOne(device, &l.owned, e, pipe, &L.attn_conv.proj, &L.attn_conv.wave_esc);
        try encOne(device, &l.owned, e, pipe, &L.mlp_conv.proj, &L.mlp_conv.wave_esc);
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
}
