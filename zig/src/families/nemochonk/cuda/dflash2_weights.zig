//! Streaming safetensors loader + bit-exact LBF11 GPU packer for NemoChonk DFlash2DraftModel on CUDA SM12.1.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys").c;
const cuda = @import("cuda");
const st = @import("core").safetensors;
const nc_cfg = @import("../config.zig");
const cfg = @import("dflash2_config.zig");
const kernels = @import("kernels.zig");
const wt = @import("weight_types.zig");
const lbf11 = @import("weights_lbf11.zig");

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

const linux_fadvise = struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
};

const max_pread: usize = 1 << 30;

const Entry = struct {
    shard: u32,
    offset: u64,
    bytes: usize,
    shape: [3]u32,
    rank: u8,
};

pub const ConvWeights = struct {
    base: Ref,
    proj: DenseWeight,
};

pub const LayerWeights = struct {
    in_norm: Ref,
    post_norm: Ref,
    q_norm: Ref,
    k_norm: Ref,
    qkv_fused: DenseWeight,
    kv_fused: DenseWeight,
    o_proj: DenseWeight,
    gate_up_fused: DenseWeight,
    down_proj: DenseWeight,
    attn_conv: ConvWeights,
    mlp_conv: ConvWeights,
};

pub const Weights = struct {
    fc: DenseWeight,
    hidden_norm: Ref,
    norm: Ref,
    hproj: DenseWeight,
    pred_cb: Ref,
    succ_cb: Ref,
    layers: [cfg.max_layers]LayerWeights,
};

pub const Loaded = struct {
    gpa: std.mem.Allocator,
    config: cfg.Config,
    owned: wt.Owned,
    weights: Weights,

    pub fn fixedBytes(l: *const Loaded) u64 {
        return l.owned.bytes;
    }

    pub fn deinit(l: *Loaded) void {
        l.owned.deinit();
    }
};

fn preadAll(fd: sys.fd_t, off: u64, dst: []u8) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const at = std.math.add(u64, off, done) catch return error.UnexpectedEof;
        const pos = std.math.cast(sys.off_t, at) orelse return error.UnexpectedEof;
        const n = sys.pread(fd, dst.ptr + done, @min(dst.len - done, max_pread), pos);
        if (n < 0 and sys.errno(n) == .INTR) continue;
        if (n <= 0) return error.UnexpectedEof;
        done += @intCast(n);
    }
}

fn openShards(a: std.mem.Allocator, io: std.Io, dir: []const u8) !struct { fds: []sys.fd_t, map: std.StringHashMapUnmanaged(Entry) } {
    var paths: std.ArrayList([:0]const u8) = .empty;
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

    const fds = try a.alloc(sys.fd_t, paths.items.len);
    var opened: usize = 0;
    errdefer for (fds[0..opened]) |fd| {
        _ = sys.close(fd);
    };
    var map: std.StringHashMapUnmanaged(Entry) = .empty;

    for (paths.items, 0..) |path, si| {
        const fd = sys.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.FileNotFound;
        fds[si] = fd;
        opened += 1;

        var lb: [8]u8 = undefined;
        try preadAll(fd, 0, &lb);
        const hlen = std.mem.readInt(u64, &lb, .little);
        if (hlen > 32 * 1024 * 1024) return error.BadSafetensors;
        const hbytes = try a.alloc(u8, @intCast(hlen));
        try preadAll(fd, 8, hbytes);
        const data_off: u64 = 8 + hlen;
        const hdr = try st.parseHeader(a, hbytes, std.math.maxInt(usize) - @as(usize, @intCast(data_off)));
        for (hdr.keys(), hdr.values()) |key, val| {
            if (val.rank > 3 or val.dtype != .bf16) continue;
            var e = Entry{
                .shard = @intCast(si),
                .offset = data_off + val.begin,
                .bytes = val.end - val.begin,
                .shape = .{ 1, 1, 1 },
                .rank = val.rank,
            };
            for (val.shape[0..val.rank], 0..) |dim, di| e.shape[di] = std.math.cast(u32, dim) orelse return error.BadSafetensors;
            try map.put(a, key, e);
        }
    }
    return .{ .fds = fds, .map = map };
}

fn find(map: *const std.StringHashMapUnmanaged(Entry), name: []const u8, shape: []const u32) !Entry {
    const e = map.get(name) orelse blk: {
        var b: [192]u8 = undefined;
        const alt = try std.fmt.bufPrint(&b, "model.{s}", .{name});
        break :blk map.get(alt) orelse {
            std.log.err("nemochonk_cuda dflash2: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
    };
    if (e.rank != shape.len or !std.mem.eql(u32, e.shape[0..e.rank], shape)) {
        std.log.err("nemochonk_cuda dflash2: shape mismatch for {s}", .{name});
        return error.TensorShape;
    }
    return e;
}

fn layerFind(map: *const std.StringHashMapUnmanaged(Entry), i: usize, suffix: []const u8, shape: []const u32) !Entry {
    var b: [160]u8 = undefined;
    const name = try std.fmt.bufPrint(&b, "layers.{d}.{s}", .{ i, suffix });
    return find(map, name, shape);
}

// Byte offset of [k_proj | v_proj] inside a staged BF16 [q_proj | k_proj | v_proj] buffer.
pub fn kvFusedByteOffset(qw: u32, hidden: u32) usize {
    return @as(usize, qw) * @as(usize, hidden) * 2;
}

fn uploadRaw(
    d: *const Driver,
    s: Stream,
    owned: *wt.Owned,
    fds: []const sys.fd_t,
    e: Entry,
    stage: []u8,
    stage_busy: *bool,
) !Ref {
    const sl = try owned.allocSlice(e.bytes);
    var done: usize = 0;
    while (done < e.bytes) {
        const chunk = @min(stage.len, e.bytes - done);
        if (stage_busy.*) {
            try s.synchronize();
            stage_busy.* = false;
        }
        try preadAll(fds[e.shard], e.offset + done, stage[0..chunk]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(sl.ptr + done, stage.ptr, chunk, s.handle), "cuMemcpyHtoDAsync");
        stage_busy.* = true;
        done += chunk;
    }
    return .{ .ptr = sl.ptr };
}

fn packDevice(
    d: *const Driver,
    s: Stream,
    owned: *wt.Owned,
    ps: *lbf11.PackStage,
    src_ptr: u64,
    byte_len: usize,
    N: u32,
    K: u32,
) !DenseWeight {
    if (K % 256 != 0) {
        const sl = try owned.allocSlice(byte_len);
        try d.check(d.api.cuMemcpyDtoDAsync_v2(sl.ptr, src_ptr, byte_len, s.handle), "cuMemcpyDtoDAsync");
        try s.synchronize();
        return .{ .bf16 = .{ .w = .{ .ptr = sl.ptr }, .N = N, .K = K } };
    }
    const lw = try ps.packFromDevice(owned, .{ .ptr = src_ptr }, N, K);
    return .{ .lbf11 = lw };
}

fn packLbf11(
    d: *const Driver,
    s: Stream,
    owned: *wt.Owned,
    ps: *lbf11.PackStage,
    fds: []const sys.fd_t,
    items: []const Entry,
    N: u32,
    K: u32,
    d_stage: cuda.DeviceBuffer,
    h_stage: []u8,
    stage_busy: *bool,
) !DenseWeight {
    var dst_off: usize = 0;
    for (items) |e| {
        var done: usize = 0;
        while (done < e.bytes) {
            const chunk = @min(h_stage.len, e.bytes - done);
            if (stage_busy.*) {
                try s.synchronize();
                stage_busy.* = false;
            }
            try preadAll(fds[e.shard], e.offset + done, h_stage[0..chunk]);
            try d.check(d.api.cuMemcpyHtoDAsync_v2(d_stage.ptr + dst_off + done, h_stage.ptr, chunk, s.handle), "cuMemcpyHtoDAsync");
            stage_busy.* = true;
            done += chunk;
        }
        dst_off += e.bytes;
    }
    const res = try packDevice(d, s, owned, ps, d_stage.ptr, dst_off, N, K);
    stage_busy.* = false;
    return res;
}

pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const Driver,
    s: Stream,
    k: *const kernels.Kernels,
    target_cfg: *const nc_cfg.Config,
    dir: []const u8,
) !Loaded {
    const c = try cfg.loadFromDir(gpa, io, dir, target_cfg);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const sh = try openShards(arena.allocator(), io, dir);
    defer {
        for (sh.fds) |fd| {
            if (builtin.os.tag == .linux) _ = linux_fadvise.posix_fadvise(fd, 0, 0, 4);
            _ = sys.close(fd);
        }
    }

    var out = Loaded{ .gpa = gpa, .config = c, .owned = .{ .gpa = gpa, .d = d }, .weights = undefined };
    errdefer out.deinit();

    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const max_w_bytes: usize = @max(@as(usize, 2 * c.ffn) * h * 2, @as(usize, h) * c.tapWidth() * 2);
    const max_blks: u32 = @intCast((max_w_bytes / 2) >> 8);
    var ps = try lbf11.PackStage.init(gpa, d, k, s, max_blks);
    defer ps.deinit();
    var d_stage = try cuda.DeviceBuffer.alloc(d, max_w_bytes);
    defer d_stage.free();
    var h_stage_buf = try cuda.HostBuffer.alloc(d, 64 * 1024 * 1024);
    defer h_stage_buf.free();
    var stage_busy = false;
    defer if (stage_busy) {
        s.synchronize() catch {};
    };
    const h_stage = h_stage_buf.bytes;

    const mp = &sh.map;
    out.weights.fc = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try find(mp, "fc.weight", &.{ h, c.tapWidth() })}, h, c.tapWidth(), d_stage, h_stage, &stage_busy);
    out.weights.hidden_norm = try uploadRaw(d, s, &out.owned, sh.fds, try find(mp, "hidden_norm.weight", &.{h}), h_stage, &stage_busy);
    out.weights.norm = try uploadRaw(d, s, &out.owned, sh.fds, try find(mp, "norm.weight", &.{h}), h_stage, &stage_busy);
    out.weights.hproj = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try find(mp, "candidate_selector.hidden_projection.weight", &.{ c.rank, h })}, c.rank, h, d_stage, h_stage, &stage_busy);
    out.weights.pred_cb = try uploadRaw(d, s, &out.owned, sh.fds, try find(mp, "candidate_selector.predecessor_codebook", &.{ c.vocab, c.rank }), h_stage, &stage_busy);
    out.weights.succ_cb = try uploadRaw(d, s, &out.owned, sh.fds, try find(mp, "candidate_selector.successor_codebook", &.{ c.vocab, c.rank }), h_stage, &stage_busy);

    const kv_off = kvFusedByteOffset(qw, h);
    for (0..c.layers) |i| {
        const q = try layerFind(mp, i, "self_attn.q_proj.weight", &.{ qw, h });
        const kt = try layerFind(mp, i, "self_attn.k_proj.weight", &.{ kvw, h });
        const vt = try layerFind(mp, i, "self_attn.v_proj.weight", &.{ kvw, h });
        const gate = try layerFind(mp, i, "mlp.gate_proj.weight", &.{ c.ffn, h });
        const up = try layerFind(mp, i, "mlp.up_proj.weight", &.{ c.ffn, h });
        const in_norm = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "input_layernorm.weight", &.{h}), h_stage, &stage_busy);
        const post_norm = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "post_attention_layernorm.weight", &.{h}), h_stage, &stage_busy);
        const q_norm = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "self_attn.q_norm.weight", &.{cfg.head_dim}), h_stage, &stage_busy);
        const k_norm = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "self_attn.k_norm.weight", &.{cfg.head_dim}), h_stage, &stage_busy);
        const qkv_fused = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{ q, kt, vt }, qw + 2 * kvw, h, d_stage, h_stage, &stage_busy);
        // Reuse staged [k_proj | v_proj] already resident in d_stage without re-reading disk or H2D.
        const kv_fused = try packDevice(d, s, &out.owned, &ps, d_stage.ptr + kv_off, kt.bytes + vt.bytes, 2 * kvw, h);
        const o_proj = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try layerFind(mp, i, "self_attn.o_proj.weight", &.{ h, qw })}, h, qw, d_stage, h_stage, &stage_busy);
        const gate_up_fused = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{ gate, up }, 2 * c.ffn, h, d_stage, h_stage, &stage_busy);
        const down_proj = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try layerFind(mp, i, "mlp.down_proj.weight", &.{ h, c.ffn })}, h, c.ffn, d_stage, h_stage, &stage_busy);
        const attn_conv = ConvWeights{
            .base = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "attention_conv.base_kernel", &.{ 2, c.conv, h }), h_stage, &stage_busy),
            .proj = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try layerFind(mp, i, "attention_conv.kernel_projection.weight", &.{ c.dyn(), h })}, c.dyn(), h, d_stage, h_stage, &stage_busy),
        };
        const mlp_conv = ConvWeights{
            .base = try uploadRaw(d, s, &out.owned, sh.fds, try layerFind(mp, i, "mlp_conv.base_kernel", &.{ 2, c.conv, h }), h_stage, &stage_busy),
            .proj = try packLbf11(d, s, &out.owned, &ps, sh.fds, &.{try layerFind(mp, i, "mlp_conv.kernel_projection.weight", &.{ c.dyn(), h })}, c.dyn(), h, d_stage, h_stage, &stage_busy),
        };
        out.weights.layers[i] = .{
            .in_norm = in_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .qkv_fused = qkv_fused,
            .kv_fused = kv_fused,
            .o_proj = o_proj,
            .gate_up_fused = gate_up_fused,
            .down_proj = down_proj,
            .attn_conv = attn_conv,
            .mlp_conv = mlp_conv,
        };
    }
    if (stage_busy) {
        try s.synchronize();
        stage_busy = false;
    }
    return out;
}
