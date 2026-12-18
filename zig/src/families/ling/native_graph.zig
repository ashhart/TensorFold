//! Resident Metal weight graph for Ling-3.1/3.2 (BF16/FP8-block128 backbone + EXL3 NAX or BF16 MoE experts).
const std = @import("std");
const mtl = @import("metal");
const st = @import("safetensors");
const config = @import("config.zig");
const kernels = @import("native_kernels.zig");

const Config = config.Config;
const Ref = kernels.Ref;

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

const ShardFile = struct {
    path: [:0]const u8,
    map: ?mtl.MappedFile = null,
    header_data: usize = 0,
    entries: std.StringHashMapUnmanaged(st.Entry) = .empty,
};

/// On-demand sharded (or single-file) safetensors reader with bounded mapped-file window so loading never doubles RAM.
const Reader = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(ShardFile) = .empty,
    where: std.StringHashMapUnmanaged(u32) = .empty,
    open_ring: [4]?u32 = .{ null, null, null, null },
    ring_next: usize = 0,

    fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Reader {
        var r = Reader{ .a = gpa, .arena = std.heap.ArenaAllocator.init(gpa) };
        errdefer r.deinit();
        const a = r.arena.allocator();
        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, a, .limited(st.index.max_bytes))) |index_bytes| {
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, index_bytes, .{});
            const map = try st.index.weightMap(parsed);
            var file_of: std.StringHashMapUnmanaged(u32) = .empty;
            for (map.keys(), map.values()) |name, val| {
                const fname = val.string;
                const gop = try file_of.getOrPut(a, fname);
                if (!gop.found_existing) {
                    gop.value_ptr.* = @intCast(r.files.items.len);
                    try r.files.append(a, .{ .path = try std.fs.path.joinZ(a, &.{ dir, fname }) });
                }
                const slot = try r.where.getOrPut(a, name);
                if (slot.found_existing) return error.DuplicateTensor;
                slot.value_ptr.* = gop.value_ptr.*;
            }
        } else |_| {
            const single = try std.fs.path.joinZ(a, &.{ dir, "model.safetensors" });
            try r.files.append(a, .{ .path = single });
            const f = try r.ensureOpen(0);
            var it = f.entries.keyIterator();
            while (it.next()) |kp| try r.where.put(a, kp.*, 0);
        }
        return r;
    }

    fn contains(r: *const Reader, name: []const u8) bool {
        return r.where.contains(name);
    }

    fn ensureOpen(r: *Reader, idx: u32) !*ShardFile {
        const f = &r.files.items[idx];
        if (f.map != null) return f;
        // Evict oldest mapped shard if ring slot occupied (keeps peak mmap <= 4 shards).
        if (r.open_ring[r.ring_next]) |old_idx| {
            if (old_idx != idx) {
                var old = &r.files.items[old_idx];
                if (old.map) |m| {
                    m.deinit();
                    old.map = null;
                }
            }
        }
        const map = try mtl.MappedFile.open(f.path);
        errdefer map.deinit();
        if (f.entries.count() == 0) {
            if (map.size < 8) return error.BadSafetensors;
            const hlen = try st.headerSize(std.mem.readInt(u64, map.bytes[0..8], .little), map.size);
            const data = 8 + hlen;
            const parsed = try st.parseHeader(r.arena.allocator(), map.bytes[8..data], map.size - data);
            var entries: std.StringHashMapUnmanaged(st.Entry) = .empty;
            try entries.ensureTotalCapacity(r.arena.allocator(), @intCast(parsed.count()));
            for (parsed.keys(), parsed.values()) |k, v| entries.putAssumeCapacity(k, v);
            f.header_data = data;
            f.entries = entries;
        }
        f.map = map;
        r.open_ring[r.ring_next] = idx;
        r.ring_next = (r.ring_next + 1) % r.open_ring.len;
        return f;
    }

    const Slice = struct { entry: st.Entry, bytes: []const u8 };

    fn get(r: *Reader, name: []const u8) !Slice {
        const idx = r.where.get(name) orelse {
            std.log.err("ling: missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        const f = try r.ensureOpen(idx);
        const e = f.entries.get(name) orelse {
            std.log.err("ling: tensor {s} missing from shard header {s}", .{ name, f.path });
            return error.MissingTensor;
        };
        const base = f.header_data;
        return .{ .entry = e, .bytes = f.map.?.bytes[base + e.begin .. base + e.end] };
    }

    fn deinit(r: *Reader) void {
        for (r.files.items) |*f| {
            if (f.map) |m| m.deinit();
            f.map = null;
        }
        r.arena.deinit();
    }
};

pub const QuantKind = enum(u8) { none, q8, q4, q4_g64 };

pub const Linear = struct {
    bf16: mtl.Buffer,
    wq: ?mtl.Buffer = null,
    sc: ?mtl.Buffer = null,
    kind: QuantKind = .none,
};

const BackbonePolicy = struct {
    kda: QuantKind = .q4,
    mla: QuantKind = .q4,
    mlp: QuantKind = .q4,
    lm_head: QuantKind = .q8,
    label: []const u8 = "q4",

    fn fromEnv() BackbonePolicy {
        const raw = if (std.c.getenv("TF_LING_BACKBONE")) |p| std.mem.span(p) else return .{};
        if (std.mem.eql(u8, raw, "bf16") or std.mem.eql(u8, raw, "none")) {
            return .{ .kda = .none, .mla = .none, .mlp = .none, .lm_head = .none, .label = "bf16" };
        }
        if (std.mem.eql(u8, raw, "q8")) {
            return .{ .kda = .q8, .mla = .q8, .mlp = .q8, .lm_head = .q8, .label = "q8" };
        }
        if (std.mem.eql(u8, raw, "q4_kda")) {
            return .{ .kda = .q4, .mla = .q8, .mlp = .q8, .lm_head = .q8, .label = "q4_kda" };
        }
        if (std.mem.eql(u8, raw, "q4")) {
            return .{ .kda = .q4, .mla = .q4, .mlp = .q4, .lm_head = .q8, .label = "q4" };
        }
        if (std.mem.eql(u8, raw, "q4_all")) {
            return .{ .kda = .q4, .mla = .q4, .mlp = .q4, .lm_head = .q4, .label = "q4_all" };
        }
        if (std.mem.eql(u8, raw, "q4_g64")) {
            return .{ .kda = .q4_g64, .mla = .q4_g64, .mlp = .q4_g64, .lm_head = .q8, .label = "q4_g64" };
        }
        if (std.mem.eql(u8, raw, "q4_g64_all")) {
            return .{ .kda = .q4_g64, .mla = .q4_g64, .mlp = .q4_g64, .lm_head = .q4_g64, .label = "q4_g64_all" };
        }
        std.log.warn("ling: unknown TF_LING_BACKBONE='{s}', defaulting to q4", .{raw});
        return .{};
    }
};

pub const KdaWeights = struct {
    qkv: Linear, // stacked [q; k; v] of shape [3*W, H]
    f: Linear,
    b: Linear,
    g: Linear,
    o: Linear,
    conv_q: mtl.Buffer,
    conv_k: mtl.Buffer,
    conv_v: mtl.Buffer,
    A_log: mtl.Buffer,
    dt_bias: mtl.Buffer,
    o_norm: mtl.Buffer,
    ptrs: kernels.KdaWeights,
};

pub const MlaWeights = struct {
    qa: ?Linear,
    qa_norm: ?mtl.Buffer,
    qb: Linear, // q_b_proj if q_lora > 0 else q_proj
    kva: Linear,
    kva_norm: mtl.Buffer,
    kvb: mtl.Buffer, // row-major BF16 [heads * 256, 512] (NOT interleaved)
    g: ?Linear,
    o: Linear,
};

pub const DenseWeights = struct {
    gate: Linear,
    up: Linear,
    down: Linear,
};

pub const Exl3Experts = struct {
    slab: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    nax_cb: u8,
};

pub const Bf16Experts = struct {
    slab: mtl.Buffer,
    desc: mtl.Buffer,
};

pub const RoutedExperts = union(enum) {
    exl3: Exl3Experts,
    bf16: Bf16Experts,
};

pub const MoeWeights = struct {
    router: Linear,
    bias: ?mtl.Buffer,
    shared: ?DenseWeights,
    routed: RoutedExperts,
};

pub const Layer = struct {
    in_norm: mtl.Buffer,
    post_norm: mtl.Buffer,
    attn: union(enum) { kda: KdaWeights, mla: MlaWeights },
    mlp: union(enum) { dense: DenseWeights, moe: MoeWeights },
};

pub const Mtp = struct {
    enorm: mtl.Buffer,
    hnorm: mtl.Buffer,
    eh_proj: Linear,
    final_norm: mtl.Buffer,
    layer: Layer,
};

pub const Graph = struct {
    gpa: std.mem.Allocator,
    c: Config,
    row_major_bf16: bool = false,
    backbone_kind: QuantKind = .none,
    embed: mtl.Buffer,
    final_norm: mtl.Buffer,
    lm_head: Linear,
    zero_bias: mtl.Buffer,
    layers: []Layer,
    mtp: ?Mtp = null,
    owned: std.ArrayList(mtl.Buffer) = .empty,

    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    fn allocBuf(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, bytes: usize) !mtl.Buffer {
        const b = try device.buffer(@max(bytes, 16), opts);
        errdefer b.deinit();
        try owned.append(gpa, b);
        return b;
    }

    fn loadRawCopy(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, name: []const u8, expect_dtype: st.DType, expect_bytes: usize) !mtl.Buffer {
        const sl = try r.get(name);
        if (sl.entry.dtype != expect_dtype or sl.bytes.len != expect_bytes) {
            std.log.err("ling: bad tensor {s} (got dtype {s} bytes {d}, want {s} {d})", .{ name, @tagName(sl.entry.dtype), sl.bytes.len, @tagName(expect_dtype), expect_bytes });
            return error.BadTensorShape;
        }
        const b = try allocBuf(owned, gpa, device, expect_bytes);
        @memcpy(b.contents()[0..expect_bytes], sl.bytes);
        return b;
    }

    fn loadF32Widened(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *Reader, name: []const u8, count: usize) !mtl.Buffer {
        const sl = try r.get(name);
        const b = try allocBuf(owned, gpa, device, count * 4);
        const dst = b.slice(f32, count);
        switch (sl.entry.dtype) {
            .f32 => {
                if (sl.bytes.len != count * 4) return error.BadTensorShape;
                @memcpy(std.mem.sliceAsBytes(dst), sl.bytes);
            },
            .bf16 => {
                if (sl.bytes.len != count * 2) return error.BadTensorShape;
                const src = std.mem.bytesAsSlice(u16, sl.bytes);
                for (src, dst) |h, *f| f.* = @bitCast(@as(u32, h) << 16);
            },
            else => return error.UnsupportedDType,
        }
        return b;
    }

    /// Read a [N, K] linear weight (BF16 or FP8 block128) into a row-major BF16 destination region.
    fn fillRowMajorBf16(
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        module: []const u8,
        N: u32,
        K: u32,
        dst: mtl.Buffer,
        dst_off: usize,
    ) !void {
        var wbuf: [256]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wbuf, "{s}.weight", .{module});
        const sl = try r.get(wname);
        const expected_elems = @as(usize, N) * K;
        if (sl.entry.rank != 2 or sl.entry.shape[0] != N or sl.entry.shape[1] != K) {
            std.log.err("ling: bad linear shape {s}: got [{d}, {d}], want [{d}, {d}]", .{ wname, sl.entry.shape[0], sl.entry.shape[1], N, K });
            return error.BadTensorShape;
        }
        const out_bytes = expected_elems * 2;
        if (sl.entry.dtype == .bf16) {
            @memcpy(dst.contents()[dst_off..][0..out_bytes], sl.bytes);
            return;
        } else if (sl.entry.dtype == .f8_e4m3) {
            var sbuf: [256]u8 = undefined;
            const sname = try std.fmt.bufPrint(&sbuf, "{s}.weight_scale_inv", .{module});
            const ssl = try r.get(sname);
            if (ssl.entry.dtype != .f32) return error.UnsupportedDType;
            const w_gpu = try device.buffer(expected_elems, opts);
            defer w_gpu.deinit();
            @memcpy(w_gpu.contents()[0..expected_elems], sl.bytes);
            const s_gpu = try device.buffer(ssl.bytes.len, opts);
            defer s_gpu.deinit();
            @memcpy(s_gpu.contents()[0..ssl.bytes.len], ssl.bytes);
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            k.fp8Dequant(e, .{ .buf = w_gpu }, .{ .buf = s_gpu }, .{ .buf = dst, .off = dst_off }, N, K);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailed;
            return;
        }
        return error.UnsupportedDType;
    }

    /// Build BF16 (row-major when NAX is available, else interleaved) + optional Q8/Q4/Q4_g64 decode weight.
    fn buildLinearFromRowMajor(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        row_major: mtl.Buffer,
        reuse_row_major: bool,
        N: u32,
        K: u32,
        req_quant: QuantKind,
    ) !Linear {
        const elems = @as(usize, N) * K;
        const bf16 = if (reuse_row_major) row_major else try allocBuf(owned, gpa, device, elems * 2);
        const eff_quant: QuantKind = if (req_quant != .none and (K % 256) == 0) req_quant else .none;
        var wq: ?mtl.Buffer = null;
        var sc: ?mtl.Buffer = null;
        switch (eff_quant) {
            .none => {},
            .q8 => {
                wq = try allocBuf(owned, gpa, device, elems);
                sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 64) * 4);
            },
            .q4 => {
                wq = try allocBuf(owned, gpa, device, elems / 2);
                sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 32) * 4);
            },
            .q4_g64 => {
                wq = try allocBuf(owned, gpa, device, elems / 2);
                sc = try allocBuf(owned, gpa, device, @as(usize, N) * (K / 64) * 4);
            },
        }
        if (reuse_row_major and eff_quant == .none) {
            return .{ .bf16 = bf16, .wq = null, .sc = null, .kind = .none };
        }
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        if (!reuse_row_major) k.interleaved(e, .{ .buf = row_major }, .{ .buf = bf16 }, N, K);
        switch (eff_quant) {
            .none => {},
            .q8 => k.quantQ8(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
            .q4 => k.quantQ4(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
            .q4_g64 => k.quantQ4g64(e, .{ .buf = row_major }, .{ .buf = wq.? }, .{ .buf = sc.? }, N, K),
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
        return .{ .bf16 = bf16, .wq = wq, .sc = sc, .kind = eff_quant };
    }

    /// Load a [N, K] linear weight (BF16 or FP8 block128), row-major when NAX is active or interleaved otherwise.
    fn loadLinear(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        module: []const u8,
        N: u32,
        K: u32,
        quant: QuantKind,
    ) !Linear {
        const out_bytes = @as(usize, N) * K * 2;
        if (k.bf16_nax != null) {
            const dst = try allocBuf(owned, gpa, device, out_bytes);
            try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
            return buildLinearFromRowMajor(owned, gpa, device, queue, k, dst, true, N, K, quant);
        }
        const stage = try device.buffer(out_bytes, opts);
        defer stage.deinit();
        try fillRowMajorBf16(device, queue, k, r, module, N, K, stage, 0);
        return buildLinearFromRowMajor(owned, gpa, device, queue, k, stage, false, N, K, quant);
    }

    /// Load a row-major (non-interleaved) [N, K] BF16 linear weight (e.g. MLA kv_b_proj).
    fn loadRowMajorLinear(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        module: []const u8,
        N: u32,
        K: u32,
    ) !mtl.Buffer {
        const dst = try allocBuf(owned, gpa, device, @as(usize, N) * K * 2);
        try fillRowMajorBf16(device, queue, k, r, module, N, K, dst, 0);
        return dst;
    }

    /// Load and vertically stack KDA [q_proj; k_proj; v_proj] into one [3*W, H] Linear weight.
    fn loadStackedQkv(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        li: usize,
        W: u32,
        H: u32,
        quant: QuantKind,
    ) !Linear {
        const part_bytes = @as(usize, W) * H * 2;
        var pbuf: [192]u8 = undefined;
        if (k.bf16_nax != null) {
            const dst = try allocBuf(owned, gpa, device, part_bytes * 3);
            try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, dst, 0);
            try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, dst, part_bytes);
            try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, dst, part_bytes * 2);
            return buildLinearFromRowMajor(owned, gpa, device, queue, k, dst, true, 3 * W, H, quant);
        }
        const stage = try device.buffer(part_bytes * 3, opts);
        defer stage.deinit();
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), W, H, stage, 0);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_proj", .{li}), W, H, stage, part_bytes);
        try fillRowMajorBf16(device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_proj", .{li}), W, H, stage, part_bytes * 2);
        return buildLinearFromRowMajor(owned, gpa, device, queue, k, stage, false, 3 * W, H, quant);
    }

    const RepackJob = struct {
        t_bytes: []const u8,
        su_bytes: []const u8,
        sv_bytes: []const u8,
        toff: usize,
        uoff: usize,
        voff: usize,
        k_tiles: usize,
        n_tiles: usize,
        tile_b: usize,
        pair_repack: bool,
    };

    fn repackWorker(slab_mem: [*]u8, jobs: []const RepackJob) void {
        for (jobs) |job| {
            if (job.pair_repack) {
                const pair_b = job.tile_b * 2;
                const n_pairs = job.n_tiles / 2;
                const src_ks = job.n_tiles * job.tile_b;
                const dst_ns = job.k_tiles * pair_b;
                for (0..job.k_tiles) |kt| {
                    const src_row = kt * src_ks;
                    for (0..n_pairs) |np| {
                        @memcpy(slab_mem[job.toff + np * dst_ns + kt * pair_b ..][0..pair_b], job.t_bytes[src_row + np * pair_b ..][0..pair_b]);
                    }
                }
            } else {
                @memcpy(slab_mem[job.toff..][0..job.t_bytes.len], job.t_bytes);
            }
            @memcpy(slab_mem[job.uoff..][0..job.su_bytes.len], job.su_bytes);
            @memcpy(slab_mem[job.voff..][0..job.sv_bytes.len], job.sv_bytes);
        }
    }

    fn loadExl3Layer(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        r: *Reader,
        c: *const Config,
        layer: usize,
    ) !Exl3Experts {
        const dg = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
        defer gpa.free(dg);
        const du = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
        defer gpa.free(du);
        const dd = try gpa.alloc(kernels.Exl3ExpertDesc, c.experts);
        defer gpa.free(dd);
        const jobs = try gpa.alloc(RepackJob, c.experts * 3);
        defer gpa.free(jobs);

        // Pass 1: measure slab size, record repack jobs, and populate relative descriptors.
        var off: usize = 0;
        var nax_cb: u8 = 0;
        var nax_ok = c.experts <= 512;
        var stem_buf: [192]u8 = undefined;
        var key_buf: [224]u8 = undefined;
        var job_i: usize = 0;

        for (0..c.experts) |e| {
            const targets = [_]struct { name: []const u8, k: usize, n: usize, dst: *kernels.Exl3ExpertDesc }{
                .{ .name = "gate_proj", .k = c.hidden, .n = c.moe_inter, .dst = &dg[e] },
                .{ .name = "up_proj", .k = c.hidden, .n = c.moe_inter, .dst = &du[e] },
                .{ .name = "down_proj", .k = c.moe_inter, .n = c.hidden, .dst = &dd[e] },
            };
            for (targets) |sp| {
                const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, sp.name });
                const t_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{stem}));
                if (t_sl.entry.dtype != .i16 or t_sl.entry.rank != 3 or t_sl.entry.shape[0] != sp.k / 16 or t_sl.entry.shape[1] != sp.n / 16 or t_sl.entry.shape[2] == 0 or t_sl.entry.shape[2] % 8 != 0)
                    return error.BadExl3Trellis;
                const halves: u32 = @intCast(t_sl.entry.shape[2] / 8);
                const tile_b: usize = t_sl.entry.shape[2] * 2;
                const k_tiles: usize = sp.k / 16;
                const n_tiles: usize = sp.n / 16;
                const pair_repack = (n_tiles & 1) == 0;
                const toff = off;
                off = align16(toff + t_sl.bytes.len);

                const su_h = try std.fmt.bufPrint(&key_buf, "{s}.suh", .{stem});
                const su_is_signs = !r.contains(su_h);
                const su_sl = if (!su_is_signs) try r.get(su_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.su", .{stem}));
                const uoff = off;
                off = align16(uoff + su_sl.bytes.len);

                const sv_h = try std.fmt.bufPrint(&key_buf, "{s}.svh", .{stem});
                const sv_is_signs = !r.contains(sv_h);
                const sv_sl = if (!sv_is_signs) try r.get(sv_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.sv", .{stem}));
                const voff = off;
                off = align16(voff + sv_sl.bytes.len);

                const cb: u32 = if (r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mul1", .{stem})))
                    2
                else if (r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mcg", .{stem})))
                    1
                else
                    0;
                const cb_slot: u8 = if (pair_repack and halves == 8 and (cb == 1 or cb == 2))
                    @intCast(cb)
                else if (pair_repack and halves == 16 and cb == 2)
                    3
                else if (pair_repack and halves == 10 and cb == 2)
                    4
                else if (pair_repack and halves == 6 and cb == 2)
                    5
                else if (pair_repack and halves == 6 and cb == 1)
                    6
                else
                    0;
                if (cb_slot == 0 or (nax_cb != 0 and nax_cb != cb_slot)) nax_ok = false else nax_cb = cb_slot;

                jobs[job_i] = .{
                    .t_bytes = t_sl.bytes,
                    .su_bytes = su_sl.bytes,
                    .sv_bytes = sv_sl.bytes,
                    .toff = toff,
                    .uoff = uoff,
                    .voff = voff,
                    .k_tiles = k_tiles,
                    .n_tiles = n_tiles,
                    .tile_b = tile_b,
                    .pair_repack = pair_repack,
                };
                job_i += 1;

                sp.dst.* = .{
                    .trellis = toff,
                    .su = uoff,
                    .sv = voff,
                    .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else @as(u64, n_tiles * tile_b),
                    .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else @as(u64, tile_b),
                    .halves = halves,
                    .codebook = cb,
                    .su_signs = @intFromBool(su_is_signs),
                    .sv_signs = @intFromBool(sv_is_signs),
                    .reserved = @intFromBool(pair_repack),
                };
            }
        }

        // Allocate slab directly in unified Metal buffer and fix up GPU base addresses.
        const slab = try allocBuf(owned, gpa, device, align16(off));
        const slab_mem = slab.contents();
        const base_addr = slab.gpuAddress();
        for (0..c.experts) |e| {
            inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
                d.trellis += base_addr;
                d.su += base_addr;
                d.sv += base_addr;
            }
        }

        // Pass 2: parallel pair-repack across up to 8 CPU threads.
        const n_threads: usize = @min(@as(usize, 8), @max(@as(usize, 1), jobs.len / 48));
        if (n_threads <= 1) {
            repackWorker(slab_mem, jobs);
        } else {
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            const chunk = (jobs.len + n_threads - 1) / n_threads;
            for (0..n_threads) |ti| {
                const s0 = ti * chunk;
                if (s0 >= jobs.len) break;
                const s1 = @min(jobs.len, s0 + chunk);
                threads[spawned] = try std.Thread.spawn(.{}, repackWorker, .{ slab_mem, jobs[s0..s1] });
                spawned += 1;
            }
            for (threads[0..spawned]) |th| th.join();
        }

        const desc_bytes = @as(usize, c.experts) * @sizeOf(kernels.Exl3ExpertDesc);
        const gb = try allocBuf(owned, gpa, device, desc_bytes);
        @memcpy(gb.contents()[0..desc_bytes], std.mem.sliceAsBytes(dg));
        const ub = try allocBuf(owned, gpa, device, desc_bytes);
        @memcpy(ub.contents()[0..desc_bytes], std.mem.sliceAsBytes(du));
        const db = try allocBuf(owned, gpa, device, desc_bytes);
        @memcpy(db.contents()[0..desc_bytes], std.mem.sliceAsBytes(dd));

        return .{ .slab = slab, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 };
    }

    fn loadBf16Layer(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        c: *const Config,
        layer: usize,
    ) !Bf16Experts {
        const gu_bytes = @as(usize, c.moe_inter) * c.hidden * 2;
        const dn_bytes = @as(usize, c.hidden) * c.moe_inter * 2;
        const per_expert = align16(gu_bytes) * 2 + align16(dn_bytes);
        const slab = try allocBuf(owned, gpa, device, per_expert * c.experts);
        const desc_buf = try allocBuf(owned, gpa, device, @as(usize, c.experts) * @sizeOf(kernels.Bf16ExpertDesc));
        const descs = desc_buf.slice(kernels.Bf16ExpertDesc, c.experts);
        const base = slab.gpuAddress();
        const mem = slab.contents();
        var stem_buf: [192]u8 = undefined;
        var key_buf: [224]u8 = undefined;

        for (0..c.experts) |e| {
            const e_off = e * per_expert;
            const g_off = e_off;
            const u_off = g_off + align16(gu_bytes);
            const d_off = u_off + align16(gu_bytes);
            descs[e] = .{ .gate = base + g_off, .up = base + u_off, .down = base + d_off };

            const parts = [_]struct { name: []const u8, off: usize, N: u32, K: u32 }{
                .{ .name = "gate_proj", .off = g_off, .N = c.moe_inter, .K = c.hidden },
                .{ .name = "up_proj", .off = u_off, .N = c.moe_inter, .K = c.hidden },
                .{ .name = "down_proj", .off = d_off, .N = c.hidden, .K = c.moe_inter },
            };
            for (parts) |p| {
                const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, p.name });
                const sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{stem}));
                const bytes = @as(usize, p.N) * p.K * 2;
                if (sl.entry.dtype == .bf16) {
                    @memcpy(mem[p.off..][0..bytes], sl.bytes);
                } else if (sl.entry.dtype == .f8_e4m3) {
                    const ssl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.weight_scale_inv", .{stem}));
                    const w_gpu = try device.buffer(sl.bytes.len, opts);
                    defer w_gpu.deinit();
                    @memcpy(w_gpu.contents()[0..sl.bytes.len], sl.bytes);
                    const s_gpu = try device.buffer(ssl.bytes.len, opts);
                    defer s_gpu.deinit();
                    @memcpy(s_gpu.contents()[0..ssl.bytes.len], ssl.bytes);
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.serial);
                    k.fp8Dequant(enc, .{ .buf = w_gpu }, .{ .buf = s_gpu }, .{ .buf = slab, .off = p.off }, p.N, p.K);
                    enc.end();
                    cb.commit();
                    cb.wait();
                    if (cb.failure() != null) return error.GpuFailed;
                } else return error.UnsupportedDType;
            }
        }
        return .{ .slab = slab, .desc = desc_buf };
    }

    fn loadLayer(
        owned: *std.ArrayList(mtl.Buffer),
        gpa: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        k: *const kernels.Kernels,
        r: *Reader,
        c: *const Config,
        policy: BackbonePolicy,
        li: usize,
    ) !Layer {
        const W = c.kda_heads * c.kda_dim;
        var pbuf: [192]u8 = undefined;
        const in_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.input_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);
        const post_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.post_attention_layernorm.weight", .{li}), .bf16, @as(usize, c.hidden) * 2);

        const attn: @FieldType(Layer, "attn") = switch (c.kind(@intCast(li))) {
            .kda => blk: {
                const qkv = try loadStackedQkv(owned, gpa, device, queue, k, r, li, W, c.hidden, policy.kda);
                const f = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.f_proj", .{li}), W, c.hidden, policy.kda);
                // Keep tiny scalar gate b_proj (N=64) in verbatim BF16.
                const b_p = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.b_proj", .{li}), c.kda_heads, c.hidden, .none);
                const g_p = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), W, c.hidden, policy.kda);
                const o = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_proj", .{li}), c.hidden, W, policy.kda);
                const cq = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const ck = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.k_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const cv = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.v_conv1d.weight", .{li}), @as(usize, W) * c.conv);
                const alog = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.A_log", .{li}), c.kda_heads);
                const dt = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dt_bias", .{li}), W);
                const on = try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.o_norm.weight", .{li}), c.kda_dim);
                break :blk .{ .kda = .{
                    .qkv = qkv,
                    .f = f,
                    .b = b_p,
                    .g = g_p,
                    .o = o,
                    .conv_q = cq,
                    .conv_k = ck,
                    .conv_v = cv,
                    .A_log = alog,
                    .dt_bias = dt,
                    .o_norm = on,
                    .ptrs = .{
                        .conv_q = cq.gpuAddress(),
                        .conv_k = ck.gpuAddress(),
                        .conv_v = cv.gpuAddress(),
                        .A_log = alog.gpuAddress(),
                        .dt_bias = dt.gpuAddress(),
                        .o_norm = on.gpuAddress(),
                    },
                } };
            },
            .mla => blk: {
                const qa: ?Linear = if (c.q_lora > 0) try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_proj", .{li}), c.q_lora, c.hidden, policy.mla) else null;
                const qa_norm: ?mtl.Buffer = if (c.q_lora > 0) try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_a_layernorm.weight", .{li}), .bf16, @as(usize, c.q_lora) * 2) else null;
                const qb = if (c.q_lora > 0)
                    try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_b_proj", .{li}), c.mla_heads * c.qkDim(), c.q_lora, policy.mla)
                else
                    try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.q_proj", .{li}), c.mla_heads * c.qkDim(), c.hidden, policy.mla);
                const kva = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_proj_with_mqa", .{li}), c.kv_lora + c.rope_dim, c.hidden, policy.mla);
                const kva_norm = try loadRawCopy(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_a_layernorm.weight", .{li}), .bf16, @as(usize, c.kv_lora) * 2);
                // kv_b_proj is row-major BF16 (NOT interleaved) for k3_mla_qlat / k3_mla_uv.
                const kvb = try loadRowMajorLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.kv_b_proj", .{li}), c.mla_heads * (c.nope + c.v_dim), c.kv_lora);
                // Keep tiny per-head MLA gate (N=64) in verbatim BF16.
                const g_p: ?Linear = if (c.head_gate) try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.g_proj", .{li}), c.mla_heads, c.hidden, .none) else null;
                const o = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.attention.dense", .{li}), c.hidden, c.mla_heads * c.v_dim, policy.mla);
                break :blk .{ .mla = .{ .qa = qa, .qa_norm = qa_norm, .qb = qb, .kva = kva, .kva_norm = kva_norm, .kvb = kvb, .g = g_p, .o = o } };
            },
        };

        const mlp: @FieldType(Layer, "mlp") = if (!c.isMoe(@intCast(li))) .{ .dense = .{
            .gate = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate_proj", .{li}), c.dense_inter, c.hidden, policy.mlp),
            .up = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.up_proj", .{li}), c.dense_inter, c.hidden, policy.mlp),
            .down = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.down_proj", .{li}), c.hidden, c.dense_inter, policy.mlp),
        } } else blk: {
            // Keep MoE router in verbatim BF16 for exact top-k routing parity.
            const router = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate", .{li}), c.experts, c.hidden, .none);
            const bias: ?mtl.Buffer = if (c.expert_bias)
                try loadF32Widened(owned, gpa, device, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.gate.expert_bias", .{li}), c.experts)
            else
                null;
            const shared: ?DenseWeights = if (c.shared_inter > 0) .{
                .gate = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.gate_proj", .{li}), c.shared_inter, c.hidden, policy.mlp),
                .up = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.up_proj", .{li}), c.shared_inter, c.hidden, policy.mlp),
                .down = try loadLinear(owned, gpa, device, queue, k, r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.shared_experts.down_proj", .{li}), c.hidden, c.shared_inter, policy.mlp),
            } else null;
            const trellis_probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.mlp.experts.0.gate_proj.trellis", .{li});
            const routed: RoutedExperts = if (r.contains(trellis_probe))
                .{ .exl3 = try loadExl3Layer(owned, gpa, device, r, c, li) }
            else
                .{ .bf16 = try loadBf16Layer(owned, gpa, device, queue, k, r, c, li) };
            break :blk .{ .moe = .{ .router = router, .bias = bias, .shared = shared, .routed = routed } };
        };

        return .{ .in_norm = in_norm, .post_norm = post_norm, .attn = attn, .mlp = mlp };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, k: *const kernels.Kernels, dir: []const u8) !Graph {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(16 << 20));
        defer gpa.free(cfg_bytes);
        var why: config.Why = .{};
        var c = try config.parse(gpa, cfg_bytes, &why);

        var r = try Reader.open(gpa, io, dir);
        defer r.deinit();

        var owned: std.ArrayList(mtl.Buffer) = .empty;
        errdefer {
            for (owned.items) |b| b.deinit();
            owned.deinit(gpa);
        }

        const policy = BackbonePolicy.fromEnv();
        if (c.layers >= 8) {
            std.log.info("ling: backbone decode quant = {s} (kda={s}, mla={s}, mlp={s}, lm_head={s})", .{
                policy.label, @tagName(policy.kda), @tagName(policy.mla), @tagName(policy.mlp), @tagName(policy.lm_head),
            });
        }

        const embed = try loadRawCopy(&owned, gpa, device, &r, "model.word_embeddings.weight", .bf16, @as(usize, c.vocab) * c.hidden * 2);
        const final_norm = try loadRawCopy(&owned, gpa, device, &r, "model.norm.weight", .bf16, @as(usize, c.hidden) * 2);
        const lm_head = try loadLinear(&owned, gpa, device, queue, k, &r, "lm_head", c.vocab, c.hidden, policy.lm_head);
        const zero_bias = try allocBuf(&owned, gpa, device, @as(usize, c.experts) * 4);
        @memset(zero_bias.slice(f32, c.experts), 0);

        const layers = try gpa.alloc(Layer, c.layers);
        errdefer gpa.free(layers);

        for (0..c.layers) |li| {
            layers[li] = try loadLayer(&owned, gpa, device, queue, k, &r, &c, policy, li);
            if (c.layers >= 32 and (li == 0 or (li + 1) % 8 == 0 or li + 1 == c.layers)) {
                std.log.info("ling: loaded layer {d}/{d}", .{ li + 1, c.layers });
            }
        }

        var mtp: ?Mtp = null;
        {
            var pbuf: [192]u8 = undefined;
            const probe = try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{c.layers});
            if (r.contains(probe)) {
                const mi: usize = c.layers;
                const enorm = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.enorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const hnorm = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.hnorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const eh_proj = try loadLinear(&owned, gpa, device, queue, k, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.eh_proj", .{mi}), c.hidden, 2 * c.hidden, policy.mla);
                const mtp_final = try loadRawCopy(&owned, gpa, device, &r, try std.fmt.bufPrint(&pbuf, "model.layers.{d}.final_layernorm.weight", .{mi}), .bf16, @as(usize, c.hidden) * 2);
                const mtp_layer = try loadLayer(&owned, gpa, device, queue, k, &r, &c, policy, mi);
                mtp = .{
                    .enorm = enorm,
                    .hnorm = hnorm,
                    .eh_proj = eh_proj,
                    .final_norm = mtp_final,
                    .layer = mtp_layer,
                };
                if (c.mtp == 0) c.mtp = 1;
                std.log.info("ling: loaded native MTP layer {d}", .{mi});
            }
        }

        return .{
            .gpa = gpa,
            .c = c,
            .row_major_bf16 = k.bf16_nax != null,
            .backbone_kind = policy.kda,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .zero_bias = zero_bias,
            .layers = layers,
            .mtp = mtp,
            .owned = owned,
        };
    }

    pub fn buffers(g: *const Graph, out: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator) !void {
        try out.appendSlice(gpa, g.owned.items);
    }

    pub fn deinit(g: *Graph) void {
        for (g.owned.items) |b| b.deinit();
        g.owned.deinit(g.gpa);
        g.gpa.free(g.layers);
    }
};
