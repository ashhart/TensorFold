//! Zero-repack FITQ 2.0 checkpoint loader for NemoChonk (`mistral_large5`) using core.fitq.v2.Container.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kf = @import("kernels_fitq2.zig");
const kf_ex = @import("kernels_fitq2_exact.zig");
const pack = @import("weights_pack.zig");

const fitq2 = cb.fitq.v2;
const Rec = cb.fitq.Record;
const moe2 = cb.fitq2_moe_metal;
const Ref = @import("kernels.zig").Ref;
const DenseW = kf.DenseW;
const MoeW = kf.MoeW;

pub const GdpFq2 = struct { wq: DenseW, wk: DenseW, wv: DenseW, wo_gate: DenseW, wo: DenseW };
pub const DsaFq2 = struct { wq: DenseW, wk: DenseW, wv: DenseW, wo: DenseW, ix_wq_b: ?DenseW = null };
pub const DenseFfnFq2 = struct { w1: DenseW, w2: DenseW };
pub const MoeFq2 = struct {
    down_proj: DenseW,
    up_proj: DenseW,
    shared_w1: DenseW,
    shared_w2: DenseW,
    routed: MoeW,
};

const HolderArrays = struct {
    gdps: []GdpFq2,
    dsas: []DsaFq2,
    ffns: []DenseFfnFq2,
    moes: []MoeFq2,

    fn deinit(self: HolderArrays, gpa: std.mem.Allocator) void {
        gpa.free(self.gdps);
        gpa.free(self.dsas);
        gpa.free(self.ffns);
        gpa.free(self.moes);
    }
};

pub const Holder = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    container: fitq2.Container,
    shard_bufs: []?mtl.Buffer,
    pipes: kf.Pipelines,
    exact: kf_ex.ExactPipelines,
    gdps: []GdpFq2,
    dsas: []DsaFq2,
    ffns: []DenseFfnFq2,
    moes: []MoeFq2,
    lm_head: DenseW,
    extra_bufs: std.ArrayList(mtl.Buffer) = .empty,

    pub fn buffers(h: *const Holder, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (h.shard_bufs) |opt| if (opt) |b| try out.append(a, b);
        try out.appendSlice(a, h.extra_bufs.items);
    }

    pub fn deinit(h: *Holder) void {
        h.exact.deinit();
        h.pipes.deinit();
        for (h.extra_bufs.items) |b| b.deinit();
        h.extra_bufs.deinit(h.gpa);
        for (h.shard_bufs) |opt| if (opt) |b| b.deinit();
        h.gpa.free(h.shard_bufs);
        h.gpa.free(h.gdps);
        h.gpa.free(h.dsas);
        h.gpa.free(h.ffns);
        h.gpa.free(h.moes);
        h.container.close(h.io);
        h.gpa.destroy(h);
    }
};

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn findSliceRef(h: *const Holder, slice: []const u8) !struct { si: usize, ref: Ref } {
    if (slice.len == 0) return error.MissingFitq2Slice;
    const addr = @intFromPtr(slice.ptr);
    for (h.container.files, 0..) |f, si| {
        const base = @intFromPtr(f.map.memory.ptr);
        if (addr >= base and addr + slice.len <= base + f.map.memory.len) {
            const b = h.shard_bufs[si] orelse return error.ShardNotMapped;
            return .{ .si = si, .ref = .{ .buf = b, .off = addr - base } };
        }
    }
    return error.SliceNotInMappedShard;
}

fn ensureExact(h: *const Holder, name: []const u8, shape: []const u32, dtype: cb.safetensors.DType) !Ref {
    const t = h.container.exactTensor(name) orelse {
        std.log.err("nemochonk fitq2: missing exact tensor {s}", .{name});
        return error.MissingTensor;
    };
    if (t.dtype != dtype or t.rank != shape.len) {
        std.log.err("nemochonk fitq2: bad dtype/rank for {s}", .{name});
        return error.BadTensorShape;
    }
    for (shape, 0..) |dim, i| if (t.shape[i] != dim) {
        std.log.err("nemochonk fitq2: shape mismatch for {s}", .{name});
        return error.BadTensorShape;
    };
    return (try findSliceRef(h, t.bytes)).ref;
}

fn copyPrivExact(h: *const Holder, p: *pack.Packer, name: []const u8, shape: []const u32, dtype: cb.safetensors.DType) !Ref {
    const t = h.container.exactTensor(name) orelse return error.MissingTensor;
    if (t.dtype != dtype or t.rank != shape.len) return error.BadTensorShape;
    for (shape, 0..) |dim, i| if (t.shape[i] != dim) return error.BadTensorShape;
    const ref = (try findSliceRef(h, t.bytes)).ref;
    const st_dt: @import("store.zig").DType = switch (dtype) {
        .bf16 => .bf16,
        .f32 => .f32,
        else => return error.BadTensorShape,
    };
    var shp: [4]u32 = .{ 1, 1, 1, 1 };
    for (shape, 0..) |dim, i| shp[i] = dim;
    return p.copyPrivate(.{ .ref = ref, .dtype = st_dt, .shape = shp, .rank = t.rank });
}

fn readBf16x3Ref(r: Ref) [3]f32 {
    const raw = r.buf.contents();
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        const b = std.mem.readInt(u16, raw[r.off + i * 2 ..][0..2], .little);
        out[i] = @bitCast(@as(u32, b) << 16);
    }
    return out;
}

fn rbf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000) return x;
    return @bitCast((bits +% (0x7FFF + ((bits >> 16) & 1))) & 0xFFFF_0000);
}

fn sig(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn loadWideConn(h: *const Holder, p: *pack.Packer, sub: u32, kind: []const u8, max_forget: f32) !weights.WideConn {
    var b: [128]u8 = undefined;
    const rl = try copyPrivExact(h, p, try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), &.{3}, .bf16);
    const wl = try copyPrivExact(h, p, try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), &.{3}, .bf16);
    const rt = try copyPrivExact(h, p, try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), &.{3}, .bf16);
    const r0 = try ensureExact(h, try fmt(&b, "layers.{d}.{s}_connection.reader.read_logit", .{ sub, kind }), &.{3}, .bf16);
    const w0 = try ensureExact(h, try fmt(&b, "layers.{d}.{s}_connection.writer.write_logit", .{ sub, kind }), &.{3}, .bf16);
    const t0 = try ensureExact(h, try fmt(&b, "layers.{d}.{s}_connection.writer.discount.retention_logit", .{ sub, kind }), &.{3}, .bf16);
    const rv = readBf16x3Ref(r0);
    const wv = readBf16x3Ref(w0);
    const tv = readBf16x3Ref(t0);
    return .{
        .read_logit = rl,
        .write_logit = wl,
        .ret_logit = rt,
        .rd = .{ rbf16(sig(rv[0])), rbf16(sig(rv[1])), rbf16(sig(rv[2])) },
        .ww = .{ rbf16(2.0 * sig(wv[0])), rbf16(2.0 * sig(wv[1])), rbf16(2.0 * sig(wv[2])) },
        .rt = .{ rbf16(1.0 - max_forget * sig(-tv[0])), rbf16(1.0 - max_forget * sig(-tv[1])), rbf16(1.0 - max_forget * sig(-tv[2])) },
    };
}

fn loadSignRef(h: *const Holder, name: []const u8) !Ref {
    const rec = h.container.record(name) orelse {
        std.log.err("nemochonk fitq2: missing sign record {s}", .{name});
        return error.MissingSignRecord;
    };
    if (rec.kind != .signs or rec.parts.bits.len == 0) return error.BadSignRecord;
    return (try findSliceRef(h, rec.parts.bits)).ref;
}

fn loadDenseFq2(h: *const Holder, name: []const u8, n: u32, k: u32) !DenseW {
    const rec = h.container.record(name) orelse {
        std.log.err("nemochonk fitq2: missing packed record {s}", .{name});
        return error.MissingPackedRecord;
    };
    if (rec.kind != .@"packed" or rec.code2 == null) return error.BadPackedRecord;
    if (rec.dim(0) != n or rec.dim(1) != k) return error.BadTensorShape;
    const streams = (try findSliceRef(h, rec.parts.streams)).ref;
    const s_row = (try findSliceRef(h, rec.parts.s_row)).ref;
    const sin: ?Ref = if (rec.sign_in) |sn| try loadSignRef(h, sn) else null;
    const sout: ?Ref = if (rec.parts.out_signs.len > 0) (try findSliceRef(h, rec.parts.out_signs)).ref else null;
    return .{
        .streams = streams,
        .s_row = s_row,
        .sign_in = sin,
        .out_signs = sout,
        .n = n,
        .k = k,
        .code = @backingInt(rec.code2.?),
        .rot_in = @intCast(rec.rot_in),
        .rot_out = @intCast(rec.rot_out),
    };
}

fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn ownedExtra(h: *Holder, device: mtl.Device, len: usize, opts: usize) !mtl.Buffer {
    const b = try device.buffer(@max(len, 16), opts);
    errdefer b.deinit();
    h.extra_bufs.appendAssumeCapacity(b);
    return b;
}

fn checkExpertCode2(gr: *const Rec, dr: *const Rec, have_code: *bool, code_id: *u32) !void {
    const grc = gr.code2 orelse return error.BadExpertShape;
    const drc = dr.code2 orelse return error.BadExpertShape;
    const gi = @backingInt(grc);
    const di = @backingInt(drc);
    if (gi != di) return error.ExpertCodeMismatch;
    if (!have_code.*) {
        code_id.* = gi;
        have_code.* = true;
    } else if (code_id.* != gi) return error.ExpertCodeMismatch;
}

fn loadMoeLayer(h: *Holder, device: mtl.Device, fs: u32, c: *const config.Config, inter: u32) !MoeW {
    var b: [160]u8 = undefined;
    const E: usize = c.experts;
    const L: u32 = c.latent;
    const shared_sin_name = try fmt(&b, "L{d}.in.experts.gate_up", .{fs});
    const shared_gu_sin = try loadSignRef(h, shared_sin_name);

    var sh0: ?usize = null;
    var sh1: ?usize = null;
    var s_total: usize = 0;
    const gu_recs = try h.gpa.alloc(*const Rec, E);
    defer h.gpa.free(gu_recs);
    const dn_recs = try h.gpa.alloc(*const Rec, E);
    defer h.gpa.free(dn_recs);
    const dn_sins = try h.gpa.alloc(*const Rec, E);
    defer h.gpa.free(dn_sins);

    var have_code = false;
    var code_id: u32 = 0;
    for (0..E) |ei| {
        const gn = try fmt(&b, "layers.{d}.experts.{d}.gate_up", .{ fs, ei });
        const gr = h.container.record(gn) orelse return error.MissingExpert;
        const dn = try fmt(&b, "layers.{d}.experts.{d}.down", .{ fs, ei });
        const dr = h.container.record(dn) orelse return error.MissingExpert;
        if (gr.dim(0) != inter or gr.dim(1) != L or dr.dim(0) != L or dr.dim(1) != inter) return error.BadExpertShape;
        try checkExpertCode2(gr, dr, &have_code, &code_id);
        const sn = dr.sign_in orelse return error.MissingSignRecord;
        const sr = h.container.record(sn) orelse return error.MissingSignRecord;
        gu_recs[ei] = gr;
        dn_recs[ei] = dr;
        dn_sins[ei] = sr;
        for ([_][]const u8{ gr.parts.streams, dr.parts.streams }) |sl| {
            const loc = try findSliceRef(h, sl);
            if (sh0 == null) {
                sh0 = loc.si;
            } else if (loc.si != sh0.?) {
                if (sh1 == null) sh1 = loc.si else if (loc.si != sh1.?) return error.ExpertSpansMoreThanTwoShards;
            }
        }
        s_total += align16(gr.parts.s_row.len) + align16(gr.parts.out_signs.len);
        s_total += align16(dr.parts.s_row.len) + align16(dr.parts.out_signs.len) + align16(sr.parts.bits.len);
    }
    const s0_i = sh0 orelse return error.MissingExpert;
    const s1_i = sh1 orelse s0_i;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    try h.extra_bufs.ensureUnusedCapacity(h.gpa, 3);
    const s_slab = try ownedExtra(h, device, @max(s_total, 256), opts);
    const gu_buf = try ownedExtra(h, device, E * @sizeOf(moe2.ExpertDesc), opts);
    const dn_buf = try ownedExtra(h, device, E * @sizeOf(moe2.ExpertDesc), opts);

    const s_dst = s_slab.contents();
    const gd = gu_buf.slice(moe2.ExpertDesc, E);
    const dd = dn_buf.slice(moe2.ExpertDesc, E);
    var cur: usize = 0;
    for (0..E) |ei| {
        const gr = gu_recs[ei];
        const dr = dn_recs[ei];
        const sr = dn_sins[ei];
        const gloc = try findSliceRef(h, gr.parts.streams);
        const dloc = try findSliceRef(h, dr.parts.streams);

        const g_soff = cur;
        @memcpy(s_dst[cur..][0..gr.parts.s_row.len], gr.parts.s_row);
        cur += align16(gr.parts.s_row.len);
        const g_sout = cur;
        @memcpy(s_dst[cur..][0..gr.parts.out_signs.len], gr.parts.out_signs);
        cur += align16(gr.parts.out_signs.len);
        gd[ei] = .{ .w_off = gloc.ref.off, .s_off = g_soff, .sin_off = 0, .sout_off = g_sout, .slab_idx = if (gloc.si == s0_i) 0 else 1 };

        const d_soff = cur;
        @memcpy(s_dst[cur..][0..dr.parts.s_row.len], dr.parts.s_row);
        cur += align16(dr.parts.s_row.len);
        const d_sout = cur;
        @memcpy(s_dst[cur..][0..dr.parts.out_signs.len], dr.parts.out_signs);
        cur += align16(dr.parts.out_signs.len);
        const d_sin = cur;
        @memcpy(s_dst[cur..][0..sr.parts.bits.len], sr.parts.bits);
        cur += align16(sr.parts.bits.len);
        dd[ei] = .{ .w_off = dloc.ref.off, .s_off = d_soff, .sin_off = d_sin, .sout_off = d_sout, .slab_idx = if (dloc.si == s0_i) 0 else 1 };
    }
    return .{
        .w_slab0 = h.shard_bufs[s0_i].?,
        .w_slab1 = h.shard_bufs[s1_i].?,
        .s_slab = s_slab,
        .gu_descs = gu_buf,
        .dn_descs = dn_buf,
        .shared_gu_sign_in = shared_gu_sin,
        .inter = inter,
        .latent = L,
        .experts = c.experts,
        .code = code_id,
    };
}

fn initHolderArrays(gpa: std.mem.Allocator, c: config.Config) !HolderArrays {
    const gdps = try gpa.alloc(GdpFq2, c.num_gdp);
    errdefer gpa.free(gdps);
    const dsas = try gpa.alloc(DsaFq2, c.num_dsa);
    errdefer gpa.free(dsas);
    const ffns = try gpa.alloc(DenseFfnFq2, c.num_dense_ffn);
    errdefer gpa.free(ffns);
    const moes = try gpa.alloc(MoeFq2, c.num_moe);
    errdefer gpa.free(moes);
    return .{ .gdps = gdps, .dsas = dsas, .ffns = ffns, .moes = moes };
}

fn initHolder(gpa: std.mem.Allocator, io: std.Io, container: fitq2.Container, shard_bufs: []?mtl.Buffer, device: mtl.Device, lib: mtl.Library, c: config.Config) !*Holder {
    var pipes = try kf.Pipelines.init(device, lib);
    errdefer pipes.deinit();
    var exact = try kf_ex.ExactPipelines.init(device, lib);
    errdefer exact.deinit();
    const arrays = try initHolderArrays(gpa, c);
    errdefer arrays.deinit(gpa);
    const h = try gpa.create(Holder);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .container = container,
        .shard_bufs = shard_bufs,
        .pipes = pipes,
        .exact = exact,
        .gdps = arrays.gdps,
        .dsas = arrays.dsas,
        .ffns = arrays.ffns,
        .moes = arrays.moes,
        .lm_head = undefined,
    };
    return h;
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, c: config.Config, opts: weights.LoadOptions) !weights.Model {
    const t0 = std.Io.Clock.awake.now(io);
    var why: cb.fitq.Why = .{};
    var container = fitq2.open(gpa, io, dir, .{ .verify_payload = false, .check_config = true, .why = &why }) catch |err| {
        std.log.err("nemochonk fitq2 open failed: {s}", .{why.text()});
        return err;
    };
    var container_owned = true;
    errdefer if (container_owned) container.close(io);

    const shard_bufs = try gpa.alloc(?mtl.Buffer, container.files.len);
    @memset(shard_bufs, null);
    var mapped_bytes: u64 = 0;
    var shards_owned = true;
    errdefer if (shards_owned) {
        for (shard_bufs) |opt| if (opt) |b| b.deinit();
        gpa.free(shard_bufs);
    };
    for (container.head.shards, container.files, 0..) |sh, f, si| {
        if (std.mem.eql(u8, sh.group, "vision") and !opts.load_vision) continue;
        if (std.mem.eql(u8, sh.group, "mtp") and !opts.load_mtp) continue;
        shard_bufs[si] = try device.bufferNoCopy(@constCast(f.map.memory.ptr), f.map.memory.len, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        mapped_bytes += f.map.memory.len;
    }

    const h = try initHolder(gpa, io, container, shard_bufs, device, lib, c);
    container_owned = false;
    shards_owned = false;
    var h_owned = true;
    errdefer if (h_owned) h.deinit();

    var m = weights.Model{
        .gpa = gpa,
        .c = c,
        .blocks = try gpa.alloc(weights.Block, c.num_blocks),
        .owned = .{ .gpa = gpa },
        .owns_all_weights = true,
        .has_fitq2 = true,
        .fitq2 = h,
    };
    h_owned = false;
    errdefer m.deinit();

    var packer = pack.Packer{ .gpa = gpa, .device = device, .owned = &m.owned };
    defer packer.deinit();
    const H = c.hidden;
    var b: [160]u8 = undefined;
    const dummy = DenseW{ .streams = .{ .buf = undefined }, .s_row = .{ .buf = undefined }, .n = 0, .k = 0, .code = 0 };
    _ = dummy;
    const zero_dw = @import("kernels.zig").DenseWeight{ .w = .{ .buf = undefined }, .N = 0, .K = 0 };
    var ffn_idx: usize = 0;

    for (c.blocks(), 0..) |spec, bi| {
        const ms = spec.mixer_sub;
        const an = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention_norm.weight", .{ms}), &.{H}, .bf16);
        const ac = try loadWideConn(h, &packer, ms, "attention", c.max_forget);
        const mixer: @FieldType(weights.Block, "mixer") = switch (spec.mixer) {
            .gdp => blk: {
                const gi = spec.gdp_idx;
                h.gdps[gi] = .{
                    .wq = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), c.gdpQDim(), H),
                    .wk = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), c.gdpKDim(), H),
                    .wv = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), c.gdpVDim(), H),
                    .wo_gate = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wo_gate.weight", .{ms}), c.gdpOutDim(), H),
                    .wo = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), H, c.gdpOutDim()),
                };
                const wd = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.w_decay.weight", .{ms}), &.{ c.gdp_heads, H }, .bf16);
                const wb = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.w_beta.weight", .{ms}), &.{ c.gdp_heads * c.gdp_householder, H }, .bf16);
                break :blk .{ .gdp = .{
                    .qkvg_fused = zero_dw,
                    .db_bf16 = .{ .w = wd, .N = c.gdp_heads, .K = H },
                    .wo = .{ .w = wb, .N = c.gdp_heads * c.gdp_householder, .K = H },
                    .conv_q = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.q_conv1d.weight", .{ms}), &.{ c.gdpQDim(), c.gdp_conv }, .bf16),
                    .conv_k = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.k_conv1d.weight", .{ms}), &.{ c.gdpKDim(), c.gdp_conv }, .bf16),
                    .conv_v = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.v_conv1d.weight", .{ms}), &.{ c.gdpVDim(), c.gdp_conv }, .bf16),
                    .A_log = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.decay.A_log", .{ms}), &.{c.gdp_heads}, .bf16),
                    .dt_bias = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.decay.dt_bias", .{ms}), &.{c.gdp_heads}, .bf16),
                    .o_norm = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.o_norm.weight", .{ms}), &.{c.gdpOutDim()}, .bf16),
                } };
            },
            .dsa => blk: {
                const di = spec.dsa_idx;
                var ix_opt: ?weights.Indexer = null;
                var ix_wqb: ?DenseW = null;
                var ix_wk_dw: ?@import("kernels.zig").DenseWeight = null;
                if (spec.has_indexer) {
                    ix_wqb = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.indexer.wq_b.weight", .{ms}), c.ix_heads * c.ix_dim, H);
                    const ix_wk = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.wk.weight", .{ms}), &.{ c.ix_dim, H }, .bf16);
                    ix_wk_dw = .{ .w = ix_wk, .N = c.ix_dim, .K = H };
                    const wp = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.weights_proj.weight", .{ms}), &.{ c.ix_heads, H }, .bf16);
                    ix_opt = .{
                        .q_input_norm_w = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.q_input_norm.weight", .{ms}), &.{H}, .bf16),
                        .q_input_norm_b = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.q_input_norm.bias", .{ms}), &.{H}, .bf16),
                        .wq_b = zero_dw,
                        .k_norm_w = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.k_norm.weight", .{ms}), &.{c.ix_dim}, .bf16),
                        .k_norm_b = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.attention.indexer.k_norm.bias", .{ms}), &.{c.ix_dim}, .bf16),
                        .weights_proj = .{ .w = wp, .N = c.ix_heads, .K = H },
                    };
                }
                h.dsas[di] = .{
                    .wq = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wq.weight", .{ms}), c.dsaOutDim(), H),
                    .wk = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wk.weight", .{ms}), c.kv_heads * c.head_dim, H),
                    .wv = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wv.weight", .{ms}), c.kv_heads * c.head_dim, H),
                    .wo = try loadDenseFq2(h, try fmt(&b, "layers.{d}.attention.wo.weight", .{ms}), H, c.dsaOutDim()),
                    .ix_wq_b = ix_wqb,
                };
                break :blk .{ .dsa = .{ .qkv_fused = zero_dw, .ix_wk_bf16 = ix_wk_dw, .wo = zero_dw, .indexer = ix_opt } };
            },
        };
        var fn_opt: ?Ref = null;
        var fc_opt: ?weights.WideConn = null;
        var ffn_val: @FieldType(weights.Block, "ffn") = .{ .none = {} };
        switch (spec.ffn) {
            .none => {},
            .dense => {
                const fs = spec.ffn_sub;
                fn_opt = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), &.{H}, .bf16);
                fc_opt = try loadWideConn(h, &packer, fs, "ffn", c.max_forget);
                h.ffns[ffn_idx] = .{
                    .w1 = try loadDenseFq2(h, try fmt(&b, "layers.{d}.ffn.ffn.w1.weight", .{fs}), c.dense_inter, H),
                    .w2 = try loadDenseFq2(h, try fmt(&b, "layers.{d}.ffn.ffn.w2.weight", .{fs}), H, c.dense_inter),
                };
                ffn_val = .{ .dense = .{ .w1 = zero_dw, .w2 = zero_dw } };
                ffn_idx += 1;
            },
            .moe => {
                const fs = spec.ffn_sub;
                const mi = spec.moe_idx;
                const inter = c.blockMoeInter(spec);
                fn_opt = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.ffn_norm.weight", .{fs}), &.{H}, .bf16);
                fc_opt = try loadWideConn(h, &packer, fs, "ffn", c.max_forget);
                const srl_r = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.shortcut_moe_reader.read_logit", .{fs}), &.{3}, .bf16);
                const srl0 = try ensureExact(h, try fmt(&b, "layers.{d}.shortcut_moe_reader.read_logit", .{fs}), &.{3}, .bf16);
                const srv = readBf16x3Ref(srl0);
                const sn = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.shortcut_moe_pre_norm.weight", .{fs}), &.{H}, .bf16);
                const gw = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.gate.weight", .{fs}), &.{ c.experts, H }, .bf16);
                const rb = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.router_biases", .{fs}), &.{c.experts}, .f32);
                const en = try copyPrivExact(h, &packer, try fmt(&b, "layers.{d}.routed_expert_norm.weight", .{fs}), &.{c.latent}, .bf16);
                h.moes[mi] = .{
                    .down_proj = try loadDenseFq2(h, try fmt(&b, "layers.{d}.routed_expert_down_proj.weight", .{fs}), c.latent, H),
                    .up_proj = try loadDenseFq2(h, try fmt(&b, "layers.{d}.routed_expert_up_proj.weight", .{fs}), H, c.latent),
                    .shared_w1 = try loadDenseFq2(h, try fmt(&b, "layers.{d}.shared_experts.w1.weight", .{fs}), c.moe_inter, H),
                    .shared_w2 = try loadDenseFq2(h, try fmt(&b, "layers.{d}.shared_experts.w2.weight", .{fs}), H, c.moe_inter),
                    .routed = try loadMoeLayer(h, device, fs, &c, inter),
                };
                ffn_val = .{ .moe = .{
                    .shortcut_read_logit = srl_r,
                    .shortcut_rd = .{ rbf16(sig(srv[0])), rbf16(sig(srv[1])), rbf16(sig(srv[2])) },
                    .shortcut_norm = sn,
                    .gate_down_fused = zero_dw,
                    .gate = .{ .w = gw, .N = c.experts, .K = H },
                    .router_biases = rb,
                    .down_proj = zero_dw,
                    .expert_norm = en,
                    .up_proj = zero_dw,
                    .shared_w1 = zero_dw,
                    .shared_w2 = zero_dw,
                } };
            },
        }
        m.blocks[bi] = .{ .spec = spec, .attn_norm = an, .attn_conn = ac, .mixer = mixer, .ffn_norm = fn_opt, .ffn_conn = fc_opt, .ffn = ffn_val };
        m.ready = bi + 1;
    }

    const tok_emb = try ensureExact(h, "tok_embeddings.weight", &.{ c.vocab, H }, .bf16);
    const frl = try copyPrivExact(h, &packer, "wide_residual_readout.read_logit", &.{3}, .bf16);
    const frl0 = try ensureExact(h, "wide_residual_readout.read_logit", &.{3}, .bf16);
    const frv = readBf16x3Ref(frl0);
    const fnorm = try copyPrivExact(h, &packer, "norm.weight", &.{H}, .bf16);
    h.lm_head = try loadDenseFq2(h, "output.weight", c.vocab, H);
    m.head = .{
        .tok_emb = tok_emb,
        .read_logit = frl,
        .read_sc = .{ rbf16(sig(frv[0])), rbf16(sig(frv[1])), rbf16(sig(frv[2])) },
        .norm = fnorm,
        .lm_head = zero_dw,
        .draft_head = zero_dw,
    };
    try packer.flush(queue);

    var extra_b: u64 = 0;
    for (h.extra_bufs.items) |eb| extra_b += eb.length();
    var owned_b: u64 = 0;
    for (m.owned.bufs.items) |ob| owned_b += ob.length();
    const dt_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).nanoseconds)) / 1e6;
    std.log.info("nemochonk fitq2: loaded {d} blocks ({d} MoE) in {d:.1} ms | mapped={d:.2} GiB extra={d:.2} GiB private={d:.2} GiB", .{
        c.num_blocks,                                      c.num_moe,                                    dt_ms,
        @as(f64, @floatFromInt(mapped_bytes)) / (1 << 30), @as(f64, @floatFromInt(extra_b)) / (1 << 30), @as(f64, @floatFromInt(owned_b)) / (1 << 30),
    });
    return m;
}

test "MoE expert code2 must agree inside and across experts" {
    var gr = Rec{ .name = "g", .kind = .@"packed", .layer = 0, .role = "", .rank = 0, .shape = undefined, .code2 = .fq3p5 };
    var dr = Rec{ .name = "d", .kind = .@"packed", .layer = 0, .role = "", .rank = 0, .shape = undefined, .code2 = .fq3p5 };
    var have = false;
    var code: u32 = 0;
    try checkExpertCode2(&gr, &dr, &have, &code);
    try std.testing.expect(have);
    try std.testing.expectEqual(@backingInt(gr.code2.?), code);

    dr.code2 = .fq5;
    try std.testing.expectError(error.ExpertCodeMismatch, checkExpertCode2(&gr, &dr, &have, &code));
    dr.code2 = .fq3p5;
    var gr2 = gr;
    var dr2 = dr;
    gr2.code2 = .fq5;
    dr2.code2 = .fq5;
    try std.testing.expectError(error.ExpertCodeMismatch, checkExpertCode2(&gr2, &dr2, &have, &code));
}

test "Holder partial-init cleanup frees earlier arrays" {
    var index: usize = 0;
    while (index < 5) : (index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = index });
        const c = config.Config{};
        if (initHolderArrays(failing.allocator(), c)) |arrays| {
            arrays.deinit(failing.allocator());
        } else |_| {}
    }
}
