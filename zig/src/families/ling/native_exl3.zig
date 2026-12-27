//! Ling-3.3 2.5 bpw EXL3 routed MoE loader (8-shard LRU safe), Metal 3/4 NAX pipes, and dispatch.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("ling_sources");
const config = @import("config.zig");
const types = @import("native_kernels_types.zig");
const io_mod = @import("native_graph_io.zig");

const Config = config.Config;
const Ref = types.Ref;

pub const Args = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    flags: u32,
    limit: f32,
    pad: u32 = 0,
};

pub const NaxArgs = extern struct {
    rows: u32,
    hidden: u32,
    num_experts: u32,
    top_k: u32,
    moe_inter: u32,
    use_buckets: u32,
};

pub const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

pub const Bucket = extern struct {
    expert: u32,
    offset: u32,
    count: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 32);
    std.debug.assert(@sizeOf(NaxArgs) == 24);
    std.debug.assert(@sizeOf(ExpertDesc) == 72);
    std.debug.assert(@sizeOf(Bucket) == 16);
}

pub const Experts = struct {
    slab: mtl.Buffer,
    gate: mtl.Buffer,
    up: mtl.Buffer,
    down: mtl.Buffer,
    nax_cb: u8,
};

pub const Scratch = struct {
    act: Ref,
    xrg: Ref,
    xru: Ref,
    sg: Ref,
    su: Ref,
    sd: Ref,
    buckets: Ref,
    bpairs: Ref,
    p2s: Ref,
    bcount: Ref,
};

/// Map (pair_repack, halves, codebook) to 2.5 bpw NAX slot (1=mul1, 2=mcg, 0=Metal 3.2 fallback).
pub fn naxSlot(pair_repack: bool, halves: u32, codebook: u32) u8 {
    if (!pair_repack or halves != 5) return 0;
    if (codebook == 2) return 1;
    if (codebook == 1) return 2;
    return 0;
}

/// Fail-closed host bounds and geometry validation before any EXL3 GPU dispatch.
pub fn validDispatch(rows_n: u32, hidden: u32, inter: u32, num_experts: u32, top_k: u32, nax_cb: u8) bool {
    if (rows_n == 0 or hidden == 0 or inter == 0 or num_experts == 0 or top_k == 0) return false;
    if (num_experts > 512 or nax_cb > 2) return false;
    if ((hidden & 127) != 0 or (inter & 127) != 0) return false;
    const pairs = @as(u64, rows_n) * top_k;
    if (pairs == 0 or pairs > 65535) return false;
    return true;
}

/// Validate EXL3 trellis tensor shape [k/16, n/16, halves*8] and exact i16 byte length.
pub fn validTrellisShape(rank: usize, shape: []const usize, byte_len: usize, k: usize, n: usize) ?struct { halves: u32, tile_b: usize } {
    if (rank != 3 or shape.len < 3) return null;
    if (k == 0 or n == 0 or (k % 128) != 0 or (n % 128) != 0) return null;
    const k_tiles = k / 16;
    const n_tiles = n / 16;
    if (shape[0] != k_tiles or shape[1] != n_tiles) return null;
    const w = shape[2];
    if (w < 8 or w > 128 or (w % 8) != 0) return null;
    const tile_b = std.math.mul(usize, w, 2) catch return null;
    const tiles = std.math.mul(usize, k_tiles, n_tiles) catch return null;
    const want = std.math.mul(usize, tiles, tile_b) catch return null;
    if (byte_len != want) return null;
    return .{ .halves = @intCast(w / 8), .tile_b = tile_b };
}

/// Validate EXL3 suh/svh (fp16) or bit-packed sign su/sv (1 bit per dim, 16-bit words) byte length.
pub fn validScaleBytes(dim: usize, is_signs: bool, byte_len: usize) bool {
    if (dim == 0) return false;
    if (is_signs) return (dim % 16) == 0 and byte_len == (dim / 16) * 2;
    return byte_len == dim * 2;
}

pub fn scratchBytes(rows_pad: usize, hidden: usize, inter: usize, topk: usize) usize {
    const p = rows_pad * topk;
    const act_b = io_mod.align16(p * inter * 2);
    const s1 = io_mod.align16(p * hidden * 2) * 2 + io_mod.align16(p * inter * 2) * 2;
    const s2 = io_mod.align16(p * hidden * 2);
    const bkt_b = io_mod.align16(p * @sizeOf(Bucket)) + io_mod.align16(p * 4) * 2 + 64;
    return act_b + @max(s1, s2) + bkt_b + 256;
}

pub fn scratchSlice(b: mtl.Buffer, rows_n: u32, hidden: u32, inter: u32, topk: u32) Scratch {
    const p: usize = @as(usize, rows_n) * topk;
    const h: usize = hidden;
    const i: usize = inter;
    const act_b = io_mod.align16(p * i * 2);
    const xrg = act_b;
    const xru = xrg + io_mod.align16(p * h * 2);
    const sg = xru + io_mod.align16(p * h * 2);
    const su = sg + io_mod.align16(p * i * 2);
    const stage1 = io_mod.align16(p * h * 2) * 2 + io_mod.align16(p * i * 2) * 2;
    const stage2 = io_mod.align16(p * h * 2);
    const buckets = act_b + @max(stage1, stage2);
    const bpairs = buckets + io_mod.align16(p * @sizeOf(Bucket));
    const p2s = bpairs + io_mod.align16(p * 4);
    const bcount = p2s + io_mod.align16(p * 4);
    return .{
        .act = .{ .buf = b, .off = 0 },
        .xrg = .{ .buf = b, .off = xrg },
        .xru = .{ .buf = b, .off = xru },
        .sg = .{ .buf = b, .off = sg },
        .su = .{ .buf = b, .off = su },
        .sd = .{ .buf = b, .off = act_b },
        .buckets = .{ .buf = b, .off = buckets },
        .bpairs = .{ .buf = b, .off = bpairs },
        .p2s = .{ .buf = b, .off = p2s },
        .bcount = .{ .buf = b, .off = bcount },
    };
}

pub const NaxPipes = struct {
    gu: [2][5]mtl.Pipeline,
    down: [2][5]mtl.Pipeline,

    pub fn load(device: mtl.Device, lib: mtl.Library, metal4_kernels: bool) ?NaxPipes {
        if (!metal4_kernels or !device.tensorUnits()) return null;
        const gu_names = [2][5][]const u8{
            .{ "tf_ling_exl3_nax_gu_m1_mul1_2p5bpw", "tf_ling_exl3_nax_gu_m8_mul1_2p5bpw", "tf_ling_exl3_nax_gu_m16_mul1_2p5bpw", "tf_ling_exl3_nax_gu_p32_mul1_2p5bpw", "tf_ling_exl3_nax_gu_p64_mul1_2p5bpw" },
            .{ "tf_ling_exl3_nax_gu_m1_mcg_2p5bpw", "tf_ling_exl3_nax_gu_m8_mcg_2p5bpw", "tf_ling_exl3_nax_gu_m16_mcg_2p5bpw", "tf_ling_exl3_nax_gu_p32_mcg_2p5bpw", "tf_ling_exl3_nax_gu_p64_mcg_2p5bpw" },
        };
        const dn_names = [2][5][]const u8{
            .{ "tf_ling_exl3_nax_down_m1_mul1_2p5bpw", "tf_ling_exl3_nax_down_m8_mul1_2p5bpw", "tf_ling_exl3_nax_down_m16_mul1_2p5bpw", "tf_ling_exl3_nax_down_p32_mul1_2p5bpw", "tf_ling_exl3_nax_down_p64_mul1_2p5bpw" },
            .{ "tf_ling_exl3_nax_down_m1_mcg_2p5bpw", "tf_ling_exl3_nax_down_m8_mcg_2p5bpw", "tf_ling_exl3_nax_down_m16_mcg_2p5bpw", "tf_ling_exl3_nax_down_p32_mcg_2p5bpw", "tf_ling_exl3_nax_down_p64_mcg_2p5bpw" },
        };
        var out: NaxPipes = undefined;
        var loaded: usize = 0;
        var ok = false;
        defer if (!ok) for (0..loaded) |i| {
            if (i < 10) out.gu[i / 5][i % 5].deinit() else out.down[(i - 10) / 5][(i - 10) % 5].deinit();
        };
        for (0..20) |i| {
            const name = if (i < 10) gu_names[i / 5][i % 5] else dn_names[(i - 10) / 5][(i - 10) % 5];
            const pipe = mtl.Pipeline.initOptional(device, lib, name, false) catch return null;
            if (i < 10) out.gu[i / 5][i % 5] = pipe else out.down[(i - 10) / 5][(i - 10) % 5] = pipe;
            loaded += 1;
            const need_256 = (i < 10 and (i % 5) < 3);
            if (pipe.maxThreads() < (if (need_256) @as(usize, 256) else 128)) return null;
        }
        ok = true;
        return out;
    }

    pub fn deinit(n: *NaxPipes) void {
        for (0..2) |c| for (0..5) |m| {
            n.down[c][m].deinit();
            n.gu[c][m].deinit();
        };
    }
};

pub const Pipes = struct {
    rot_gu_in: mtl.Pipeline,
    gu_matmul: mtl.Pipeline,
    swiglu_rot_in: mtl.Pipeline,
    down_matmul: mtl.Pipeline,
    rot_out_combine: mtl.Pipeline,
    bucket: mtl.Pipeline,
    nax: ?NaxPipes = null,

    pub fn init(device: mtl.Device, lib_ops: mtl.Library, metal4_kernels: bool) !Pipes {
        const rot_gu_in = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_rot_gu_in", false);
        errdefer rot_gu_in.deinit();
        const gu_matmul = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_gu_matmul", false);
        errdefer gu_matmul.deinit();
        const swiglu_rot_in = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_swiglu_rot_in", false);
        errdefer swiglu_rot_in.deinit();
        const down_matmul = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_down_matmul", false);
        errdefer down_matmul.deinit();
        const rot_out_combine = try mtl.Pipeline.init(device, lib_ops, "tf_ling_exl3_rot_out_combine", false);
        errdefer rot_out_combine.deinit();

        const lib_nax = try mtl.Library.fromSource(device, sources.moe_exl3_nax, mtl.CompileOptions.mlx());
        defer lib_nax.deinit();
        const bucket = try mtl.Pipeline.init(device, lib_nax, "tf_ling_exl3_bucket", false);
        errdefer bucket.deinit();
        const nax = if (bucket.maxThreads() >= 256) NaxPipes.load(device, lib_nax, metal4_kernels) else null;

        return .{
            .rot_gu_in = rot_gu_in,
            .gu_matmul = gu_matmul,
            .swiglu_rot_in = swiglu_rot_in,
            .down_matmul = down_matmul,
            .rot_out_combine = rot_out_combine,
            .bucket = bucket,
            .nax = nax,
        };
    }

    pub fn deinit(p: *Pipes) void {
        if (p.nax) |*n| n.deinit();
        p.bucket.deinit();
        p.rot_out_combine.deinit();
        p.down_matmul.deinit();
        p.swiglu_rot_in.deinit();
        p.gu_matmul.deinit();
        p.rot_gu_in.deinit();
    }

    pub fn prep(
        p: *const Pipes,
        e: anytype,
        x: Ref,
        slab: mtl.Buffer,
        desc_g: Ref,
        desc_u: Ref,
        nax_cb: u8,
        picks: Ref,
        sc: Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        if (!validDispatch(rows_n, hidden, inter, num_experts, top_k, nax_cb)) return;
        e.useResource(slab, mtl.ResourceUsage.read);
        const pairs = rows_n * top_k;
        const use_nax = p.nax != null and nax_cb != 0;
        const sorted = use_nax and rows_n >= 32;
        const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
        const args = Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
        const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };

        if (use_nax and rows_n > 1) {
            e.setPipeline(p.bucket);
            bind(e, .{ picks, sc.buckets, sc.bpairs, sc.bcount, sc.p2s });
            e.setValue(nargs, 5);
            e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
            if (sorted) e.barrier();
        }
        e.setPipeline(p.rot_gu_in);
        bind(e, .{ x, desc_g, desc_u, picks, sc.xrg, sc.xru });
        e.setValue(args, 6);
        e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 7);
        const rg_w: u32 = if (rows_n == 1) (hidden + 127) / 128 else (hidden + 511) / 512;
        e.dispatchGroups(mtl.Size.of(rg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
        e.barrier();
    }

    pub fn body(
        p: *const Pipes,
        e: anytype,
        desc_g: Ref,
        desc_u: Ref,
        desc_d: Ref,
        nax_cb: u8,
        picks: Ref,
        weights: Ref,
        shared: Ref,
        out: Ref,
        sc: Scratch,
        rows_n: u32,
        hidden: u32,
        inter: u32,
        num_experts: u32,
        top_k: u32,
        has_shared: bool,
        limit: f32,
    ) void {
        if (!validDispatch(rows_n, hidden, inter, num_experts, top_k, nax_cb)) return;
        const pairs = rows_n * top_k;
        const use_nax = p.nax != null and nax_cb != 0;
        const sorted = use_nax and rows_n >= 32;
        const flags: u32 = (@as(u32, @intFromBool(has_shared))) | (if (sorted) @as(u32, 2) else 0);
        const args = Args{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .flags = flags, .limit = limit };
        const nargs = NaxArgs{ .rows = rows_n, .hidden = hidden, .num_experts = num_experts, .top_k = top_k, .moe_inter = inter, .use_buckets = @intFromBool(rows_n > 1) };
        const use_p64 = rows_n >= 3072 or (rows_n >= 1024 and num_experts <= 256);

        if (use_nax) {
            const cbi: usize = @as(usize, nax_cb - 1);
            const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
            e.setPipeline(p.nax.?.gu[cbi][mi]);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sg, sc.su });
            e.setValue(nargs, 10);
            if (mi >= 3) {
                const bmax: u32 = if (mi == 4) 64 else 32;
                e.dispatchGroups(mtl.Size.of((inter + 127) / 128, @min(pairs, num_experts + pairs / bmax), 2), mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
            }
        } else {
            e.setPipeline(p.gu_matmul);
            bind(e, .{ sc.xrg, sc.xru, desc_g, desc_u, picks, sc.sg, sc.su });
            e.setValue(args, 7);
            e.dispatchGroups(mtl.Size.of(inter / 32, pairs, 2), mtl.Size.of(256, 1, 1));
        }
        e.barrier();

        e.setPipeline(p.swiglu_rot_in);
        bind(e, .{ sc.sg, sc.su, desc_g, desc_u, desc_d, picks, sc.act });
        e.setValue(args, 7);
        e.setBuffer(sc.bpairs.buf, sc.bpairs.off, 8);
        const wg_w: u32 = if (rows_n == 1) (inter + 127) / 128 else (inter + 511) / 512;
        e.dispatchGroups(mtl.Size.of(wg_w, pairs, 1), mtl.Size.of(if (rows_n == 1) 32 else 128, 1, 1));
        e.barrier();

        if (use_nax) {
            const cbi: usize = @as(usize, nax_cb - 1);
            const mi: usize = if (rows_n == 1) 0 else if (rows_n <= 8) 1 else if (rows_n < 32) 2 else if (!use_p64) 3 else 4;
            e.setPipeline(p.nax.?.down[cbi][mi]);
            bind(e, .{ sc.act, desc_d, picks, sc.buckets, sc.bpairs, sc.bcount, sc.sd });
            e.setValue(nargs, 7);
            if (mi >= 3) {
                const bmax: u32 = if (mi == 4) 64 else 32;
                e.dispatchGroups(mtl.Size.of((hidden + 127) / 128, @min(pairs, num_experts + pairs / bmax), 1), mtl.Size.of(128, 1, 1));
            } else {
                e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
            }
        } else {
            e.setPipeline(p.down_matmul);
            bind(e, .{ sc.act, desc_d, picks, sc.sd });
            e.setValue(args, 4);
            e.dispatchGroups(mtl.Size.of(hidden / 32, pairs, 1), mtl.Size.of(128, 1, 1));
        }
        e.barrier();

        e.setPipeline(p.rot_out_combine);
        bind(e, .{ sc.sd, desc_d, picks, weights, shared, out });
        e.setValue(args, 6);
        e.setBuffer(sc.p2s.buf, sc.p2s.off, 7);
        e.dispatchGroups(mtl.Size.of(hidden / 128, rows_n, 1), mtl.Size.of(256, 1, 1));
    }
};

fn bind(e: anytype, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

fn repackCopy(dst: []u8, src: []const u8, k_tiles: usize, n_tiles: usize, tile_b: usize, pair_repack: bool) void {
    if (!pair_repack) {
        @memcpy(dst[0..src.len], src);
        return;
    }
    const pair_b = tile_b * 2;
    const n_pairs = n_tiles / 2;
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    for (0..k_tiles) |kt| {
        const src_row = kt * src_ks;
        for (0..n_pairs) |np| {
            @memcpy(dst[np * dst_ns + kt * pair_b ..][0..pair_b], src[src_row + np * pair_b ..][0..pair_b]);
        }
    }
}

/// Load EXL3 experts for `layer` with two LRU-safe passes (never holds mmap slices across Reader.get).
pub fn loadLayer(owned: *std.ArrayList(mtl.Buffer), gpa: std.mem.Allocator, device: mtl.Device, r: *io_mod.Reader, c: *const Config, layer: usize) !Experts {
    if (c.experts == 0 or c.experts > 512 or (c.hidden % 128) != 0 or (c.moe_inter % 128) != 0) return error.BadExl3Trellis;
    const dg = try gpa.alloc(ExpertDesc, c.experts);
    defer gpa.free(dg);
    const du = try gpa.alloc(ExpertDesc, c.experts);
    defer gpa.free(du);
    const dd = try gpa.alloc(ExpertDesc, c.experts);
    defer gpa.free(dd);

    const CopySpec = struct { toff: usize, uoff: usize, voff: usize, t_len: usize, u_len: usize, v_len: usize, k_tiles: usize, n_tiles: usize, tile_b: usize, pair_repack: bool, su_signs: bool, sv_signs: bool };
    const specs = try gpa.alloc(CopySpec, @as(usize, c.experts) * 3);
    defer gpa.free(specs);

    var off: usize = 0;
    var nax_cb: u8 = 0;
    var nax_ok = true;
    var stem_buf: [192]u8 = undefined;
    var key_buf: [224]u8 = undefined;
    var si: usize = 0;

    for (0..c.experts) |e| {
        const targets = [_]struct { name: []const u8, k: usize, n: usize, dst: *ExpertDesc }{
            .{ .name = "gate_proj", .k = c.hidden, .n = c.moe_inter, .dst = &dg[e] },
            .{ .name = "up_proj", .k = c.hidden, .n = c.moe_inter, .dst = &du[e] },
            .{ .name = "down_proj", .k = c.moe_inter, .n = c.hidden, .dst = &dd[e] },
        };
        for (targets) |sp| {
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, sp.name });
            const t_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{stem}));
            if (t_sl.entry.dtype != .i16) return error.BadExl3Trellis;
            const info = validTrellisShape(t_sl.entry.rank, &t_sl.entry.shape, t_sl.bytes.len, sp.k, sp.n) orelse return error.BadExl3Trellis;
            const k_tiles = sp.k / 16;
            const n_tiles = sp.n / 16;
            const pair_repack = (n_tiles & 1) == 0;
            const toff = off;
            off = io_mod.align16(std.math.add(usize, toff, t_sl.bytes.len) catch return error.BadExl3Trellis);

            const su_h = try std.fmt.bufPrint(&key_buf, "{s}.suh", .{stem});
            const su_signs = !r.contains(su_h);
            const su_sl = if (!su_signs) try r.get(su_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.su", .{stem}));
            if (!validScaleBytes(sp.k, su_signs, su_sl.bytes.len)) return error.BadExl3Trellis;
            const uoff = off;
            off = io_mod.align16(std.math.add(usize, uoff, su_sl.bytes.len) catch return error.BadExl3Trellis);

            const sv_h = try std.fmt.bufPrint(&key_buf, "{s}.svh", .{stem});
            const sv_signs = !r.contains(sv_h);
            const sv_sl = if (!sv_signs) try r.get(sv_h) else try r.get(try std.fmt.bufPrint(&key_buf, "{s}.sv", .{stem}));
            if (!validScaleBytes(sp.n, sv_signs, sv_sl.bytes.len)) return error.BadExl3Trellis;
            const voff = off;
            off = io_mod.align16(std.math.add(usize, voff, sv_sl.bytes.len) catch return error.BadExl3Trellis);

            const has_mul1 = r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mul1", .{stem}));
            const has_mcg = r.contains(try std.fmt.bufPrint(&key_buf, "{s}.mcg", .{stem}));
            if (has_mul1 and has_mcg) return error.TwoCodebookMarkers;
            const cb: u32 = if (has_mul1) 2 else if (has_mcg) 1 else 0;
            if (c.codebook) |want| {
                const want_cb: u32 = switch (want) {
                    .mul1 => 2,
                    .mcg => 1,
                    .inst3 => 0,
                };
                if (cb != want_cb) return error.CodebookDiffers;
            }
            const slot = naxSlot(pair_repack, info.halves, cb);
            if (slot == 0 or (nax_cb != 0 and nax_cb != slot)) nax_ok = false else nax_cb = slot;

            specs[si] = .{ .toff = toff, .uoff = uoff, .voff = voff, .t_len = t_sl.bytes.len, .u_len = su_sl.bytes.len, .v_len = sv_sl.bytes.len, .k_tiles = k_tiles, .n_tiles = n_tiles, .tile_b = info.tile_b, .pair_repack = pair_repack, .su_signs = su_signs, .sv_signs = sv_signs };
            si += 1;
            sp.dst.* = .{
                .trellis = toff,
                .su = uoff,
                .sv = voff,
                .tile_k_stride = if (pair_repack) @as(u64, info.tile_b * 2) else @as(u64, n_tiles * info.tile_b),
                .tile_n_stride = if (pair_repack) @as(u64, k_tiles * info.tile_b * 2) else @as(u64, info.tile_b),
                .halves = info.halves,
                .codebook = cb,
                .su_signs = @intFromBool(su_signs),
                .sv_signs = @intFromBool(sv_signs),
                .reserved = @intFromBool(pair_repack),
            };
        }
    }

    const slab = try io_mod.allocBuf(owned, gpa, device, io_mod.align16(off));
    const slab_mem = slab.contents();
    const base_addr = slab.gpuAddress();
    for (0..c.experts) |e| inline for (.{ &dg[e], &du[e], &dd[e] }) |d| {
        d.trellis += base_addr;
        d.su += base_addr;
        d.sv += base_addr;
    };

    si = 0;
    for (0..c.experts) |e| {
        inline for (.{ "gate_proj", "up_proj", "down_proj" }) |pname| {
            const sp = specs[si];
            si += 1;
            const stem = try std.fmt.bufPrint(&stem_buf, "model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, e, pname });
            {
                const t_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.trellis", .{stem}));
                repackCopy(slab_mem[sp.toff..][0..sp.t_len], t_sl.bytes, sp.k_tiles, sp.n_tiles, sp.tile_b, sp.pair_repack);
            }
            {
                const su_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.{s}", .{ stem, if (sp.su_signs) "su" else "suh" }));
                @memcpy(slab_mem[sp.uoff..][0..sp.u_len], su_sl.bytes);
            }
            {
                const sv_sl = try r.get(try std.fmt.bufPrint(&key_buf, "{s}.{s}", .{ stem, if (sp.sv_signs) "sv" else "svh" }));
                @memcpy(slab_mem[sp.voff..][0..sp.v_len], sv_sl.bytes);
            }
        }
    }

    const desc_bytes = @as(usize, c.experts) * @sizeOf(ExpertDesc);
    const gb = try io_mod.allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(gb.contents()[0..desc_bytes], std.mem.sliceAsBytes(dg));
    const ub = try io_mod.allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(ub.contents()[0..desc_bytes], std.mem.sliceAsBytes(du));
    const db = try io_mod.allocBuf(owned, gpa, device, desc_bytes);
    @memcpy(db.contents()[0..desc_bytes], std.mem.sliceAsBytes(dd));
    return .{ .slab = slab, .gate = gb, .up = ub, .down = db, .nax_cb = if (nax_ok) nax_cb else 0 };
}

test "EXL3 2.5 bpw host validation, NAX slot routing, and zero-dispatch refusal" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 1), naxSlot(true, 5, 2));
    try t.expectEqual(@as(u8, 2), naxSlot(true, 5, 1));
    try t.expectEqual(@as(u8, 0), naxSlot(false, 5, 2));
    try t.expectEqual(@as(u8, 0), naxSlot(true, 8, 2));
    try t.expectEqual(@as(u8, 0), naxSlot(true, 6, 1));
    try t.expectEqual(@as(u8, 0), naxSlot(true, 5, 0));

    try t.expect(validDispatch(8, 4096, 1280, 512, 8, 1));
    try t.expect(validDispatch(1, 4096, 1280, 512, 8, 2));
    try t.expect(!validDispatch(0, 4096, 1280, 512, 8, 1));
    try t.expect(!validDispatch(1, 4090, 1280, 512, 8, 1));
    try t.expect(!validDispatch(1, 4096, 1200, 512, 8, 1));
    try t.expect(!validDispatch(1, 4096, 1280, 0, 8, 1));
    try t.expect(!validDispatch(1, 4096, 1280, 513, 8, 1));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 0, 1));
    try t.expect(!validDispatch(1, 4096, 1280, 512, 8, 3));
    try t.expect(!validDispatch(8192, 4096, 1280, 512, 8, 1));

    const shape_ok = [_]usize{ 4096 / 16, 1280 / 16, 40 };
    const ti = validTrellisShape(3, &shape_ok, 256 * 80 * 80, 4096, 1280).?;
    try t.expectEqual(@as(u32, 5), ti.halves);
    try t.expectEqual(@as(usize, 80), ti.tile_b);
    try t.expect(validTrellisShape(2, &shape_ok, 256 * 80 * 80, 4096, 1280) == null);
    try t.expect(validTrellisShape(3, &shape_ok, 256 * 80 * 80 - 2, 4096, 1280) == null);
    try t.expect(validScaleBytes(4096, false, 8192));
    try t.expect(!validScaleBytes(4096, false, 4096));
    try t.expect(validScaleBytes(4096, true, 512));
    try t.expect(!validScaleBytes(4096, true, 256));

    const MockEnc = struct {
        dispatches: usize = 0,
        pub fn useResource(_: *@This(), _: mtl.Buffer, _: anytype) void {}
        pub fn setPipeline(_: *@This(), _: mtl.Pipeline) void {}
        pub fn setBuffer(_: *@This(), _: mtl.Buffer, _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn barrier(_: *@This()) void {}
        pub fn dispatchGroups(self: *@This(), _: mtl.Size, _: mtl.Size) void {
            self.dispatches += 1;
        }
    };
    const dummy_pipes: Pipes = undefined;
    const dummy_buf: mtl.Buffer = undefined;
    const dummy_ref = Ref{ .buf = dummy_buf, .off = 0 };
    const dummy_sc = Scratch{ .act = dummy_ref, .xrg = dummy_ref, .xru = dummy_ref, .sg = dummy_ref, .su = dummy_ref, .sd = dummy_ref, .buckets = dummy_ref, .bpairs = dummy_ref, .p2s = dummy_ref, .bcount = dummy_ref };
    var enc = MockEnc{};
    dummy_pipes.prep(&enc, dummy_ref, dummy_buf, dummy_ref, dummy_ref, 3, dummy_ref, dummy_sc, 1, 4096, 1280, 512, 8, true, 10.0);
    dummy_pipes.body(&enc, dummy_ref, dummy_ref, dummy_ref, 1, dummy_ref, dummy_ref, dummy_ref, dummy_ref, dummy_sc, 0, 4096, 1280, 512, 8, true, 10.0);
    dummy_pipes.body(&enc, dummy_ref, dummy_ref, dummy_ref, 1, dummy_ref, dummy_ref, dummy_ref, dummy_ref, dummy_sc, 1, 4096, 1280, 513, 8, true, 10.0);
    try t.expectEqual(@as(usize, 0), enc.dispatches);
}
