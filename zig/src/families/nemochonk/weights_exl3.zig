//! EXL3 4.0/3.0 bpw (mcg) weight loader for NemoChonk: pair-repacked dense & pruned MoE slabs.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const pack = @import("weights_pack.zig");
const exl3 = @import("kernels_exl3.zig");

const Config = config.Config;
const Packer = pack.Packer;
const Ref = store.Ref;

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

fn copyHostToPrivate(device: mtl.Device, queue: mtl.Queue, owned: *pack.Owned, data: []const u8) !mtl.Buffer {
    const staging = try device.buffer(align16(data.len), mtl.ResourceOptions.shared);
    defer staging.deinit();
    @memcpy(staging.contents()[0..data.len], data);
    const dst = try owned.allocBuf(device, align16(data.len));
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    bl.copy(staging, 0, dst, 0, data.len);
    bl.end();
    cb.commit();
    cb.wait();
    return dst;
}

/// Try to load a single 4.0/3.0 bpw mcg EXL3 dense projection and pair-repack [N/32, K/16, pair_b].
pub fn tryLoadDense(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    src: store.Source,
    p: *Packer,
    stem: []const u8,
    N: u32,
    K: u32,
) !?exl3.DenseWeight {
    var b: [192]u8 = undefined;
    const tr = (try src.getOptional(try fmt(&b, "{s}.trellis", .{stem}), .i16, &.{})) orelse return null;
    if (tr.rank != 3 or tr.shape[0] != K / 16 or tr.shape[1] != N / 16) return error.TensorShape;
    const bits: u8 = switch (tr.shape[2]) {
        64 => 4,
        48 => 3,
        else => return error.TensorShape,
    };
    const su = try src.get(try fmt(&b, "{s}.suh", .{stem}), .f16, &.{K});
    const sv = try src.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{N});
    const k_tiles: usize = K / 16;
    const n_tiles: usize = N / 16;
    const n_pairs: usize = n_tiles / 2;
    const tile_b: usize = @as(usize, tr.shape[2]) * 2;
    const pair_b: usize = tile_b * 2;

    const repacked = try gpa.alloc(u8, n_pairs * k_tiles * pair_b);
    defer gpa.free(repacked);
    const src_tr = tr.ref.buf.contents()[tr.ref.off..][0..tr.bytes()];
    const src_ks = n_tiles * tile_b;
    const dst_ns = k_tiles * pair_b;
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(repacked[np * dst_ns + kt * pair_b ..][0..pair_b], src_tr[kt * src_ks + np * pair_b ..][0..pair_b]);
    };

    const tr_buf = try copyHostToPrivate(device, queue, p.owned, repacked);
    return .{
        .trellis = .{ .buf = tr_buf, .off = 0 },
        .suh = try p.copyPrivate(su),
        .svh = try p.copyPrivate(sv),
        .N = N,
        .K = K,
        .ks = pair_b,
        .ns = @intCast(dst_ns),
        .bits = bits,
    };
}

/// Try to load and fuse multiple EXL3 dense projections sharing suh along N into [sum_N/32, K/16, pair_b].
pub fn tryLoadFusedDense(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    src: store.Source,
    p: *Packer,
    stems: []const []const u8,
    ns: []const u32,
    K: u32,
) !?exl3.DenseWeight {
    var b: [192]u8 = undefined;
    const tr0 = (try src.getOptional(try fmt(&b, "{s}.trellis", .{stems[0]}), .i16, &.{})) orelse return null;
    if (tr0.rank != 3 or tr0.shape[0] != K / 16 or tr0.shape[1] != ns[0] / 16) return error.TensorShape;
    const tile_i16: u32 = tr0.shape[2];
    const bits: u8 = switch (tile_i16) {
        64 => 4,
        48 => 3,
        else => return error.TensorShape,
    };
    const su0 = try src.get(try fmt(&b, "{s}.suh", .{stems[0]}), .f16, &.{K});

    var sum_n: u32 = 0;
    for (ns) |n| sum_n += n;
    const k_tiles: usize = K / 16;
    const total_n_tiles: usize = sum_n / 16;
    const total_n_pairs: usize = total_n_tiles / 2;
    const tile_b: usize = @as(usize, tile_i16) * 2;
    const pair_b: usize = tile_b * 2;
    const dst_ns: usize = k_tiles * pair_b;

    const cat_tr = try gpa.alloc(u8, total_n_pairs * dst_ns);
    defer gpa.free(cat_tr);
    const cat_sv = try gpa.alloc(u8, @as(usize, sum_n) * 2);
    defer gpa.free(cat_sv);

    var n_off: usize = 0;
    for (stems, ns, 0..) |stem, n_i, idx| {
        const tr = if (idx == 0) tr0 else try src.get(try fmt(&b, "{s}.trellis", .{stem}), .i16, &.{ K / 16, n_i / 16, tile_i16 });
        const sv = try src.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{n_i});
        const src_tr = tr.ref.buf.contents()[tr.ref.off..][0..tr.bytes()];
        const nt_i: usize = n_i / 16;
        const src_ks = nt_i * tile_b;
        const base_nt = n_off / 16;
        for (0..nt_i) |lt| {
            const gt = base_nt + lt;
            const np = gt >> 1;
            const half_off = (gt & 1) * tile_b;
            for (0..k_tiles) |kt| {
                @memcpy(
                    cat_tr[np * dst_ns + kt * pair_b + half_off ..][0..tile_b],
                    src_tr[kt * src_ks + lt * tile_b ..][0..tile_b],
                );
            }
        }
        const src_sv = sv.ref.buf.contents()[sv.ref.off..][0..sv.bytes()];
        @memcpy(cat_sv[n_off * 2 ..][0 .. @as(usize, n_i) * 2], src_sv);
        n_off += n_i;
    }

    const tr_buf = try copyHostToPrivate(device, queue, p.owned, cat_tr);
    const sv_buf = try copyHostToPrivate(device, queue, p.owned, cat_sv);
    const su_ref = try p.copyPrivate(su0);
    return .{
        .trellis = .{ .buf = tr_buf, .off = 0 },
        .suh = su_ref,
        .svh = .{ .buf = sv_buf, .off = 0 },
        .N = sum_n,
        .K = K,
        .ks = pair_b,
        .ns = @intCast(dst_ns),
        .bits = bits,
    };
}

/// Try to load a dead-neuron-pruned variable-active_i 4.0/3.0 bpw EXL3 MoE layer into one Private slab.
pub fn tryLoadMoe(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    c: *const Config,
    prefix: []const u8,
    src: store.Source,
    p: *Packer,
) !?exl3.MoeWeight {
    var b: [192]u8 = undefined;
    const E: usize = c.experts;
    const L: usize = c.latent;
    const act_t = (try src.getOptional(try fmt(&b, "{s}.experts.active_i", .{prefix}), .i32, &.{c.experts})) orelse return null;
    const act_bytes = act_t.ref.buf.contents()[act_t.ref.off..][0 .. E * 4];

    const active_arr = try gpa.alloc(u32, E);
    defer gpa.free(active_arr);
    const padded_arr = try gpa.alloc(u32, E);
    defer gpa.free(padded_arr);

    const e0_act = std.mem.readInt(u32, act_bytes[0..4], .little);
    const e0_pad: u32 = @max(@as(u32, 128), ((e0_act + 127) / 128) * 128);
    const probe = (try src.getOptional(try fmt(&b, "{s}.experts.0.w1.trellis", .{prefix}), .i16, &.{})) orelse return null;
    if (probe.rank != 3 or probe.shape[0] != c.latent / 16 or probe.shape[1] != e0_pad / 16) return error.TensorShape;
    const tile_i16: u32 = probe.shape[2];
    const bits: u8 = switch (tile_i16) {
        64 => 4,
        48 => 3,
        else => return error.TensorShape,
    };
    const tile_b: usize = @as(usize, tile_i16) * 2;
    const pair_b: usize = tile_b * 2;

    var max_padded: u32 = 128;
    var slab_bytes: usize = 0;
    for (0..E) |ei| {
        const act = std.mem.readInt(u32, act_bytes[ei * 4 ..][0..4], .little);
        const pad: u32 = @max(@as(u32, 128), ((act + 127) / 128) * 128);
        active_arr[ei] = act;
        padded_arr[ei] = pad;
        if (pad > max_padded) max_padded = pad;
        const w1_tr_b = (L / 16) * (@as(usize, pad) / 16) * tile_b;
        const w2_tr_b = (@as(usize, pad) / 16) * (L / 16) * tile_b;
        slab_bytes += align16(w1_tr_b) + align16(w2_tr_b) + align16(@as(usize, pad) * 2) + align16(@as(usize, pad) * 2) + align16(L * 2);
    }

    // Shared w1.suh from expert 0 (identical across all experts of this layer).
    const w1_su0 = try src.get(try fmt(&b, "{s}.experts.0.w1.suh", .{prefix}), .f16, &.{c.latent});
    const w1_suh_ref = try p.copyPrivate(w1_su0);

    const host_slab = try gpa.alloc(u8, align16(slab_bytes));
    defer gpa.free(host_slab);
    @memset(host_slab, 0);

    const descs = try gpa.alloc(exl3.ExpertDesc, E);
    defer gpa.free(descs);

    const l_tiles: usize = L / 16;
    const l_pairs: usize = l_tiles / 2;

    var off: usize = 0;
    for (0..E) |ei| {
        const e_u32: u32 = @intCast(ei);
        const act = active_arr[ei];
        const pad: usize = padded_arr[ei];
        const p_tiles: usize = pad / 16;
        const p_pairs: usize = p_tiles / 2;

        // 1. Pair-repack w1.trellis [L/16, pad/16, tile_b] -> [pad/32, L/16, pair_b]
        const w1_tr = try src.get(try fmt(&b, "{s}.experts.{d}.w1.trellis", .{ prefix, e_u32 }), .i16, &.{ c.latent / 16, @intCast(p_tiles), tile_i16 });
        const w1_src = w1_tr.ref.buf.contents()[w1_tr.ref.off..][0..w1_tr.bytes()];
        const o_w1_tr = off;
        const w1_src_ks = p_tiles * tile_b;
        const w1_dst_ns = l_tiles * pair_b;
        for (0..p_pairs) |np| for (0..l_tiles) |kt| {
            @memcpy(host_slab[o_w1_tr + np * w1_dst_ns + kt * pair_b ..][0..pair_b], w1_src[kt * w1_src_ks + np * pair_b ..][0..pair_b]);
        };
        off = align16(o_w1_tr + w1_tr.bytes());

        // 2. Pair-repack w2.trellis [pad/16, L/16, tile_b] -> [L/32, pad/16, pair_b]
        const w2_tr = try src.get(try fmt(&b, "{s}.experts.{d}.w2.trellis", .{ prefix, e_u32 }), .i16, &.{ @intCast(p_tiles), c.latent / 16, tile_i16 });
        const w2_src = w2_tr.ref.buf.contents()[w2_tr.ref.off..][0..w2_tr.bytes()];
        const o_w2_tr = off;
        const w2_src_ks = l_tiles * tile_b;
        const w2_dst_ns = p_tiles * pair_b;
        for (0..l_pairs) |np| for (0..p_tiles) |kt| {
            @memcpy(host_slab[o_w2_tr + np * w2_dst_ns + kt * pair_b ..][0..pair_b], w2_src[kt * w2_src_ks + np * pair_b ..][0..pair_b]);
        };
        off = align16(o_w2_tr + w2_tr.bytes());

        // 3. w1.svh, w2.suh, w2.svh
        const w1_sv = try src.get(try fmt(&b, "{s}.experts.{d}.w1.svh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w1_sv = off;
        @memcpy(host_slab[o_w1_sv..][0..w1_sv.bytes()], w1_sv.ref.buf.contents()[w1_sv.ref.off..][0..w1_sv.bytes()]);
        off = align16(o_w1_sv + w1_sv.bytes());

        const w2_su = try src.get(try fmt(&b, "{s}.experts.{d}.w2.suh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w2_su = off;
        @memcpy(host_slab[o_w2_su..][0..w2_su.bytes()], w2_su.ref.buf.contents()[w2_su.ref.off..][0..w2_su.bytes()]);
        off = align16(o_w2_su + w2_su.bytes());

        const w2_sv = try src.get(try fmt(&b, "{s}.experts.{d}.w2.svh", .{ prefix, e_u32 }), .f16, &.{c.latent});
        const o_w2_sv = off;
        @memcpy(host_slab[o_w2_sv..][0..w2_sv.bytes()], w2_sv.ref.buf.contents()[w2_sv.ref.off..][0..w2_sv.bytes()]);
        off = align16(o_w2_sv + w2_sv.bytes());

        descs[ei] = .{
            .w1_trellis = o_w1_tr,
            .w2_trellis = o_w2_tr,
            .w1_svh = o_w1_sv,
            .w2_suh = o_w2_su,
            .w2_svh = o_w2_sv,
            .active_i = act,
            .padded_i = @intCast(pad),
            .w1_n_stride = w1_dst_ns,
            .w2_n_stride = w2_dst_ns,
        };
    }

    const slab_buf = try copyHostToPrivate(device, queue, p.owned, host_slab);
    const base = slab_buf.gpuAddress();
    for (descs) |*d| {
        d.w1_trellis += base;
        d.w2_trellis += base;
        d.w1_svh += base;
        d.w2_suh += base;
        d.w2_svh += base;
    }
    const table_buf = try copyHostToPrivate(device, queue, p.owned, std.mem.sliceAsBytes(descs));
    try p.flushBlits(queue);

    return .{
        .slab = slab_buf,
        .table = table_buf,
        .w1_suh = w1_suh_ref,
        .max_padded_i = max_padded,
        .bits = bits,
    };
}
