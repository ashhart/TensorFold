//! Routed EXL3 MoE expert slab packing and descriptor loading split out of exl3.zig.
const std = @import("std");
const mtl = @import("metal");
const cp = @import("core").checkpoint_metal;
const cfg = @import("config.zig");
const exl3 = @import("exl3.zig");
const load = @import("exl3_load.zig");
const Bf16Mat = exl3.Bf16Mat;
const Exl3Moe = exl3.Exl3Moe;
const ExpertDesc = exl3.ExpertDesc;
const align16 = exl3.align16;
const ownBuffer = exl3.ownBuffer;
const inspectMeta = load.inspectMeta;
const readBytesAny = load.readBytesAny;
const codebookOf = load.codebookOf;
const loadBf16Mat = load.loadBf16Mat;

const MoeProjMeta = struct {
    trellis_bytes: usize,
    su_bytes: usize,
    sv_bytes: usize,
    su_ext: []const u8,
    sv_ext: []const u8,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

fn inspectMoeProj(ta: std.mem.Allocator, ck: *const cp.Checkpoint, stem: []const u8, k: usize, n: usize) !MoeProjMeta {
    if (k == 0 or n == 0 or k % 16 != 0 or n % 16 != 0) return error.BadNativeTensor;
    const t_name = try std.mem.concat(ta, u8, &.{ stem, ".trellis" });
    const te = try inspectMeta(ck, t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return error.BadNativeTensor;
    const want_t_bytes = try std.math.mul(usize, try std.math.mul(usize, te.shape[0], te.shape[1]), try std.math.mul(usize, te.shape[2], 2));
    if (te.bytes != want_t_bytes) return error.BadNativeTensor;
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return error.BadNativeTensor;
    const suh_name = try std.mem.concat(ta, u8, &.{ stem, ".suh" });
    const su_packed = !ck.has(suh_name);
    const su_ext: []const u8 = if (su_packed) "su" else "suh";
    const sv_ext: []const u8 = if (su_packed) "sv" else "svh";
    const su_m = try inspectMeta(ck, if (su_packed) try std.mem.concat(ta, u8, &.{ stem, ".su" }) else suh_name);
    const sv_m = try inspectMeta(ck, try std.mem.concat(ta, u8, &.{ stem, ".", sv_ext }));
    const su_ok = if (su_packed)
        ((su_m.dtype == .u16 or su_m.dtype == .i16) and su_m.rank == 1 and su_m.shape[0] == k / 16 and su_m.bytes == (k / 16) * 2)
    else
        (su_m.dtype == .f16 and su_m.rank == 1 and su_m.shape[0] == k and su_m.bytes == k * 2);
    const sv_ok = if (su_packed)
        ((sv_m.dtype == .u16 or sv_m.dtype == .i16) and sv_m.rank == 1 and sv_m.shape[0] == n / 16 and sv_m.bytes == (n / 16) * 2)
    else
        (sv_m.dtype == .f16 and sv_m.rank == 1 and sv_m.shape[0] == n and sv_m.bytes == n * 2);
    if (!su_ok or !sv_ok) return error.BadNativeTensor;
    const cb_enum = try codebookOf(ta, ck, stem);
    const cb: u32 = switch (cb_enum) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{
        .trellis_bytes = te.bytes,
        .su_bytes = su_m.bytes,
        .sv_bytes = sv_m.bytes,
        .su_ext = su_ext,
        .sv_ext = sv_ext,
        .halves = halves,
        .codebook = cb,
        .su_signs = @intFromBool(su_packed),
        .sv_signs = @intFromBool(su_packed),
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
    };
}

/// Packs one layer's EXL3 routed experts into a contiguous GPU slab and builds its descriptor tables.
pub fn loadExl3MoeLayer(a: std.mem.Allocator, device: mtl.Device, ck: *const cp.Checkpoint, stage: *cp.Stage, owned: *std.ArrayList(mtl.Buffer), lp: []const u8, c: cfg.Config) !Exl3Moe {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const cat = struct {
        fn f(alloc: std.mem.Allocator, p: []const u8, sub: []const u8) ![]const u8 {
            return std.mem.concat(alloc, u8, &.{ p, sub });
        }
    }.f;

    const router = try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.gate"), c.experts, c.hidden);
    const shared_gate = try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert_gate"), 1, c.hidden);
    const shared_affine = ck.has(try cat(ta, lp, "mlp.shared_expert.gate_proj.scales"));
    const shared_g: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.gate_proj"), c.intermediate, c.hidden);
    const shared_u: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.up_proj"), c.intermediate, c.hidden);
    const shared_down: ?Bf16Mat = if (shared_affine) null else try loadBf16Mat(a, device, ck, stage, owned, try cat(ta, lp, "mlp.shared_expert.down_proj"), c.hidden, c.intermediate);

    var slab_bytes: usize = 0;
    var max_trellis_bytes: usize = 0;
    for (0..c.experts) |e| {
        for ([_]struct { []const u8, usize, usize }{
            .{ "gate_proj", c.hidden, c.moe_intermediate },
            .{ "up_proj", c.hidden, c.moe_intermediate },
            .{ "down_proj", c.moe_intermediate, c.hidden },
        }) |spec| {
            const stem = try std.fmt.allocPrint(ta, "{s}mlp.experts.{d}.{s}", .{ lp, e, spec[0] });
            const info = try inspectMoeProj(ta, ck, stem, spec[1], spec[2]);
            const entry_bytes = try std.math.add(usize, try std.math.add(usize, align16(info.trellis_bytes), align16(info.su_bytes)), align16(info.sv_bytes));
            slab_bytes = try std.math.add(usize, slab_bytes, entry_bytes);
            max_trellis_bytes = @max(max_trellis_bytes, info.trellis_bytes);
        }
    }
    if (slab_bytes == 0 or max_trellis_bytes == 0) return error.BadNativeTensor;

    const total_slab = align16(slab_bytes);
    const slab = try device.buffer(total_slab, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, slab);
    const slab_dst = slab.contents()[0..total_slab];
    @memset(slab_dst, 0);

    const tmp_trellis = try a.alloc(u8, max_trellis_bytes);
    defer a.free(tmp_trellis);
    const dg = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dg);
    const du = try a.alloc(ExpertDesc, c.experts);
    defer a.free(du);
    const dd = try a.alloc(ExpertDesc, c.experts);
    defer a.free(dd);

    var off: usize = 0;
    var nax_cb: u8 = 0;
    var nax_ok = c.experts <= 256;
    const base_addr = slab.gpuAddress();

    for (0..c.experts) |e| {
        var iter_arena = std.heap.ArenaAllocator.init(a);
        defer iter_arena.deinit();
        const ia = iter_arena.allocator();
        const targets = [_]struct { []const u8, usize, usize, *ExpertDesc }{
            .{ "gate_proj", c.hidden, c.moe_intermediate, &dg[e] },
            .{ "up_proj", c.hidden, c.moe_intermediate, &du[e] },
            .{ "down_proj", c.moe_intermediate, c.hidden, &dd[e] },
        };
        for (targets) |spec| {
            const stem = try std.fmt.allocPrint(ia, "{s}mlp.experts.{d}.{s}", .{ lp, e, spec[0] });
            const info = try inspectMoeProj(ia, ck, stem, spec[1], spec[2]);
            const t_name = try std.mem.concat(ia, u8, &.{ stem, ".trellis" });
            const raw_t = tmp_trellis[0..info.trellis_bytes];
            try readBytesAny(ck, t_name, raw_t);

            const toff = off;
            const k_tiles: usize = spec[1] / 16;
            const n_tiles: usize = spec[2] / 16;
            const tile_b: usize = @intCast(info.tile_n_stride);
            const pair_repack = (n_tiles & 1) == 0;
            if (pair_repack) {
                const pair_b = tile_b * 2;
                const n_pairs = n_tiles / 2;
                const src_ks = n_tiles * tile_b;
                const dst_ns = k_tiles * pair_b;
                for (0..k_tiles) |kt| {
                    const src_row = kt * src_ks;
                    for (0..n_pairs) |np| {
                        @memcpy(slab_dst[toff + np * dst_ns + kt * pair_b ..][0..pair_b], raw_t[src_row + np * pair_b ..][0..pair_b]);
                    }
                }
            } else {
                @memcpy(slab_dst[toff..][0..info.trellis_bytes], raw_t);
            }
            off = align16(toff + info.trellis_bytes);

            const uoff = off;
            const su_name = try std.fmt.allocPrint(ia, "{s}.{s}", .{ stem, info.su_ext });
            try readBytesAny(ck, su_name, slab_dst[uoff..][0..info.su_bytes]);
            off = align16(uoff + info.su_bytes);

            const voff = off;
            const sv_name = try std.fmt.allocPrint(ia, "{s}.{s}", .{ stem, info.sv_ext });
            try readBytesAny(ck, sv_name, slab_dst[voff..][0..info.sv_bytes]);
            off = align16(voff + info.sv_bytes);

            const cb_slot: u8 = if (pair_repack and info.halves == 8 and (info.codebook == 1 or info.codebook == 2))
                @intCast(info.codebook)
            else if (pair_repack and info.halves == 16 and info.codebook == 2)
                3
            else
                0;
            if (cb_slot == 0) {
                nax_ok = false;
            } else if (nax_cb == 0) {
                nax_cb = cb_slot;
            } else if (nax_cb != cb_slot) {
                nax_ok = false;
            }

            spec[3].* = .{
                .trellis = base_addr + toff,
                .su = base_addr + uoff,
                .sv = base_addr + voff,
                .tile_k_stride = if (pair_repack) @as(u64, tile_b * 2) else info.tile_k_stride,
                .tile_n_stride = if (pair_repack) @as(u64, k_tiles * tile_b * 2) else info.tile_n_stride,
                .halves = info.halves,
                .codebook = info.codebook,
                .su_signs = info.su_signs,
                .sv_signs = info.sv_signs,
                .reserved = @intFromBool(pair_repack),
            };
        }
    }

    const desc_bytes = try std.math.mul(usize, c.experts, @sizeOf(ExpertDesc));
    const gb = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, gb);
    @memcpy(gb.contents()[0..desc_bytes], std.mem.sliceAsBytes(dg));

    const ub = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, ub);
    @memcpy(ub.contents()[0..desc_bytes], std.mem.sliceAsBytes(du));

    const db = try device.buffer(desc_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    try ownBuffer(a, owned, db);
    @memcpy(db.contents()[0..desc_bytes], std.mem.sliceAsBytes(dd));

    return .{
        .router = router,
        .shared_gate = shared_gate,
        .shared_g = shared_g,
        .shared_u = shared_u,
        .shared_down = shared_down,
        .shared_affine = shared_affine,
        .slab = slab,
        .gate_desc = gb,
        .up_desc = ub,
        .down_desc = db,
        .nax_cb = if (nax_ok) nax_cb else 0,
    };
}
