//! Hy4-flash EXL3 routed MoE loader, sizing, and CUDA dispatch (TP=1/2/4 expert-parallel).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const weights = @import("weights.zig");
const cuda_rows = @import("../rows_cuda.zig");

const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const exl3_experts = cuda.exl3_experts;
const exl3_upload = cuda.exl3_upload;
const exl3_load = core.exl3_load;

pub const chunk_rows: usize = 256;
pub const max_local_experts: usize = 512;

/// Loaded EXL3 routed experts for one MoE layer on this rank (expert range [e_lo, e_lo + local_experts)).
pub const Layer = struct {
    exl3: exl3_experts.Layer,
    e_lo: u32 = 0,
    total_experts: u32 = 0,
};

/// Chunked device scratch for EXL3 routed MoE execution (`rows <= chunk_rows` per chunk).
pub const Scratch = struct {
    buf: DeviceBuffer,
    local_picks: DeviceBuffer, // i32 [cap_rows * topk]
    sc: exl3_experts.Scratch,

    pub fn init(d: *const cuda.Driver, rows: usize, topk: usize, experts: usize, latent: usize, inter: usize) !Scratch {
        const cap_rows: usize = @min(@max(rows, 1), chunk_rows);
        const dummy: exl3_experts.Layer = .{
            .gate = 0,
            .up = 0,
            .down = 0,
            .gate_k2 = 0,
            .up_k2 = 0,
            .down_k2 = 0,
            .suh_g = 0,
            .suh_u = 0,
            .svh_g = 0,
            .svh_u = 0,
            .suh_d = 0,
            .svh_d = 0,
            .experts = @min(experts, max_local_experts),
            .dims = latent,
            .width = inter,
            .codebook = .mul1,
        };
        const bytes = try exl3_experts.fusedBytes(dummy, cap_rows, topk);
        var buf = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer buf.free();
        var lp = try DeviceBuffer.alloc(d, @max(cap_rows * topk * 4, 16));
        errdefer lp.free();
        const sc = try exl3_experts.fusedScratch(buf.ptr, dummy, cap_rows, topk);
        return .{ .buf = buf, .local_picks = lp, .sc = sc };
    }

    pub fn deinit(s: *Scratch) void {
        s.local_picks.free();
        s.buf.free();
        s.* = undefined;
    }
};

fn readProj(
    ck: *core.checkpoint.Checkpoint,
    prefix: []const u8,
    k: usize,
    n: usize,
    cb_out: *?cuda.exl3.Codebook,
) !exl3_upload.Proj {
    var nb: [192]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&nb, "{s}.trellis", .{prefix});
    const tr = try ck.get(t_name);
    if (tr.dtype != .i16 or tr.rank != 3) return error.BadExl3Shape;
    if (tr.dim(0) != k / 16 or tr.dim(1) != n / 16 or tr.dim(2) % 8 != 0) return error.BadExl3Shape;
    const k2 = tr.dim(2) / 8;
    if (k2 < 2 or k2 > 16) return error.BadExl3Shape;

    var cb: cuda.exl3.Codebook = .inst3;
    var found_marker = false;
    for (exl3_load.markers) |m| {
        const mn = try std.fmt.bufPrint(&nb, "{s}.{s}", .{ prefix, m.name });
        if (ck.has(mn)) {
            if (found_marker) return error.BadExl3Shape;
            const mt = try ck.get(mn);
            if (mt.bytes.len != 4 or std.mem.readInt(u32, mt.bytes[0..4], .little) != m.value) return error.BadExl3Shape;
            found_marker = true;
            cb = switch (m.codebook) {
                .inst3 => .inst3,
                .mcg => .mcg,
                .mul1 => .mul1,
            };
        }
    }
    if (k2 % 2 == 1 and cb == .inst3) return error.BadExl3Shape;
    if (cb_out.*) |prev| {
        if (prev != cb) return error.BadExl3Shape;
    } else cb_out.* = cb;

    const suh_name = try std.fmt.bufPrint(&nb, "{s}.suh", .{prefix});
    if (ck.has(suh_name)) {
        const suh = try ck.expect(suh_name, .f16, &.{k});
        const svh = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.svh", .{prefix}), .f16, &.{n});
        return .{ .trellis = tr.bytes, .suh = suh.bytes, .svh = svh.bytes, .k2 = @intCast(k2), .signs = false };
    }
    const su = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.su", .{prefix}), .i16, &.{k / 16});
    const sv = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.sv", .{prefix}), .i16, &.{n / 16});
    return .{ .trellis = tr.bytes, .suh = su.bytes, .svh = sv.bytes, .k2 = @intCast(k2), .signs = true };
}

/// Expert range [e_lo, e_lo + count) for `rank` of `world`.
pub fn rankRange(total: usize, rank: usize, world: usize) !struct { lo: usize, count: usize } {
    if (world == 0 or rank >= world or total == 0 or total % world != 0) return error.TpShape;
    const per = total / world;
    if (per > max_local_experts) return error.BadExl3Shape;
    return .{ .lo = rank * per, .count = per };
}

/// Upload local rank's EXL3 routed experts for `layer` using 64 MiB aligned slabs (avoids GB10 alloc overhead).
pub fn loadLayer(
    w: *weights.Weights,
    ck: *core.checkpoint.Checkpoint,
    layer: usize,
    total_experts: usize,
    inter: usize,
    latent: usize,
    limit: f32,
    at_rank: weights.Rank,
) !Layer {
    if (latent % 128 != 0 or inter % 128 != 0) return error.BadExl3Shape;
    _ = try exl3_experts.plan(latent, inter, true);
    _ = try exl3_experts.plan(inter, latent, false);
    const rg = try rankRange(total_experts, at_rank.rank, at_rank.world);

    const gates = try w.gpa.alloc(exl3_upload.Proj, rg.count);
    defer w.gpa.free(gates);
    const ups = try w.gpa.alloc(exl3_upload.Proj, rg.count);
    defer w.gpa.free(ups);
    const downs = try w.gpa.alloc(exl3_upload.Proj, rg.count);
    defer w.gpa.free(downs);

    var cb: ?cuda.exl3.Codebook = null;
    var pb: [160]u8 = undefined;
    var u_gu: ?u32 = null;
    var u_dn: ?u32 = null;
    var gu_uniform = true;
    var dn_uniform = true;

    for (0..rg.count) |el| {
        const e = rg.lo + el;
        gates[el] = try readProj(ck, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.experts.{d}.gate_proj", .{ layer, e }), latent, inter, &cb);
        ups[el] = try readProj(ck, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.experts.{d}.up_proj", .{ layer, e }), latent, inter, &cb);
        downs[el] = try readProj(ck, try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.experts.{d}.down_proj", .{ layer, e }), inter, latent, &cb);
        if (u_gu) |prev| {
            if (prev != gates[el].k2 or prev != ups[el].k2) gu_uniform = false;
        } else {
            u_gu = gates[el].k2;
            if (ups[el].k2 != gates[el].k2) gu_uniform = false;
        }
        if (u_dn) |prev| {
            if (prev != downs[el].k2) dn_uniform = false;
        } else u_dn = downs[el].k2;
    }

    var uploader: exl3_upload.Uploader = .{
        .d = w.d,
        .gpa = w.gpa,
        .max_buffers = rg.count * 3 + 32,
        .slab = 64 << 20,
    };
    errdefer uploader.deinit();

    var ex = try exl3_upload.layer(&uploader, w.gpa, latent, inter, cb orelse return error.BadExl3Shape, limit, 0, gates, ups, downs);
    if (gu_uniform) ex.uniform_k2_gu = u_gu orelse 0;
    if (dn_uniform) ex.uniform_k2_d = u_dn orelse 0;
    if (gu_uniform and dn_uniform and ex.uniform_k2_gu == ex.uniform_k2_d) ex.uniform_k2 = ex.uniform_k2_gu;

    try w.buffers.appendSlice(w.gpa, uploader.bufs.items);
    w.bytes += uploader.bytes;
    uploader.bufs.clearAndFree(w.gpa);

    return .{
        .exl3 = ex,
        .e_lo = @intCast(rg.lo),
        .total_experts = @intCast(total_experts),
    };
}

/// Fail-closed validation before any GPU launch (returns error with 0 launches on malformed inputs).
pub fn validateCall(l: Layer, sc: Scratch, rows: usize, topk: usize, x: u64, x_stride: usize, pick: u64, ey: u64) !void {
    if (rows == 0 or topk == 0 or topk > 32 or l.exl3.experts == 0 or l.exl3.experts > max_local_experts) return error.BadExl3Shape;
    if (@as(u64, l.e_lo) + l.exl3.experts > l.total_experts) return error.BadExl3Shape;
    if (rows > sc.sc.rows or topk != sc.sc.slots) return error.BadExl3Shape;
    if (x_stride < l.exl3.dims) return error.BadExl3Shape;
    if (x == 0 or pick == 0 or ey == 0 or sc.local_picks.ptr == 0) return error.BadExl3Shape;
    if (l.exl3.gate == 0 or l.exl3.up == 0 or l.exl3.down == 0) return error.BadExl3Shape;
}

/// Run one chunk (`rows <= sc.sc.rows`) of local EXL3 routed experts into FP32 `ey[rows * topk, latent]`.
pub fn forwardChunk(
    exl3x: *const exl3_experts.Experts,
    router: *const cuda.grouped.Router,
    rows_op: *const cuda_rows.Rows,
    s: Stream,
    l: Layer,
    sc: Scratch,
    plan: cuda.grouped.Plan,
    x: u64,
    x_stride: usize,
    pick: u64,
    ey: u64,
    rows: usize,
    topk: usize,
) !void {
    try validateCall(l, sc, rows, topk, x, x_stride, pick, ey);
    const pairs = rows * topk;
    try rows_op.localPicks(s, pick, sc.local_picks.ptr, pairs, l.e_lo, l.exl3.experts);
    try exl3x.runWith(s, l.exl3, x, x_stride, .bf16, sc.local_picks.ptr, 0, rows, 0, sc.sc, ey, .{
        .router = router,
        .plan = plan,
        .tile = 16,
        .reject_invalid = true,
    });
}

test "hy4 EXL3 fail-closed forwardChunk refusal with zero GPU launches" {
    const exl3x: exl3_experts.Experts = undefined;
    const router: cuda.grouped.Router = undefined;
    const rows_op: cuda_rows.Rows = undefined;
    const s: Stream = undefined;
    const plan: cuda.grouped.Plan = .{ .members = 1, .items = 1, .counts = 1, .rank = 1, .hist = 1 };
    const base_l: Layer = .{
        .exl3 = .{
            .gate = 0x100,
            .up = 0x200,
            .down = 0x300,
            .gate_k2 = 0x400,
            .up_k2 = 0x500,
            .down_k2 = 0x600,
            .suh_g = 0x700,
            .suh_u = 0x800,
            .svh_g = 0x900,
            .svh_u = 0xa00,
            .suh_d = 0xb00,
            .svh_d = 0xc00,
            .experts = 256,
            .dims = 1536,
            .width = 1536,
            .codebook = .mul1,
            .limit = 10.0,
        },
        .e_lo = 0,
        .total_experts = 512,
    };
    const base_sc: Scratch = .{
        .buf = undefined,
        .local_picks = .{ .d = undefined, .ptr = 0x2000, .len = 4096 },
        .sc = .{
            .xg = 0x3000,
            .xu = 0x4000,
            .xd = 0x5000,
            .z = 0x6000,
            .y = 0,
            .ids = 0x7000,
            .count = 0x8000,
            .members = 0x9000,
            .rows = 16,
            .slots = 16,
        },
    };
    // Every refusal returns before touching Stream/Driver (zero GPU launches).
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, base_l, base_sc, plan, 1, 1536, 2, 3, 0, 16));
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, base_l, base_sc, plan, 1, 1536, 2, 3, 17, 16));
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, base_l, base_sc, plan, 1, 1536, 2, 3, 1, 8));
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, base_l, base_sc, plan, 1, 1024, 2, 3, 1, 16));
    var bad = base_l;
    bad.e_lo = 300;
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, bad, base_sc, plan, 1, 1536, 2, 3, 1, 16));
    bad = base_l;
    bad.exl3.gate = 0;
    try std.testing.expectError(error.BadExl3Shape, forwardChunk(&exl3x, &router, &rows_op, s, bad, base_sc, plan, 1, 1536, 2, 3, 1, 16));
}
