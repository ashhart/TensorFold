//! Per-expert ModelOpt NVFP4 MoE loader for Flash Next on HIP (packs gate/up with split globals + BF16 shared expert).
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const config = @import("../config.zig");
const model = @import("model.zig");

const Allocator = std.mem.Allocator;
const quant = core.quant;
const Tensor = core.checkpoint.Tensor;

/// Reads a 2D float tensor as FP32 rows, checking expected `(rows, cols)` shape.
fn floatRows(a: Allocator, t: anytype, key: []const u8, want_rows: usize, want_cols: usize) ![]f32 {
    const w = try t.get(key);
    if (!quant.convert.isFloat(w.dtype) or w.rank != 2 or w.shape[0] != want_rows or w.shape[1] != want_cols)
        return error.UnexpectedTensor;
    const wide = try quant.convert.float32(a, w);
    const out = try a.alloc(f32, want_rows * want_cols);
    for (out, 0..) |*o, i| o.* = quant.convert.load(.f32, wide.bytes, i);
    return out;
}

/// Loads router rows `[E + 1, D]` (routed gate + shared gate) in BF16 and widened FP32, matching `core.quant.experts`.
fn loadRouter(a: Allocator, t: anytype, u: quant.Uploader, base: []const u8, experts: usize, hidden: usize) !struct { rows32: u64, rows16: u64 } {
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    const gate = try floatRows(a, t, try std.fmt.bufPrint(&b1, "{s}.mlp.gate.weight", .{base}), experts, hidden);
    const sgate = try floatRows(a, t, try std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert_gate.weight", .{base}), 1, hidden);
    const rows = experts + 1;
    const r16 = try a.alloc(u8, rows * hidden * 2);
    const r32 = try a.alloc(u8, rows * hidden * 4);
    var at: usize = 0;
    for ([_][]f32{ gate, sgate }) |part| for (part) |v| {
        const half = quant.convert.bf16(v);
        std.mem.writeInt(u16, r16[2 * at ..][0..2], half, .little);
        std.mem.writeInt(u32, r32[4 * at ..][0..4], @as(u32, half) << 16, .little);
        at += 1;
    };
    const t16: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ rows, hidden, 1, 1, 1 }, .bytes = r16 };
    const t32: Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ rows, hidden, 1, 1, 1 }, .bytes = r32 };
    return .{ .rows32 = (try u.tensor(t32)).ptr, .rows16 = (try u.tensor(t16)).ptr };
}

/// Loads the BF16 dense shared expert (`gate_up` `[2*SW, D]` + `down` `[D, SW]`) for rank 0.
fn loadShared(a: Allocator, t: anytype, u: quant.Uploader, base: []const u8, sw: usize, d: usize) !hip.moe.Shared {
    if (d % 128 != 0 or sw % 128 != 0) return error.UnsupportedFormat;
    var b1: [256]u8 = undefined;
    var b2: [256]u8 = undefined;
    var b3: [256]u8 = undefined;
    const g = try t.get(try std.fmt.bufPrint(&b1, "{s}.mlp.shared_expert.gate_proj.weight", .{base}));
    const up = try t.get(try std.fmt.bufPrint(&b2, "{s}.mlp.shared_expert.up_proj.weight", .{base}));
    const dn = try t.get(try std.fmt.bufPrint(&b3, "{s}.mlp.shared_expert.down_proj.weight", .{base}));
    for ([_]struct { x: Tensor, n: usize, k: usize }{ .{ .x = g, .n = sw, .k = d }, .{ .x = up, .n = sw, .k = d }, .{ .x = dn, .n = d, .k = sw } }) |item| {
        if (item.x.dtype != .bf16 or item.x.rank != 2 or item.x.shape[0] != item.n or item.x.shape[1] != item.k)
            return error.UnexpectedTensor;
    }
    const gu_bytes = try a.alloc(u8, g.bytes.len + up.bytes.len);
    @memcpy(gu_bytes[0..g.bytes.len], g.bytes);
    @memcpy(gu_bytes[g.bytes.len..], up.bytes);
    const gu_t: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 2 * sw, d, 1, 1, 1 }, .bytes = gu_bytes };
    const gu_proj = try quant.view(try quant.upload(u, .{ .dense = .{ .weight = gu_t } }), false);
    const dn_proj = try quant.view(try quant.upload(u, .{ .dense = .{ .weight = dn } }), false);
    return .{ .gate_up = gu_proj, .down = dn_proj };
}

fn checkNv(h: quant.nvfp4.Host, n: usize, k: usize) error{UnexpectedTensor}!void {
    if (h.weight.rank != 2 or h.weight.shape[0] != n or h.weight.shape[1] != k / 2) return error.UnexpectedTensor;
    if (h.scale.rank != 2 or h.scale.shape[0] != n or h.scale.shape[1] != k / quant.nvfp4.group) return error.UnexpectedTensor;
    if (h.global.len != 1) return error.UnexpectedTensor;
}

/// Loads one layer's per-expert ModelOpt NVFP4 routed stack and BF16 dense shared expert onto `u`.
pub fn routed(a: Allocator, t: anytype, u: quant.Uploader, base: []const u8, c: *const config.Config, rank: ?quant.Rank, act: model.Kind) !model.Routed {
    if (act != .bf16) return error.UnsupportedActivation;
    const world: usize = if (rank) |r| r.world else 1;
    const ridx: usize = if (rank) |r| r.rank else 0;
    if (world == 0 or c.experts % world != 0) return error.UnevenSplit;
    const local_e = c.experts / world;
    const e0 = ridx * local_e;
    const d = c.hidden;
    const w = c.expert_width;
    if (d % 64 != 0 or w % 64 != 0) return error.UnsupportedFormat;

    const rtr = try loadRouter(a, t, u, base, c.experts, d);
    const shared: ?hip.moe.Shared = if (ridx == 0) try loadShared(a, t, u, base, c.shared_width, d) else null;

    const fw_row = try std.math.mul(usize, w, d / 2);
    const fs_row = try std.math.mul(usize, try std.math.mul(usize, w, d / quant.nvfp4.group), 2);
    const dw_row = try std.math.mul(usize, d, w / 2);
    const ds_row = try std.math.mul(usize, try std.math.mul(usize, d, w / quant.nvfp4.group), 2);
    const local2 = try std.math.mul(usize, local_e, 2);
    const fused_w = try a.alloc(u8, try std.math.mul(usize, local2, fw_row));
    const fused_s = try a.alloc(u8, try std.math.mul(usize, local2, fs_row));
    const fused_g = try a.alloc(f32, local2);
    const down_w = try a.alloc(u8, try std.math.mul(usize, local_e, dw_row));
    const down_s = try a.alloc(u8, try std.math.mul(usize, local_e, ds_row));
    const down_g = try a.alloc(f32, local_e);

    var key_buf: [256]u8 = undefined;
    for (0..local_e) |li| {
        const ge = e0 + li;
        const g = try quant.nvfp4.read(a, t, try std.fmt.bufPrint(&key_buf, "{s}.mlp.experts.{d}.gate_proj", .{ base, ge }));
        try checkNv(g, w, d);
        const up = try quant.nvfp4.read(a, t, try std.fmt.bufPrint(&key_buf, "{s}.mlp.experts.{d}.up_proj", .{ base, ge }));
        try checkNv(up, w, d);
        const dn = try quant.nvfp4.read(a, t, try std.fmt.bufPrint(&key_buf, "{s}.mlp.experts.{d}.down_proj", .{ base, ge }));
        try checkNv(dn, d, w);

        const fw_base = li * 2 * fw_row;
        const fs_base = li * 2 * fs_row;
        @memcpy(fused_w[fw_base..][0..fw_row], g.weight.bytes);
        @memcpy(fused_w[fw_base + fw_row ..][0..fw_row], up.weight.bytes);
        @memcpy(fused_s[fs_base..][0..fs_row], g.scale.bytes);
        @memcpy(fused_s[fs_base + fs_row ..][0..fs_row], up.scale.bytes);
        fused_g[li * 2] = g.global[0];
        fused_g[li * 2 + 1] = up.global[0];

        @memcpy(down_w[li * dw_row ..][0..dw_row], dn.weight.bytes);
        @memcpy(down_s[li * ds_row ..][0..ds_row], dn.scale.bytes);
        down_g[li] = dn.global[0];
    }

    const fv = try quant.nvfp4.uploadStack(
        u,
        .{ .dtype = .u8, .rank = 3, .shape = .{ local_e, 2 * w, d / 2, 1, 1 }, .bytes = fused_w },
        .{ .dtype = .bf16, .rank = 3, .shape = .{ local_e, 2 * w, d / quant.nvfp4.group, 1, 1 }, .bytes = fused_s },
        fused_g,
        true,
    );
    const dv = try quant.nvfp4.uploadStack(
        u,
        .{ .dtype = .u8, .rank = 3, .shape = .{ local_e, d, w / 2, 1, 1 }, .bytes = down_w },
        .{ .dtype = .bf16, .rank = 3, .shape = .{ local_e, d, w / quant.nvfp4.group, 1, 1 }, .bytes = down_s },
        down_g,
        false,
    );

    var remap_ptr: u64 = 0;
    if (rank != null) {
        const rm = try a.alloc(i32, c.experts + 1);
        @memset(rm, -1);
        for (0..local_e) |i| rm[e0 + i] = @intCast(i);
        const rt: Tensor = .{ .dtype = .i32, .rank = 1, .shape = .{ c.experts + 1, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(rm) };
        remap_ptr = (try u.tensor(rt)).ptr;
    }

    return .{
        .rows32 = rtr.rows32,
        .rows16 = rtr.rows16,
        .top_k = c.topk,
        .rows = c.experts + 1,
        .remap = remap_ptr,
        .exact = true,
        .experts = .{
            .fused = .{ .n = fv.n, .k = fv.k, .nvfp4 = fv.matrix },
            .down = .{ .n = dv.n, .k = dv.k, .nvfp4 = dv.matrix },
            .count = local_e,
            .width = w,
            .dims = d,
            .shared = shared,
        },
    };
}

test "routed packs per-expert NVFP4 gate/up with split globals, BF16 shared expert, TP remap, and exact planned bytes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const FakeTable = struct {
        map: std.StringHashMapUnmanaged(Tensor) = .empty,
        pub fn get(self: *const @This(), key: []const u8) !Tensor {
            return self.map.get(key) orelse error.MissingTensor;
        }
    };
    const RecUploader = struct {
        next: u64 = 0x1000,
        last_bytes: std.ArrayList([]const u8) = .empty,
        total_bytes: u64 = 0,
        a: Allocator,
        fn put(ctx: *anyopaque, tensor: Tensor) !quant.Buf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.next;
            self.next += 0x10000;
            self.total_bytes += tensor.bytes.len;
            try self.last_bytes.append(self.a, try self.a.dupe(u8, tensor.bytes));
            return .{ .ptr = ptr, .len = tensor.bytes.len, .dtype = tensor.dtype, .rank = tensor.rank, .shape = tensor.shape };
        }
        fn uploader(self: *@This()) quant.Uploader {
            return .{ .ctx = self, .put = put };
        }
    };

    // Unequal D != W to catch transposed or mis-indexed gate/up/down planes.
    const E: usize = 2;
    const D: usize = 128;
    const W: usize = 64;
    const SW: usize = 128;
    var ft: FakeTable = .{};
    const r_gate = try a.alloc(u16, E * D);
    for (r_gate, 0..) |*v, i| v.* = if (i < D) 0x3f80 else 0x4000;
    const s_gate = try a.alloc(u16, D);
    @memset(s_gate, 0x4040);
    try ft.map.put(a, "l0.mlp.gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ E, D, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(r_gate) });
    try ft.map.put(a, "l0.mlp.shared_expert_gate.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ 1, D, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(s_gate) });
    const sh_g = try a.alloc(u16, SW * D);
    @memset(sh_g, 0x3f80);
    const sh_u = try a.alloc(u16, SW * D);
    @memset(sh_u, 0x4000);
    const sh_d = try a.alloc(u16, D * SW);
    @memset(sh_d, 0x4040);
    try ft.map.put(a, "l0.mlp.shared_expert.gate_proj.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ SW, D, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sh_g) });
    try ft.map.put(a, "l0.mlp.shared_expert.up_proj.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ SW, D, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sh_u) });
    try ft.map.put(a, "l0.mlp.shared_expert.down_proj.weight", .{ .dtype = .bf16, .rank = 2, .shape = .{ D, SW, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sh_d) });

    // Distinct per-expert & per-projection code bytes, E4M3 scales, and F32 globals.
    const g_vals = [_]f32{ 0.25, 0.5, 0.75, 1.25, 1.5, 2.0 };
    const s_codes = [_]u8{ 0x30, 0x34, 0x38, 0x3c, 0x40, 0x44 };
    for (0..E) |e| for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |p, pi| {
        const stem = try std.fmt.allocPrint(a, "l0.mlp.experts.{d}.{s}", .{ e, p });
        const n_rows = if (pi == 2) D else W;
        const k_cols = if (pi == 2) W else D;
        const wb = try a.alloc(u8, n_rows * (k_cols / 2));
        @memset(wb, @intCast(0x10 + e * 3 + pi));
        const sb = try a.alloc(u8, n_rows * (k_cols / 16));
        @memset(sb, s_codes[e * 3 + pi]);
        try ft.map.put(a, try std.fmt.allocPrint(a, "{s}.weight", .{stem}), .{ .dtype = .u8, .rank = 2, .shape = .{ n_rows, k_cols / 2, 1, 1, 1 }, .bytes = wb });
        try ft.map.put(a, try std.fmt.allocPrint(a, "{s}.weight_scale", .{stem}), .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n_rows, k_cols / 16, 1, 1, 1 }, .bytes = sb });
        try ft.map.put(a, try std.fmt.allocPrint(a, "{s}.weight_scale_2", .{stem}), .{ .dtype = .f32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.asBytes(&g_vals[e * 3 + pi]) });
    };

    var cfg: config.Config = undefined;
    cfg.experts = E;
    cfg.hidden = D;
    cfg.expert_width = W;
    cfg.shared_width = SW;
    cfg.topk = 1;

    // TP=1 uploads: router32, router16, shared_gu, shared_dn, fused (w, s, g), down (w, s, g).
    var rec: RecUploader = .{ .a = a };
    const r0 = try routed(a, &ft, rec.uploader(), "l0", &cfg, null, .bf16);
    try std.testing.expectEqual(@as(usize, E), r0.experts.count);
    try std.testing.expectEqual(@as(usize, E + 1), r0.rows);
    try std.testing.expect(r0.experts.shared != null and r0.remap == 0);
    try std.testing.expect(r0.experts.fused.nvfp4.?.split_globals and !r0.experts.down.nvfp4.?.split_globals);
    try std.testing.expectEqual(@as(usize, 10), rec.last_bytes.items.len);
    // Router row 2 (shared gate) in BF16 and FP32
    try std.testing.expectEqual(@as(u16, 0x4040), std.mem.readInt(u16, rec.last_bytes.items[1][2 * D * 2 ..][0..2], .little));
    try std.testing.expectEqual(@as(u32, 0x4040_0000), std.mem.readInt(u32, rec.last_bytes.items[0][2 * D * 4 ..][0..4], .little));
    // Shared gate_up boundary: gate (0x3f80) then up (0x4000)
    try std.testing.expectEqual(@as(u16, 0x3f80), std.mem.readInt(u16, rec.last_bytes.items[2][0..2], .little));
    try std.testing.expectEqual(@as(u16, 0x4000), std.mem.readInt(u16, rec.last_bytes.items[2][SW * D * 2 ..][0..2], .little));
    // Fused codes boundary for expert 0 & 1: [gate0(0x10), up0(0x11), gate1(0x13), up1(0x14)]
    const fw_row = W * (D / 2);
    const fw = rec.last_bytes.items[4];
    try std.testing.expectEqual(@as(u8, 0x10), fw[0]);
    try std.testing.expectEqual(@as(u8, 0x10), fw[fw_row - 1]);
    try std.testing.expectEqual(@as(u8, 0x11), fw[fw_row]);
    try std.testing.expectEqual(@as(u8, 0x13), fw[2 * fw_row]);
    try std.testing.expectEqual(@as(u8, 0x14), fw[3 * fw_row]);
    // Fused globals [g0_gate, g0_up, g1_gate, g1_up] and down globals [g0_down, g1_down]
    const want_fg0 = [_]f32{ 0.25, 0.5, 1.25, 1.5 };
    const want_dg0 = [_]f32{ 0.75, 2.0 };
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_fg0), rec.last_bytes.items[6]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_dg0), rec.last_bytes.items[9]);
    // Exact byte match against plan.zig's MoE device accounting for TP=1
    const ex_one: u64 = 2 * (W * D / 2 + W * (D / 16) * 2 + 4) + (D * W / 2 + D * (W / 16) * 2 + 4);
    const want_tp1: u64 = (E + 1) * D * 6 + 3 * SW * D * 2 + E * ex_one;
    try std.testing.expectEqual(want_tp1, rec.total_bytes);

    // Rank 1 of 2: router32, router16, fused (w, s, g), down (w, s, g), remap.
    var rec1: RecUploader = .{ .a = a };
    const r1 = try routed(a, &ft, rec1.uploader(), "l0", &cfg, .{ .rank = 1, .world = 2 }, .bf16);
    try std.testing.expectEqual(@as(usize, 1), r1.experts.count);
    try std.testing.expect(r1.experts.shared == null and r1.remap != 0);
    try std.testing.expectEqual(@as(usize, 9), rec1.last_bytes.items.len);
    try std.testing.expectEqual(@as(u8, 0x13), rec1.last_bytes.items[2][0]);
    try std.testing.expectEqual(@as(u8, 0x14), rec1.last_bytes.items[2][fw_row]);
    const want_fg1 = [_]f32{ 1.25, 1.5 };
    const want_dg1 = [_]f32{2.0};
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_fg1), rec1.last_bytes.items[4]);
    try std.testing.expectEqual(@as(u8, 0x15), rec1.last_bytes.items[5][0]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_dg1), rec1.last_bytes.items[7]);
    const want_rm = [_]i32{ -1, 0, -1 };
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_rm), rec1.last_bytes.items[8]);
    const want_tp2_r1: u64 = (E + 1) * D * 6 + (E + 1) * 4 + (E / 2) * ex_one;
    try std.testing.expectEqual(want_tp2_r1, rec1.total_bytes);
    try std.testing.expectError(error.UnsupportedActivation, routed(a, &ft, rec1.uploader(), "l0", &cfg, null, .f16));
}

test "hip native admission caps NVFP4 experts at 1023 and refuses linear-attention MTP" {
    const native = @import("native.zig");
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var c = try config.parse(a, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    var problem: []const u8 = "";
    // ModelOpt NVFP4 appends a shared-gate router row (E + 1), so 1024 routed experts exceeds the 1024-row kernel cap
    var nv = c;
    nv.quant_format = .modelopt_nvfp4;
    nv.experts = 1024;
    try std.testing.expectError(error.Refused, native.admit(arena.allocator(), a, &nv, "{}", 1, 0, 1, 1 << 40, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "1..1023") != null);
    // Linear-attention MTP passes index.admitHip when its keys exist, then native.admit refuses before head.zig
    var lin = c;
    lin.mtp.kinds[0] = .linear_attention;
    const idx = @embedFile("../fixtures/index.json");
    const extra =
        \\"weight_map":{
        \\"language_model.mtp.layers.0.linear_attn.in_proj_qkv.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.in_proj_z.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.in_proj_b.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.in_proj_a.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.out_proj.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.A_log":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.dt_bias":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.conv1d.weight":"m.safetensors",
        \\"language_model.mtp.layers.0.linear_attn.norm.weight":"m.safetensors",
    ;
    const lin_idx = try std.mem.replaceOwned(u8, a, idx, "\"weight_map\":{", extra);
    defer a.free(lin_idx);
    try std.testing.expectError(error.Refused, native.admit(arena.allocator(), a, &lin, lin_idx, 1, 0, 1, 1 << 40, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "sparse-attention MTP") != null);
}
