//! Exact routed NemoChonk FITQ 2.0 MoE projections: GPU encoder -> code-9 decode, bit-exact vs Kulisch.
const std = @import("std");
const metal = @import("metal");
const nc = @import("nc_fitq2");
const common = @import("metal_nemochonk_fitq2_common.zig");
const mref = @import("metal_nemochonk_fitq2_moe_ref.zig");
const ref = @import("metal_nemochonk_fitq2_ref.zig");
const rig_ = @import("rig.zig");

const kex = nc.kex;
const kf = nc.kf;
const Desc = @import("tensorfold").fitq2_moe_metal.ExpertDesc;

const Meta = extern struct { e_cut: i32, s4_flag: u32, sum_x: i64, fb: u32, pad: u32 };

fn fillDesc(buf: metal.Buffer, mf: *const mref.MoeFixture, w_guard: usize, s_guard: usize, gu: bool) void {
    const d = buf.slice(Desc, @intCast(mf.experts));
    for (0..mf.experts) |i| {
        d[i] = .{
            .w_off = w_guard + (if (gu) mf.gu_w_off[i] else mf.dn_w_off[i]),
            .s_off = s_guard + (if (gu) mf.gu_s_off[i] else mf.dn_s_off[i]),
            .sin_off = if (gu) 0 else s_guard + mf.dn_sin_off[i],
            .sout_off = s_guard + (if (gu) mf.gu_sout_off[i] else mf.dn_sout_off[i]),
            .slab_idx = 0,
        };
    }
}

fn runOne(a: std.mem.Allocator, shared: *common.Shared, rows_in: u32, topk_in: u32, gu: bool) !bool {
    const latent: u32 = 256;
    const inter: u32 = 512;
    const experts: u32 = 4;
    const rows: usize = @intCast(rows_in);
    const topk: usize = @intCast(topk_in);
    const pairs = rows * topk;
    const n: usize = if (gu) inter else latent;
    const k: usize = if (gu) latent else inter;
    var mf = try mref.makeMoe(a, experts, latent, inter, 9, if (gu) 0x600D else 0xD00D);
    defer mf.deinit();
    var rig = rig_.Rig{ .a = a, .device = shared.device, .queue = shared.queue };
    defer rig.deinit();
    const h_x = try a.alloc(u16, rows * k);
    defer a.free(h_x);
    var st: u32 = 0x1234567;
    for (h_x) |*v| {
        const r = ref.randNext(&st);
        v.* = ref.bf16OfF32(@as(f32, @floatFromInt(@as(i32, @intCast(r % 17)) - 8)) * 0.125);
    }
    const h_tids = try a.alloc(u32, pairs);
    defer a.free(h_tids);
    for (0..pairs) |i| h_tids[i] = @intCast(i % experts);
    const x_ref = try rig.input(std.mem.sliceAsBytes(h_x));
    const tids_ref = try rig.input(std.mem.sliceAsBytes(h_tids));
    const w_ref = try rig.input(mf.w_slab);
    const s_ref = try rig.input(mf.s_slab);
    const sign_ref = try rig.input(if (gu) mf.shared_sign else &.{});
    const desc = try shared.device.buffer(@as(usize, experts) * @sizeOf(Desc), metal.ResourceOptions.shared);
    defer desc.deinit();
    fillDesc(desc, &mf, w_ref.off, s_ref.off, gu);
    const mw: kf.MoeW = .{
        .w_slab0 = w_ref.buf,
        .w_slab1 = w_ref.buf,
        .s_slab = s_ref.buf,
        .gu_descs = desc,
        .dn_descs = desc,
        .shared_gu_sign_in = common.ref(sign_ref),
        .inter = inter,
        .latent = latent,
        .experts = experts,
        .code = 9,
    };
    const y_ref = try rig.output(pairs * n * 4);
    const es = try common.exactScratch(&rig);
    const pass = rig.begin();
    shared.exact.prepDense(pass.e, common.ref(x_ref), if (gu) common.ref(sign_ref) else null, rows_in, @intCast(k), @intCast(k), 0.0, 5, true, es);
    const aa = kex.ExactArgs{ .m = @intCast(pairs), .n = @intCast(n), .k = @intCast(k), .code = 9, .slices = 5, .split_k = 1, .dst_stride = @intCast(n), .col_off = 0, .src_stride = @intCast(k), .top_k = @intCast(topk), .num_experts = experts, .flags = 8 | 16, .out_f32 = 1 };
    const e = pass.e;
    const tids_f = common.ref(tids_ref);
    e.setPipeline(shared.exact.moe_dec_fq3p5);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(desc, 0, 3);
    e.setBuffer(tids_f.buf, tids_f.off, 4);
    e.setBuffer(es.xi.buf, es.xi.off, 5);
    e.setBuffer(es.xlo.buf, es.xlo.off, 6);
    e.setBuffer(es.xhi.buf, es.xhi.off, 7);
    e.setBuffer(es.meta.buf, es.meta.off, 8);
    e.setBuffer(y_ref.buf, y_ref.off, 9);
    e.setBuffer(es.partial.buf, es.partial.off, 10);
    e.setValue(aa, 11);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 12);
    e.setBuffer(es.xmid.buf, es.xmid.off, 13);
    e.dispatchGroups(metal.Size.of((n + 63) / 64, 1, pairs), metal.Size.of(64, 1, 1));
    try rig.finish(pass);
    const meta_bytes = es.meta.buf.contents()[es.meta.off..][0 .. rows * @sizeOf(Meta)];
    for (0..rows) |r| {
        const m: *const Meta = @ptrCast(@alignCast(meta_bytes[r * @sizeOf(Meta) ..][0..@sizeOf(Meta)]));
        if (m.fb != 0 or m.pad != 0) {
            std.debug.print("FAIL nemochonk fitq2 exact moe: peel/fallback row in controlled fixture\n", .{});
            return false;
        }
    }
    const x_rot = try a.alloc(f32, rows * k);
    defer a.free(x_rot);
    ref.rotateInput(h_x, if (gu) mf.shared_sign else null, rows, k, 0.0, x_rot);
    const got_bytes = rig.bytes(y_ref, pairs * n * 4);
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, got_bytes));
    const want = try a.alloc(f32, n);
    defer a.free(want);
    const fixture = if (gu) mf.gu else mf.dn;
    for (0..pairs) |pair| {
        const row = pair / topk;
        const eidx: usize = @intCast(h_tids[pair]);
        ref.exactDenseProjection(&fixture[eidx], x_rot[row * k ..][0..k], 1, want);
        for (0..n) |col| {
            if (ref.f32Bits(got[pair * n + col]) != ref.f32Bits(want[col])) {
                std.debug.print("FAIL nemochonk fitq2 exact moe {s} pair={d} col={d}\n", .{ if (gu) "GU" else "DN", pair, col });
                return false;
            }
        }
    }
    return true;
}

pub fn run(a: std.mem.Allocator, shared: *common.Shared, only: ?[]const u8) !usize {
    if (only) |needle| if (std.mem.indexOf(u8, needle, "nemochonk fitq2") == null) return 0;
    if (!shared.hasTensor()) return 0;
    var bad: usize = 0;
    for ([_]u32{ 1, 4 }) |rows| {
        if (!try runOne(a, shared, rows, 2, true)) bad += 1;
        if (!try runOne(a, shared, rows, 2, false)) bad += 1;
    }
    if (bad == 0) std.debug.print("PASS nemochonk fitq2 exact routed MoE code 9: GU and DN bridge projections bit-exact for M=1 and M=4\n", .{});
    return bad;
}
