//! Metal GPU byte-equality parity test and planted controls for SLC hybrid vs 2D EXL3 expert prefill (1d).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const exl3 = @import("../../../core/exl3_projection.zig");
const prefill_2d = @import("experts_exl3_prefill_2d.zig");
const prefill_slc = @import("experts_exl3_prefill_slc.zig");
const stage_prof = @import("stage_prof.zig");
const u = @import("parity_gpu_util_test.zig");

const HIDDEN: u32 = 2304;
const INTER: u32 = 1152;
const EXPERTS: u32 = 128;
const TOPK: u32 = 8;
const HALVES: u8 = 8;
const POOL: usize = 8;
const GATE_CAP: f32 = 4.0;
const UP_CAP: f32 = 25.0;

const UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };
const SwigluArgs = extern struct { pairs: u32, inter: u32, gate_cap: f32, up_cap: f32 };
const CombineArgs = extern struct { rows: u32, topk: u32, hidden: u32, experts: u32 };

fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

const SynthProj = struct {
    trellis: [POOL]mtl.Buffer,
    suh: mtl.Buffer,
    svh: mtl.Buffer,
    descs: mtl.Buffer,

    fn init(device: mtl.Device, k: u32, n: u32, seed: u64) !SynthProj {
        const width = exl3.format.Width{ .halves = HALVES };
        const words_per_mat: usize = (@as(usize, k) / 16) * (@as(usize, n) / 16) * width.tileWords();
        var trellis: [POOL]mtl.Buffer = undefined;
        var built: usize = 0;
        errdefer for (trellis[0..built]) |b| b.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..POOL) |i| {
            const buf = try u.makeShared(device, words_per_mat * 2);
            for (buf.slice(i16, words_per_mat)) |*w| w.* = rng.int(i16);
            trellis[i] = buf;
            built += 1;
        }
        const suh = try u.fillBufF16(device, @as(usize, EXPERTS) * k, seed + 101, 0.5);
        errdefer suh.deinit();
        const svh = try u.fillBufF16(device, @as(usize, EXPERTS) * n, seed + 202, 0.5);
        errdefer svh.deinit();
        const descs = try u.makeShared(device, @as(usize, EXPERTS) * @sizeOf(exl3.ExpertDescriptor));
        errdefer descs.deinit();
        const table = descs.slice(exl3.ExpertDescriptor, EXPERTS);
        for (0..EXPERTS) |e| {
            const m = exl3.Matrix{
                .trellis = .{ .buffer = trellis[e % POOL], .offset = 0 },
                .suh = .{ .buffer = suh, .offset = e * @as(usize, k) * 2 },
                .svh = .{ .buffer = svh, .offset = e * @as(usize, n) * 2 },
                .k = k,
                .n = n,
                .width = width,
                .codebook = .mcg,
            };
            table[e] = try exl3.descriptor(m);
        }
        return .{ .trellis = trellis, .suh = suh, .svh = svh, .descs = descs };
    }

    fn deinit(p: *SynthProj) void {
        p.descs.deinit();
        p.svh.deinit();
        p.suh.deinit();
        for (p.trellis) |b| b.deinit();
    }

    fn appendBufs(p: *const SynthProj, dst: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        for (p.trellis) |b| try dst.append(a, b);
        try dst.append(a, p.suh);
        try dst.append(a, p.svh);
    }
};

/// Build a routing table with exact per-expert counts and guaranteed distinct experts per row (all counts <= rows).
fn buildRoutes(gpa: std.mem.Allocator, rows: u32, counts: []const u32) ![]u32 {
    const pairs: usize = @as(usize, rows) * TOPK;
    var sum: usize = 0;
    for (counts) |c| {
        std.debug.assert(c <= rows);
        sum += c;
    }
    std.debug.assert(sum == pairs);
    const ids = try gpa.alloc(u32, pairs);
    var pos: usize = 0;
    for (counts, 0..) |c, e| {
        for (0..c) |_| {
            const row = pos % rows;
            const slot = pos / rows;
            ids[row * TOPK + slot] = @intCast(e);
            pos += 1;
        }
    }
    return ids;
}

/// Counts for rows=1024 (hotThresh=320): experts straddle 320 (321..512 hot; 320, 319, 256, 128, 1..200 cold; 0 empty).
fn countsFor1024() [EXPERTS]u32 {
    var c: [EXPERTS]u32 = @splat(0);
    const fixed = [_]u32{ 512, 480, 450, 400, 384, 350, 333, 322, 321, 321, 320, 319, 257, 256, 255, 129, 128, 127, 65, 64, 63, 17, 7, 1 };
    var rem: u32 = 1024 * TOPK;
    for (fixed, 0..) |v, i| {
        c[i] = v;
        rem -= v;
    }
    const span: usize = 96;
    const base = rem / @as(u32, span);
    const extra = rem % @as(u32, span);
    for (0..span) |i| c[fixed.len + i] = base + @as(u32, @intFromBool(i < extra));
    return c;
}

/// Counts for rows=2624 (hotThresh=256): experts straddle 256 and 320 (257..1600 hot; 256, 255, 1..200 cold; 0 empty).
fn countsFor2624() [EXPERTS]u32 {
    var c: [EXPERTS]u32 = @splat(0);
    const fixed = [_]u32{
        1600, 600, 512, 400, 321, 320, 319, 280, 258, 257,
        257,  256, 255, 254, 192, 129, 128, 127, 65,  64,
        63,   17,  7,   1,
    };
    var rem: u32 = 2624 * TOPK;
    for (fixed, 0..) |v, i| {
        c[i] = v;
        rem -= v;
    }
    const span: usize = 96;
    const base = rem / @as(u32, span);
    const extra = rem % @as(u32, span);
    for (0..span) |i| c[fixed.len + i] = base + @as(u32, @intFromBool(i < extra));
    return c;
}

const SlcRig = struct {
    a: std.mem.Allocator,
    proj: exl3.Pipelines,
    gen_2d: prefill_2d.Gen,
    epi: prefill_2d.EpiVec4,
    sio: prefill_2d.SortedIo,
    meta_2d: mtl.Buffer,
    gate_w: SynthProj,
    up_w: SynthProj,
    down_w: SynthProj,
    weight_bufs: []mtl.Buffer,

    fn init(a: std.mem.Allocator, device: mtl.Device, max_pairs: usize) !SlcRig {
        var proj = try exl3.Pipelines.load(device);
        errdefer proj.deinit();
        const p2d_src = try prefill_2d.prefill2dSource(a, 0, src.experts_exl3_units);
        defer a.free(p2d_src);
        var gen_2d = try prefill_2d.loadPrefill2dGen(device, p2d_src);
        errdefer {
            gen_2d.compact.deinit();
            gen_2d.pair.n64.deinit();
            gen_2d.pair.n32.deinit();
        }
        const epi_src = try prefill_2d.epiVec4Source(a, src.experts_exl3_units);
        defer a.free(epi_src);
        var epi = try prefill_2d.loadEpiVec4(device, epi_src);
        errdefer epi.deinit();
        var sio = try prefill_2d.SortedIo.load(device, max_pairs);
        errdefer sio.deinit();
        const meta_2d = try u.makeShared(device, prefill_2d.meta_words * 4);
        errdefer meta_2d.deinit();
        var gate_w = try SynthProj.init(device, HIDDEN, INTER, 0x1d01);
        errdefer gate_w.deinit();
        var up_w = try SynthProj.init(device, HIDDEN, INTER, 0x1d02);
        errdefer up_w.deinit();
        var down_w = try SynthProj.init(device, INTER, HIDDEN, 0x1d03);
        errdefer down_w.deinit();
        var wlist: std.ArrayList(mtl.Buffer) = .empty;
        errdefer wlist.deinit(a);
        try gate_w.appendBufs(&wlist, a);
        try up_w.appendBufs(&wlist, a);
        try down_w.appendBufs(&wlist, a);
        return .{
            .a = a,
            .proj = proj,
            .gen_2d = gen_2d,
            .epi = epi,
            .sio = sio,
            .meta_2d = meta_2d,
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .weight_bufs = try wlist.toOwnedSlice(a),
        };
    }

    fn deinit(r: *SlcRig) void {
        r.a.free(r.weight_bufs);
        r.down_w.deinit();
        r.up_w.deinit();
        r.gate_w.deinit();
        r.meta_2d.deinit();
        r.sio.deinit();
        r.epi.deinit();
        r.gen_2d.compact.deinit();
        r.gen_2d.pair.n64.deinit();
        r.gen_2d.pair.n32.deinit();
        r.proj.deinit();
    }
};

fn runSlcVs2d(
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    rig: *const SlcRig,
    slc: *const prefill_slc.PrefillSlc,
    rows: u32,
    counts_host: []const u32,
    plan_overlap: bool,
) !bool {
    const pairs: u32 = rows * TOPK;
    const cap: u32 = rows;
    const r: usize = rows;
    const p: usize = pairs;

    const ids_host = try buildRoutes(a, rows, counts_host);
    defer a.free(ids_host);
    const ids_buf = try u.uploadSlice(device, u32, ids_host);
    defer ids_buf.deinit();
    const weights_buf = try u.fillBufF32(device, p, 0x1d10 + rows, 0.5);
    defer weights_buf.deinit();
    const rot_g = try u.fillBufF16(device, r * HIDDEN, 0x1d11 + rows, 0.35);
    defer rot_g.deinit();
    const rot_u = try u.fillBufF16(device, r * HIDDEN, 0x1d12 + rows, 0.35);
    defer rot_u.deinit();

    const groups_bytes = (@as(usize, EXPERTS) + @as(usize, EXPERTS) * cap) * 4;
    const groups_buf = try u.makePrivate(device, groups_bytes);
    defer groups_buf.deinit();
    const counts_v = exl3.View{ .buffer = groups_buf, .offset = 0 };
    const members_v = exl3.View{ .buffer = groups_buf, .offset = @as(usize, EXPERTS) * 4 };

    // Scratch layout matches experts_exl3_load.zig so planes0..3 and planes4 mirror production.
    const planes0: usize = 0;
    const planes1: usize = align16(p * INTER * 2);
    const planes2: usize = planes1 + align16(p * INTER * 2);
    const planes3: usize = planes2 + align16(p * INTER * 2);
    const planes4: usize = planes3 + align16(p * HIDDEN * 2);
    const exl3_need = @max(
        (try exl3.scratchBytes(HIDDEN, INTER, p)) + p * INTER * 4,
        try exl3.scratchBytes(INTER, HIDDEN, p),
    );
    const scratch = try u.makePrivate(device, planes4 + align16(exl3_need));
    defer scratch.deinit();
    try std.testing.expect(prefill_slc.canRun(HIDDEN, INTER, EXPERTS, TOPK, rows, planes3 - planes0));

    const out_2d = try u.makeShared(device, r * HIDDEN * 2);
    defer out_2d.deinit();
    const out_slc = try u.makeShared(device, r * HIDDEN * 2);
    defer out_slc.deinit();

    // 1. Group, compact, invert, and optionally overlap SLC planner.
    const cb_grp = queue.commandBuffer();
    const e_grp = cb_grp.compute(.concurrent);
    const hook: ?prefill_2d.SortedIo.SlcPlan = if (plan_overlap) .{
        .pipeline = slc.plan,
        .meta = slc.meta,
        .args = prefill_slc.planArgsWords(EXPERTS, INTER, HIDDEN, rows),
    } else null;
    rig.sio.encodeGroupSortedCompactSlc(
        e_grp,
        .{ .buf = ids_buf },
        .{ .buf = counts_v.buffer, .off = counts_v.offset },
        .{ .buf = members_v.buffer, .off = members_v.offset },
        rig.meta_2d,
        pairs,
        EXPERTS,
        cap,
        INTER / prefill_2d.gu_tile_width,
        HIDDEN / prefill_2d.down_tile_width,
        prefill_2d.tile_shift,
        hook,
    );
    e_grp.end();
    try u.commitAndWait(cb_grp);

    // 2. Reference 2D sorted-IO path (gate/up M=128 N=64 -> swiglu_rot -> down M=128 N=32 -> combine_sorted).
    const sums_g_off = planes4 + align16(p * HIDDEN * 2);
    const sums_u_off = sums_g_off + p * INTER * 4;
    const sums_d_off = planes4 + align16(p * INTER * 2);
    const work_off = @as(usize, prefill_2d.work_word) * 4;
    const cb_2d = queue.commandBuffer();
    const e_2d = cb_2d.compute(.concurrent);
    for (rig.weight_bufs) |wb| e_2d.useResource(wb, mtl.ResourceUsage.read);

    e_2d.setPipeline(rig.gen_2d.pair.n64);
    e_2d.setBuffer(rot_g, 0, 0);
    e_2d.setBuffer(rig.proj.lut, 0, 1);
    e_2d.setBuffer(rig.gate_w.descs, 0, 2);
    e_2d.setBuffer(counts_v.buffer, counts_v.offset, 3);
    e_2d.setBuffer(members_v.buffer, members_v.offset, 4);
    e_2d.setBuffer(rig.meta_2d, work_off, 5);
    e_2d.setBuffer(scratch, sums_g_off, 6);
    e_2d.setValue(UnitsArgs{ .k = HIDDEN, .n = INTER, .cap = cap, .experts = EXPERTS | (TOPK << 16) }, 7);
    e_2d.dispatchIndirect(rig.meta_2d, @as(usize, prefill_2d.gu_arg_word) * 4, mtl.Size.of(prefill_2d.gu_kernel_threads, 1, 1));

    e_2d.setBuffer(rot_u, 0, 0);
    e_2d.setBuffer(rig.up_w.descs, 0, 2);
    e_2d.setBuffer(scratch, sums_u_off, 6);
    e_2d.dispatchIndirect(rig.meta_2d, @as(usize, prefill_2d.gu_arg_word) * 4, mtl.Size.of(prefill_2d.gu_kernel_threads, 1, 1));
    e_2d.barrier();

    e_2d.setPipeline(rig.epi.swiglu_f32);
    e_2d.setBuffer(scratch, sums_g_off, 0);
    e_2d.setBuffer(scratch, sums_u_off, 1);
    e_2d.setBuffer(rig.gate_w.descs, 0, 2);
    e_2d.setBuffer(rig.up_w.descs, 0, 3);
    e_2d.setBuffer(rig.down_w.descs, 0, 4);
    e_2d.setBuffer(counts_v.buffer, counts_v.offset, 5);
    e_2d.setBuffer(rig.meta_2d, work_off, 6);
    e_2d.setBuffer(scratch, planes4, 7);
    e_2d.setValue(SwigluArgs{ .pairs = pairs, .inter = INTER, .gate_cap = GATE_CAP, .up_cap = UP_CAP }, 8);
    e_2d.dispatchIndirect(rig.meta_2d, @as(usize, prefill_2d.swiglu_arg_word) * 4, mtl.Size.of(prefill_2d.swiglu_threads, 1, 1));
    e_2d.barrier();

    e_2d.setPipeline(rig.gen_2d.pair.n32);
    e_2d.setBuffer(scratch, planes4, 0);
    e_2d.setBuffer(rig.proj.lut, 0, 1);
    e_2d.setBuffer(rig.down_w.descs, 0, 2);
    e_2d.setBuffer(counts_v.buffer, counts_v.offset, 3);
    e_2d.setBuffer(members_v.buffer, members_v.offset, 4);
    e_2d.setBuffer(rig.meta_2d, work_off, 5);
    e_2d.setBuffer(scratch, sums_d_off, 6);
    e_2d.setValue(UnitsArgs{ .k = INTER, .n = HIDDEN, .cap = cap, .experts = EXPERTS | (prefill_2d.x_sorted_div << 16) }, 7);
    e_2d.dispatchIndirect(rig.meta_2d, @as(usize, prefill_2d.down_arg_word) * 4, mtl.Size.of(prefill_2d.down_kernel_threads, 1, 1));
    e_2d.barrier();

    e_2d.setPipeline(rig.epi.combine_sorted_f32);
    e_2d.setBuffer(scratch, sums_d_off, 0);
    e_2d.setBuffer(rig.down_w.descs, 0, 1);
    e_2d.setBuffer(ids_buf, 0, 2);
    e_2d.setBuffer(weights_buf, 0, 3);
    e_2d.setBuffer(out_2d, 0, 4);
    e_2d.setValue(CombineArgs{ .rows = rows, .topk = TOPK, .hidden = HIDDEN, .experts = EXPERTS }, 5);
    e_2d.setBuffer(rig.sio.inv_pos, 0, 6);
    e_2d.dispatchGroups(mtl.Size.of(HIDDEN / 128, (rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
    e_2d.end();
    try u.commitAndWait(cb_2d);

    // 3. SLC hybrid path via production prefill_slc.encode.
    const cb_slc = queue.commandBuffer();
    const e_slc = cb_slc.compute(.concurrent);
    for (rig.weight_bufs) |wb| e_slc.useResource(wb, mtl.ResourceUsage.read);
    var st = stage_prof.Stages{ .queue = queue, .split = false, .cb = cb_slc, .e = e_slc };
    const ctx = prefill_slc.EncodeCtx{
        .scratch = scratch,
        .planes0 = planes0,
        .planes3 = planes3,
        .planes4 = planes4,
        .rot_g = .{ .buffer = rot_g },
        .rot_u = .{ .buffer = rot_u },
        .lut = rig.proj.lut,
        .desc_g = .{ .buffer = rig.gate_w.descs },
        .desc_u = .{ .buffer = rig.up_w.descs },
        .desc_d = .{ .buffer = rig.down_w.descs },
        .halves_g = HALVES,
        .halves_u = HALVES,
        .halves_d = HALVES,
        .cold_gate = rig.gen_2d.pair.n64,
        .cold_up = rig.gen_2d.pair.n64,
        .cold_swiglu = rig.epi.swiglu_f32,
        .cold_down = rig.gen_2d.pair.n32,
        .counts = counts_v,
        .members = members_v,
        .meta_2d = rig.meta_2d,
        .inv_pos = rig.sio.inv_pos,
        .ids = .{ .buffer = ids_buf },
        .weights = .{ .buffer = weights_buf },
        .out = .{ .buffer = out_slc },
        .rows = rows,
        .cap = cap,
        .topk = TOPK,
        .experts = EXPERTS,
        .hidden = HIDDEN,
        .inter = INTER,
        .gate_cap = GATE_CAP,
        .up_cap = UP_CAP,
        .weight_bufs = rig.weight_bufs,
        .plan_done = plan_overlap,
    };
    try prefill_slc.encode(slc, &st, &ctx);
    st.enc().end();
    try u.commitAndWait(cb_slc);

    return u.bytesEqual(out_2d, out_slc, r * HIDDEN * 2);
}

test "inkling2 exl3 parity 1d: SLC hybrid matches 2D path across 1024 and 2624 rows (320/256 hot thresholds) plus controls" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.testing.allocator;

    var rig = try SlcRig.init(a, device, 2624 * TOPK);
    defer rig.deinit();

    const slc_src = try prefill_slc.slcSource(a, 0, src.experts_exl3_units);
    defer a.free(slc_src);
    var slc = try prefill_slc.PrefillSlc.load(device, slc_src);
    defer slc.deinit();
    const slc_h_src = try prefill_slc.slcSource(a, HALVES, src.experts_exl3_units);
    defer a.free(slc_h_src);
    slc.deq_halves[HALVES] = try prefill_slc.loadDeqHalves(device, slc_h_src);

    try std.testing.expectEqual(@as(u32, 320), prefill_slc.hotThresh(1024));
    try std.testing.expectEqual(@as(u32, 256), prefill_slc.hotThresh(2624));

    const c1024 = countsFor1024();
    const c2624 = countsFor2624();
    try std.testing.expect(try runSlcVs2d(a, device, queue, &rig, &slc, 1024, &c1024, true));
    try std.testing.expect(try runSlcVs2d(a, device, queue, &rig, &slc, 2624, &c2624, false));

    // Planted control 1: corrupt hot-expert down_bf store in SLC path -> proves hot path ran and mismatch is caught.
    const bad_hot_src = try u.replaceOnce(
        a,
        slc_src,
        "*reinterpret_cast<device bfloat4*>(down_bf + ulong(goff + g0 + r) * N_FIX + n0 + 4u * lane) = o;",
        "*reinterpret_cast<device bfloat4*>(down_bf + ulong(goff + g0 + r) * N_FIX + n0 + 4u * lane) = bfloat4(bfloat(0.0f));",
    );
    defer a.free(bad_hot_src);
    var slc_bad_hot = try prefill_slc.PrefillSlc.load(device, bad_hot_src);
    defer slc_bad_hot.deinit();
    try std.testing.expect(!try runSlcVs2d(a, device, queue, &rig, &slc_bad_hot, 1024, &c1024, true));

    // Planted control 2: corrupt cold-expert down_bf store in SLC path -> proves cold path ran and mismatch is caught.
    const bad_cold_src = try u.replaceOnce(
        a,
        slc_src,
        "*reinterpret_cast<device bfloat4*>(down_bf + col_off) = o;",
        "*reinterpret_cast<device bfloat4*>(down_bf + col_off) = bfloat4(bfloat(0.0f));",
    );
    defer a.free(bad_cold_src);
    var slc_bad_cold = try prefill_slc.PrefillSlc.load(device, bad_cold_src);
    defer slc_bad_cold.deinit();
    try std.testing.expect(!try runSlcVs2d(a, device, queue, &rig, &slc_bad_cold, 1024, &c1024, true));
    std.debug.print("PASS inkling2 exl3 parity 1d: SLC hybrid matches 2D at rows=1024(t=320),2624(t=256), hot+cold controls red=true\n", .{});
}
