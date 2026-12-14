//! Live Apple Silicon Metal GPU parity gate for Loop4-HC v3.0 kernels against strict-FP32 host reference.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
const bf16 = @import("bf16_round");
const B = F.metal_storage.Backend(M);
const Kernels = F.metal_loop4hc.Kernels(M);
const loop_cfg = F.loop4hc_config;
const loop_adp = F.loop4hc_adapter;
const loop_w = F.loop4hc_weights;
const ref = F.loop4hc_reference;

const Stats = struct {
    exact: usize = 0,
    total: usize = 0,
    over_1ulp: usize = 0,
    max_diff: f32 = 0,
    max_ulp: u32 = 0,
    sum_sq_err: f64 = 0,

    fn merge(s: *Stats, got: []const u16, want: []const u16) void {
        for (got, want) |g, w| {
            s.total += 1;
            if (g == w) {
                s.exact += 1;
                continue;
            }
            const gf = bf16.value(g);
            const wf = bf16.value(w);
            const diff = @abs(gf - wf);
            if (diff > s.max_diff) s.max_diff = diff;
            s.sum_sq_err += @as(f64, diff) * @as(f64, diff);
            const ulp: u32 = if (g > w) g - w else w - g;
            if (ulp > s.max_ulp) s.max_ulp = ulp;
            if (ulp > 1 and diff > 1e-4) s.over_1ulp += 1;
        }
    }

    fn rmse(s: Stats) f64 {
        return if (s.total == 0) 0 else @sqrt(s.sum_sq_err / @as(f64, @floatFromInt(s.total)));
    }
};

fn fillDetBf16(buf: []u16, seed: usize, scale: f32) void {
    for (buf, 0..) |*dst, i| {
        const v: i32 = @as(i32, @intCast((i * 37 + seed * 13 + 7) % 29)) - 14;
        dst.* = bf16.bits(@as(f32, @floatFromInt(v)) * scale / 14.0);
    }
}

fn allocDetF32(a: std.mem.Allocator, len: usize, seed: usize, scale: f32) ![]f32 {
    const out = try a.alloc(f32, len);
    for (out, 0..) |*dst, i| {
        const v: i32 = @as(i32, @intCast((i * 41 + seed * 17 + 5) % 31)) - 15;
        dst.* = @as(f32, @floatFromInt(v)) * scale / 15.0;
    }
    return out;
}

fn buildSyntheticRaw(gpa: std.mem.Allocator, adp: loop_cfg.Adapter, zero_gates: bool) !loop_w.HostRaw {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const s = adp.streamDim();
    const m = adp.maxExtraPasses();
    const hq = adp.hc_count * adp.query_dim;
    const g_scale: f32 = if (zero_gates) 0.0 else 0.25;
    const entry: loop_w.RawEntry = .{
        .q_proj = try allocDetF32(a, s * adp.query_dim, 1, 0.2),
        .k_proj = try allocDetF32(a, s * adp.query_dim, 2, 0.2),
        .q_pass_emb = try allocDetF32(a, m * hq, 3, 0.15),
        .q_rem_emb = try allocDetF32(a, m * hq, 4, 0.15),
        .anchor_logit_bias = try allocDetF32(a, adp.hc_count, 5, 1.0),
        .slot_bias = try allocDetF32(a, m * adp.hc_count, 6, 0.3),
        .norm_s_weight = try allocDetF32(a, s, 7, 0.2),
        .norm_a_weight = try allocDetF32(a, s, 8, 0.2),
        .entry_a = try allocDetF32(a, adp.entry_rank * 2 * s, 9, 0.04),
        .entry_b = try allocDetF32(a, s * adp.entry_rank, 10, 0.04),
        .g_open_base = try allocDetF32(a, s, 11, g_scale),
        .g_open_pass = try allocDetF32(a, m * s, 12, g_scale * 0.5),
        .g_open_rem = try allocDetF32(a, m * s, 13, g_scale * 0.5),
        .g_mix_base = try allocDetF32(a, s, 14, g_scale),
        .g_mix_pass = try allocDetF32(a, m * s, 15, g_scale * 0.5),
        .g_mix_rem = try allocDetF32(a, m * s, 16, g_scale * 0.5),
    };
    var mixers: [loop_cfg.mixer_count]loop_w.RawMixer = undefined;
    for (&mixers, 0..) |*mx, idx| {
        const base = 20 + idx * 16;
        mx.* = .{
            .q_proj = try allocDetF32(a, s * adp.query_dim, base + 1, 0.2),
            .k_proj = try allocDetF32(a, s * adp.query_dim, base + 2, 0.2),
            .q_pass_emb = try allocDetF32(a, m * hq, base + 3, 0.15),
            .q_rem_emb = try allocDetF32(a, m * hq, base + 4, 0.15),
            .self_logit_bias = try allocDetF32(a, adp.hc_count, base + 5, 1.0),
            .slot_bias = try allocDetF32(a, m * adp.hc_count, base + 6, 0.3),
            .norm_weight = try allocDetF32(a, s, base + 7, 0.2),
            .mix_a = try allocDetF32(a, adp.mixer_rank * s, base + 8, 0.04),
            .mix_b = try allocDetF32(a, s * adp.mixer_rank, base + 9, 0.04),
            .g_state_base = try allocDetF32(a, s, base + 10, g_scale),
            .g_state_pass = try allocDetF32(a, m * s, base + 11, g_scale * 0.5),
            .g_state_rem = try allocDetF32(a, m * s, base + 12, g_scale * 0.5),
            .gamma_base = try allocDetF32(a, s, base + 13, g_scale),
            .gamma_pass = try allocDetF32(a, m * s, base + 14, g_scale * 0.5),
            .gamma_rem = try allocDetF32(a, m * s, base + 15, g_scale * 0.5),
        };
    }
    return .{ .arena = arena, .entry = entry, .mixers = mixers, .precision = .fp32, .digest = @splat(0) };
}

fn rawEntryToRef(e: loop_w.RawEntry) ref.EntryWeights {
    return .{
        .q_proj = e.q_proj,
        .k_proj = e.k_proj,
        .q_pass_emb = e.q_pass_emb,
        .q_rem_emb = e.q_rem_emb,
        .anchor_logit_bias = e.anchor_logit_bias,
        .slot_bias = e.slot_bias,
        .norm_s_weight = e.norm_s_weight,
        .norm_a_weight = e.norm_a_weight,
        .entry_a = e.entry_a,
        .entry_b = e.entry_b,
        .g_open_base = e.g_open_base,
        .g_open_pass = e.g_open_pass,
        .g_open_rem = e.g_open_rem,
        .g_mix_base = e.g_mix_base,
        .g_mix_pass = e.g_mix_pass,
        .g_mix_rem = e.g_mix_rem,
    };
}

fn rawMixerToRef(m: loop_w.RawMixer) ref.MixerWeights {
    return .{
        .q_proj = m.q_proj,
        .k_proj = m.k_proj,
        .q_pass_emb = m.q_pass_emb,
        .q_rem_emb = m.q_rem_emb,
        .self_logit_bias = m.self_logit_bias,
        .slot_bias = m.slot_bias,
        .norm_weight = m.norm_weight,
        .mix_a = m.mix_a,
        .mix_b = m.mix_b,
        .g_state_base = m.g_state_base,
        .g_state_pass = m.g_state_pass,
        .g_state_rem = m.g_state_rem,
        .gamma_base = m.gamma_base,
        .gamma_pass = m.gamma_pass,
        .gamma_rem = m.gamma_rem,
    };
}

fn readBf16(buf: M.Buffer, dst: []u16) void {
    @memcpy(std.mem.sliceAsBytes(dst), buf.contents()[0 .. dst.len * 2]);
}

fn viewOf(buf: M.Buffer) Kernels.View {
    return .{ .buffer = buf, .offset = 0, .len = buf.length() };
}

fn runSuite(
    a: std.mem.Allocator,
    b: *B,
    k: *const Kernels,
    adp: loop_cfg.Adapter,
    raw: *const loop_w.HostRaw,
    label: []const u8,
    rows: usize,
    num_passes: usize,
    expect_bit_exact: bool,
) !void {
    const s = adp.streamDim();
    const extra = num_passes - 1;
    var dw = try loop_w.DeviceWeights(B).fromRaw(a, b, adp, num_passes, raw);
    defer {
        b.drain() catch {};
        dw.deinitDrained(b);
    }

    const total_bf16 = rows * s;
    const h_base = try a.alloc(u16, total_bf16);
    defer a.free(h_base);
    fillDetBf16(h_base, 101, 1.2);
    if (expect_bit_exact) h_base[0] = 0x8000;

    var h_prevs: [3][]u16 = undefined;
    for (0..3) |i| {
        h_prevs[i] = try a.alloc(u16, total_bf16);
        fillDetBf16(h_prevs[i], 110 + i, 0.9 + @as(f32, @floatFromInt(i)) * 0.25);
    }
    defer for (h_prevs) |buf| a.free(buf);

    const d_base = try b.upload(std.mem.sliceAsBytes(h_base));
    defer b.release(d_base);
    var d_prevs: [3]M.Buffer = undefined;
    for (0..3) |i| d_prevs[i] = try b.upload(std.mem.sliceAsBytes(h_prevs[i]));
    defer for (d_prevs) |buf| b.release(buf);
    const d_out = try b.allocate(total_bf16 * 2);
    defer b.release(d_out);

    const d_tilde = try b.allocate(total_bf16 * 4);
    defer b.release(d_tilde);
    const d_cat = try b.allocate(total_bf16 * 2 * 4);
    defer b.release(d_cat);
    const d_rms = try b.allocate(rows * adp.hc_count * 4);
    defer b.release(d_rms);
    const d_mid = try b.allocate(rows * @max(adp.entry_rank, adp.mixer_rank) * 4);
    defer b.release(d_mid);
    const scratch: Kernels.ScratchViews = .{
        .tilde = viewOf(d_tilde),
        .cat = viewOf(d_cat),
        .base_rms = viewOf(d_rms),
        .mid = viewOf(d_mid),
    };

    const got = try a.alloc(u16, total_bf16);
    defer a.free(got);
    const want = try a.alloc(u16, total_bf16);
    defer a.free(want);

    const entry_dims: ref.Dims = .{
        .hc_count = adp.hc_count,
        .hidden = adp.hidden_size,
        .rank = adp.entry_rank,
        .query_dim = adp.query_dim,
        .max_extra_passes = adp.maxExtraPasses(),
    };
    const mixer_dims: ref.Dims = .{
        .hc_count = adp.hc_count,
        .hidden = adp.hidden_size,
        .rank = adp.mixer_rank,
        .query_dim = adp.query_dim,
        .max_extra_passes = adp.maxExtraPasses(),
    };

    var entry_stats: Stats = .{};
    for (0..extra) |p_idx| {
        const rem_idx = (num_passes - 1) - (p_idx + 1);
        var pviews: [3]Kernels.View = undefined;
        for (0..p_idx + 1) |i| pviews[i] = viewOf(d_prevs[i]);
        try b.commands.?.begin();
        try k.encodeWorkspaceEntry(try b.commands.?.encoder(), adp, rows, dw.buffer, dw.layout, p_idx, viewOf(d_base), pviews[0 .. p_idx + 1], scratch, viewOf(d_out));
        try b.commands.?.submit();
        try b.drain();
        readBf16(d_out, got);

        for (0..rows) |r| {
            var rprev: [3][]const u16 = undefined;
            for (0..p_idx + 1) |i| rprev[i] = h_prevs[i][r * s ..][0..s];
            try ref.workspaceEntry(a, entry_dims, rawEntryToRef(raw.entry), h_base[r * s ..][0..s], rprev[0 .. p_idx + 1], p_idx, rem_idx, adp.rms_eps, want[r * s ..][0..s]);
        }
        entry_stats.merge(got, want);
    }

    var mixer_stats: Stats = .{};
    for (0..loop_cfg.mixer_count) |m_idx| {
        for (0..extra) |p_idx| {
            const rem_idx = (num_passes - 1) - (p_idx + 1);
            var pviews: [3]Kernels.View = undefined;
            for (0..p_idx + 1) |i| pviews[i] = viewOf(d_prevs[i]);
            try b.commands.?.begin();
            try k.encodeCrossPassMixer(try b.commands.?.encoder(), adp, rows, dw.buffer, dw.layout, m_idx, p_idx, viewOf(d_base), pviews[0 .. p_idx + 1], scratch, viewOf(d_out));
            try b.commands.?.submit();
            try b.drain();
            readBf16(d_out, got);

            for (0..rows) |r| {
                var rprev: [3][]const u16 = undefined;
                for (0..p_idx + 1) |i| rprev[i] = h_prevs[i][r * s ..][0..s];
                try ref.crossPassMixer(a, mixer_dims, rawMixerToRef(raw.mixers[m_idx]), h_base[r * s ..][0..s], rprev[0 .. p_idx + 1], p_idx, rem_idx, adp.rms_eps, want[r * s ..][0..s]);
            }
            mixer_stats.merge(got, want);
        }
    }

    var cd0_stats: Stats = .{};
    var cd15_stats: Stats = .{};
    for ([_]struct { omega: f32, stats: *Stats }{ .{ .omega = 0.0, .stats = &cd0_stats }, .{ .omega = 0.15, .stats = &cd15_stats } }) |cd| {
        try b.commands.?.begin();
        try k.encodeCdHidden(try b.commands.?.encoder(), rows, adp.hc_count, adp.hidden_size, cd.omega, adp.rms_eps, viewOf(d_base), viewOf(d_prevs[0]), viewOf(d_out));
        try b.commands.?.submit();
        try b.drain();
        readBf16(d_out, got);
        for (0..rows) |r| {
            try ref.loopCdHidden(a, adp.hc_count, adp.hidden_size, h_base[r * s ..][0..s], h_prevs[0][r * s ..][0..s], cd.omega, adp.rms_eps, want[r * s ..][0..s]);
        }
        cd.stats.merge(got, want);
    }

    std.debug.print(
        "LOOP4HC_METAL {s} T={d} rows={d} slab={d}B | entry={d}/{d} rmse={e:.2} max_diff={e:.3} over1={d} | mixer={d}/{d} rmse={e:.2} max_diff={e:.3} over1={d} | cd0={d}/{d} | cd015={d}/{d} rmse={e:.2} max_diff={e:.3} over1={d}\n",
        .{
            label,
            num_passes,
            rows,
            dw.layout.bytes,
            entry_stats.exact,
            entry_stats.total,
            entry_stats.rmse(),
            entry_stats.max_diff,
            entry_stats.over_1ulp,
            mixer_stats.exact,
            mixer_stats.total,
            mixer_stats.rmse(),
            mixer_stats.max_diff,
            mixer_stats.over_1ulp,
            cd0_stats.exact,
            cd0_stats.total,
            cd15_stats.exact,
            cd15_stats.total,
            cd15_stats.rmse(),
            cd15_stats.max_diff,
            cd15_stats.over_1ulp,
        },
    );

    if (cd0_stats.exact != cd0_stats.total) return error.Loop4HcCdZeroNotExact;
    if (expect_bit_exact and (entry_stats.exact != entry_stats.total or mixer_stats.exact != mixer_stats.total)) {
        return error.Loop4HcZeroGateNotExact;
    }
    if (entry_stats.over_1ulp != 0 or mixer_stats.over_1ulp != 0 or cd15_stats.over_1ulp != 0) {
        return error.Loop4HcMetalParityExceeded;
    }
    if (entry_stats.rmse() > 5e-4 or mixer_stats.rmse() > 5e-4 or cd15_stats.rmse() > 5e-4) {
        return error.Loop4HcMetalParityExceeded;
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var sidecar: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--sidecar") and i + 1 < args.len) {
            sidecar = args[i + 1];
            i += 1;
        }
    }

    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = try M.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var commands = M.CommandSession.init(a, queue);
    var commands_closed = false;
    defer if (!commands_closed) commands.deinit() catch {};
    var b: B = .{ .device = device, .queue = queue, .commands = &commands };
    var k = try Kernels.load(device);
    defer k.deinit();

    const adp: loop_cfg.Adapter = .{};
    if (sidecar) |path| {
        var raw = try loop_w.loadRaw(a, init.io, path, adp);
        defer raw.deinit();
        const hex = std.fmt.bytesToHex(raw.digest, .lower);
        std.debug.print("LOOP4HC_SIDECAR path={s} precision={t} sha256={s}\n", .{ path, raw.precision, hex });
        const want_hex = if (raw.precision == .fp32) loop_adp.fp32_sha256 else loop_adp.bf16_sha256;
        if (!std.mem.eql(u8, &hex, want_hex)) return error.Loop4HcSidecarDigestMismatch;
        for ([_]usize{ 3, 4 }) |t_passes| {
            for ([_]usize{ 1, 4 }) |rows| {
                try runSuite(a, &b, &k, adp, &raw, if (raw.precision == .fp32) "real-fp32" else "real-bf16", rows, t_passes, false);
            }
        }
    } else {
        var syn = try buildSyntheticRaw(a, adp, false);
        defer syn.deinit();
        for ([_]usize{ 1, 4 }) |rows| {
            try runSuite(a, &b, &k, adp, &syn, "synthetic", rows, 4, false);
        }
        var zero = try buildSyntheticRaw(a, adp, true);
        defer zero.deinit();
        for ([_]usize{ 1, 4 }) |rows| {
            try runSuite(a, &b, &k, adp, &zero, "zero-gate", rows, 4, true);
        }
    }
    try commands.deinit();
    commands_closed = true;
}
