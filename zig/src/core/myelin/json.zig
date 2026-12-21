//! JSON and SSE telemetry rendering for TensorFold Myelin HTTP endpoints.
const std = @import("std");
const pol = @import("policy.zig");
const st_mod = @import("state.zig");
const bench = @import("bench.zig");
const codegen = @import("codegen.zig");
const open = @import("open_kernels.zig");
const Allocator = std.mem.Allocator;

/// Renders full JSON telemetry for GET /v1/myelin/status.
pub fn renderStatusJson(st: *st_mod.State, a: Allocator) ![]u8 {
    return renderStatusJsonWithOpen(st, &.{}, a);
}

/// Renders full JSON telemetry including registered Open Non-Matmul Kernels, Witness, Journal, Profile, and Receipts.
pub fn renderStatusJsonWithOpen(st: *st_mod.State, open_targets: []const open.OpenTarget, a: Allocator) ![]u8 {
    st.mutex.lockUncancelable(st.io);
    defer st.mutex.unlock(st.io);
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    var evolved_n: u32 = 0;
    var proven_n: u32 = 0;
    var total_explored: u64 = 0;
    var total_space: u64 = 0;
    var weighted_base: f64 = 0;
    var weighted_active: f64 = 0;
    var peak_gbs: f64 = 0;
    var summary_shapes: usize = st.shape_count;
    if (st.shape_count > 0) {
        for (st.shapes[0..st.shape_count]) |s| {
            if (s.promotions > 0) evolved_n += 1;
            if (s.stage >= 4) proven_n += 1;
            total_explored += s.visited.count;
            total_space += @max(s.space_size, s.visited.count);
            if (s.baseline_us > 0 and s.active_us > 0) {
                const weight: f64 = @floatFromInt(@max(s.calls, 1));
                weighted_base += s.baseline_us * weight;
                weighted_active += s.active_us * weight;
                const gbs = @as(f64, @floatFromInt(s.weight_bytes)) / (s.active_us * 1e3);
                if (gbs > peak_gbs) peak_gbs = gbs;
            }
        }
    } else if (open_targets.len > 0) {
        summary_shapes = open_targets.len;
        for (open_targets) |t| {
            const is_evolved = t.active_pipe != null;
            if (is_evolved) evolved_n += 1;
            if (is_evolved and t.witness_calls.load(.monotonic) > 0) proven_n += 1;
            if (t.baseline_us > 0 and t.active_us > 0) {
                const weight: f64 = @floatFromInt(@max(t.calls.load(.monotonic), 1));
                weighted_base += t.baseline_us * weight;
                weighted_active += t.active_us * weight;
            }
        }
    }
    const overall_gain = if (weighted_base > 0) (weighted_base - weighted_active) / weighted_base * 100.0 else 0;
    try o.print("{{\"enabled\":true,\"mode\":\"{s}\",\"continuous\":{},\"paused\":{},\"uptime_ms\":{d},\"activity\":", .{
        @tagName(st.currentMode()),
        st.continuous.load(.acquire),
        st.paused.load(.acquire),
        @max(0, st_mod.nowMs(st.io) - st.started_ms),
    });
    try pol.writeJsonString(o, st.activity_buf[0..st.activity_len]);
    try o.writeAll(",\"chip\":");
    try pol.writeJsonString(o, st.policy.chip());
    try o.print(",\"live\":{{\"shape_id\":{d},\"origin\":\"{s}\",\"dna\":", .{ st.live_shape_id, @tagName(st.live_origin) });
    try pol.writeJsonString(o, st.live_dna_buf[0..st.live_dna_len]);
    try o.writeAll("},\"model\":");
    try pol.writeJsonString(o, st.policy.model());
    try o.print(",\"chip_gbs\":{d:.1},\"chip_tflops\":{d:.1},\"peak_gbs\":{d:.1},\"allow_sk\":{},\"cache_hits\":{d},\"commit_every\":{d},\"commit_baseline\":{d},\"commit_gain_pct\":{d:.2}", .{
        st.policy.chip_gbs,
        st.policy.chip_tflops,
        peak_gbs,
        st.policy.allow_sk,
        st.policy.cache_hits,
        st.policy.commit_every,
        st.policy.commit_baseline,
        st.policy.commit_gain_pct,
    });
    try o.print(",\"summary\":{{\"shapes\":{d},\"evolved\":{d},\"proven\":{d},\"max_gen\":{d},\"explored\":{d},\"space_total\":{d},\"compiled\":{d},\"promoted\":{d},\"rejected\":{d},\"transfers\":{d},\"breeds\":{d},\"forage_wins\":{d},\"exact_checks\":{d},\"exact_passes\":{d},\"overall_gain_pct\":{d:.2},\"baseline_decode_tps\":{d:.2},\"latest_decode_tps\":{d:.2},\"peak_decode_tps\":{d:.2},\"baseline_prefill_tps\":{d:.1},\"latest_prefill_tps\":{d:.1},\"peak_prefill_tps\":{d:.1}}}", .{
        summary_shapes,
        evolved_n,
        proven_n,
        st.max_generation,
        total_explored,
        total_space,
        st.total_compiled,
        st.total_promoted,
        st.total_rejected,
        st.total_transfers,
        st.total_breeds,
        st.total_forage_wins,
        st.total_exact_checks,
        st.total_exact_passes,
        overall_gain,
        st.baseline_decode_tps,
        st.latest_decode_tps,
        st.peak_decode_tps,
        st.baseline_prefill_tps,
        st.latest_prefill_tps,
        st.peak_prefill_tps,
    });
    try o.writeAll(",\"shapes\":[");
    for (st.shapes[0..st.shape_count], 0..) |s, i| {
        if (i > 0) try o.writeByte(',');
        var dbuf: [48]u8 = undefined;
        var bbuf: [48]u8 = undefined;
        const achieved_gbs = if (s.active_us > 0) @as(f64, @floatFromInt(s.weight_bytes)) / (s.active_us * 1e3) else 0;
        const bw_pct = if (st.policy.chip_gbs > 0) @min(100.0, achieved_gbs / st.policy.chip_gbs * 100.0) else 0;
        const rows_f: f64 = @floatFromInt(@max(if (s.bench_rows > 0) s.bench_rows else s.last_rows, 1));
        const flops: f64 = 2.0 * rows_f * @as(f64, @floatFromInt(s.key.n)) * @as(f64, @floatFromInt(s.key.k));
        const total_bytes: f64 = @as(f64, @floatFromInt(s.weight_bytes)) + 2.0 * rows_f * @as(f64, @floatFromInt(s.key.k + s.key.n));
        const ai = if (total_bytes > 0) flops / total_bytes else 0;
        const base_gflops = if (s.baseline_us > 0) flops / (s.baseline_us * 1e3) else 0;
        const active_gflops = if (s.active_us > 0) flops / (s.active_us * 1e3) else 0;
        try o.print("{{\"id\":{d},\"role\":", .{s.id});
        try pol.writeJsonString(o, s.role());
        try o.print(",\"phase\":\"{s}\",\"n\":{d},\"k\":{d},\"bits\":{d},\"group\":{d},\"sk\":{d},\"external_sums\":{},\"calls\":{d},\"last_rows\":{d},\"peak_rows\":{d},\"checked_rows\":{d},\"served_blocks\":{d},\"weight_mb\":{d:.2},\"state\":\"{s}\",\"stage\":{d},\"gen\":{d},\"explored\":{d},\"space\":{d},\"tested\":{d},\"promotions\":{d},\"bit_exact\":{}", .{
            @tagName(s.key.phase),
            s.key.n,
            s.key.k,
            s.key.bits,
            s.key.group,
            s.active_genome.effectiveSk(s.key),
            s.key.external_sums,
            s.calls,
            s.last_rows,
            s.peak_rows,
            s.checked_rows,
            s.served_blocks,
            @as(f64, @floatFromInt(s.weight_bytes)) / 1e6,
            @tagName(s.state),
            s.stage,
            s.generation,
            s.visited.count,
            @max(s.space_size, s.visited.count),
            s.candidates_tested,
            s.promotions,
            s.bit_exact,
        });
        try o.print(",\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"roofline_us\":{d:.2},\"achieved_gbs\":{d:.1},\"bw_pct\":{d:.1},\"ai\":{d:.2},\"base_gflops\":{d:.1},\"active_gflops\":{d:.1},\"base_occ\":{d},\"active_occ\":{d},\"base_tgem\":{d},\"active_tgem\":{d},\"gain_pct\":{d:.2},\"compile_ms\":{d:.1},\"has_source\":{},\"custom\":{},\"witness_calls\":{d},\"witness_proven\":{},\"journal_depth\":{d},\"tx_id\":{d},\"code_sha256\":\"{s}\",\"baseline_dna\":", .{
            s.baseline_us,
            s.active_us,
            s.roofline_us,
            achieved_gbs,
            bw_pct,
            ai,
            base_gflops,
            active_gflops,
            s.base_max_threads,
            s.active_max_threads,
            s.base_tgem_bytes,
            s.active_tgem_bytes,
            s.gain_pct,
            s.compile_ms_last,
            true,
            s.custom,
            s.witness_calls,
            (s.promotions > 0 or s.custom) and s.witness_calls > 0,
            s.journal_depth,
            s.tx_id,
            s.code_sha256,
        });
        try pol.writeJsonString(o, s.baseline_genome.formatDna(&bbuf));
        try o.writeAll(",\"active_dna\":");
        const active_dna = if (s.custom and s.custom_label_len > 0) s.customLabel() else s.active_genome.formatDna(&dbuf);
        try pol.writeJsonString(o, active_dna);
        try o.writeByte('}');
    }
    try o.writeAll("],\"open_kernels\":");
    try open.writeOpenTargetsJson(o, open_targets);
    try o.writeAll(",\"model_profile\":");
    try st.model_profile.writeJson(o);
    try o.print(",\"receipts\":{{\"verified\":{},\"total_tx\":{d},\"retained\":{d},\"head_hash\":\"{s}\"}}", .{
        st.ledger.verifyChain(),
        st.ledger.next_tx_id - 1,
        st.ledger.count,
        st.ledger.head_hash,
    });
    try o.print(",\"hive\":{{\"mode\":\"{s}\",\"effective_mode\":\"{s}\",\"interval_minutes\":{d},\"last_revision\":{d},\"zero_logs\":{}}}", .{
        st.hive.mode.name(),
        st.hive.effective_mode.name(),
        st.hive.interval_minutes,
        st.hive.last_revision,
        st.hive.zero_logs,
    });
    try o.writeAll(",\"speed\":[");
    const sp_start = if (st.speed_count < st_mod.max_speed_points) 0 else st.speed_head;
    for (0..st.speed_count) |k| {
        if (k > 0) try o.writeByte(',');
        const pt = st.speed[(sp_start + k) % st_mod.max_speed_points];
        try o.print("{{\"ts\":{d},\"decode_tps\":{d:.2},\"prefill_tps\":{d:.1},\"evolved\":{d},\"mode\":\"{s}\"}}", .{
            pt.ts_ms,
            pt.decode_tps,
            pt.prefill_tps,
            pt.evolved_shapes,
            @tagName(pt.mode),
        });
    }
    try o.writeAll("],\"prefill_speed\":[");
    const pf_start = if (st.prefill_count < st_mod.max_prefill_points) 0 else st.prefill_head;
    for (0..st.prefill_count) |k| {
        if (k > 0) try o.writeByte(',');
        const pt = st.prefill_speed[(pf_start + k) % st_mod.max_prefill_points];
        try o.print("{{\"ts\":{d},\"prefill_tps\":{d:.1},\"evolved\":{d},\"mode\":\"{s}\"}}", .{
            pt.ts_ms,
            pt.prefill_tps,
            pt.evolved_shapes,
            @tagName(pt.mode),
        });
    }
    try o.writeAll("],\"events\":[");
    const ev_start = if (st.event_count < st_mod.max_events) 0 else st.event_head;
    for (0..st.event_count) |k| {
        if (k > 0) try o.writeByte(',');
        const ev = st.events[(ev_start + k) % st_mod.max_events];
        try writeEventJson(o, &ev);
    }
    try o.writeAll("]}");
    return w.toOwnedSlice();
}

pub fn copySourceJson(st: *st_mod.State, a: Allocator, shape_id: u32) !?[]u8 {
    st.mutex.lockUncancelable(st.io);
    defer st.mutex.unlock(st.io);
    for (st.shapes[0..st.shape_count]) |s| {
        if (s.id != shape_id) continue;
        var w: std.Io.Writer.Allocating = .init(a);
        errdefer w.deinit();
        const o = &w.writer;
        var dbuf: [48]u8 = undefined;
        var bbuf: [48]u8 = undefined;
        try o.print("{{\"id\":{d},\"target_kind\":\"matmul\",\"role\":", .{s.id});
        try pol.writeJsonString(o, s.role());
        try o.writeAll(",\"phase\":\"");
        try o.writeAll(@tagName(s.key.phase));
        try o.writeAll("\",\"dna\":");
        const active_dna = if (s.custom and s.custom_label_len > 0) s.customLabel() else s.active_genome.formatDna(&dbuf);
        try pol.writeJsonString(o, active_dna);
        try o.writeAll(",\"baseline_dna\":");
        try pol.writeJsonString(o, s.baseline_genome.formatDna(&bbuf));
        try o.print(",\"baseline_us\":{d:.2},\"active_us\":{d:.2},\"base_occ\":{d},\"active_occ\":{d},\"base_tgem\":{d},\"active_tgem\":{d},\"gen\":{d},\"bit_exact\":{},\"gain_pct\":{d:.2},\"custom\":{},\"witness_calls\":{d},\"journal_depth\":{d},\"tx_id\":{d},\"code_sha256\":\"{s}\",\"row_mult\":{d},\"tile_mult\":{d},\"sg_m\":{d},\"compact_m1\":{},\"inline_sums\":{},\"lineage\":[", .{
            s.baseline_us,
            s.active_us,
            s.base_max_threads,
            s.active_max_threads,
            s.base_tgem_bytes,
            s.active_tgem_bytes,
            s.generation,
            s.bit_exact,
            s.gain_pct,
            s.custom,
            s.witness_calls,
            s.journal_depth,
            s.tx_id,
            s.code_sha256,
            s.active_genome.rowBlocks(),
            s.active_genome.tn,
            s.active_genome.sg_m,
            s.active_genome.compact_m1,
            s.active_genome.inline_sums,
        });
        for (s.lineage[0..s.lineage_len], 0..) |step, li| {
            if (li > 0) try o.writeByte(',');
            var lbuf: [48]u8 = undefined;
            try o.print("{{\"gen\":{d},\"origin\":\"{s}\",\"us\":{d:.2},\"gain_pct\":{d:.2},\"donor_id\":{d},\"dna\":", .{ step.gen, @tagName(step.origin), step.us, step.gain_pct, step.donor_id });
            try pol.writeJsonString(o, step.genome.formatDna(&lbuf));
            try o.writeByte('}');
        }
        try o.writeAll("],\"source\":");
        if (s.active_source) |src| {
            try pol.writeJsonString(o, src);
        } else {
            var ranges: [2][2]usize = undefined;
            const layout = bench.layoutFor(s.key, s.active_genome, &ranges);
            const gen_src = codegen.emitRegKernel(a, layout, s.active_genome) catch null;
            defer if (gen_src) |g| a.free(g);
            try pol.writeJsonString(o, gen_src orelse "// Static baseline tf_lane_reg\n");
        }
        try o.writeByte('}');
        return try w.toOwnedSlice();
    }
    return null;
}

pub fn renderEventsSse(st: *st_mod.State, a: Allocator, after_seq: u64, last_seq: *u64) Allocator.Error![]u8 {
    var buf: [32]st_mod.Event = undefined;
    const n = st.eventsSince(after_seq, &buf);
    if (n == 0) return a.alloc(u8, 0);
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    for (buf[0..n]) |ev| {
        o.writeAll("event: myelin\ndata: ") catch return error.OutOfMemory;
        writeEventJson(o, &ev) catch return error.OutOfMemory;
        o.writeAll("\n\n") catch return error.OutOfMemory;
        if (ev.seq > last_seq.*) last_seq.* = ev.seq;
    }
    return w.toOwnedSlice();
}

pub fn writeEventJson(o: anytype, ev: *const st_mod.Event) !void {
    try o.print("{{\"seq\":{d},\"ts\":{d},\"kind\":\"{s}\",\"shape_id\":{d},\"donor_id\":{d},\"label\":", .{
        ev.seq,
        ev.ts_ms,
        @tagName(ev.kind),
        ev.shape_id,
        ev.donor_id,
    });
    try pol.writeJsonString(o, ev.label());
    try o.writeAll(",\"dna\":");
    try pol.writeJsonString(o, ev.dna());
    try o.print(",\"compile_ms\":{d:.1},\"baseline_us\":{d:.2},\"candidate_us\":{d:.2},\"gain_pct\":{d:.2},\"bit_exact\":{},\"message\":", .{
        ev.compile_ms,
        ev.baseline_us,
        ev.candidate_us,
        ev.gain_pct,
        ev.bit_exact,
    });
    try pol.writeJsonString(o, ev.msg());
    try o.writeByte('}');
}
