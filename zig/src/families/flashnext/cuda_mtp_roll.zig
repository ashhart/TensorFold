//! A partial keep: the kept rows replayed over the DeltaNet layers (as a graph), or moved on with pending rows.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const Draft = @import("cuda_mtp_draft.zig").Draft;
const window_graph = @import("cuda_window_graph.zig");
const std = @import("std");

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// Grid X for vectorized uint4 (8 BF16/thread, 2048 BF16/CTA) device-scalar late rollback.
pub fn lateRollDevGridX(widest: usize) u32 {
    return @intCast((widest + 2047) / 2048);
}

const BuiltJobs = struct {
    jobs: parts.RollJobs,
    hash: u64,
};

fn buildRollJobs(o: anytype, seq: *prompt.Seq, d: *Draft) BuiltJobs {
    var t: parts.RollJobs = .{};
    var n: usize = 0;
    const proj_stride = if (d.recover_ssm) gdn.conv_dim else gdn.proj_width;
    for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        const lk = d.keep.layers[layer];
        t.j[n] = .{ .win = seq.conv[n].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(proj_stride), .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim) };
        n += 1;
    }
    t.j[n] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide) };
    n += 1;
    t.n = @intCast(n);
    var h = std.hash.Wyhash.init(0);
    h.update(std.mem.sliceAsBytes(t.j[0..n]));
    return .{ .jobs = t, .hash = h.final() };
}

/// Per-driver lazy runtime for Thor zero-bubble device-argument rollback & control kernels (`thor_head1b.fatbin`).
const DevRuntime = struct {
    const ring_slots: usize = 64;

    mod: cuda.Module,
    late_roll_dev_fn: cuda.Function,
    late_ctl_dev_fn: cuda.Function,
    late_ctl_advance_dev_fn: cuda.Function,
    late_roll_and_ctl_dev_fn: cuda.Function,
    jobs_dev: cuda.DeviceBuffer,
    kept_dev: cuda.DeviceBuffer,
    ctl_dev: cuda.DeviceBuffer,
    jobs_pin: cuda.copy_source.Buffer,
    kept_pin: cuda.copy_source.Buffer,
    ctl_pin: cuda.copy_source.Buffer,
    cached_jobs_hash: u64 = 0,
    has_cached_jobs: bool = false,
    kept_ring_idx: usize = 0,
    ctl_ring_idx: usize = 0,

    const Slot = struct {
        driver: usize = 0,
        probed: bool = false,
        rt: ?DevRuntime = null,
    };

    var mutex: std.atomic.Mutex = .unlocked;
    var slots: [8]Slot = @splat(.{});

    fn lock() void {
        while (!mutex.tryLock()) std.Thread.yield() catch {};
    }

    fn init(d: *const cuda.Driver) ?DevRuntime {
        // Load thor_head1b external fatbin FIRST so host tests with fake drivers safely return null without calling CUDA allocs.
        var mod = cuda.Module.loadExternal(d, "thor_head1b", null) catch return null;
        errdefer mod.unload();
        const late_roll_dev_fn = mod.function("tf_thor_late_roll_dev_k") catch return null;
        const late_ctl_dev_fn = mod.function("tf_thor_late_ctl_dev_k") catch return null;
        const late_ctl_advance_dev_fn = mod.function("tf_thor_late_ctl_advance_dev_k") catch return null;
        const late_roll_and_ctl_dev_fn = mod.function("tf_thor_late_roll_and_ctl_dev_k") catch return null;

        const jobs_bytes = parts.roll_jobs_max * @sizeOf(parts.RollJob);
        var jobs_dev = cuda.DeviceBuffer.alloc(d, jobs_bytes) catch return null;
        errdefer jobs_dev.free();
        var kept_dev = cuda.DeviceBuffer.alloc(d, 64) catch return null;
        errdefer kept_dev.free();
        var ctl_dev = cuda.DeviceBuffer.alloc(d, 64) catch return null;
        errdefer ctl_dev.free();
        var jobs_pin = cuda.copy_source.Buffer.alloc(d, jobs_bytes) catch return null;
        errdefer jobs_pin.free();
        var kept_pin = cuda.copy_source.Buffer.alloc(d, ring_slots * 4) catch return null;
        errdefer kept_pin.free();
        var ctl_pin = cuda.copy_source.Buffer.alloc(d, ring_slots * 4) catch return null;
        errdefer ctl_pin.free();

        return .{
            .mod = mod,
            .late_roll_dev_fn = late_roll_dev_fn,
            .late_ctl_dev_fn = late_ctl_dev_fn,
            .late_ctl_advance_dev_fn = late_ctl_advance_dev_fn,
            .late_roll_and_ctl_dev_fn = late_roll_and_ctl_dev_fn,
            .jobs_dev = jobs_dev,
            .kept_dev = kept_dev,
            .ctl_dev = ctl_dev,
            .jobs_pin = jobs_pin,
            .kept_pin = kept_pin,
            .ctl_pin = ctl_pin,
        };
    }

    fn get(d: *const cuda.Driver) ?*DevRuntime {
        const key = @intFromPtr(d);
        lock();
        defer unlock();
        for (&slots) |*sl| {
            if (sl.probed and sl.driver == key) return if (sl.rt != null) &sl.rt.? else null;
        }
        for (&slots) |*sl| {
            if (!sl.probed) {
                sl.driver = key;
                sl.probed = true;
                sl.rt = init(d);
                return if (sl.rt != null) &sl.rt.? else null;
            }
        }
        return null;
    }

    fn unlock() void {
        mutex.unlock();
    }

    fn ensureJobs(rt: *DevRuntime, st: cuda.Stream, built: *const BuiltJobs) !void {
        if (rt.has_cached_jobs and rt.cached_jobs_hash == built.hash) return;
        const n: usize = @intCast(built.jobs.n);
        const bytes_n = n * @sizeOf(parts.RollJob);
        try rt.jobs_pin.wait();
        @memcpy(rt.jobs_pin.bytes[0..bytes_n], std.mem.sliceAsBytes(built.jobs.j[0..n]));
        try rt.jobs_pin.copyTo(rt.jobs_dev, 0, rt.jobs_pin.bytes[0..bytes_n], st);
        rt.cached_jobs_hash = built.hash;
        rt.has_cached_jobs = true;
    }

    fn stageKept(rt: *DevRuntime, st: cuda.Stream, keep: usize) !void {
        const idx = rt.kept_ring_idx;
        rt.kept_ring_idx = (idx + 1) % ring_slots;
        const vals = rt.kept_pin.slice(c_int);
        vals[idx] = cint(keep);
        try rt.kept_pin.copyTo(rt.kept_dev, 0, std.mem.asBytes(&vals[idx]), st);
    }

    fn stageCtlWord(rt: *DevRuntime, st: cuda.Stream, dst_ctl: u64, word: u32) !void {
        const idx = rt.ctl_ring_idx;
        rt.ctl_ring_idx = (idx + 1) % ring_slots;
        const vals = rt.ctl_pin.slice(u32);
        vals[idx] = word;
        const dst_buf: cuda.DeviceBuffer = .{ .d = st.d, .ptr = dst_ctl, .len = 4, .borrowed = true };
        try rt.ctl_pin.copyTo(dst_buf, 0, std.mem.asBytes(&vals[idx]), st);
    }
};

/// Async pinned-ring stage of RecoverSSM control word (replaces ungraphed cuMemsetD32Async under TF_THOR_ZERO_BUBBLE_GRAPH=1).
/// Returns false when `thor_head1b` runtime is unavailable so caller falls back cleanly to cuMemsetD32Async.
pub fn stageLateCtl(driver: *const cuda.Driver, stream: cuda.Stream, dst_ctl: u64, word: u32) !bool {
    const rt = DevRuntime.get(driver) orelse return false;
    try rt.stageCtlWord(stream, dst_ctl, word);
    return true;
}

/// Graph-safe 1-thread device copy for RecoverSSM control word (`*dst_ctl = *src_ctl_dev`).
pub fn lateCtlDev(driver: *const cuda.Driver, stream: cuda.Stream, dst_ctl: u64, src_ctl_dev: u64) !void {
    const rt = DevRuntime.get(driver) orelse return error.Invalid;
    var a: cuda.Args = .{};
    a.add(dst_ctl);
    a.add(src_ctl_dev);
    try cuda.launch.launch(rt.late_ctl_dev_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, stream, &a);
}

/// Graph-safe 1-thread on-GPU RecoverSSM ring journal advance from device scalar `*kept_n_dev`.
pub fn lateCtlAdvanceDev(driver: *const cuda.Driver, stream: cuda.Stream, dst_ctl: u64, kept_n_dev: u64, late_rows: usize, store_above: u32) !void {
    const rt = DevRuntime.get(driver) orelse return error.Invalid;
    var a: cuda.Args = .{};
    a.add(dst_ctl);
    a.add(kept_n_dev);
    a.add(cint(late_rows));
    a.add(@as(c_int, @intCast(store_above)));
    try cuda.launch.launch(rt.late_ctl_advance_dev_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, stream, &a);
}

/// Graph-safe device-scalar rollback: reads `*kept_n_dev` on GPU (no-op if keep <= 0 || keep >= max_rows).
/// Zero host D2H syncs required; safe to capture inside device-chained verify -> lateRoll_dev -> absorb_dev graphs.
pub fn lateRollDev(o: anytype, seq: *prompt.Seq, d: *Draft, kept_n_dev: u64, max_rows: usize) !void {
    const rt = DevRuntime.get(o.e.driver) orelse return error.Invalid;
    const built = buildRollJobs(o, seq, d);
    try rt.ensureJobs(o.e.stream.*, &built);
    const n: usize = @intCast(built.jobs.n);
    const widest = @max(gdn.conv_dim, wt.wide);
    var a: cuda.Args = .{};
    a.add(rt.jobs_dev.ptr);
    a.add(built.jobs.n);
    a.add(kept_n_dev);
    a.add(cint(max_rows));
    try cuda.launch.launch(rt.late_roll_dev_fn, .{ .grid = .{ .x = lateRollDevGridX(widest), .y = @intCast(n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
}

/// Fused graph-safe device-scalar rollback + RecoverSSM ring journal advance in 1 kernel launch.
pub fn lateRollAndCtlDev(o: anytype, seq: *prompt.Seq, d: *Draft, kept_n_dev: u64, max_rows: usize, store_above: u32) !void {
    const rt = DevRuntime.get(o.e.driver) orelse return error.Invalid;
    const built = buildRollJobs(o, seq, d);
    try rt.ensureJobs(o.e.stream.*, &built);
    const n: usize = @intCast(built.jobs.n);
    const widest = @max(gdn.conv_dim, wt.wide);
    const dst_ctl: u64 = if (d.log) |b| b.ptr else 0;
    var a: cuda.Args = .{};
    a.add(rt.jobs_dev.ptr);
    a.add(built.jobs.n);
    a.add(kept_n_dev);
    a.add(cint(max_rows));
    a.add(dst_ctl);
    a.add(cint(parts.late_rows));
    a.add(@as(c_int, @intCast(store_above)));
    try cuda.launch.launch(rt.late_roll_and_ctl_dev_fn, .{ .grid = .{ .x = lateRollDevGridX(widest), .y = @intCast(n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
}

const LateRollDevPass = struct {
    fn_handle: cuda.Function,
    stream: cuda.Stream,
    jobs_dev: u64,
    n_jobs: c_int,
    kept_dev: u64,
    max_rows: c_int,
    grid_x: u32,

    pub fn run(r: @This()) !void {
        var a: cuda.Args = .{};
        a.add(r.jobs_dev);
        a.add(r.n_jobs);
        a.add(r.kept_dev);
        a.add(r.max_rows);
        try cuda.launch.launch(r.fn_handle, .{ .grid = .{ .x = r.grid_x, .y = @intCast(r.n_jobs) }, .block = .{ .x = 256 } }, r.stream, &a);
    }
};

/// Keep-invariant graphed late rollback: stages 4-byte `keep` via pinned ring, replays 1 cached graph across all keep/window widths.
/// Falls back cleanly to eager `lateRoll` when `thor_head1b.fatbin` is absent.
pub fn lateRollGraphed(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    const rt = DevRuntime.get(o.e.driver) orelse return lateRoll(o, seq, d, keep);
    const st = o.e.stream.*;
    const built = buildRollJobs(o, seq, d);
    try rt.ensureJobs(st, &built);
    try rt.stageKept(st, keep);
    const n: usize = @intCast(built.jobs.n);
    const widest = @max(gdn.conv_dim, wt.wide);
    // d.layout.rows is constant across verify widths; rollback only calls lateRollGraphed when 1 <= keep < d.rows <= d.layout.rows.
    const max_rows = d.layout.rows;
    const pass: LateRollDevPass = .{
        .fn_handle = rt.late_roll_dev_fn,
        .stream = st,
        .jobs_dev = rt.jobs_dev.ptr,
        .n_jobs = built.jobs.n,
        .kept_dev = rt.kept_dev.ptr,
        .max_rows = cint(max_rows),
        .grid_x = lateRollDevGridX(widest),
    };
    if (!window_graph.enabled()) return pass.run();
    const key = window_graph.LateRollKey.init(seq.gen, d.gen, n, max_rows, rt.jobs_dev.ptr, rt.kept_dev.ptr, 0);
    try o.e.graphs.late_roll.run(o.e.gpa, st, key, pass);
}

/// Launches the 30 DeltaNet flush kernels (RecoverSSM or legacy chain_late) reading first/pending from device ctl word.
pub fn flushLateRun(o: anytype, seq: *prompt.Seq, d: *Draft) !void {
    const st = o.e.stream.*;
    var li: usize = 0;
    for (o.e.layers[0..o.e.n_layers], 0..) |*lw, layer| {
        if (!lw.linear) continue;
        defer li += 1;
        const lk = d.keep.layers[layer];
        if (d.recover_ssm) if (o.e.batch_k.gdn_recover) |rec| {
            try rec.flushFmt(st, lk.log, lk.log_ctl, seq.state[li].ptr, seq.gdn_state_fmt);
            continue;
        };
        var a: cuda.Args = .{};
        a.add(@as(u64, 0));
        a.add(lk.log);
        a.add(lk.log_ctl);
        a.add(cint(parts.late_rows));
        a.add(cint(parts.late_rows));
        a.add(seq.state[li].ptr);
        a.add(seq.state[li].ptr);
        a.add(cint(0));
        a.add(@as(u64, 0));
        try cuda.launch.launch(o.e.batch_k.chain_late, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, st, &a);
    }
}

/// Captures all 30 DeltaNet flushLate kernels into 1 CUDA graph replay (ctl word already staged before launch).
pub fn flushLateGraphed(o: anytype, seq: *prompt.Seq, d: *Draft) !void {
    const Pass = struct {
        o: @TypeOf(o),
        seq: *prompt.Seq,
        d: *Draft,
        pub fn run(r: @This()) !void {
            try flushLateRun(r.o, r.seq, r.d);
        }
    };
    const key = window_graph.FlushLateKey.init(seq, d, wt.linear_n);
    try o.e.graphs.flush_late.run(o.e.gpa, o.e.stream.*, key, Pass{ .o = o, .seq = seq, .d = d });
}

/// fn_late_roll: each DeltaNet layer's conv window and the n-gram tail from their saved copies, `keep` rows on.
pub fn lateRoll(o: anytype, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    const built = buildRollJobs(o, seq, d);
    const t = built.jobs;
    const n: usize = @intCast(t.n);
    var a: cuda.Args = .{};
    a.add(t);
    a.add(cint(keep));
    const widest = @max(gdn.conv_dim, wt.wide);
    try cuda.launch.launch(o.e.batch_k.late_roll, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(n) }, .block = .{ .x = 256 } }, o.e.stream.*, &a);
}

/// Batched fn_late_roll across multiple streams in one upload + one launch (fallbacks to single-lane rollback).
pub fn lateRollMany(o: anytype, seqs: []const *prompt.Seq, ds: []const *Draft, keeps: []const usize) !void {
    const e = o.e;
    const k = &e.batch_k;
    const s = if (e.batch_s) |*bs| bs else return error.CannotRewind;
    const lrl = k.late_roll_lanes orelse {
        for (seqs, ds, keeps) |seq, d, kp| try o.rollback(seq, d, kp);
        return;
    };
    const linear_n = wt.linear_n;
    const jobs_per_lane = linear_n + 1;
    if (ds.len == 0) return;
    if (ds.len == 1 or ds.len * jobs_per_lane > parts.dev_roll_max) {
        for (seqs, ds, keeps) |seq, d, kp| try o.rollback(seq, d, kp);
        return;
    }
    for (seqs, ds, keeps) |seq, d, kp| {
        if (kp == 0 or kp > d.rows) return error.CannotRewind;
        if (kp < d.rows and (!d.open or d.log == null)) return error.CannotRewind;
        if (!d.layout.heads.eql(seq.heads)) return error.DraftHeads;
    }
    for (e.layers[0..e.n_layers]) |*lw| if (lw.linear) {
        _ = try k.gdnSet(lw.heads);
        if (!lw.heads.eql(seqs[0].heads)) return error.DraftHeads;
    };
    try s.ready();
    const dev = s.hostLanesDev();
    const jobs: []parts.RollBatchJob = @alignCast(std.mem.bytesAsSlice(parts.RollBatchJob, dev[parts.dev_roll_off .. parts.dev_roll_off + parts.dev_roll_max * @sizeOf(parts.RollBatchJob)]));
    var nj: usize = 0;
    for (seqs, ds, keeps) |seq, d, kp| {
        seq.fed = d.fed0 + kp;
        var hist = d.history;
        for (d.ids[0..kp]) |t| hist = .{ hist[1], t };
        seq.history = hist;
        if (kp == d.rows) {
            d.settle(seq);
            continue;
        }
        var li: usize = 0;
        const proj_stride = if (d.recover_ssm) gdn.conv_dim else gdn.proj_width;
        for (e.layers[0..e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            const lk = d.keep.layers[layer];
            jobs[nj] = .{ .win = seq.conv[li].ptr, .hist = lk.hist, .rows = lk.proj, .stride = @intCast(proj_stride), .taps = @intCast(gdn.taps - 1), .c = @intCast(gdn.conv_dim), .keep = @intCast(kp) };
            nj += 1;
            li += 1;
        }
        jobs[nj] = .{ .win = seq.tail.ptr, .hist = d.saved.ptr + d.layout.tail_at, .rows = d.saved.ptr + d.layout.nrow_at, .stride = @intCast(wt.wide), .taps = @intCast(wt.ple_tail_n), .c = @intCast(wt.wide), .keep = @intCast(kp) };
        nj += 1;
        d.keptLate(kp);
        d.rows = kp;
        d.open = false;
    }
    if (nj == 0) return;
    const dst = s.lanes_dev + parts.dev_roll_off;
    try s.upload(dst, std.mem.sliceAsBytes(jobs[0..nj]));
    try s.uploaded();
    var a: cuda.Args = .{};
    a.add(dst);
    a.add(cint(nj));
    const widest = @max(gdn.conv_dim, wt.wide);
    try cuda.launch.launch(lrl, .{ .grid = .{ .x = @intCast((widest + 255) / 256), .y = @intCast(nj) }, .block = .{ .x = 256 } }, e.stream.*, &a);
}

/// The kept rows replayed on the window's start state (device work alone: a graph holds it).
const Replay = struct {
    e: *prompt.Engine,
    st: cuda.Stream,
    s: *parts.Scratch,
    seq: *prompt.Seq,
    d: *Draft,
    keep: usize,

    pub fn run(r: @This()) !void {
        const k = &r.e.batch_k;
        const rs = r.s;
        try copyAsync(r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.tail_at, wt.ple_tail_n * wt.wide * 2);
        try shift(k, r.st, r.seq.tail.ptr, r.d.saved.ptr + r.d.layout.nrow_at, wt.wide, r.keep, wt.ple_tail_n, wt.wide);
        var li: usize = 0;
        for (r.e.layers[0..r.e.n_layers], 0..) |*lw, layer| {
            if (!lw.linear) continue;
            defer li += 1;
            // the sequence's state is still the window's start (the pass wrote its end state to the spare)
            const lk = r.d.keep.layers[layer];
            const h = lw.heads;
            const g = try k.gdnSet(h);
            try copyAsync(r.st, r.seq.conv[li].ptr, lk.hist, r.d.layout.conv);
            var f: cuda.Args = .{};
            for ([_]u64{ lk.proj, r.seq.conv[li].ptr, lw.cw.ptr, lw.a_log.ptr, lw.dt.ptr, rs.gq, rs.gk, rs.gv, rs.ggb }) |v| f.add(v);
            try cuda.launch.launch(g.front, .{ .grid = .{ .x = @intCast(r.keep), .y = h.nk + h.nv }, .block = .{ .x = 256 } }, r.st, &f);
            var a: cuda.Args = .{};
            for ([_]u64{ rs.gq, rs.gk, rs.gv, rs.ggb, r.seq.state[li].ptr }) |v| a.add(v);
            a.add(cint(r.keep));
            a.add(rs.ys);
            try cuda.launch.launch(g.chain, .{ .grid = .{ .x = h.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, r.st, &a);
            try shift(k, r.st, r.seq.conv[li].ptr, lk.proj, h.projWidth(), r.keep, gdn.taps - 1, h.convDim());
        }
    }
};

/// The replay of `keep` kept rows; its ~146 launches as one graph on each rank, keyed by every buffer they touch.
pub fn replay(e: *prompt.Engine, s: *parts.Scratch, seq: *prompt.Seq, d: *Draft, keep: usize) !void {
    return graphed(e, s, seq, d, keep, Replay{ .e = e, .st = e.stream.*, .s = s, .seq = seq, .d = d, .keep = keep });
}

/// `r` (no collective runs in it) as the engine's rollback graph for these buffers and rows, or eagerly when off.
pub fn graphed(e: anytype, s: *const parts.Scratch, seq: anytype, d: anytype, keep: usize, r: anytype) !void {
    if (!window_graph.enabled()) return r.run();
    const key: window_graph.RollbackKey = .init(seq, d, keep, s);
    try e.graphs.rollback.run(e.gpa, e.stream.*, key, r);
}

fn copyAsync(stream: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    if (n == 0) return;
    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, stream.handle), "cuMemcpyDtoDAsync");
}

fn shift(k: *const parts.Kernels, st: cuda.Stream, win: u64, rows_ptr: u64, stride: usize, n: usize, taps: usize, c: usize) !void {
    var a: cuda.Args = .{};
    a.add(win);
    a.add(rows_ptr);
    a.add(@as(c_longlong, @intCast(stride)));
    a.add(cint(n));
    a.add(cint(taps));
    a.add(cint(c));
    try cuda.launch.launch(k.shift, .{ .grid = .{ .x = @intCast((c + 255) / 256) }, .block = .{ .x = 256 } }, st, &a);
}

test "RollJob ABI matches thor_head1b.cu and lateRollDev grid covers conv_dim and wide" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 40), @sizeOf(parts.RollJob));
    try t.expectEqual(@as(usize, 0), @offsetOf(parts.RollJob, "win"));
    try t.expectEqual(@as(usize, 8), @offsetOf(parts.RollJob, "hist"));
    try t.expectEqual(@as(usize, 16), @offsetOf(parts.RollJob, "rows"));
    try t.expectEqual(@as(usize, 24), @offsetOf(parts.RollJob, "stride"));
    try t.expectEqual(@as(usize, 32), @offsetOf(parts.RollJob, "taps"));
    try t.expectEqual(@as(usize, 36), @offsetOf(parts.RollJob, "c"));
    const widest = @max(gdn.conv_dim, wt.wide);
    const gx = lateRollDevGridX(widest);
    try t.expect(@as(usize, gx) * 2048 >= widest);
    try t.expect((@as(usize, gx) - 1) * 2048 < widest);
}
