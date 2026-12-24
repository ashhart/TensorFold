//! Run-to-run determinism self-tests for NemoChonk CUDA: DSA top-k emission order and the GDP kept-row replay.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");

const Ref = nc.kernels.Ref;

fn bf16(x: f32) u16 {
    return @truncate(@as(u32, @bitCast(x)) >> 16);
}

pub fn run(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    var failed = false;
    // Stride 4608: every row 16-byte aligned (vector loads). Stride 4607: rows 1-3, 5-7, 9 unaligned (scalar loads).
    for ([_]u32{ 4608, 4607 }) |slot_keys| {
        topkRepeat(gpa, d, stream, k, rng, slot_keys, false) catch |e| if (e == error.SelfTestFailed) {
            failed = true;
        } else return e;
    }
    for ([_]u32{ 4608, 4607, 16384, 16383 }) |slot_keys| {
        topkRepeat(gpa, d, stream, k, rng, slot_keys, true) catch |e| if (e == error.SelfTestFailed) {
            failed = true;
        } else return e;
    }
    gdpReplayRepeat(gpa, d, stream, k, rng) catch |e| if (e == error.SelfTestFailed) {
        failed = true;
    } else return e;
    if (failed) return error.SelfTestFailed;
}

/// Host oracle: every key above the k-th largest, then the first keys equal to it by index; indices in ascending order.
fn oracleTopk(gpa: std.mem.Allocator, sr: []const f32, topk: usize, out: []u32) !void {
    const keys = try gpa.alloc(u32, sr.len);
    defer gpa.free(keys);
    for (sr, keys) |v, *kk| {
        const fb: u32 = @bitCast(v);
        kk.* = if (fb & 0x80000000 != 0) ~fb else fb ^ 0x80000000;
    }
    const sorted = try gpa.dupe(u32, keys);
    defer gpa.free(sorted);
    std.mem.sort(u32, sorted, {}, std.sort.desc(u32));
    const kth = sorted[topk - 1];
    var greater: usize = 0;
    for (keys) |kk| greater += @intFromBool(kk > kth);
    var quota = topk - greater;
    var n: usize = 0;
    for (keys, 0..) |kk, j| {
        if (kk > kth or (kk == kth and quota > 0)) {
            if (kk == kth) quota -= 1;
            out[n] = @intCast(j);
            n += 1;
        }
    }
}

/// nc_dsa_ix_topk_fast over heavy-tie score rows: 24 launches give the same bytes, equal to the index-ordered oracle.
fn topkRepeat(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random, slot_keys: u32, use_par: bool) !void {
    var c_ends = if (slot_keys >= 16383)
        [_]u32{ 2049, 8192, 8193, 9001, 10240, 12289, 14335, 16383, 16383, 11111 }
    else
        [_]u32{ 2049, 2051, 2303, 2560, 3000, 4097, 4351, 4608, 4608, 3333 };
    for (&c_ends) |*ce| ce.* = @min(ce.*, slot_keys);
    const rows: u32 = c_ends.len;
    const topk: u32 = 2048;
    const scores = try gpa.alloc(f32, rows * slot_keys);
    defer gpa.free(scores);
    for (0..rows) |r| {
        // Few distinct levels put the threshold inside a large group of equal keys (the partial-tie path).
        const levels: u32 = switch (r % 5) {
            0 => 1,
            1 => 3,
            2 => 2,
            3 => 16,
            else => 100000,
        };
        for (0..slot_keys) |j| {
            const q: f32 = @floatFromInt(rng.uintLessThan(u32, levels));
            scores[r * slot_keys + j] = if (levels == 100000) rng.float(f32) - 0.5 else q * 0.25 - 0.5;
        }
    }
    const mr = try gpa.alloc(nc.kernels.DsaRow, rows);
    defer gpa.free(mr);
    for (mr, c_ends) |*m, ce| m.* = .{ .slot = 0, .pos = ce - 1 };
    var d_sc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scores));
    defer d_sc.free();
    var d_mr = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(mr));
    defer d_mr.free();
    const poison = try gpa.alloc(u32, rows * topk);
    defer gpa.free(poison);
    @memset(poison, 0xFFFFFFFF);
    var d_out = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(poison));
    defer d_out.free();
    const scr_poison = try gpa.alloc(u8, rows * nc.kernels.dsa_topk_par_row_bytes);
    defer gpa.free(scr_poison);
    @memset(scr_poison, 0xAA);
    var d_scr = try cuda.DeviceBuffer.fromHost(d, scr_poison);
    defer d_scr.free();
    const da = nc.kernels.DsaArgs{ .rows = rows, .slot_keys = slot_keys, .topk = topk, .use_sparse = 1, .splits = 1, .qkv_stride = 4736, .has_ix = 1 };

    const first = try gpa.alloc(u32, rows * topk);
    defer gpa.free(first);
    const got = try gpa.alloc(u32, rows * topk);
    defer gpa.free(got);
    const want = try gpa.alloc(u32, topk);
    defer gpa.free(want);
    // The deterministic reference kernel (index-ordered, lowest-index ties): the fast kernel must equal it bit for bit.
    var d_ref = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(poison));
    defer d_ref.free();
    var ref_args = cuda.Args{};
    ref_args.add(d_sc.ptr);
    ref_args.add(d_mr.ptr);
    ref_args.add(d_ref.ptr);
    ref_args.add(da);
    try cuda.launch.launch(k.dsa_ix_topk, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &ref_args);
    const ref = try gpa.alloc(u32, rows * topk);
    defer gpa.free(ref);
    try stream.synchronize();
    try d_ref.download(0, std.mem.sliceAsBytes(ref));
    var runs_differ: u32 = 0;
    var runs_off_ref: u32 = 0;
    var rows_off_oracle: u32 = 0;
    for (0..24) |rep| {
        try d_out.upload(0, std.mem.sliceAsBytes(poison));
        if (use_par) {
            try d_scr.upload(0, scr_poison);
            try k.dsaIxTopkPar(stream, Ref.fromBuf(d_sc), Ref.fromBuf(d_mr), Ref.fromBuf(d_out), Ref.fromBuf(d_scr), da);
        } else {
            try k.dsaIxTopk(stream, Ref.fromBuf(d_sc), Ref.fromBuf(d_mr), Ref.fromBuf(d_out), da);
        }
        try stream.synchronize();
        try d_out.download(0, std.mem.sliceAsBytes(got));
        if (rep == 0) {
            @memcpy(first, got);
            for (0..rows) |r| {
                try oracleTopk(gpa, scores[r * slot_keys ..][0..c_ends[r]], topk, want);
                if (!std.mem.eql(u32, got[r * topk ..][0..topk], want)) rows_off_oracle += 1;
            }
        } else if (!std.mem.eql(u32, got, first)) runs_differ += 1;
        if (!std.mem.eql(u32, got, ref)) runs_off_ref += 1;
    }
    std.debug.print("  DSA {s} top-k, heavy ties, row stride {d} keys (10 rows x 24 runs): runs differing from run 0 = {d}, runs off the reference kernel = {d}, rows off the oracle = {d}\n", .{ if (use_par) "par" else "fast", slot_keys, runs_differ, runs_off_ref, rows_off_oracle });
    if (runs_differ != 0 or runs_off_ref != 0 or rows_off_oracle != 0) return error.SelfTestFailed;
}

const Trial = struct {
    gdp: nc.state.State,
    host_s: []u8,
    host_conv: []u8,
    host_lg: []u8,
    host_lk: []u8,
    host_lu: []u8,
    host_lx: []u8,

    fn fillF32(bytes: []u8, rng: *std.Random, lo: f32, hi: f32) void {
        for (std.mem.bytesAsSlice(f32, bytes)) |*v| v.* = lo + (hi - lo) * rng.float(f32);
    }

    fn fillBf16(bytes: []u8, rng: *std.Random, scale: f32) void {
        for (std.mem.bytesAsSlice(u16, bytes)) |*v| v.* = bf16((rng.float(f32) - 0.5) * scale);
    }

    /// Restores the recurrent state and the log of every slot to the same bytes before a launch.
    fn reset(t: *Trial) !void {
        const g = t.gdp.gdp[0];
        try g.S.upload(0, t.host_s);
        try g.conv.upload(0, t.host_conv);
        try g.log_g.upload(0, t.host_lg);
        try g.log_k.upload(0, t.host_lk);
        try g.log_u.upload(0, t.host_lu);
        try g.log_x.upload(0, t.host_lx);
    }

    /// A hash of everything a replay changes: the state, its conv window and the log.
    fn digest(t: *Trial, gpa: std.mem.Allocator, y: cuda.DeviceBuffer) !u64 {
        const g = t.gdp.gdp[0];
        var h = std.hash.Wyhash.init(0);
        for ([_]cuda.DeviceBuffer{ g.S, g.conv, g.log_g, g.log_k, g.log_u, g.log_x, y }) |b| {
            const bytes = try gpa.alloc(u8, b.len);
            defer gpa.free(bytes);
            try b.download(0, bytes);
            h.update(bytes);
        }
        return h.final();
    }
};

/// Kept-row replay while the main loop rewrites the same log rows: the decode kernel (rows <= 16), then rows > 16.
fn gdpReplayRepeat(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, k: *const nc.kernels.Kernels, rng: *std.Random) !void {
    const nseg: u32 = 64;
    const log_rows: u32 = 24;
    const stride: u32 = 18528;
    var c = nc.config.Config{};
    c.num_gdp = 1;
    c.num_dsa = 0;
    var t = Trial{ .gdp = try nc.state.State.init(gpa, d, c, .{ .slots = nseg, .log_rows = log_rows, .max_ctx = 128 }, false), .host_s = &.{}, .host_conv = &.{}, .host_lg = &.{}, .host_lk = &.{}, .host_lu = &.{}, .host_lx = &.{} };
    defer t.gdp.deinit();
    const g = t.gdp.gdp[0];
    const sizes = [_]usize{ g.S.len, g.conv.len, g.log_g.len, g.log_k.len, g.log_u.len, g.log_x.len };
    const bufs = [_]*[]u8{ &t.host_s, &t.host_conv, &t.host_lg, &t.host_lk, &t.host_lu, &t.host_lx };
    for (bufs, sizes) |p, n| p.* = try gpa.alloc(u8, n);
    defer for (bufs) |p| gpa.free(p.*);
    Trial.fillF32(t.host_s, rng, -0.1, 0.1);
    Trial.fillBf16(t.host_conv, rng, 1.0);
    Trial.fillF32(t.host_lg, rng, 0.5, 1.0);
    Trial.fillF32(t.host_lk, rng, -0.1, 0.1);
    Trial.fillF32(t.host_lu, rng, -0.1, 0.1);
    Trial.fillBf16(t.host_lx, rng, 1.0);

    var failed = false;
    const cases = [_]struct { rows: u32, name: []const u8 }{ .{ .rows = 1, .name = "decode kernel, 1 row" }, .{ .rows = 20, .name = "state kernel, 20 rows" } };
    for (cases) |cs| {
        const total = nseg * cs.rows;
        const qkvg = try gpa.alloc(u16, total * stride);
        defer gpa.free(qkvg);
        for (qkvg) |*v| v.* = bf16((rng.float(f32) - 0.5) * 1.0);
        var d_qkvg = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(qkvg));
        defer d_qkvg.free();
        const gb = try gpa.alloc(f32, total * 24 * 4);
        defer gpa.free(gb);
        for (gb) |*v| v.* = 0.5 + 0.5 * rng.float(f32);
        var d_gb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(gb));
        defer d_gb.free();
        const cw = try gpa.alloc(u16, 9216 * 4);
        defer gpa.free(cw);
        for (cw) |*v| v.* = bf16((rng.float(f32) - 0.5) * 0.5);
        var d_cw = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(cw));
        defer d_cw.free();
        const small = try gpa.alloc(u16, 1536);
        defer gpa.free(small);
        @memset(small, bf16(0.5));
        var d_small = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(small));
        defer d_small.free();
        const gw = nc.kernels.GdpWeights{ .conv_q = d_cw.ptr, .conv_k = d_cw.ptr, .conv_v = d_cw.ptr, .A_log = d_small.ptr, .dt_bias = d_small.ptr, .o_norm = d_small.ptr };
        var d_u = try cuda.DeviceBuffer.alloc(d, total * 1536 * 4);
        defer d_u.free();
        var d_y = try cuda.DeviceBuffer.alloc(d, total * 1536 * 2);
        defer d_y.free();
        // Non-commit segments replay log rows 0 and 1, then rewrite log rows from 0: the shape of a decode window.
        const segs = try gpa.alloc(nc.kernels.GdpSeg, nseg);
        defer gpa.free(segs);
        for (segs, 0..) |*s, i| s.* = .{ .first = @intCast(i * cs.rows), .rows = cs.rows, .kept = 2, .flags = 0, .slot = @intCast(i), .keep_path = 0x10 };
        var d_gseg = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(segs));
        defer d_gseg.free();
        const ga = nc.kernels.GdpArgs{ .log_rows = log_rows, .eps = 1e-5 };

        var first: u64 = 0;
        var differ: u32 = 0;
        const reps: u32 = 40;
        for (0..reps) |rep| {
            try t.reset();
            try d_qkvg.upload(0, std.mem.sliceAsBytes(qkvg)); // the conv kernel rewrites qkvg in place
            if (cs.rows <= 16) {
                try k.gdpDec(stream, Ref.fromBuf(d_qkvg), Ref.fromBuf(d_y), Ref.fromBuf(d_gseg), nseg, t.gdp.gdpState(0, 0), gw, ga);
            } else {
                try k.gdpRound(stream, Ref.fromBuf(d_qkvg), Ref.fromBuf(d_gb), Ref.fromBuf(d_u), Ref.fromBuf(d_small), Ref.fromBuf(d_y), Ref.fromBuf(d_gseg), nseg, total, t.gdp.gdpState(0, 0), gw, ga);
            }
            try stream.synchronize();
            const h = try t.digest(gpa, d_y);
            if (rep == 0) first = h else if (h != first) differ += 1;
        }
        std.debug.print("  GDP kept-row replay, {s} ({d} segments x {d} runs): runs differing from run 0 = {d}\n", .{ cs.name, nseg, reps, differ });
        if (differ != 0) failed = true;
    }
    if (failed) return error.SelfTestFailed;
}
