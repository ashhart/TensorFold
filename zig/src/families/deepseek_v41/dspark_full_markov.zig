//! Opt-in full-vocab CUDA DSpark Markov chain (TF_DSV41_DRAFT_FULL_MARKOV=1), bit-exact to chainFull/Metal.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const fwd = @import("forward.zig");
const dspark = @import("draft/dspark.zig");
const partition = @import("partition.zig");
const grow_device = @import("grow_device.zig");
const ph = @import("phases.zig");

/// Partial blocks launched per TP shard for dsv41_ds_markov_top1_part.
pub const gpu_parts: usize = 256;
pub const none_id: i32 = -1;

pub const Top1 = struct {
    val: f32 = -std.math.inf(f32),
    id: i32 = none_id,
};

fn invalidLegacyBlank(raw: ?[]const u8) bool {
    return raw != null and raw.?.len != 0 and std.mem.trim(u8, raw.?, " \t\r\n").len == 0;
}

/// TF_DSV41_DRAFT_FULL_MARKOV: 1 = full-vocabulary Markov chain before selection; unset / 0 = default shortlist.
pub fn fromEnv() !bool {
    if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_DRAFT_FULL_MARKOV"))) {
        return error.BadDraftFullMarkov;
    }
    return @import("sys").environment.read(bool, "TF_DSV41_DRAFT_FULL_MARKOV", false) catch
        return error.BadDraftFullMarkov;
}

/// Order-preserving IEEE-754 float key matching Metal markov.metal:tf_mk_fkey and ds_markov_full.cuh:fkey.
pub fn floatKey(v: f32) u32 {
    var u: u32 = @bitCast(v);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0;
    if (u == 0x8000_0000) u = 0;
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

/// Strict total order: higher value wins, ties go to lower global token id, none_id always loses.
pub fn better(va: f32, ia: i32, vb: f32, ib: i32) bool {
    if (ia == none_id) return false;
    if (ib == none_id) return true;
    const ka = floatKey(va);
    const kb = floatKey(vb);
    return ka > kb or (ka == kb and ia < ib);
}

/// Largest vocabulary shard width across `world` TP ranks (rank 0 always owns the largest block share).
pub fn maxShardLen(vocab: u32, world: usize) !usize {
    return (try partition.share(vocab, 0, world)).len;
}

/// Pack `[rows, local_v]` into `[rows, max_shard]` with zero tail padding when `local_v < max_shard`.
pub fn packLocalLogits(logits: []const f32, rows: usize, local_v: usize, max_shard: usize, dst: []f32) void {
    std.debug.assert(local_v <= max_shard);
    std.debug.assert(logits.len >= rows * local_v);
    std.debug.assert(dst.len >= rows * max_shard);
    for (0..rows) |i| {
        const out_row = dst[i * max_shard ..][0..max_shard];
        @memcpy(out_row[0..local_v], logits[i * local_v ..][0..local_v]);
        if (local_v < max_shard) @memset(out_row[local_v..], 0.0);
    }
}

/// Unpack gathered `[world][rows][max_shard]` shards into row-major `[rows][vocab]` base logits.
pub fn unpackShards(gathered: []const f32, world: usize, rows: usize, vocab: u32, out: []f32) !void {
    const max_shard = try maxShardLen(vocab, world);
    const V: usize = vocab;
    if (gathered.len < world * rows * max_shard or out.len < rows * V) return error.Shape;
    for (0..world) |w| {
        const sh = try partition.share(vocab, w, world);
        const lo: usize = sh.lo;
        const len: usize = sh.len;
        for (0..rows) |i| {
            const src = gathered[(w * rows + i) * max_shard ..][0..len];
            @memcpy(out[i * V + lo ..][0..len], src);
        }
    }
}

/// Exact host mirror of `dsv41_ds_markov_top1_part` over one rank's local shard `[vocab_lo, vocab_lo + local_v)`.
pub fn localTop1Greedy(m: dspark.Markov, local_logits: []const f32, vocab_lo: u32, prev: u32) Top1 {
    var best: Top1 = .{};
    var ids_buf: [64]i32 = undefined;
    var z_buf: [64]f32 = undefined;
    var j: usize = 0;
    while (j < local_logits.len) {
        const n = @min(ids_buf.len, local_logits.len - j);
        for (0..n) |t| ids_buf[t] = @intCast(vocab_lo + @as(u32, @intCast(j + t)));
        dspark.markovZ(m, ids_buf[0..n], local_logits[j .. j + n], prev, z_buf[0..n]);
        for (0..n) |t| {
            if (better(z_buf[t], ids_buf[t], best.val, best.id)) {
                best = .{ .val = z_buf[t], .id = ids_buf[t] };
            }
        }
        j += n;
    }
    return best;
}

/// Reduce partial `(val, id)` pairs using exact `(value desc, id asc)` total order.
pub fn mergePartials(vals: []const f32, ids: []const i32) Top1 {
    std.debug.assert(vals.len == ids.len);
    var best: Top1 = .{};
    for (vals, ids) |v, id| {
        if (better(v, id, best.val, best.id)) best = .{ .val = v, .id = id };
    }
    return best;
}

/// Full-vocabulary Markov chain matching `dspark.chainFull` bit for bit across greedy and keyed sampling.
pub fn chainFull(
    scratch: std.mem.Allocator,
    m: dspark.Markov,
    full_logits: []const f32,
    vocab: usize,
    anchor: u32,
    params: dspark.Params,
    hid: ?[]const f32,
    drafts: []u32,
    conf: []f32,
) !void {
    if (drafts.len != conf.len or full_logits.len < drafts.len * vocab) return error.Shape;
    const d = if (hid) |h| h.len / drafts.len else 0;
    const hp = try scratch.alloc(f32, drafts.len);
    defer scratch.free(hp);
    if (hid != null and m.conf != null) m.hidDots(hid.?[0 .. d * drafts.len], drafts.len, hp);

    if (!params.sampled) {
        var prev = anchor;
        for (drafts, conf, 0..) |*t, *q, i| {
            const best = localTop1Greedy(m, full_logits[i * vocab ..][0..vocab], 0, prev);
            const tok: u32 = if (best.id >= 0) @intCast(best.id) else prev;
            q.* = if (hid != null) m.confidenceAfter(hp[i], d, prev) else 0.5;
            t.* = tok;
            prev = tok;
        }
        return;
    }

    const ids = try scratch.alloc(i32, vocab);
    defer scratch.free(ids);
    const z = try scratch.alloc(f32, vocab);
    defer scratch.free(z);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    var prev = anchor;
    for (drafts, conf, 0..) |*t, *q, i| {
        dspark.markovZ(m, ids, full_logits[i * vocab ..][0..vocab], prev, z);
        const tok = (try dspark.pick(scratch, ids, z, params.pos0 + i, params.sampling())) orelse prev;
        q.* = if (hid != null) m.confidenceAfter(hp[i], d, prev) else 0.5;
        t.* = tok;
        prev = tok;
    }
}

/// Sharded multi-rank full-vocabulary chain directly over gathered `[world][rows][max_shard]` base logits.
pub fn chainFullSharded(
    scratch: std.mem.Allocator,
    m: dspark.Markov,
    gathered: []const f32,
    world: usize,
    rows: usize,
    vocab: u32,
    anchor: u32,
    params: dspark.Params,
    hid: ?[]const f32,
    drafts: []u32,
    conf: []f32,
) !void {
    const V: usize = vocab;
    const full = try scratch.alloc(f32, rows * V);
    defer scratch.free(full);
    try unpackShards(gathered, world, rows, vocab, full);
    return chainFull(scratch, m, full, V, anchor, params, hid, drafts, conf);
}

/// Populate per-row top-`c` base-logit candidates `(cand, base)` for draft trees when requested.
pub fn fillTreeCandidates(
    scratch: std.mem.Allocator,
    full_logits: []const f32,
    vocab: usize,
    rows: usize,
    c: usize,
    out_cand: ?[]i32,
    out_base: ?[]f32,
) !void {
    if (out_cand == null and out_base == null) return;
    const need = rows * c;
    if (out_cand) |cd| if (cd.len != need) return error.CandidateWidth;
    if (out_base) |bs| if (bs.len != need) return error.CandidateWidth;
    const tmp_ids: []i32 = if (out_cand == null) try scratch.alloc(i32, c) else &.{};
    defer if (out_cand == null) scratch.free(tmp_ids);
    const tmp_vals: []f32 = if (out_base == null) try scratch.alloc(f32, c) else &.{};
    defer if (out_base == null) scratch.free(tmp_vals);
    for (0..rows) |i| {
        const dst_ids = if (out_cand) |cd| cd[i * c ..][0..c] else tmp_ids;
        const dst_vals = if (out_base) |bs| bs[i * c ..][0..c] else tmp_vals;
        try dspark.candidates(scratch, full_logits[i * vocab ..][0..vocab], 0, dst_ids, dst_vals);
    }
}

/// Per-pass state embedded in `GpuPass` and `SlotPass`. Allocates zero bytes when `enabled == false`.
pub const State = struct {
    enabled: bool = false,
    last_rows: usize = 0,
    last_max_shard: usize = 0,
    last_gpu_ptr: u64 = 0,
    host_ready: bool = false,
    part_val: ?cuda.DeviceBuffer = null,
    part_id: ?cuda.DeviceBuffer = null,
    full_logits: []f32 = &.{},
    gathered_host: []f32 = &.{},

    pub fn deinit(s: *State, gpa: std.mem.Allocator) void {
        if (s.part_val) |*b| b.free();
        if (s.part_id) |*b| b.free();
        if (s.full_logits.len != 0) gpa.free(s.full_logits);
        if (s.gathered_host.len != 0) gpa.free(s.gathered_host);
        s.* = .{};
    }

    fn ensureHost(s: *State, gpa: std.mem.Allocator, world: usize, rows: usize, vocab: u32, max_shard: usize) !void {
        const need_full = rows * @as(usize, vocab);
        if (s.full_logits.len < need_full) {
            if (s.full_logits.len != 0) gpa.free(s.full_logits);
            s.full_logits = try gpa.alloc(f32, need_full);
        }
        if (world > 1) {
            const need_g = world * rows * max_shard;
            if (s.gathered_host.len < need_g) {
                if (s.gathered_host.len != 0) gpa.free(s.gathered_host);
                s.gathered_host = try gpa.alloc(f32, need_g);
            }
        }
    }

    /// Runs inside `glue.ds_out` when `TF_DSV41_DRAFT_FULL_MARKOV=1`: gathers full base logits across ranks.
    pub fn gatherStep(
        s: *State,
        gpa: std.mem.Allocator,
        f: *fwd.Forward,
        r: *run.Runner,
        logits_t: calls.Tensor,
        hid_t: calls.Tensor,
        send: *?cuda.DeviceBuffer,
        gathered: *?cuda.DeviceBuffer,
        hid_dst: []f32,
        has_conf: bool,
    ) !void {
        const th = ph.start(f.phases, .@"draft.host");
        defer th.stop();
        const comm = f.comm;
        const W: usize = comm.world();
        const R: usize = @intCast(logits_t.shape[0]);
        const local_v: usize = @intCast(logits_t.shape[1]);
        const D: usize = f.cfg.hidden;
        const max_shard = try maxShardLen(f.cfg.vocab, W);
        const logits_addr = try r.tensorAddr(logits_t);

        s.last_rows = R;
        s.last_max_shard = max_shard;
        s.host_ready = false;

        if (W == 1) {
            s.last_gpu_ptr = logits_addr;
        } else {
            const dst = try grow_device.grow(gathered, r.d, 4 * W * R * max_shard);
            if (local_v == max_shard) {
                try comm.allGather(logits_addr, dst, R * max_shard, .f32, r.stream.handle);
            } else {
                const raw = try gpa.alloc(f32, R * local_v);
                defer gpa.free(raw);
                const padded = try gpa.alloc(f32, R * max_shard);
                defer gpa.free(padded);
                try r.stream.synchronize();
                try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = logits_addr, .len = 4 * raw.len }, 0, std.mem.sliceAsBytes(raw));
                packLocalLogits(raw, R, local_v, max_shard, padded);
                const src = try grow_device.grow(send, r.d, 4 * padded.len);
                try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = src, .len = 4 * padded.len }, 0, std.mem.sliceAsBytes(padded), r.stream.handle);
                try comm.allGather(src, dst, R * max_shard, .f32, r.stream.handle);
            }
            s.last_gpu_ptr = dst;
        }

        const is_leader = comm.rank() == 0 or f.link == null;
        if (has_conf and is_leader) {
            const hid16 = try gpa.alloc(u16, R * D);
            defer gpa.free(hid16);
            try r.stream.synchronize();
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = try r.tensorAddr(hid_t), .len = 2 * hid16.len }, 0, std.mem.sliceAsBytes(hid16));
            for (hid16, hid_dst[0 .. R * D]) |b, *h| h.* = dspark.bf16(b);
        }
    }

    /// Download and unpack full base logits once on host for sampling, head4, trees, or fallback.
    fn materializeHost(s: *State, gpa: std.mem.Allocator, f: *fwd.Forward, r: *run.Runner) ![]const f32 {
        const W: usize = f.comm.world();
        const R = s.last_rows;
        const V: usize = f.cfg.vocab;
        if (!s.host_ready) {
            try s.ensureHost(gpa, W, R, f.cfg.vocab, s.last_max_shard);
            try r.stream.synchronize();
            if (W == 1) {
                try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = s.last_gpu_ptr, .len = 4 * R * V }, 0, std.mem.sliceAsBytes(s.full_logits[0 .. R * V]));
            } else {
                const g_len = W * R * s.last_max_shard;
                try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = s.last_gpu_ptr, .len = 4 * g_len }, 0, std.mem.sliceAsBytes(s.gathered_host[0..g_len]));
                try unpackShards(s.gathered_host[0..g_len], W, R, f.cfg.vocab, s.full_logits[0 .. R * V]);
            }
            s.host_ready = true;
        }
        return s.full_logits[0 .. R * V];
    }

    /// Full-vocab Markov chain for one slot; uses CUDA top-1 kernel for greedy when present, else host chainFull.
    pub fn finishSlot(
        s: *State,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        f: *fwd.Forward,
        r: *run.Runner,
        markov: dspark.Markov,
        has_conf: bool,
        slot_row0: usize,
        c: usize,
        anchor: u32,
        params: dspark.Params,
        hid: ?[]const f32,
        out_drafts: []u32,
        out_conf: []f32,
        out_cand: ?[]i32,
        out_base: ?[]f32,
    ) !void {
        const block = out_drafts.len;
        const V: usize = f.cfg.vocab;
        const ops = r.kernels.others(r.stream);
        const can_gpu_greedy = !params.sampled and markov.head4 == null and out_cand == null and out_base == null and
            ops.f.ds_markov_full != null and r.weights.get("dspark.markov.w1") != null and
            r.weights.get("dspark.markov.w2") != null and s.last_gpu_ptr != 0;

        if (can_gpu_greedy) {
            return s.finishSlotGpuGreedy(gpa, scratch, f, r, markov, has_conf, slot_row0, anchor, hid, out_drafts, out_conf);
        }

        const full = try s.materializeHost(gpa, f, r);
        const slot_logits = full[slot_row0 * V ..][0 .. block * V];
        try chainFull(scratch, markov, slot_logits, V, anchor, params, if (has_conf) hid else null, out_drafts, out_conf);
        try fillTreeCandidates(scratch, slot_logits, V, block, c, out_cand, out_base);
    }

    fn finishSlotGpuGreedy(
        s: *State,
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        f: *fwd.Forward,
        r: *run.Runner,
        markov: dspark.Markov,
        has_conf: bool,
        slot_row0: usize,
        anchor: u32,
        hid: ?[]const f32,
        out_drafts: []u32,
        out_conf: []f32,
    ) !void {
        const W: usize = f.comm.world();
        const R = s.last_rows;
        const total_parts = W * gpu_parts;
        const pval_dev = try grow_device.grow(&s.part_val, r.d, 4 * total_parts);
        const pid_dev = try grow_device.grow(&s.part_id, r.d, 4 * total_parts);
        const pval_host = try gpa.alloc(f32, total_parts);
        defer gpa.free(pval_host);
        const pid_host = try gpa.alloc(i32, total_parts);
        defer gpa.free(pid_host);

        const w1_gpu = r.weights.get("dspark.markov.w1").?.ptr;
        const w2_gpu = r.weights.get("dspark.markov.w2").?.ptr;
        const ops = r.kernels.others(r.stream);
        const d = if (has_conf and hid != null) hid.?.len / out_drafts.len else 0;
        const hp = try scratch.alloc(f32, out_drafts.len);
        defer scratch.free(hp);
        if (has_conf and hid != null and markov.conf != null) {
            markov.hidDots(hid.?[0 .. d * out_drafts.len], out_drafts.len, hp);
        }

        var prev = anchor;
        for (out_drafts, out_conf, 0..) |*t, *q, step| {
            if (prev >= f.cfg.vocab) return error.BadCandidates;
            for (0..W) |w| {
                const sh = try partition.share(f.cfg.vocab, w, W);
                const row_off = if (W == 1)
                    (slot_row0 + step) * @as(usize, f.cfg.vocab)
                else
                    (w * R + slot_row0 + step) * s.last_max_shard;
                try ops.dsMarkovTop1Part(
                    s.last_gpu_ptr + 4 * row_off,
                    w1_gpu,
                    w2_gpu,
                    prev,
                    sh.len,
                    sh.lo,
                    markov.rank,
                    gpu_parts,
                    pval_dev + 4 * w * gpu_parts,
                    pid_dev + 4 * w * gpu_parts,
                );
            }
            try r.stream.synchronize();
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = pval_dev, .len = 4 * total_parts }, 0, std.mem.sliceAsBytes(pval_host));
            try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = pid_dev, .len = 4 * total_parts }, 0, std.mem.sliceAsBytes(pid_host));
            const best = mergePartials(pval_host, pid_host);
            const tok: u32 = if (best.id >= 0) @intCast(best.id) else prev;
            q.* = if (has_conf and hid != null) markov.confidenceAfter(hp[step], d, prev) else 0.5;
            t.* = tok;
            prev = tok;
        }
    }
};
