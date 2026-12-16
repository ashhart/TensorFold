//! A window's keyed choices from the ranks' logits: every rank runs the same steps alike; rank 0's tokens are used.

const std = @import("std");
const tp = @import("tp");
const smp = @import("dsv41_serve").sampling;

pub const Sampling = smp.Sampling;

/// The device top-k's bounds: a larger k, or a wider slice, gathers whole rows instead (the same tokens).
pub const max_k: usize = 1024;
pub const max_cols: usize = 1 << 16;

/// The device side of the steps: `lg` is this rank's fp32 logits [n, C] (row stride C), addresses device addresses.
pub const Device = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Each row's best k (value desc, then the lower column), packed fp32 [n, 2k] at `out` with ids column + id0.
        top: *const fn (ptr: *anyopaque, lg: u64, n: usize, C: usize, k: usize, id0: u32, out: u64) anyerror!void,
        /// float64 [n, 2] at `out`: each row's (max, sum exp(v / t - max / t)).
        stats: *const fn (ptr: *anyopaque, lg: u64, n: usize, C: usize, t: f64, out: u64) anyerror!void,
        /// Scratch slot `slot` of at least `bytes` (grown, kept).
        scratch: *const fn (ptr: *anyopaque, slot: u32, bytes: usize) anyerror!u64,
        /// The device bytes at `src` into `dst`, after the stream's work.
        download: *const fn (ptr: *anyopaque, src: u64, dst: []u8) anyerror!void,
        /// The stream the collectives run on.
        stream: *const fn (ptr: *anyopaque) tp.collective.Stream,
        pad: ?*const fn (ptr: *anyopaque, src: u64, cols: usize, stride: usize, out: u64) anyerror!void = null,
    };
};

/// The candidates' count of a sampling (``Batcher._decode``) at `nucleus` (TF_DSV41_NUCLEUS, 0: off).
extern "c" fn exp(x: f64) f64;
extern "c" fn log(x: f64) f64;

/// glue.cu vs_choose mirrored on the host: row tokens from gathered candidates `g`, row r at pos0 + r; -1: nucleus.
pub fn chooseMirror(scratch: []u64, work: []f64, g: []const f32, W: usize, n: usize, k: usize, count: usize, s: Sampling, pos0: u64, out: []i64) void {
    const C = W * k;
    for (0..n) |r| {
        const keys = scratch[0..C];
        for (0..C) |i| {
            const w = i / k;
            const j = i - w * k;
            const row = g[(w * n + r) * 2 * k ..][0 .. 2 * k];
            const bits: u32 = @bitCast(row[j] + 0.0);
            const mono: u32 = if (bits & 0x8000_0000 != 0) ~bits else bits | 0x8000_0000;
            const id: u32 = @bitCast(row[k + j]);
            keys[i] = @as(u64, mono) << 32 | (0xFFFF_FFFF - id);
        }
        std.sort.pdq(u64, keys, {}, std.sort.desc(u64));
        const idOf = struct {
            fn f(x: u64) i64 {
                return @intCast(0xFFFF_FFFF - (x & 0xFFFF_FFFF));
            }
        }.f;
        const valueOf = struct {
            fn f(x: u64) f64 {
                const mono: u32 = @truncate(x >> 32);
                const v: f32 = @bitCast(if (mono & 0x8000_0000 != 0) mono & 0x7FFF_FFFF else ~mono);
                return v;
            }
        }.f;
        if (!(s.temperature > 0)) {
            out[r] = idOf(keys[0]);
            continue;
        }
        if (s.top_k == 0 and s.top_p > 0 and s.top_p < 1) {
            out[r] = -1;
            continue;
        }
        const width = if (count > 0 and count < C) count else C;
        var kk: usize = if (s.top_k != 0) @min(s.top_k, width) else width;
        kk = @min(@max(kk, 1), 1024);
        const tt = @max(s.temperature, 1e-6);
        const s0 = valueOf(keys[0]) / tt;
        var keep = kk;
        if (s.top_p > 0 and s.top_p < 1) {
            for (0..kk) |j| work[j] = exp(valueOf(keys[j]) / tt - s0);
            const total = @import("lanes").sampling.pairwiseSum(work[0..kk]);
            var cum: f64 = 0;
            var below: usize = 0;
            for (0..kk) |j| {
                cum += work[j] / total;
                if (cum < s.top_p) below += 1;
            }
            keep = below + 1;
        }
        const floor_ = s0 + (if (s.min_p > 0) log(s.min_p) else -std.math.inf(f64));
        const lim = @min(keep, kk);
        var best: usize = 0;
        var best_score = -std.math.inf(f64);
        for (0..lim) |j| {
            const x = valueOf(keys[j]) / tt;
            if (s.min_p > 0 and x < floor_) continue;
            const id: u64 = @intCast(idOf(keys[j]));
            const score = x - log(-log(@import("lanes").sampling.uniform(s.seed, pos0 +% r, id)));
            if (j == 0 or score > best_score) {
                best = j;
                best_score = score;
            }
        }
        out[r] = idOf(keys[best]);
    }
}

/// sampling_gpu.zig's hook over a call's gathered candidates [W][n][2 k] (`count` merged), before their download.
pub const AfterGather = struct { ctx: *anyopaque, run: *const fn (ctx: *anyopaque, gathered: u64, n: usize, k: usize, count: usize, host: []u8) anyerror!bool };

pub fn countOf(s: Sampling, vocab: u32, nucleus: u32) u32 {
    return smp.candidateCount(s, vocab, nucleus);
}

/// T > 0: a keyed choice (T <= 0 is greedy: forward.greedy).
pub fn sampled(s: ?Sampling) bool {
    return if (s) |x| x.temperature > 0 else false;
}

/// TF_DSV41_NUCLEUS (``nucleus.candidates``): candidates a nucleus row, default 512, 0 = off.
pub fn nucleusEnv() !u32 {
    return @import("sys").environment.read(u32, "TF_DSV41_NUCLEUS", smp.nucleus_count);
}

/// One rank's sampler: the host scratch, sized once for the whole vocabulary (picking allocates nothing).
pub const Pipe = struct {
    gpa: std.mem.Allocator,
    comm: tp.collective.Collective,
    /// This rank's vocabulary slice; global ids are lo + column.
    V: u32,
    lo: ?u32,
    vocab: u32,
    stride: u32,
    min_cols: u32,
    nucleus: u32,
    picker: smp.Picker,
    values: []f32,
    ids: []u32,
    host: std.array_list.Aligned(u8, .@"16") = .empty,
    full: std.ArrayList(u32) = .empty,
    picks: std.ArrayList(smp.Pick) = .empty,
    /// the candidates' download taken over: true when it downloaded `host`; null or false: the device's own download
    after_gather: ?AfterGather = null,
    /// rows taken whole in the last call (the nucleus fallback or k > max_k): the tests' and logs' count
    whole_rows: usize = 0,

    pub fn init(gpa: std.mem.Allocator, comm: tp.collective.Collective, V: u32, nucleus: u32) !Pipe {
        return initPart(gpa, comm, V, null, @intCast(@as(usize, V) * comm.world()), V, V, nucleus);
    }

    pub fn initVocab(gpa: std.mem.Allocator, comm: tp.collective.Collective, vocab: u32, nucleus: u32) !Pipe {
        return initVocabAt(gpa, comm, @intCast(comm.rank()), vocab, nucleus);
    }

    pub fn initVocabAt(gpa: std.mem.Allocator, comm: tp.collective.Collective, rank: u32, vocab: u32, nucleus: u32) !Pipe {
        const partition = @import("partition.zig");
        const part = try partition.share(vocab, rank, comm.world());
        const first = try partition.share(vocab, 0, comm.world());
        const last = try partition.share(vocab, comm.world() - 1, comm.world());
        return initPart(gpa, comm, part.len, part.lo, vocab, first.len, last.len, nucleus);
    }

    fn initPart(gpa: std.mem.Allocator, comm: tp.collective.Collective, V: u32, lo: ?u32, vocab: u32, stride: u32, min_cols: u32, nucleus: u32) !Pipe {
        var picker = try smp.Picker.init(gpa, vocab);
        errdefer picker.deinit();
        const values = try gpa.alloc(f32, vocab);
        errdefer gpa.free(values);
        return .{ .gpa = gpa, .comm = comm, .V = V, .lo = lo, .vocab = vocab, .stride = stride, .min_cols = min_cols, .nucleus = nucleus, .picker = picker, .values = values, .ids = try gpa.alloc(u32, vocab) };
    }

    pub fn deinit(p: *Pipe) void {
        p.picker.deinit();
        p.gpa.free(p.values);
        p.gpa.free(p.ids);
        p.host.deinit(p.gpa);
        p.full.deinit(p.gpa);
        p.picks.deinit(p.gpa);
    }

    fn hostBytes(p: *Pipe, bytes: usize) ![]align(16) u8 {
        try p.host.resize(p.gpa, bytes);
        return p.host.items;
    }

    /// The keyed choices of rows [0, n) of `lg` under `s` (T > 0), row i keyed at `positions[i]` (followers: null).
    pub fn choose(p: *Pipe, dev: Device, lg: u64, n: usize, s: Sampling, positions: ?[]const u64, out: []u32) !void {
        std.debug.assert(out.len >= n and n > 0);
        const W: usize = p.comm.world();
        const V: usize = p.V;
        const count: usize = countOf(s, p.vocab, p.nucleus);
        const k = @min(count, p.min_cols);
        p.whole_rows = 0;
        try p.picks.resize(p.gpa, n);
        if (k > max_k or p.stride > max_cols or (p.stride != p.min_cols and count > p.min_cols)) {
            // every row whole (top_k 0 without the nucleus path, a top_k past the device bound, or one rank's 129,280)
            p.full.clearRetainingCapacity();
            for (0..n) |r| try p.full.append(p.gpa, @intCast(r));
            return p.wholeRows(dev, lg, s, count, positions, out);
        }
        const nuc = smp.isNucleus(s) and p.nucleus > 0;
        const vt = dev.vtable;
        const stream = vt.stream(dev.ptr);
        const row_f32 = 2 * k;
        const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
        const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
        try vt.top(dev.ptr, lg, n, V, k, p.lo orelse @intCast(p.comm.rank() * V), packed_);
        try p.comm.allGather(packed_, gathered, n * row_f32, .f32, stream);
        var stats_dev: u64 = 0;
        if (nuc) {
            const st = try vt.scratch(dev.ptr, 2, 16 * n);
            stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
            try vt.stats(dev.ptr, lg, n, V, s.temperature, st);
            try p.comm.allGather(st, stats_dev, 2 * n, .f64, stream);
        }
        const cand_bytes = 4 * W * n * row_f32;
        const stat_bytes: usize = if (nuc) 16 * W * n else 0;
        const host = try p.hostBytes(cand_bytes + stat_bytes);
        const taken = if (p.after_gather) |h| try h.run(h.ctx, gathered, n, k, count, host[0..cand_bytes]) else false;
        if (!taken) try vt.download(dev.ptr, gathered, host[0..cand_bytes]);
        if (nuc) try vt.download(dev.ptr, stats_dev, host[cand_bytes..][0..stat_bytes]);
        const cand: smp.Candidates = .{ .data = @alignCast(std.mem.bytesAsSlice(f32, host[0..cand_bytes])), .world = @intCast(W), .rows = @intCast(n), .k = @intCast(k) };
        const all_stats: []const f64 = if (nuc) @alignCast(std.mem.bytesAsSlice(f64, host[cand_bytes..][0..stat_bytes])) else &.{};
        var stats: [tp.host.max_ranks][2]f64 = undefined;
        p.full.clearRetainingCapacity();
        for (0..n) |r| {
            const m = cand.row(@intCast(r), p.values, p.ids);
            // rank w's (m, s) of row r: [W][n][2]
            if (nuc) for (stats[0..W], 0..) |*st, w| {
                st.* = .{ all_stats[2 * (w * n + r)], all_stats[2 * (w * n + r) + 1] };
            };
            const row: smp.Row = .{ .values = p.values[0..m], .ids = p.ids[0..m], .stats = if (nuc) stats[0..W] else &.{}, .count = count };
            switch (p.picker.pick(row, if (positions) |ps| ps[r] else 0, s)) {
                .token => |t| out[r] = t,
                .full_row => try p.full.append(p.gpa, @intCast(r)),
            }
        }
        if (p.full.items.len > 0) try p.wholeRows(dev, lg, s, 0, positions, out);
    }

    /// The rows in `full`, each gathered whole in rank order and picked from all its tokens (`count` = their cut).
    fn wholeRows(p: *Pipe, dev: Device, lg: u64, s: Sampling, count: usize, positions: ?[]const u64, out: []u32) !void {
        for (p.full.items) |r| out[r] = try p.wholeRow(dev, lg + 4 * @as(u64, r) * p.V, s, count, if (positions) |ps| ps[r] else 0);
    }

    /// One row at `row` (this rank's slice), gathered whole and picked at `position` (`wholeRows`' step).
    pub fn wholeRow(p: *Pipe, dev: Device, row: u64, s: Sampling, count: usize, position: u64) !u32 {
        const W: usize = p.comm.world();
        const V: usize = p.V;
        const vt = dev.vtable;
        const stride: usize = p.stride;
        const recv = try vt.scratch(dev.ptr, 4, 4 * W * stride);
        const host = try p.hostBytes(4 * W * stride);
        const vals: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, host));
        for (p.ids, 0..) |*id, i| id.* = @intCast(i);
        var send = row;
        if (stride != p.min_cols) {
            const padded = try vt.scratch(dev.ptr, 5, 4 * stride);
            const pad = vt.pad orelse return error.UnevenDeviceUnsupported;
            try pad(dev.ptr, row, V, stride, padded);
            send = padded;
        }
        try p.comm.allGather(send, recv, stride, .f32, vt.stream(dev.ptr));
        try vt.download(dev.ptr, recv, host);
        if (stride == p.min_cols) {
            @memcpy(p.values, vals);
        } else {
            for (0..W) |rank| {
                const part = try @import("partition.zig").share(p.vocab, rank, W);
                @memcpy(p.values[part.lo..][0..part.len], vals[rank * stride ..][0..part.len]);
            }
        }
        const r: smp.Row = .{ .values = p.values, .ids = p.ids, .count = count };
        p.whole_rows += 1;
        return p.picker.pick(r, position, s).token; // no statistics: never .full_row
    }

    /// Exact FP64 full-vocab nucleus + Exact Maximal Coupling fallback for a drafted EMC row that exceeded Tier-1.
    pub fn wholeRowEmc(p: *Pipe, dev: Device, row: u64, s: Sampling, position: u64, ep: @import("draft/iface.zig").EmcProposal) !u32 {
        const W: usize = p.comm.world();
        const V: usize = p.V;
        const vt = dev.vtable;
        const stride: usize = p.stride;
        const recv = try vt.scratch(dev.ptr, 4, 4 * W * stride);
        const host = try p.hostBytes(4 * W * stride);
        const vals: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, host));
        for (p.ids, 0..) |*id, i| id.* = @intCast(i);
        var send = row;
        if (stride != p.min_cols) {
            const padded = try vt.scratch(dev.ptr, 5, 4 * stride);
            const pad = vt.pad orelse return error.UnevenDeviceUnsupported;
            try pad(dev.ptr, row, V, stride, padded);
            send = padded;
        }
        try p.comm.allGather(send, recv, stride, .f32, vt.stream(dev.ptr));
        try vt.download(dev.ptr, recv, host);
        if (stride == p.min_cols) {
            @memcpy(p.values, vals);
        } else {
            for (0..W) |rank| {
                const part = try @import("partition.zig").share(p.vocab, rank, W);
                @memcpy(p.values[part.lo..][0..part.len], vals[rank * stride ..][0..part.len]);
            }
        }
        p.whole_rows += 1;
        if (ep.draft_tok < 0 or ep.keep <= 0 or ep.keep > 128 or !(ep.q_chosen > 0.0) or s.min_p > 0.0) {
            const r: smp.Row = .{ .values = p.values, .ids = p.ids, .count = 0 };
            return p.picker.pick(r, position, s).token;
        }
        // Sort full vocabulary descending by (val, id) matching Picker.
        const n = p.values.len;
        const keys = p.picker.keys[0..n];
        for (keys, p.values, p.ids) |*kk, v, id| {
            const bits: u32 = @bitCast(v + 0.0);
            const mono: u32 = if (bits & 0x8000_0000 == 0) bits | 0x8000_0000 else ~bits;
            kk.* = @as(u64, mono) << 32 | (0xFFFF_FFFF - id);
        }
        std.sort.pdq(u64, keys, {}, std.sort.desc(u64));
        const valOf = struct {
            fn f(k: u64) f64 {
                const mono: u32 = @truncate(k >> 32);
                const v: f32 = @bitCast(if (mono & 0x8000_0000 != 0) mono & 0x7FFF_FFFF else ~mono);
                return v;
            }
        }.f;
        const idOf = struct {
            fn f(k: u64) u32 {
                return 0xFFFF_FFFF - @as(u32, @truncate(k));
            }
        }.f;
        const tt = @max(s.temperature, 1e-6);
        const s0 = valOf(keys[0]) / tt;
        const probs = p.picker.work[0..n];
        for (probs, keys) |*q, kk| q.* = exp(valOf(kk) / tt - s0);
        const total = @import("lanes").sampling.pairwiseSum(probs);
        var keep: usize = n;
        if (s.top_p > 0 and s.top_p < 1) {
            var cum: f64 = 0;
            var below: usize = 0;
            for (probs) |q| {
                cum += q / total;
                if (cum < s.top_p) below += 1 else break;
            }
            keep = @min(below + 1, n);
        }
        var znuc: f64 = 0;
        for (probs[0..keep]) |q| znuc += q;
        const dtok: u32 = @intCast(ep.draft_tok);
        var pd: f64 = 0.0;
        for (keys[0..keep], probs[0..keep]) |kk, w| {
            if (idOf(kk) == dtok) {
                pd = w / znuc;
                break;
            }
        }
        const acc_salt: u64 = 0x517CC1B727220A95;
        const res_salt: u64 = 0x94D049BB133111EB;
        const u_acc = @import("lanes").sampling.uniform(s.seed ^ acc_salt, position, 0);
        if (pd > 0.0 and (pd >= ep.q_chosen or u_acc <= pd / ep.q_chosen)) return dtok;
        const qkeep: usize = @intCast(ep.keep);
        var best_tok: u32 = idOf(keys[0]);
        var best_sc: f64 = -std.math.inf(f64);
        var has_best = false;
        for (keys[0..keep], probs[0..keep]) |kk, w| {
            const id = idOf(kk);
            const pj = w / znuc;
            var lo: usize = 0;
            var hi: usize = qkeep;
            while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (ep.ids[mid] < @as(i32, @intCast(id))) lo = mid + 1 else hi = mid;
            }
            const qj: f64 = if (lo < qkeep and ep.ids[lo] == @as(i32, @intCast(id))) ep.probs[lo] else 0.0;
            const diff = pj - qj;
            if (!(diff > 0.0)) continue;
            const sc = log(diff) - log(-log(@import("lanes").sampling.uniform(s.seed ^ res_salt, position, id)));
            if (!has_best or sc > best_sc) {
                best_sc = sc;
                best_tok = id;
                has_best = true;
            }
        }
        if (has_best) return best_tok;
        // Degenerate numeric case (p <= q everywhere up to FP64 rounding): fall back to exact target draw from p.
        var fallback_tok: u32 = idOf(keys[0]);
        var fallback_sc: f64 = -std.math.inf(f64);
        for (keys[0..keep]) |kk| {
            const id = idOf(kk);
            const sc = valOf(kk) / tt - log(-log(@import("lanes").sampling.uniform(s.seed ^ res_salt, position, id)));
            if (sc > fallback_sc) {
                fallback_sc = sc;
                fallback_tok = id;
            }
        }
        return fallback_tok;
    }

    /// A sampled segment: logits rows [row0, row0 + n) under `s`, row i keyed at `positions[i]`, tokens into `out`.
    pub const Seg = struct { row0: u32, n: u32, s: Sampling, positions: ?[]const u64 = null, out: []u32, emc: ?[]const @import("draft/iface.zig").EmcProposal = null };

    /// Whether `chooseSegments` takes a segment under `s`: a keyed candidates-path row within the device bounds.
    pub fn batchable(p: *const Pipe, s: Sampling) bool {
        if (!sampled(s) or p.stride > max_cols) return false;
        const count = countOf(s, p.vocab, p.nucleus);
        return @min(count, p.min_cols) <= max_k and (p.stride == p.min_cols or count <= p.min_cols);
    }

    /// `chooseSegments`' hook over the gathered candidates before their download; true when it downloaded `host`.
    pub const SegGather = struct { ctx: *anyopaque, run: *const fn (ctx: *anyopaque, gathered: u64, n: usize, k: usize, segs: []const Seg, host: []u8) anyerror!bool };

    /// Several keyed segments of one forward in one gather; each row's kept candidates and order equal `choose`'s.
    pub fn chooseSegments(p: *Pipe, dev: Device, lg: u64, segs: []const Seg, hook: ?SegGather) !void {
        std.debug.assert(segs.len > 0);
        const W: usize = p.comm.world();
        const V: usize = p.V;
        const vocab = p.vocab;
        var count: usize = 0;
        var nuc = false;
        const r0: usize = segs[0].row0;
        var end: usize = r0;
        for (segs) |g| {
            if (!p.batchable(g.s)) return error.NotBatchable;
            if (g.row0 < end or g.n == 0 or g.out.len < g.n) return error.BadSegments;
            end = g.row0 + g.n;
            count = @max(count, countOf(g.s, vocab, p.nucleus));
            nuc = nuc or smp.isNucleus(g.s);
        }
        const n = end - r0;
        const k = @min(count, p.min_cols);
        p.whole_rows = 0;
        const vt = dev.vtable;
        const stream = vt.stream(dev.ptr);
        const row_f32 = 2 * k;
        const span = lg + 4 * @as(u64, r0) * V;
        const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
        const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
        try vt.top(dev.ptr, span, n, V, k, p.lo orelse @intCast(p.comm.rank() * V), packed_);
        try p.comm.allGather(packed_, gathered, n * row_f32, .f32, stream);
        var stats_dev: u64 = 0;
        if (nuc) {
            const st = try vt.scratch(dev.ptr, 2, 16 * n);
            stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
            for (segs) |g| if (smp.isNucleus(g.s)) try vt.stats(dev.ptr, lg + 4 * @as(u64, g.row0) * V, g.n, V, g.s.temperature, st + 16 * (g.row0 - r0));
            try p.comm.allGather(st, stats_dev, 2 * n, .f64, stream);
        }
        const cand_bytes = 4 * W * n * row_f32;
        const stat_bytes: usize = if (nuc) 16 * W * n else 0;
        const host = try p.hostBytes(cand_bytes + stat_bytes);
        const taken = if (hook) |h| try h.run(h.ctx, gathered, n, k, segs, host[0..cand_bytes]) else false;
        if (!taken) try vt.download(dev.ptr, gathered, host[0..cand_bytes]);
        if (nuc) try vt.download(dev.ptr, stats_dev, host[cand_bytes..][0..stat_bytes]);
        const cand: smp.Candidates = .{ .data = @alignCast(std.mem.bytesAsSlice(f32, host[0..cand_bytes])), .world = @intCast(W), .rows = @intCast(n), .k = @intCast(k) };
        const all_stats: []const f64 = if (nuc) @alignCast(std.mem.bytesAsSlice(f64, host[cand_bytes..][0..stat_bytes])) else &.{};
        var stats: [tp.host.max_ranks][2]f64 = undefined;
        // every pick from the downloaded rows first (a whole row reuses the host buffer), the whole rows after
        p.full.clearRetainingCapacity();
        for (segs) |g| {
            const own = countOf(g.s, vocab, p.nucleus);
            const st_on = smp.isNucleus(g.s);
            for (0..g.n) |i| {
                const r = g.row0 - r0 + i;
                const m = cand.row(@intCast(r), p.values, p.ids);
                if (st_on) for (stats[0..W], 0..) |*x, w| {
                    x.* = .{ all_stats[2 * (w * n + r)], all_stats[2 * (w * n + r) + 1] };
                };
                const row: smp.Row = .{ .values = p.values[0..m], .ids = p.ids[0..m], .stats = if (st_on) stats[0..W] else &.{}, .count = own };
                switch (p.picker.pick(row, if (g.positions) |ps| ps[i] else 0, g.s)) {
                    .token => |t| g.out[i] = t,
                    .full_row => try p.full.append(p.gpa, @intCast(r)),
                }
            }
        }
        var j: usize = 0;
        for (segs) |g| for (0..g.n) |i| {
            const r = g.row0 - r0 + i;
            if (j == p.full.items.len or p.full.items[j] != r) continue;
            j += 1;
            g.out[i] = try p.wholeRow(dev, lg + 4 * @as(u64, g.row0 + i) * V, g.s, 0, if (g.positions) |ps| ps[i] else 0);
        };
    }
};

/// The reference device: `lg` and every address are host pointers (``tp.host``'s ranks share one address space).
pub const HostDevice = struct {
    gpa: std.mem.Allocator,
    bufs: [8][]align(16) u8 = @splat(&.{}),
    keys: std.ArrayList(u64) = .empty,

    pub fn deinit(h: *HostDevice) void {
        for (h.bufs) |b| if (b.len > 0) h.gpa.free(b);
        h.keys.deinit(h.gpa);
    }

    pub fn device(h: *HostDevice) Device {
        return .{ .ptr = h, .vtable = &.{ .top = top, .stats = stats, .scratch = scratch, .download = download, .stream = stream, .pad = pad } };
    }

    fn self_(p: *anyopaque) *HostDevice {
        return @ptrCast(@alignCast(p));
    }

    fn f32s(a: u64, n: usize) []f32 {
        return @as([*]f32, @ptrFromInt(a))[0..n];
    }

    /// ``pick.keys``' order on any fp32 values: larger value (-0.0 as +0.0), then the lower column.
    fn key(v: f32, col: usize) u64 {
        const bits: u32 = @bitCast(v + 0.0);
        const mono: u32 = if (bits & 0x8000_0000 == 0) bits | 0x8000_0000 else ~bits;
        return @as(u64, mono) << 32 | (0xFFFF_FFFF - @as(u32, @intCast(col)));
    }

    fn top(p: *anyopaque, lg: u64, n: usize, C: usize, k: usize, id0: u32, out: u64) anyerror!void {
        const h = self_(p);
        try h.keys.resize(h.gpa, C);
        const o = f32s(out, n * 2 * k);
        for (0..n) |r| {
            const row = f32s(lg + 4 * r * C, C);
            for (h.keys.items, row, 0..) |*kk, v, c| kk.* = key(v, c);
            std.sort.pdq(u64, h.keys.items, {}, std.sort.desc(u64));
            for (h.keys.items[0..k], 0..) |kk, j| {
                const c = 0xFFFF_FFFF - @as(u32, @truncate(kk));
                o[r * 2 * k + j] = row[c];
                o[r * 2 * k + k + j] = @bitCast(c + id0);
            }
        }
    }

    fn stats(_: *anyopaque, lg: u64, n: usize, C: usize, t: f64, out: u64) anyerror!void {
        const o = @as([*]f64, @ptrFromInt(out))[0 .. 2 * n];
        for (0..n) |r| {
            const row = f32s(lg + 4 * r * C, C);
            var m = -std.math.inf(f64);
            for (row) |v| m = @max(m, @as(f64, v));
            const mt = m / t;
            var s: f64 = 0;
            for (row) |v| s += @exp(@as(f64, v) / t - mt);
            o[2 * r] = m;
            o[2 * r + 1] = s;
        }
    }

    fn scratch(p: *anyopaque, slot: u32, bytes: usize) anyerror!u64 {
        const h = self_(p);
        if (h.bufs[slot].len < bytes) {
            if (h.bufs[slot].len > 0) h.gpa.free(h.bufs[slot]);
            h.bufs[slot] = try h.gpa.alignedAlloc(u8, .@"16", bytes);
        }
        return @intFromPtr(h.bufs[slot].ptr);
    }

    fn download(_: *anyopaque, src: u64, dst: []u8) anyerror!void {
        @memcpy(dst, @as([*]const u8, @ptrFromInt(src))[0..dst.len]);
    }

    fn pad(_: *anyopaque, src: u64, cols: usize, stride: usize, out: u64) anyerror!void {
        const dst = f32s(out, stride);
        @memset(dst, -std.math.inf(f32));
        @memcpy(dst[0..cols], f32s(src, cols));
    }

    fn stream(_: *anyopaque) tp.collective.Stream {
        return null;
    }
};
