// GPU bit-exact LBF11 (11.3-bit lossless BF16) packer and ASCII_32K draft shortlist builder for NemoChonk CUDA.
const std = @import("std");
const cuda = @import("cuda");
const kernels = @import("kernels.zig");
const shards_mod = @import("shards.zig");
const wt = @import("weight_types.zig");
const ascii = @import("ascii_shortlist.zig");

pub const draft_len: u32 = ascii.ascii_32k_len;

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Shards = shards_mod.Shards;
const TensorLoc = shards_mod.TensorLoc;
const Ref = kernels.Ref;
const Lbf11Weight = kernels.Lbf11Weight;
const DenseWeight = kernels.DenseWeight;
const Owned = wt.Owned;

pub const PackStage = struct {
    gpa: std.mem.Allocator,
    d: *const Driver,
    k: *const kernels.Kernels,
    stream: Stream,
    d_hist: DeviceBuffer,
    d_cnts: DeviceBuffer,
    h_hist: HostBuffer,
    h_cnts_buf: HostBuffer,
    h_cnts: []u32,

    pub fn init(gpa: std.mem.Allocator, d: *const Driver, k: *const kernels.Kernels, stream: Stream, max_blks: usize) !PackStage {
        var d_hist = try DeviceBuffer.alloc(d, 256 * 4);
        errdefer d_hist.free();
        const cnt_len = @max(max_blks, 256);
        var d_cnts = try DeviceBuffer.alloc(d, cnt_len * 4);
        errdefer d_cnts.free();
        var h_hist = try HostBuffer.alloc(d, 256 * 4);
        errdefer h_hist.free();
        var h_cnts_buf = try HostBuffer.alloc(d, cnt_len * 4);
        errdefer h_cnts_buf.free();
        return .{
            .gpa = gpa,
            .d = d,
            .k = k,
            .stream = stream,
            .d_hist = d_hist,
            .d_cnts = d_cnts,
            .h_hist = h_hist,
            .h_cnts_buf = h_cnts_buf,
            .h_cnts = h_cnts_buf.slice(u32),
        };
    }

    pub fn deinit(ps: *PackStage) void {
        ps.h_cnts_buf.free();
        ps.h_hist.free();
        ps.d_cnts.free();
        ps.d_hist.free();
    }

    pub fn pickBaseExp(hist: *const [256]u32) u32 {
        var best_base: u32 = 116;
        var best_sum: u64 = 0;
        for (0..250) |b| {
            var s: u64 = 0;
            for (0..7) |i| s += hist[b + i];
            if (s > best_sum) {
                best_sum = s;
                best_base = @intCast(b);
            }
        }
        return best_base;
    }

    // Compress an already-resident BF16 matrix [N, K] (K % 256 == 0) in `src_bf16` into bit-exact LBF11 inside `owned`.
    pub fn packFromDevice(ps: *PackStage, owned: *Owned, src_bf16: Ref, N: u32, K: u32) !Lbf11Weight {
        std.debug.assert(K % 256 == 0);
        const total_u32: u32 = N * K;
        const num_blks: u32 = N * (K >> 8);
        std.debug.assert(num_blks <= ps.h_cnts.len);

        try ps.d.check(ps.d.api.cuMemsetD8Async(ps.d_hist.ptr, 0, 256 * 4, ps.stream.handle), "cuMemsetD8Async");
        try ps.k.lbf11Hist(ps.stream, src_bf16, Ref.fromBuf(ps.d_hist), total_u32);
        try ps.d_hist.downloadAsync(0, ps.h_hist.bytes, ps.stream.handle);
        try ps.stream.synchronize();
        const e_base = pickBaseExp(ps.h_hist.slice(u32)[0..256]);

        try ps.k.lbf11Count(ps.stream, src_bf16, Ref.fromBuf(ps.d_cnts), num_blks, e_base);
        const cnts = ps.h_cnts[0..num_blks];
        try ps.d_cnts.downloadAsync(0, std.mem.sliceAsBytes(cnts), ps.stream.handle);
        try ps.stream.synchronize();

        var total_esc: u32 = 0;
        for (cnts) |*c| {
            const cur = c.*;
            c.* = total_esc;
            total_esc += cur;
        }

        const sm_sl = try owned.allocSlice(@as(usize, N) * K);
        const bp_sl = try owned.allocSlice(@as(usize, num_blks) * 96);
        const eo_sl = try owned.allocSlice(@as(usize, num_blks) * 4);
        const es_sl = try owned.allocSlice(@max(@as(usize, total_esc), 16));

        if (cnts.len > 0) {
            try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(eo_sl.ptr, cnts.ptr, cnts.len * 4, ps.stream.handle), "cuMemcpyHtoDAsync");
        }
        try ps.k.lbf11Pack(
            ps.stream,
            src_bf16,
            .{ .ptr = sm_sl.ptr },
            .{ .ptr = bp_sl.ptr },
            .{ .ptr = eo_sl.ptr },
            .{ .ptr = es_sl.ptr },
            num_blks,
            e_base,
        );
        try ps.stream.synchronize();

        return .{
            .sm = .{ .ptr = sm_sl.ptr },
            .bp = .{ .ptr = bp_sl.ptr },
            .esc_off = .{ .ptr = eo_sl.ptr },
            .esc = .{ .ptr = es_sl.ptr },
            .e_base = e_base,
            .N = N,
            .K = K,
        };
    }

    // Stream a single or fused BF16 dense matrix from shards into `d_tmp`, pack bit-exact LBF11 into `owned`.
    pub fn packFromShards(
        ps: *PackStage,
        owned: *Owned,
        shards: *const Shards,
        items: []const TensorLoc,
        N: u32,
        K: u32,
        h_stage: HostBuffer,
        cpu_stage: []u8,
        d_tmp: DeviceBuffer,
    ) !Lbf11Weight {
        const cap = @min(h_stage.bytes.len, cpu_stage.len);
        var h_busy = false;
        errdefer if (h_busy) ps.stream.synchronize() catch {};
        var off: usize = 0;
        for (items) |loc| {
            var done: usize = 0;
            while (done < loc.bytes) {
                const ch = @min(cap, loc.bytes - done);
                try shards.readRange(loc.shard, loc.offset + done, cpu_stage[0..ch]);
                if (h_busy) {
                    try ps.stream.synchronize();
                    h_busy = false;
                }
                @memcpy(h_stage.bytes[0..ch], cpu_stage[0..ch]);
                try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(d_tmp.ptr + off + done, h_stage.bytes.ptr, ch, ps.stream.handle), "cuMemcpyHtoDAsync");
                h_busy = true;
                done += ch;
            }
            off += loc.bytes;
        }
        return ps.packFromDevice(owned, Ref.fromBuf(d_tmp), N, K);
    }

    pub fn packFromShardsColSlice(
        ps: *PackStage,
        owned: *Owned,
        shards: *const Shards,
        loc: TensorLoc,
        N: u32,
        k_off: u32,
        K: u32,
        k_full: u32,
        h_stage: HostBuffer,
        cpu_stage: []u8,
        d_tmp: DeviceBuffer,
    ) !Lbf11Weight {
        const full_row_bytes: usize = @as(usize, k_full) * 2;
        const slice_row_bytes: usize = @as(usize, K) * 2;
        const col_byte_off: usize = @as(usize, k_off) * 2;
        const cap = @min(h_stage.bytes.len, cpu_stage.len);
        const rows_per_batch = @max(@as(usize, 1), cap / full_row_bytes);
        var h_busy = false;
        errdefer if (h_busy) ps.stream.synchronize() catch {};
        var r0: usize = 0;
        while (r0 < N) {
            const take = @min(rows_per_batch, @as(usize, N) - r0);
            try shards.readRange(loc.shard, loc.offset + r0 * full_row_bytes, cpu_stage[0 .. take * full_row_bytes]);
            if (h_busy) {
                try ps.stream.synchronize();
                h_busy = false;
            }
            for (0..take) |i| {
                const src = cpu_stage[i * full_row_bytes + col_byte_off ..][0..slice_row_bytes];
                @memcpy(h_stage.bytes[i * slice_row_bytes ..][0..slice_row_bytes], src);
            }
            try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(d_tmp.ptr + r0 * slice_row_bytes, h_stage.bytes.ptr, take * slice_row_bytes, ps.stream.handle), "cuMemcpyHtoDAsync");
            h_busy = true;
            r0 += take;
        }
        return ps.packFromDevice(owned, Ref.fromBuf(d_tmp), N, K);
    }

    pub const DraftBuilt = struct { head: DenseWeight, lut: Ref };

    // Build exact LBF11 ASCII_32K draft shortlist head + GPU LUT directly from split LBF11 output.weight halves.
    pub fn buildAscii32kDraftHead(
        ps: *PackStage,
        io: std.Io,
        owned: *Owned,
        model_dir: []const u8,
        vocab: u32,
        lm_lo: Lbf11Weight,
        lm_hi: Lbf11Weight,
        d_tmp: DeviceBuffer,
    ) !DraftBuilt {
        const host_lut = try ascii.buildAscii32k(ps.gpa, io, model_dir, vocab);
        defer ps.gpa.free(host_lut);
        const lut_sl = try owned.allocSlice(host_lut.len * 4);
        try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(lut_sl.ptr, host_lut.ptr, host_lut.len * 4, ps.stream.handle), "cuMemcpyHtoDAsync");
        errdefer ps.stream.synchronize() catch {};
        const lut_ref = Ref{ .ptr = lut_sl.ptr };
        try ps.k.lbf11GatherLutBf16(ps.stream, lm_lo, lm_hi, lut_ref, Ref.fromBuf(d_tmp), ascii.ascii_32k_len, lm_lo.N);
        const packed_w = try ps.packFromDevice(owned, Ref.fromBuf(d_tmp), ascii.ascii_32k_len, lm_lo.K);
        return .{ .head = .{ .lbf11 = packed_w }, .lut = lut_ref };
    }

    // Build exact LBF11 ASCII_32K draft shortlist head directly from output.weight on disk (TP=1 and TP=2).
    pub fn buildAscii32kDraftHeadFromShards(
        ps: *PackStage,
        io: std.Io,
        owned: *Owned,
        shards: *const Shards,
        vocab: u32,
        K: u32,
        lm_loc: TensorLoc,
        h_stage: HostBuffer,
        d_tmp: DeviceBuffer,
    ) !DraftBuilt {
        const host_lut = try ascii.buildAscii32k(ps.gpa, io, shards.dir, vocab);
        defer ps.gpa.free(host_lut);
        const lut_sl = try owned.allocSlice(host_lut.len * 4);
        try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(lut_sl.ptr, host_lut.ptr, host_lut.len * 4, ps.stream.handle), "cuMemcpyHtoDAsync");
        errdefer ps.stream.synchronize() catch {};
        const lut_ref = Ref{ .ptr = lut_sl.ptr };
        const row_b: usize = @as(usize, K) * 2;
        const rows_per_batch: usize = @max(1, h_stage.bytes.len / row_b);
        var i: usize = 0;
        while (i < host_lut.len) {
            const take = @min(rows_per_batch, host_lut.len - i);
            if (i > 0) try ps.stream.synchronize();
            for (0..take) |j| {
                const tok = host_lut[i + j];
                try shards.readRangeSingle(lm_loc.shard, lm_loc.offset + @as(u64, tok) * row_b, h_stage.bytes[j * row_b ..][0..row_b]);
            }
            try ps.d.check(ps.d.api.cuMemcpyHtoDAsync_v2(d_tmp.ptr + i * row_b, h_stage.bytes.ptr, take * row_b, ps.stream.handle), "cuMemcpyHtoDAsync");
            i += take;
        }
        const packed_w = try ps.packFromDevice(owned, Ref.fromBuf(d_tmp), ascii.ascii_32k_len, K);
        return .{ .head = .{ .lbf11 = packed_w }, .lut = lut_ref };
    }
};

pub const BatchJob = struct {
    job: wt.LoadJob,
    buf_off: usize,
};

pub fn readBatch4(shards: *const Shards, shard: u32, items: []const BatchJob, cpu_stage: []u8) !void {
    if (items.len == 1) {
        try shards.readRange(shard, items[0].job.loc.offset, cpu_stage[items[0].buf_off..][0..items[0].job.loc.bytes]);
        return;
    }
    const n_threads = @min(@as(usize, 4), items.len);
    const Worker = struct {
        shards: *const Shards,
        shard: u32,
        items: []const BatchJob,
        cpu_stage: []u8,
        ok: bool = false,
        fn run(w: *@This()) void {
            for (w.items) |it| {
                w.shards.readRangeSingle(w.shard, it.job.loc.offset, w.cpu_stage[it.buf_off..][0..it.job.loc.bytes]) catch return;
            }
            w.ok = true;
        }
    };
    var ws: [4]Worker = undefined;
    var threads: [3]?std.Thread = .{ null, null, null };
    const per = (items.len + n_threads - 1) / n_threads;
    for (0..n_threads) |i| {
        const b0 = @min(i * per, items.len);
        const b1 = @min(b0 + per, items.len);
        ws[i] = .{ .shards = shards, .shard = shard, .items = items[b0..b1], .cpu_stage = cpu_stage };
    }
    for (0..n_threads - 1) |i| {
        if (ws[i + 1].items.len > 0) {
            threads[i] = std.Thread.spawn(.{}, Worker.run, .{&ws[i + 1]}) catch null;
            if (threads[i] == null) ws[i + 1].run();
        } else ws[i + 1].ok = true;
    }
    ws[0].run();
    for (threads) |mt| if (mt) |t| t.join();
    for (0..n_threads) |i| if (!ws[i].ok) return error.ShardReadFailed;
}

pub fn executeRaw(
    gpa: std.mem.Allocator,
    d: *const Driver,
    jobs: *std.ArrayList(wt.LoadJob),
    shards: *const Shards,
    stream: Stream,
    h_stage: HostBuffer,
    cpu_stage: []u8,
) !void {
    if (jobs.items.len == 0) return;
    std.sort.block(wt.LoadJob, jobs.items, {}, wt.LoadJob.lessThan);
    const stage_cap = @min(h_stage.bytes.len, cpu_stage.len);
    var cur_shard: ?u32 = null;
    var bytes_since_drop: u64 = 0;
    const drop_interval: u64 = 512 * 1024 * 1024;
    var batch = std.ArrayList(BatchJob).empty;
    defer batch.deinit(gpa);
    var stage_busy = false;
    errdefer if (stage_busy) stream.synchronize() catch {};

    var ji: usize = 0;
    while (ji < jobs.items.len) {
        const first = jobs.items[ji];
        if (cur_shard) |prev| if (prev != first.loc.shard) {
            if (stage_busy) {
                try stream.synchronize();
                stage_busy = false;
            }
            shards.dropShardCache(prev);
            bytes_since_drop = 0;
            std.log.info("nemochonk_cuda: finished raw shard {d} (dropped page cache)", .{prev + 1});
        };
        cur_shard = first.loc.shard;

        if (first.loc.bytes > stage_cap) {
            var done: usize = 0;
            while (done < first.loc.bytes) {
                const chunk = @min(stage_cap, first.loc.bytes - done);
                try shards.readRange(first.loc.shard, first.loc.offset + done, cpu_stage[0..chunk]);
                if (stage_busy) {
                    try stream.synchronize();
                    stage_busy = false;
                }
                @memcpy(h_stage.bytes[0..chunk], cpu_stage[0..chunk]);
                try d.check(d.api.cuMemcpyHtoDAsync_v2(first.dst_ptr + done, h_stage.bytes.ptr, chunk, stream.handle), "cuMemcpyHtoDAsync");
                stage_busy = true;
                done += chunk;
            }
            bytes_since_drop += first.loc.bytes;
            if (bytes_since_drop >= drop_interval) {
                shards.dropShardUpTo(first.loc.shard, first.loc.offset + first.loc.bytes);
                bytes_since_drop = 0;
            }
            ji += 1;
            continue;
        }

        batch.clearRetainingCapacity();
        var used: usize = 0;
        var max_end: u64 = first.loc.offset;
        while (ji < jobs.items.len) {
            const nxt = jobs.items[ji];
            if (nxt.loc.shard != first.loc.shard) break;
            if (used + nxt.loc.bytes > stage_cap) break;
            try batch.append(gpa, .{ .job = nxt, .buf_off = used });
            used += nxt.loc.bytes;
            max_end = @max(max_end, nxt.loc.offset + nxt.loc.bytes);
            ji += 1;
        }

        try readBatch4(shards, first.loc.shard, batch.items, cpu_stage);
        if (stage_busy) {
            try stream.synchronize();
            stage_busy = false;
        }
        @memcpy(h_stage.bytes[0..used], cpu_stage[0..used]);

        var bi: usize = 0;
        while (bi < batch.items.len) {
            const bj = batch.items[bi];
            var run_len = bj.job.loc.bytes;
            bi += 1;
            while (bi < batch.items.len) {
                const nb = batch.items[bi];
                if (nb.job.buf_base != bj.job.buf_base) break;
                if (nb.job.dst_ptr != bj.job.dst_ptr + run_len) break;
                if (nb.buf_off != bj.buf_off + run_len) break;
                run_len += nb.job.loc.bytes;
                bi += 1;
            }
            try d.check(d.api.cuMemcpyHtoDAsync_v2(bj.job.dst_ptr, h_stage.bytes.ptr + bj.buf_off, run_len, stream.handle), "cuMemcpyHtoDAsync");
            stage_busy = true;
        }

        bytes_since_drop += used;
        if (bytes_since_drop >= drop_interval) {
            shards.dropShardUpTo(first.loc.shard, max_end);
            bytes_since_drop = 0;
        }
    }
    if (stage_busy) try stream.synchronize();
    if (cur_shard) |last| shards.dropShardCache(last);
    jobs.clearRetainingCapacity();
}
