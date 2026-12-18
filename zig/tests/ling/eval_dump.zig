//! Resident TFLING2 tap and top-k logit dumper for tf-ling-eval (`--dump-tfling`).
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");

const RolloutRecord = struct {
    token_ids: []u32,
    prompt_len: u32,
    domain_id: u32,
};

const RolloutJson = struct {
    token_ids: []const u32,
    prompt_len: u32 = 0,
    domain: []const u8 = "general",
};

fn domainToId(name: []const u8) u32 {
    if (std.mem.eql(u8, name, "code")) return 1;
    if (std.mem.eql(u8, name, "math") or std.mem.eql(u8, name, "think") or std.mem.eql(u8, name, "reasoning")) return 2;
    if (std.mem.eql(u8, name, "json") or std.mem.eql(u8, name, "tools") or std.mem.eql(u8, name, "tool") or std.mem.eql(u8, name, "structured")) return 3;
    return 0;
}

const TopEntry = struct {
    id: u32,
    val: f32,
};

fn topkAndLseRow(bf_row: []const u16, topk: usize, out_ids: []u32, out_logits_f16: []u16) f32 {
    var max_v: f32 = -std.math.inf(f32);
    for (bf_row) |bits| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) {
        @memset(out_ids[0..topk], 0);
        @memset(out_logits_f16[0..topk], 0xFC00);
        return 0.0;
    }
    var heap: [256]TopEntry = undefined;
    var filled: usize = 0;
    var min_val: f32 = -std.math.inf(f32);
    var min_pos: usize = 0;
    const cutoff: f32 = max_v - 20.0;
    var sum_exp: f64 = 0.0;
    for (bf_row, 0..) |bits, idx| {
        const v: f32 = @bitCast(@as(u32, bits) << 16);
        if (v > cutoff) sum_exp += @exp(@as(f64, v - max_v));
        if (filled < topk) {
            heap[filled] = .{ .id = @intCast(idx), .val = v };
            if (filled == 0 or v < min_val or (v == min_val and idx > heap[min_pos].id)) {
                min_val = v;
                min_pos = filled;
            }
            filled += 1;
        } else if (v > min_val or (v == min_val and idx < heap[min_pos].id)) {
            heap[min_pos] = .{ .id = @intCast(idx), .val = v };
            min_val = heap[0].val;
            min_pos = 0;
            for (1..topk) |j| {
                if (heap[j].val < min_val or (heap[j].val == min_val and heap[j].id > heap[min_pos].id)) {
                    min_val = heap[j].val;
                    min_pos = j;
                }
            }
        }
    }
    // Insertion sort descending by (val, -id) for clean deterministic top-K output.
    for (1..filled) |i| {
        const cur = heap[i];
        var j: usize = i;
        while (j > 0 and (cur.val > heap[j - 1].val or (cur.val == heap[j - 1].val and cur.id < heap[j - 1].id))) {
            heap[j] = heap[j - 1];
            j -= 1;
        }
        heap[j] = cur;
    }
    for (0..topk) |i| {
        if (i < filled) {
            out_ids[i] = heap[i].id;
            out_logits_f16[i] = @bitCast(@as(f16, @floatCast(heap[i].val)));
        } else {
            out_ids[i] = 0;
            out_logits_f16[i] = 0xFC00;
        }
    }
    return @floatCast(@as(f64, max_v) + @log(sum_exp));
}

pub const DumpOpts = struct {
    model_dir: []const u8,
    rollouts_path: []const u8,
    out_path: []const u8,
    topk: usize,
    ctx_len: u32,
    batch_rows: u32,
    shard_size: usize,
    start_idx: usize,
    limit: usize,
    taps: []const u32,
};

pub fn runDumpTfling(a: std.mem.Allocator, io: std.Io, opts: DumpOpts) !void {
    if (opts.topk > 256) return error.InvalidTopK;
    if (opts.taps.len == 0 or opts.taps.len > 8) return error.InvalidTaps;

    const raw = try std.Io.Dir.cwd().readFileAlloc(io, opts.rollouts_path, a, .limited(2 << 30));
    defer a.free(raw);

    var recs: std.ArrayList(RolloutRecord) = .empty;
    defer {
        for (recs.items) |r| a.free(r.token_ids);
        recs.deinit(a);
    }

    var line_idx: usize = 0;
    var skipped: usize = 0;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        defer line_idx += 1;
        if (line_idx < opts.start_idx) continue;
        if (opts.limit > 0 and recs.items.len >= opts.limit) break;

        var parsed = std.json.parseFromSlice(RolloutJson, a, line, .{ .ignore_unknown_fields = true }) catch |err| {
            std.debug.print("ling-dump: skip line {d} ({s})\n", .{ line_idx, @errorName(err) });
            skipped += 1;
            continue;
        };
        defer parsed.deinit();
        const L = parsed.value.token_ids.len;
        if (L < 2 or L > opts.ctx_len) {
            skipped += 1;
            continue;
        }
        const ids_copy = try a.dupe(u32, parsed.value.token_ids);
        try recs.append(a, .{
            .token_ids = ids_copy,
            .prompt_len = @min(parsed.value.prompt_len, @as(u32, @intCast(L))),
            .domain_id = domainToId(parsed.value.domain),
        });
    }
    if (recs.items.len == 0) {
        std.debug.print("ling-dump: no valid rollouts to dump (skipped={d})\n", .{skipped});
        return;
    }
    std.debug.print("ling-dump: loaded {d} rollouts (skipped={d}) from {s}, topk={d}, ctx={d}, batch={d}\n", .{
        recs.items.len, skipped, opts.rollouts_path, opts.topk, opts.ctx_len, opts.batch_rows,
    });

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device);
    defer k.deinit();

    var t0 = std.Io.Timestamp.now(io, .awake);
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, opts.model_dir);
    defer graph.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-dump: loaded {d}L model in {d:.1} s\n", .{ graph.c.layers, load_ms / 1000.0 });

    const c_opts: mtl.CompileOptions = .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise };
    const lib_df = try mtl.Library.fromSource(device, ling.sources.dflash2, c_opts);
    defer lib_df.deinit();
    const tap_pipe = try mtl.Pipeline.init(device, lib_df, "qwen4_df_tap", false);
    defer tap_pipe.deinit();

    const eff_batch: u32 = std.math.clamp(opts.batch_rows, 32, 4096);
    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 1, opts.ctx_len, eff_batch, opts.topk > 0, 1.0, 0);
    defer m.deinit();
    try m.enableTaps(opts.taps, tap_pipe);

    const H: usize = graph.c.hidden;
    const V: usize = graph.c.vocab;
    const num_taps: usize = opts.taps.len;
    const tap_row_bytes: usize = num_taps * H * 2;
    const has_topk = opts.topk > 0;
    const flags: u32 = if (has_topk) 1 else 0; // bit 0: append teacher_lse[L] fp32

    const max_L: usize = opts.ctx_len;
    const seq_taps = try a.alloc(u8, max_L * tap_row_bytes);
    defer a.free(seq_taps);
    const seq_tids = try a.alloc(u32, if (has_topk) max_L * opts.topk else 0);
    defer a.free(seq_tids);
    const seq_tlog = try a.alloc(u16, if (has_topk) max_L * opts.topk else 0);
    defer a.free(seq_tlog);
    const seq_tlse = try a.alloc(f32, if (has_topk) max_L else 0);
    defer a.free(seq_tlse);

    const shard_sz: usize = if (opts.shard_size == 0) recs.items.len else opts.shard_size;
    var shard_idx: usize = 0;
    var rec_off: usize = 0;
    var grand_toks: u64 = 0;
    var grand_gen: u64 = 0;
    const run_t0 = std.Io.Timestamp.now(io, .awake);

    var path_buf: [1024]u8 = undefined;
    while (rec_off < recs.items.len) {
        const s_len = @min(shard_sz, recs.items.len - rec_off);
        const shard_recs = recs.items[rec_off..][0..s_len];
        const shard_path = if (opts.shard_size == 0)
            opts.out_path
        else
            try std.fmt.bufPrint(&path_buf, "{s}_{d:0>4}.tfling", .{ opts.out_path, shard_idx });

        var f = try std.Io.Dir.cwd().createFile(io, shard_path, .{});
        defer f.close(io);

        var hdr: [32]u8 = @splat(0);
        if (has_topk) {
            @memcpy(hdr[0..8], "TFLING2\x00");
            std.mem.writeInt(u32, hdr[8..12], 2, .little);
            std.mem.writeInt(u32, hdr[12..16], @intCast(num_taps), .little);
            std.mem.writeInt(u32, hdr[16..20], @intCast(H), .little);
            std.mem.writeInt(u32, hdr[20..24], @intCast(s_len), .little);
            std.mem.writeInt(u32, hdr[24..28], @intCast(opts.topk), .little);
            std.mem.writeInt(u32, hdr[28..32], flags, .little);
        } else {
            @memcpy(hdr[0..8], "TFLING1\x00");
            std.mem.writeInt(u32, hdr[8..12], 1, .little);
            std.mem.writeInt(u32, hdr[12..16], @intCast(num_taps), .little);
            std.mem.writeInt(u32, hdr[16..20], @intCast(H), .little);
            std.mem.writeInt(u32, hdr[20..24], @intCast(s_len), .little);
        }
        try f.writeStreamingAll(io, &hdr);
        for (opts.taps) |tl| {
            var tb: [4]u8 = undefined;
            std.mem.writeInt(u32, &tb, tl, .little);
            try f.writeStreamingAll(io, &tb);
        }

        const st0 = std.Io.Timestamp.now(io, .awake);
        var shard_toks: u64 = 0;
        for (shard_recs, 0..) |rec, ri| {
            const L = rec.token_ids.len;
            const logit_start: usize = if (rec.prompt_len > 0) rec.prompt_len - 1 else 0;
            m.state.reset(0);
            m.slots[0].taps_start = 0;
            m.slots[0].taps_end = 0;

            var pos: usize = 0;
            while (pos < L) {
                const chunk = @min(L - pos, eff_batch);
                const need_logits = has_topk and (pos + chunk > logit_start);
                const mode: ling.round.LogitsMode = if (need_logits) .all else .none;
                try m.runMode(&.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, rec.token_ids[pos..][0..chunk], mode);
                // Copy taps directly from contiguous tap_scratch for this chunk.
                const tap_src = m.tap_scratch.?.slice(u8, chunk * tap_row_bytes);
                @memcpy(seq_taps[pos * tap_row_bytes ..][0 .. chunk * tap_row_bytes], tap_src);

                if (has_topk) {
                    const bf_all = if (need_logits) m.scratch.logits.slice(u16, chunk * V) else &.{};
                    for (0..chunk) |r| {
                        const gp = pos + r;
                        const dst_id = seq_tids[gp * opts.topk ..][0..opts.topk];
                        const dst_lg = seq_tlog[gp * opts.topk ..][0..opts.topk];
                        if (gp < logit_start or !need_logits) {
                            @memset(dst_id, 0);
                            @memset(dst_lg, 0xFC00);
                            seq_tlse[gp] = 0.0;
                        } else {
                            seq_tlse[gp] = topkAndLseRow(bf_all[r * V ..][0..V], opts.topk, dst_id, dst_lg);
                        }
                    }
                }
                m.state.advance(0, @intCast(chunk), true, @intCast(chunk));
                pos += chunk;
            }

            var sh: [16]u8 = undefined;
            std.mem.writeInt(u32, sh[0..4], @intCast(L), .little);
            std.mem.writeInt(u32, sh[4..8], rec.prompt_len, .little);
            std.mem.writeInt(u32, sh[8..12], rec.domain_id, .little);
            std.mem.writeInt(u32, sh[12..16], 0, .little);
            try f.writeStreamingAll(io, &sh);
            try f.writeStreamingAll(io, std.mem.sliceAsBytes(rec.token_ids));
            try f.writeStreamingAll(io, seq_taps[0 .. L * tap_row_bytes]);
            if (has_topk) {
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tids[0 .. L * opts.topk]));
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tlog[0 .. L * opts.topk]));
                try f.writeStreamingAll(io, std.mem.sliceAsBytes(seq_tlse[0..L]));
            }

            shard_toks += L;
            grand_toks += L;
            grand_gen += L -| rec.prompt_len;
            if ((ri + 1) % 20 == 0 or ri + 1 == s_len) {
                const elapsed_s = @as(f64, @floatFromInt(run_t0.untilNow(io, .awake).toNanoseconds())) / 1e9;
                std.debug.print("ling-dump: shard {d} seq {d}/{d} (total {d}/{d}, {d} toks, {d} gen, {d:.1} tok/s)\n", .{
                    shard_idx, ri + 1, s_len, rec_off + ri + 1, recs.items.len, grand_toks, grand_gen, @as(f64, @floatFromInt(grand_toks)) / @max(elapsed_s, 1e-3),
                });
            }
        }
        const s_s = @as(f64, @floatFromInt(st0.untilNow(io, .awake).toNanoseconds())) / 1e9;
        std.debug.print("ling-dump: wrote {s} ({d} seqs, {d} toks in {d:.1} s)\n", .{ shard_path, s_len, shard_toks, s_s });
        rec_off += s_len;
        shard_idx += 1;
    }
}
