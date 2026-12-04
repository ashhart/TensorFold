//! Standalone CLI runner and verifier for Qwen3.8 Flash Next (qwen4_exp) on Intel Xe2 GPUs (TP={1,2,4} + PLE + MTP).
const std = @import("std");
const eng = @import("xpu_engine.zig");
const checkpoint = @import("xpu_checkpoint.zig");
const Engine = eng.Engine;

const gpa = std.heap.c_allocator;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len == 2 and std.mem.eql(u8, argv[1], "--check-fp8-kernel")) {
        if (!eng.fwd.has_qwen4_fp8) return error.Qwen4Fp8PrototypeDisabled;
        return @import("xpu_fp8_probe.zig").run(gpa);
    }
    if (argv.len < 3) {
        std.debug.print("usage: xpu-flashnext MODEL_DIR (--check-checkpoint | --bench=N | --sweep-chunks=N | --teacher-forced=IDS_FILE | IDS_FILE) [STEPS]\n", .{});
        return;
    }
    if (std.mem.eql(u8, argv[2], "--check-checkpoint")) return checkCheckpoint(io, argv[1]);

    const steps: usize = if (argv.len > 3) try std.fmt.parseInt(usize, argv[3], 10) else 32;
    const env = @import("sys").environment;
    try env.checkScope(.xpu, env.Process{});
    const tp: usize = try env.read(u32, "XPU_TP", 4);
    const ctx: usize = try env.read(usize, "XPU_CTX", 16384);
    const want_mtp: bool = try env.read(bool, "XPU_MTP", true);
    const verify_test: bool = try env.read(bool, "XPU_VERIFY_TEST", false);
    const chunk: u32 = try env.read(u32, "XPU_CHUNK", @intCast(eng.ld.default_solo_rows));
    const mtp_depth: u32 = try env.read(u32, "XPU_MTP_DEPTH", 6);
    const mtp_conf: f64 = try env.read(f64, "XPU_MTP_CONF", -0.4);
    const host_cache: bool = try env.read(bool, "XPU_HOST_CACHE", false);
    const drafter: ?[]const u8 = try env.path("XPU_DRAFTER", @import("sys").getenv("XPU_DRAFTER"));
    const tap_mixed = (try env.read(u32, "XPU_DFLASH2_TAP_MODE", 1)) == 1;
    const ctrl_fast: bool = try env.read(bool, "XPU_CTRL_FAST", false);

    var bench_lens: std.ArrayList(usize) = .empty;
    defer bench_lens.deinit(gpa);
    var file_ids: std.ArrayList(u32) = .empty;
    defer file_ids.deinit(gpa);
    const teacher_prefix = "--teacher-forced=";
    const teacher = std.mem.startsWith(u8, argv[2], teacher_prefix);
    const sweep = if (std.mem.startsWith(u8, argv[2], "--sweep-chunks=")) try std.fmt.parseInt(usize, argv[2][15..], 10) else null;
    if (sweep != null) {
        if (sweep.? == 0 or steps == 0 or steps >= ctx or sweep.? > ctx - steps - 1) return error.PromptTooLong;
    } else if (std.mem.startsWith(u8, argv[2], "--bench=")) {
        var bit = std.mem.tokenizeScalar(u8, argv[2][8..], ',');
        while (bit.next()) |part| try bench_lens.append(gpa, try std.fmt.parseInt(usize, part, 10));
    } else {
        const file = if (teacher) argv[2][teacher_prefix.len..] else argv[2];
        const text = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .limited(16 << 20));
        defer gpa.free(text);
        var it = std.mem.tokenizeAny(u8, text, " \t\r\n,[]");
        while (it.next()) |w| try file_ids.append(gpa, try std.fmt.parseInt(u32, w, 10));
    }

    const e = try Engine.init(gpa, io, argv[1], .{
        .context = ctx,
        .tp = tp,
        .mtp = want_mtp and drafter == null,
        .solo_rows = chunk,
        .mtp_drafts = mtp_depth,
        .mtp_conf = mtp_conf,
        .host_cache = host_cache,
        .drafter = drafter,
        .dflash2_tap_mixed = tap_mixed,
        .ctrl_fast = ctrl_fast,
    });
    defer e.deinit();
    e.r.ngram.waitWarm();

    std.debug.print(
        "loaded {s} (tp={d}, chunk={d}, mtp={}, draft={s}, vram/rank={d:.2} GiB, ple_ram={d:.2} GiB) in {d:.1} s\n",
        .{ if (e.r.shp.model.fp8) "Qwen4-35B-A3B-FP8 W8A16" else if (e.r.shp.model.layers == 40) "Qwen4-35B-A3B MLX-Q4-G32" else "Qwen3.8-Flash-Next", tp, e.solo_rows, e.head != null, e.draftName(), @as(f64, @floatFromInt(e.allocatedBytesPerRank())) / (1 << 30), @as(f64, @floatFromInt(e.r.ngram.total_bytes)) / (1 << 30), e.load_seconds },
    );

    if (teacher) {
        if (steps == 0 or steps >= file_ids.items.len or file_ids.items.len > ctx) return error.InvalidTeacherForcedFixture;
        return teacherForced(e, file_ids.items[0..steps], file_ids.items[steps..]);
    }
    if (sweep) |len| return sweepChunks(e, len, steps);
    if (bench_lens.items.len > 0) {
        var can_sweep = bench_lens.items.len > 1 and !verify_test;
        for (bench_lens.items, 0..) |n, idx| {
            if (n < 64 or n % 64 != 0 or (idx > 0 and n <= bench_lens.items[idx - 1])) can_sweep = false;
        }
        if (can_sweep) {
            try runIncrementalSweep(e, bench_lens.items, steps);
        } else {
            for (bench_lens.items) |n| {
                var ids: std.ArrayList(u32) = .empty;
                defer ids.deinit(gpa);
                for (0..n) |i| try ids.append(gpa, @intCast((i * 7919 + 13) % 200000));
                std.debug.print("\n=== Bench prompt_len={d} ===\n", .{n});
                try runOnePrompt(e, ids.items, steps, verify_test);
            }
        }
    } else {
        try runOnePrompt(e, file_ids.items, steps, verify_test);
    }
}

fn checkCheckpoint(io: std.Io, dir: []const u8) !void {
    const model = try eng.ld.geometry.read(gpa, io, dir);
    if (model.fp8) try checkFp8Experts(io, dir, model);
    var ngram = try eng.ple.Ngram.initWithFormat(gpa, io, dir, model.fp8);
    defer ngram.deinit();
    if (ngram.width() != model.hidden or ngram.hash.n != 3) return error.UnexpectedCheckpointPle;
    const tokens = [_]u32{ 273, 810, @intCast(ngram.hash.eos), 485, 247, 510 };
    const out = try gpa.alloc(u16, tokens.len * ngram.width());
    defer gpa.free(out);
    const split = try gpa.alloc(u16, out.len);
    defer gpa.free(split);
    var one_history = [_]i64{ ngram.hash.eos, ngram.hash.eos };
    var split_history = one_history;
    try ngram.rows(&one_history, &tokens, out);
    const seam = 3 * ngram.width();
    try ngram.rows(&split_history, tokens[0..3], split[0..seam]);
    try ngram.rows(&split_history, tokens[3..], split[seam..]);
    if (!std.mem.eql(u16, out, split) or !std.mem.eql(i64, &one_history, &split_history)) return error.PleChunkMismatch;
    if (std.mem.allEqual(u16, out, 0)) return error.EmptyPleRows;
    const digest = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(out));
    std.debug.print("PLE pass: {d} shard slices, {d} mapped bytes, {d} rows of {d} BF16 values, hash {x:0>16} (whole == chunked)\n", .{
        ngram.hash.shards, ngram.total_bytes, tokens.len, ngram.width(), digest,
    });
}

fn checkFp8Experts(io: std.Io, dir: []const u8, model: eng.ld.geometry.Shape) !void {
    const fp8 = @import("core").quant.fp8;
    var store = try eng.ld.Store.open(gpa, io, dir);
    defer store.deinit();
    var buf: [256]u8 = undefined;
    for (0..model.layers) |layer| {
        for (0..model.experts) |expert| {
            for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |projection, i| {
                const down = i == 2;
                const n = if (down) model.hidden else model.expert_width;
                const k = if (down) model.expert_width else model.hidden;
                const stem = try std.fmt.bufPrint(&buf, "language_model.model.layers.{d}.mlp.experts.{d}.{s}", .{ layer, expert, projection });
                _ = try fp8.read(&store, stem, n, k, .f32, null);
            }
        }
        store.release();
    }
    std.debug.print("FP8 pass: {d} expert matrices and FP32 block-scale headers\n", .{model.layers * model.experts * 3});
    for ([_]usize{ 2, 4 }) |tp| {
        const plan = try eng.ld.TpShape.forModel(model, tp);
        std.debug.print("TP={d}: {d} local experts, {d} query heads, {d} KV heads, weight floor {d} bytes/rank\n", .{
            tp, plan.local_e, plan.nq, plan.nkv, plan.fp8WeightFloor(),
        });
    }
}

fn runIncrementalSweep(e: *Engine, lens: []const usize, steps: usize) !void {
    const max_n = lens[lens.len - 1];
    const ids = try gpa.alloc(u32, max_n);
    defer gpa.free(ids);
    for (0..max_n) |i| ids[i] = @intCast((i * 7919 + 13) % 200000);

    try e.reset();
    var save_dsts: [eng.ld.max_tp]*anyopaque = undefined;
    for (0..e.r.tp) |rk| save_dsts[rk] = e.r.acts[rk].prompt_streams;

    var prev_n: usize = 0;
    var cum_plain_sec: f64 = 0;
    var cum_mtp_sec: f64 = 0;

    const step_cap: usize = e.solo_rows;
    for (lens, 0..) |target_n, idx| {
        std.debug.print("\n=== Bench prompt_len={d} ===\n", .{target_n});
        e.draftPromptLen(target_n);
        var t = prev_n;
        while (t + step_cap < target_n) {
            const n = @min(step_cap, target_n - t);
            const tp0 = eng.nowSec();
            try e.r.forwardPass(ids[t .. t + n], true, .none, if (e.r.has_mtp) save_dsts else null);
            e.m.pos = e.r.cur.pos;
            cum_plain_sec += eng.nowSec() - tp0;
            if (e.r.has_mtp) {
                const tm0 = eng.nowSec();
                _ = try e.r.forwardMtp(ids[t + 1 .. t + 1 + n], save_dsts, t, false, false);
                cum_mtp_sec += eng.nowSec() - tm0;
            }
            t += n;
        }
        // Final chunk `[t .. target_n]` (<= `e.solo_rows`)
        const tp0 = eng.nowSec();
        try e.r.forwardPass(ids[t..target_n], true, .last, if (e.r.has_mtp) save_dsts else null);
        e.m.pos = e.r.cur.pos;
        const dt_last_plain = eng.nowSec() - tp0;

        var dt_last_mtp: f64 = 0;
        if (e.r.has_mtp and t + 1 < target_n) {
            const tm0 = eng.nowSec();
            _ = try e.r.forwardMtp(ids[t + 1 .. target_n], save_dsts, t, false, false);
            dt_last_mtp = eng.nowSec() - tm0;
        }

        const plain_sec = cum_plain_sec + dt_last_plain;
        const full_sec = plain_sec + cum_mtp_sec + dt_last_mtp;
        std.debug.print("prompt: {d} tokens in {d:.3} s ({d:.1} tok/s", .{ target_n, plain_sec, @as(f64, @floatFromInt(target_n)) / plain_sec });
        if (e.r.has_mtp) {
            std.debug.print("; w/ MTP absorb: {d:.3} s, {d:.1} tok/s", .{ full_sec, @as(f64, @floatFromInt(target_n)) / full_sec });
        }
        std.debug.print(")\n", .{});

        e.draftPromptLen(0);
        const first_tok = try e.argmax();
        const sn = try e.snapSave(@intCast(target_n));

        var serial: std.ArrayList(u32) = .empty;
        defer serial.deinit(gpa);
        try serial.append(gpa, first_tok);
        const td0 = eng.nowSec();
        for (1..steps) |_| {
            try e.stepRow(serial.items[serial.items.len - 1]);
            try serial.append(gpa, try e.argmax());
        }
        const td1 = eng.nowSec();
        std.debug.print("decode (plain): {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ steps - 1, td1 - td0, @as(f64, @floatFromInt(steps - 1)) / (td1 - td0) });
        std.debug.print("tokens:", .{});
        for (serial.items) |tok| std.debug.print(" {d}", .{tok});
        std.debug.print("\n", .{});

        if (e.head != null) {
            try e.snapRestore(sn);
            try runMtpFromReady(e, first_tok, serial.items);
        }

        if (idx + 1 < lens.len) {
            try e.snapRestore(sn);
            e.snapDrop(sn);
            if (e.r.has_mtp) {
                var st: [eng.ld.max_tp]*anyopaque = undefined;
                for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].last_streams;
                const tm0 = eng.nowSec();
                _ = try e.r.forwardMtp(ids[target_n .. target_n + 1], st, target_n - 1, false, false);
                cum_mtp_sec += eng.nowSec() - tm0;
            }
            cum_plain_sec = plain_sec;
            cum_mtp_sec += dt_last_mtp;
            prev_n = target_n;
        } else {
            e.snapDrop(sn);
        }
    }
}

fn prefillPlain(e: *Engine, prompt_ids: []const u32) !void {
    const step: usize = e.solo_rows;
    e.draftPromptLen(prompt_ids.len);
    defer e.draftPromptLen(0);
    var t: usize = 0;
    while (t < prompt_ids.len) {
        const n = @min(step, prompt_ids.len - t);
        const last = (t + n == prompt_ids.len);
        try e.r.forwardPass(prompt_ids[t .. t + n], true, if (last) .last else .none, null);
        e.m.pos = e.r.cur.pos;
        t += n;
    }
}

fn teacherForced(e: *Engine, prompt: []const u32, labels: []const u32) !void {
    try eng.fwd.ops.checkIds(labels);
    const logits = try gpa.alloc(f32, e.vocab());
    defer gpa.free(logits);
    try e.reset();
    try prefillPlain(e, prompt);
    for (labels, 0..) |label, pos| {
        var top: [64]f32 = undefined;
        var ids: [64]u32 = undefined;
        try e.candidates(2, &top, &ids);
        try e.fetchLogits(logits);
        const digest = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(logits));
        std.debug.print("step={d} label={d} top={d} runner_up={d} logit={d:.6} next={d:.6} margin={d:.6} label_logit={d:.6} logits={x:0>16}\n", .{
            pos, label, ids[0], ids[1], top[0], top[1], top[0] - top[1], logits[label], digest,
        });
        if (pos + 1 < labels.len) try e.stepRow(label);
    }
}

fn sweepChunks(e: *Engine, prompt_len: usize, steps: usize) !void {
    const ids = try gpa.alloc(u32, prompt_len);
    defer gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % 200000);
    const ref = try gpa.alloc(u32, steps);
    defer gpa.free(ref);
    const got = try gpa.alloc(u32, steps);
    defer gpa.free(got);
    const cap = e.solo_rows;
    var n: usize = 0;
    for ([_]u32{ 2048, 1024, 512, 256, 256, 512, 1024, 2048 }) |chunk| {
        if (chunk > cap) continue;
        e.solo_rows = chunk;
        try e.reset();
        const start = eng.nowSec();
        try prefillPlain(e, ids);
        const first = eng.nowSec();
        got[0] = try e.argmax();
        for (1..steps) |j| {
            try e.stepRow(got[j - 1]);
            got[j] = try e.argmax();
        }
        const end = eng.nowSec();
        if (n == 0) @memcpy(ref, got);
        const equal = std.mem.eql(u32, ref, got);
        std.debug.print("chunk={d} trial={d} prompt={d} prefill_s={d:.3} decode_tps={d:.2} equal={}\n", .{
            chunk, n + 1, prompt_len, first - start, @as(f64, @floatFromInt(steps - 1)) / (end - first), equal,
        });
        if (!equal) return error.ChunkSweepTokenMismatch;
        n += 1;
    }
    if (n == 0) return error.NoSweepChunks;
}

fn runOnePrompt(e: *Engine, prompt_ids: []const u32, steps: usize, verify_test: bool) !void {
    // 1. Plain prefill + serial greedy decode
    try e.reset();
    const t0 = eng.nowSec();
    try prefillPlain(e, prompt_ids);
    const t1 = eng.nowSec();

    var serial: std.ArrayList(u32) = .empty;
    defer serial.deinit(gpa);
    try serial.append(gpa, try e.argmax());
    for (1..steps) |_| {
        try e.stepRow(serial.items[serial.items.len - 1]);
        try serial.append(gpa, try e.argmax());
    }
    const t2 = eng.nowSec();

    std.debug.print("prompt: {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ prompt_ids.len, t1 - t0, @as(f64, @floatFromInt(prompt_ids.len)) / (t1 - t0) });
    std.debug.print("decode (plain): {d} tokens in {d:.3} s ({d:.1} tok/s)\n", .{ steps - 1, t2 - t1, @as(f64, @floatFromInt(steps - 1)) / (t2 - t1) });
    std.debug.print("tokens:", .{});
    for (serial.items) |tok| std.debug.print(" {d}", .{tok});
    std.debug.print("\n", .{});

    // 2. Optional stand-in verify rollback exactness check (perfect & all-wrong 8-row windows)
    if (verify_test) {
        try runVerifyTest(e, prompt_ids, serial.items);
    }

    // 3. Real MTP speculative decode benchmark & bit-exactness check vs serial
    if (e.head != null) {
        try runMtpBench(e, prompt_ids, serial.items);
    }
}

fn runVerifyTest(e: *Engine, prompt: []const u32, serial: []const u32) !void {
    for ([_]bool{ true, false }) |perfect| {
        try e.reset();
        try prefillPlain(e, prompt);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(gpa);
        try got.append(gpa, try e.argmax());
        var rounds: usize = 0;
        while (got.items.len < serial.len) {
            var block: [8]u32 = undefined;
            block[0] = got.items[got.items.len - 1];
            for (1..8) |j| {
                const at = got.items.len - 1 + j;
                block[j] = if (perfect and at < serial.len) serial[at] else 0;
            }
            try e.verifyRows(&block);
            var g: [8]i32 = undefined;
            try e.rowTokens(&g);
            var acc: u32 = 0;
            while (acc + 1 < 8 and @as(u32, @intCast(g[acc])) == block[acc + 1]) acc += 1;
            try e.keepRows(acc + 1);
            for (g[0 .. acc + 1]) |t| try got.append(gpa, @intCast(t));
            rounds += 1;
        }
        const same = std.mem.eql(u32, got.items[0..serial.len], serial);
        std.debug.print("verify test ({s} drafts): {d} rounds, equal to serial: {}\n", .{ if (perfect) "perfect" else "wrong", rounds, same });
        if (!same) return error.VerifyMismatch;
    }
}

fn runMtpBench(e: *Engine, prompt: []const u32, serial: []const u32) !void {
    try e.reset();
    try e.prefillSpan(prompt, 0, prompt.len, e.solo_rows);
    var g0: [1]i32 = undefined;
    try e.rowTokens(&g0);
    try runMtpFromReady(e, @intCast(g0[0]), serial);
}

fn runMtpFromReady(e: *Engine, first_tok: u32, serial: []const u32) !void {
    const depth = e.maxDrafts();
    const conf = e.mtp_conf;

    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(gpa);
    try got.append(gpa, first_tok);

    var drafts: [16]u32 = undefined;
    var rounds: usize = 0;
    var total_drafted: usize = 0;
    var total_accepted: usize = 0;
    var t_draft: f64 = 0;
    var t_verify: f64 = 0;

    // First round drafts from prompt's final row + first token
    var first_round = true;
    var prev_start: u32 = 0;
    var prev_kept: [16]u32 = undefined;
    var prev_kept_n: usize = 0;

    const t0 = eng.nowSec();
    while (got.items.len < serial.len) {
        const d0 = eng.nowSec();
        const nd = if (first_round) blk: {
            first_round = false;
            break :blk try e.draftFirst(got.items[0], depth, &drafts);
        } else try e.draftKept(prev_kept[0..prev_kept_n], prev_start, depth, &drafts);
        const d1 = eng.nowSec();
        t_draft += d1 - d0;

        const win_len = 1 + nd;
        var win: [16]u32 = undefined;
        win[0] = got.items[got.items.len - 1];
        @memcpy(win[1..win_len], drafts[0..nd]);

        prev_start = e.m.pos;
        const v0 = eng.nowSec();
        if (win_len == 1) {
            try e.stepRow(win[0]);
            const next_tok = try e.argmax();
            prev_kept[0] = next_tok;
            prev_kept_n = 1;
            try got.append(gpa, next_tok);
        } else {
            try e.verifyRows(win[0..win_len]);
            var g: [16]i32 = undefined;
            try e.rowTokens(g[0..win_len]);
            var acc: usize = 0;
            while (acc < nd and @as(u32, @intCast(g[acc])) == drafts[acc]) acc += 1;
            try e.keepRows(@intCast(acc + 1));
            for (0..acc + 1) |k| {
                const tok: u32 = @intCast(g[k]);
                prev_kept[k] = tok;
                try got.append(gpa, tok);
            }
            prev_kept_n = acc + 1;
            total_drafted += nd;
            total_accepted += acc;
        }
        t_verify += eng.nowSec() - v0;
        rounds += 1;
    }
    const dt = eng.nowSec() - t0;
    const gen_n = got.items.len - 1;
    const same = std.mem.eql(u32, got.items[0..serial.len], serial);
    std.debug.print(
        "decode ({s} depth={d}, conf={d:.2}): {d} tokens in {d} rounds ({d:.2} tok/round, accepted {d}/{d}), {d:.1} tok/s (draft {d:.2} ms + verify {d:.2} ms/round), equal to serial: {}\n",
        .{
            e.draftName(),
            depth,
            conf,
            gen_n,
            rounds,
            @as(f64, @floatFromInt(gen_n)) / @as(f64, @floatFromInt(rounds)),
            total_accepted,
            total_drafted,
            @as(f64, @floatFromInt(gen_n)) / dt,
            t_draft * 1e3 / @as(f64, @floatFromInt(rounds)),
            t_verify * 1e3 / @as(f64, @floatFromInt(rounds)),
            same,
        },
    );
    if (!same) return error.MtpSerialMismatch;
}
