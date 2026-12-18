//! Standalone Ling Metal evaluator: runs prompt token IDs, dumps FP32 logits and/or greedy generation + tok/s.
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");
const eval_profile = @import("eval_profile.zig");
const eval_dump = @import("eval_dump.zig");

const runProfile = eval_profile.runProfile;
const DumpOpts = eval_dump.DumpOpts;
const runDumpTfling = eval_dump.runDumpTfling;

fn usage() void {
    std.debug.print(
        \\Usage: tf-ling-eval <model_dir> --ids <comma-separated-u32> [--dump-logits <path>] [--gen <n>] [--context <n>]
        \\       tf-ling-eval <model_dir> --rollouts <in.jsonl> --dump-tfling <out_or_prefix> [--topk 64] [--context 8192] [--batch 512] [--shard-size 0] [--start 0] [--limit 0] [--taps 1,18,35,52,70]
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--profile")) {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const device = try mtl.Device.init();
        defer device.deinit();
        const queue = try device.queue();
        defer queue.deinit();
        var k = try ling.kernels.Kernels.init(a, device);
        defer k.deinit();
        std.debug.print("ling-profile: device={s} nax={any} bf16_nax={any} mla_nax={any} mla_dec_nax={any} qlat_nax={any} uv_nax={any}\n", .{ device.name(), k.nax != null, k.bf16_nax != null, k.mla_nax != null, k.mla_decode_nax != null, k.mla_qlat_nax != null, k.mla_uv_nax != null });
        try runProfile(a, device, queue, &k);
        return;
    }
    if (args.len < 2) {
        usage();
        return;
    }
    const dir = args[1];
    var ids_list: std.ArrayList(u32) = .empty;
    defer ids_list.deinit(a);
    var dump_path: ?[]const u8 = null;
    var rollouts_path: ?[]const u8 = null;
    var dump_tfling: ?[]const u8 = null;
    var topk: usize = 64;
    var batch_rows: u32 = 512;
    var shard_size: usize = 0;
    var start_idx: usize = 0;
    var limit: usize = 0;
    var tap_buf: [8]u32 = .{ 1, 18, 35, 52, 70, 0, 0, 0 };
    var tap_len: usize = 5;
    var gen_n: usize = 0;
    var ctx_len: u32 = 4096;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--ids") and i + 1 < args.len) {
            i += 1;
            var it = std.mem.splitScalar(u8, args[i], ',');
            while (it.next()) |tok| {
                const s = std.mem.trim(u8, tok, " \t\r\n");
                if (s.len == 0) continue;
                try ids_list.append(a, try std.fmt.parseInt(u32, s, 10));
            }
        } else if (std.mem.eql(u8, args[i], "--dump-logits") and i + 1 < args.len) {
            i += 1;
            dump_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--gen") and i + 1 < args.len) {
            i += 1;
            gen_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--context") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--rollouts") and i + 1 < args.len) {
            i += 1;
            rollouts_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--dump-tfling") and i + 1 < args.len) {
            i += 1;
            dump_tfling = args[i];
        } else if (std.mem.eql(u8, args[i], "--topk") and i + 1 < args.len) {
            i += 1;
            topk = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--batch") and i + 1 < args.len) {
            i += 1;
            batch_rows = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--shard-size") and i + 1 < args.len) {
            i += 1;
            shard_size = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--start") and i + 1 < args.len) {
            i += 1;
            start_idx = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--limit") and i + 1 < args.len) {
            i += 1;
            limit = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--taps") and i + 1 < args.len) {
            i += 1;
            tap_len = 0;
            var tit = std.mem.splitScalar(u8, args[i], ',');
            while (tit.next()) |ts| {
                const s = std.mem.trim(u8, ts, " \t\r\n");
                if (s.len == 0) continue;
                if (tap_len >= tap_buf.len) return error.InvalidTaps;
                tap_buf[tap_len] = try std.fmt.parseInt(u32, s, 10);
                tap_len += 1;
            }
        }
    }
    if (dump_tfling != null or rollouts_path != null) {
        if (dump_tfling == null or rollouts_path == null) {
            usage();
            return error.MissingDumpArgs;
        }
        try runDumpTfling(a, io, .{
            .model_dir = dir,
            .rollouts_path = rollouts_path.?,
            .out_path = dump_tfling.?,
            .topk = topk,
            .ctx_len = ctx_len,
            .batch_rows = batch_rows,
            .shard_size = shard_size,
            .start_idx = start_idx,
            .limit = limit,
            .taps = tap_buf[0..tap_len],
        });
        return;
    }
    if (ids_list.items.len == 0) {
        usage();
        return error.MissingIds;
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device);
    defer k.deinit();
    std.debug.print("ling-eval: device={s} nax={any} bf16_nax={any} mla_nax={any}\n", .{ device.name(), k.nax != null, k.bf16_nax != null, k.mla_nax != null });

    var t0 = std.Io.Timestamp.now(io, .awake);
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, dir);
    defer graph.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-eval: loaded {d}L hidden={d} experts={d} in {d:.1} ms\n", .{ graph.c.layers, graph.c.hidden, graph.c.experts, load_ms });

    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 1, @max(ctx_len, @as(u32, @intCast(ids_list.items.len + gen_n + 16))), ling.backend.configuredPrefillRows(), dump_path != null, 1.0, 0);
    defer m.deinit();

    const vocab = graph.c.vocab;
    const all_logits: []f32 = if (dump_path != null) try a.alloc(f32, ids_list.items.len * vocab) else &.{};
    defer if (dump_path != null) a.free(all_logits);

    // Prefill in chunks of batch_rows
    t0 = std.Io.Timestamp.now(io, .awake);
    var pos: usize = 0;
    var last_tok: u32 = 0;
    while (pos < ids_list.items.len) {
        const chunk = @min(ids_list.items.len - pos, m.batch_rows);
        const mode: ling.round.LogitsMode = if (dump_path != null) .all else if (pos + chunk == ids_list.items.len) .last else .none;
        try m.runMode(&.{.{ .slot = 0, .rows = @intCast(chunk), .commit = true }}, ids_list.items[pos..][0..chunk], mode);
        if (dump_path != null) {
            const bf = m.scratch.logits.slice(u16, chunk * vocab);
            for (0..chunk) |r| {
                const dst = all_logits[(pos + r) * vocab ..][0..vocab];
                const src = bf[r * vocab ..][0..vocab];
                for (src, dst) |bits, *out| out.* = @bitCast(@as(u32, bits) << 16);
            }
            last_tok = m.scratch.tokens.slice(u32, chunk)[chunk - 1];
        } else if (mode == .last) {
            last_tok = m.scratch.tokens.slice(u32, 1)[0];
        }
        m.state.advance(0, @intCast(chunk), true, @intCast(chunk));
        pos += chunk;
    }
    const pf_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-eval: prefill {d} toks in {d:.1} ms ({d:.1} tok/s), next={d}\n", .{ ids_list.items.len, pf_ms, @as(f64, @floatFromInt(ids_list.items.len)) * 1000.0 / @max(pf_ms, 0.001), last_tok });

    if (dump_path) |path| {
        var f = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer f.close(io);
        var hdr: [16]u8 = undefined;
        @memcpy(hdr[0..8], "TFLINGL1");
        std.mem.writeInt(u32, hdr[8..12], @intCast(ids_list.items.len), .little);
        std.mem.writeInt(u32, hdr[12..16], vocab, .little);
        try f.writeStreamingAll(io, &hdr);
        try f.writeStreamingAll(io, std.mem.sliceAsBytes(all_logits));
        std.debug.print("ling-eval: wrote logits to {s}\n", .{path});
    }

    if (gen_n > 0) {
        var gen_ids = try a.alloc(u32, gen_n);
        defer a.free(gen_ids);
        gen_ids[0] = last_tok;
        const gt0 = std.Io.Timestamp.now(io, .awake);
        for (1..gen_n) |step_i| {
            try m.run(&.{.{ .slot = 0, .rows = 1, .commit = true }}, &.{gen_ids[step_i - 1]});
            gen_ids[step_i] = m.scratch.tokens.slice(u32, 1)[0];
            m.state.advance(0, 1, true, 1);
        }
        const gen_ms = @as(f64, @floatFromInt(gt0.untilNow(io, .awake).toNanoseconds())) / 1e6;
        const steps = if (gen_n > 1) gen_n - 1 else 1;
        std.debug.print("ling-eval: decode {d} toks in {d:.1} ms ({d:.2} tok/s)\nGEN_IDS:", .{ steps, gen_ms, @as(f64, @floatFromInt(steps)) * 1000.0 / @max(gen_ms, 0.001) });
        for (gen_ids, 0..) |id, idx| std.debug.print("{s}{d}", .{ if (idx == 0) " " else ",", id });
        std.debug.print("\n", .{});
    }
}
