//! Standalone lossless Ling-3.1/3.2/3.3 Metal evaluator (prefill logits dump + greedy decode).
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");

fn usage() void {
    std.debug.print(
        "usage: tf-ling-eval <model_dir> --ids 1,2,3 [--dump-logits FILE] [--dspark DIR] [--dump-dspark FILE] [--gen N] [--context N] [--no-metal4]\n",
        .{},
    );
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        usage();
        return;
    }
    const dir = args[1];
    var ids_list: std.ArrayList(u32) = .empty;
    defer ids_list.deinit(a);
    var dump_path: ?[]const u8 = null;
    var dspark_dir: ?[]const u8 = null;
    var dump_dspark: ?[]const u8 = null;
    var gen_n: usize = 0;
    var ctx_len: u32 = 4096;
    var metal4 = true;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--no-metal4")) {
            metal4 = false;
        } else if (std.mem.eql(u8, args[i], "--ids") and i + 1 < args.len) {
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
        } else if (std.mem.eql(u8, args[i], "--dspark") and i + 1 < args.len) {
            i += 1;
            dspark_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--dump-dspark") and i + 1 < args.len) {
            i += 1;
            dump_dspark = args[i];
        } else if (std.mem.eql(u8, args[i], "--gen") and i + 1 < args.len) {
            i += 1;
            gen_n = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--context") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        }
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
    var k = try ling.kernels.Kernels.init(a, device, metal4);
    defer k.deinit();
    std.debug.print("ling-eval: device={s} bf16_nax={any} mla_qlat_nax={any}\n", .{ device.name(), k.bf16_nax != null, k.mla_qlat_nax != null });

    var t0 = std.Io.Timestamp.now(io, .awake);
    var graph = try ling.graph.Graph.load(a, io, device, queue, &k, dir);
    defer graph.deinit();
    const load_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e6;
    std.debug.print("ling-eval: loaded {d}L hidden={d} experts={d} in {d:.1} ms\n", .{ graph.c.layers, graph.c.hidden, graph.c.experts, load_ms });

    const m = try ling.backend.Metal.initOpts(a, &graph, device, queue, &k, 1, @max(ctx_len, @as(u32, @intCast(ids_list.items.len + gen_n + 16))), ling.backend.configuredPrefillRows(), dump_path != null, 1.0, 0);
    defer m.deinit();

    var ds_problem: []const u8 = "";
    const ds_opt: ?*ling.dspark.Drafter = if (dspark_dir) |dd|
        try ling.dspark.Drafter.load(a, io, m, dd, null, &ds_problem)
    else
        null;
    defer if (ds_opt) |ds| ds.deinit();

    const vocab = graph.c.vocab;
    const all_logits: []f32 = if (dump_path != null) try a.alloc(f32, ids_list.items.len * vocab) else &.{};
    defer if (dump_path != null) a.free(all_logits);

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

    if (ds_opt) |ds| {
        const res = try ds.debugPropose(0, ids_list.items.len, last_tok);
        std.debug.print("DSPARK_DRAFT:", .{});
        for (res.tokens, 0..) |tok, idx| std.debug.print("{s}{d}", .{ if (idx == 0) " " else ",", tok });
        std.debug.print("\nDSPARK_CONF:", .{});
        for (res.probs, 0..) |pr, idx| std.debug.print("{s}{d:.6}", .{ if (idx == 0) " " else ",", pr });
        std.debug.print("\n", .{});
        if (dump_dspark) |dpath| {
            var df = try std.Io.Dir.cwd().createFile(io, dpath, .{});
            defer df.close(io);
            const f32_buf = try a.alloc(f32, res.base_logits_bf16.len);
            defer a.free(f32_buf);
            for (res.base_logits_bf16, f32_buf) |bits, *out| out.* = @bitCast(@as(u32, bits) << 16);
            var dhdr: [16]u8 = undefined;
            @memcpy(dhdr[0..8], "TFDSPK01");
            std.mem.writeInt(u32, dhdr[8..12], ds.c.block, .little);
            std.mem.writeInt(u32, dhdr[12..16], vocab, .little);
            try df.writeStreamingAll(io, &dhdr);
            try df.writeStreamingAll(io, std.mem.sliceAsBytes(f32_buf));
        }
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
