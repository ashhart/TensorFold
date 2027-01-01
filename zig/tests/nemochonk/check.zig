//! Live numerical parity, NAX prefill parity, profiling, & throughput benchmark for Mistral 5 Nano (NemoChonk) on
const std = @import("std");
pub const tf_metal4 = true;
const mtl = @import("metal");
const nc = @import("nemochonk");
const nc_lib = @import("nemochonk_metallib");
const check_bench = @import("check_bench.zig");
const check_profile = @import("check_profile.zig");
const check_sample = @import("check_sample.zig");
const check_long = @import("check_long.zig");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const Parity = struct {
    cos: f64,
    max_abs: f32,
    rmse: f64,
};

fn compareF32(a: []const f32, b: []const f32) Parity {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var max_abs: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
        se += @as(f64, d) * @as(f64, d);
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0) dot / denom else 0,
        .max_abs = max_abs,
        .rmse = @sqrt(se / @as(f64, @floatFromInt(a.len))),
    };
}

fn compareBf16ToF32(bf: []const u16, ref: []const f32) Parity {
    std.debug.assert(bf.len == ref.len);
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var max_abs: f32 = 0;
    for (bf, ref) |xb, y| {
        const x = bf16ToF32(xb);
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
        se += @as(f64, d) * @as(f64, d);
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return .{
        .cos = if (denom > 0) dot / denom else 0,
        .max_abs = max_abs,
        .rmse = @sqrt(se / @as(f64, @floatFromInt(ref.len))),
    };
}

fn runCmd(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU FAILURE: {s}\n", .{msg});
        return error.GpuFailed;
    }
}

fn readU32(bytes: []const u8, off: *usize) u32 {
    const v = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return v;
}

fn readF32Slice(gpa: std.mem.Allocator, bytes: []const u8, off: *usize) ![]f32 {
    const n = readU32(bytes, off);
    const out = try gpa.alloc(f32, n);
    for (out) |*dst| {
        dst.* = @bitCast(std.mem.readInt(u32, bytes[off.*..][0..4], .little));
        off.* += 4;
    }
    return out;
}

fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var model_dir_opt: ?[]const u8 = if (std.c.getenv("TF_NEMOCHONK_MODEL")) |p| std.mem.span(p) else null;
    var golden_path: ?[]const u8 = null;
    var private_experts: bool = blk: {
        var ram: u64 = 0;
        var rlen: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &ram, &rlen, null, 0) != 0) break :blk false;
        break :blk ram >= 128 * 1024 * 1024 * 1024;
    };
    var verify_parity: bool = false;
    var run_bench: bool = false;
    var do_profile: bool = false;
    var do_nax_parity: bool = false;
    var do_sample_parity: bool = false;
    var do_long: bool = false;
    var use_metal4: bool = true;
    var prefill_len: u32 = 1024;
    var chunk_size: u32 = 1024;
    var decode_tokens: u32 = 128;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_dir_opt = args[i];
        } else if (std.mem.eql(u8, args[i], "--golden") and i + 1 < args.len) {
            i += 1;
            golden_path = args[i];
        } else if (std.mem.eql(u8, args[i], "--private-experts")) {
            private_experts = true;
        } else if (std.mem.eql(u8, args[i], "--no-private-experts")) {
            private_experts = false;
        } else if (std.mem.eql(u8, args[i], "--verify-parity")) {
            verify_parity = true;
        } else if (std.mem.eql(u8, args[i], "--bench")) {
            run_bench = true;
        } else if (std.mem.eql(u8, args[i], "--profile")) {
            do_profile = true;
        } else if (std.mem.eql(u8, args[i], "--metal3")) {
            use_metal4 = false;
        } else if (std.mem.eql(u8, args[i], "--nax-parity")) {
            do_nax_parity = true;
        } else if (std.mem.eql(u8, args[i], "--sample-parity")) {
            do_sample_parity = true;
        } else if (std.mem.eql(u8, args[i], "--long")) {
            do_long = true;
        } else if (std.mem.eql(u8, args[i], "--prefill") and i + 1 < args.len) {
            i += 1;
            prefill_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--chunk") and i + 1 < args.len) {
            i += 1;
            chunk_size = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--decode") and i + 1 < args.len) {
            i += 1;
            decode_tokens = try std.fmt.parseInt(u32, args[i], 10);
        }
    }

    const t0 = nowNs(io);
    const pool0 = mtl.objc.Pool.push();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = if (use_metal4) (device.queue4() catch try device.queue()) else try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromBytes(device, nc_lib.bytes);
    defer lib.deinit();
    var k = try nc.kernels.Kernels.init(device, lib);
    defer k.deinit();

    if (do_sample_parity) {
        try check_sample.runSampleParity(gpa, device, queue, &k);
        if (model_dir_opt == null and !do_long) {
            pool0.pop();
            return;
        }
    }
    if (do_long and model_dir_opt == null) {
        try check_long.runLongDsaCheck(gpa, io, device, queue, &k);
        pool0.pop();
        return;
    }

    const model_dir = model_dir_opt orelse {
        std.debug.print("usage: tf-nemochonk-check --model <dir> (or --long, or set TF_NEMOCHONK_MODEL)\n", .{});
        return error.MissingModelDir;
    };
    const cfg = try nc.config.Config.loadFromDir(gpa, io, model_dir);
    var shards: ?nc.shards.Shards = null;
    defer if (shards) |*sh| sh.deinit();
    const is_fitq2 = (std.Io.Dir.cwd().statFile(io, try std.fs.path.join(gpa, &.{ model_dir, "fitq_manifest.json" }), .{}) catch null) != null;
    const load_q = try device.queue();
    var model = if (is_fitq2) try nc.weights_fitq2.load(gpa, io, model_dir, device, load_q, lib, cfg, .{
        .load_mtp = false,
        .private_experts = false,
        .dir = model_dir,
        .io = io,
    }) else blk: {
        shards = try nc.shards.Shards.open(gpa, io, device, model_dir, private_experts);
        break :blk try nc.weights.Model.load(gpa, device, load_q, cfg, shards.?.source(), .{
            .load_mtp = true,
            .private_experts = private_experts,
            .dir = model_dir,
            .io = io,
            .lbf11_k = &k,
        });
    };
    load_q.deinit();
    defer model.deinit();
    if (!model.usesShards()) {
        shards.?.deinit();
        shards = null;
    }
    pool0.pop();

    const load_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
    var mapped_bytes: u64 = 0;
    if (shards) |*sh| for (sh.files.items) |f| {
        if (f.map) |mp| mapped_bytes += mp.size;
    };
    std.debug.print("NemoChonk loaded in {d:.1} ms | exact=lbf11+bf16+mxfp4 kv=bf16 draft_vocab={d} priv_xp={} | mapped={d:.2} GiB private_gpu={d:.2} GiB | nax_dense={} nax_xp={} nax_gdp={} m4={}\n", .{
        load_ms,
        model.head.draft_head.N,
        private_experts,
        @as(f64, @floatFromInt(mapped_bytes)) / (1024.0 * 1024.0 * 1024.0),
        @as(f64, @floatFromInt(model.owned.bytes)) / (1024.0 * 1024.0 * 1024.0),
        k.bf16_nax_bf16 != null,
        k.xp_w1_nax != null,
        k.gdp_chunk_recur_nax != null,
        queue.isMetal4(),
    });

    const eff_prefill: u32 = if (do_long) @max(prefill_len, 33000) else prefill_len;
    const max_ctx: u32 = @max(4096, eff_prefill + decode_tokens + 64);
    const rows_max: u32 = chunk_size;
    var state = try nc.state.State.init(gpa, device, cfg, .{
        .slots = 1,
        .max_ctx = max_ctx,
        .log_rows = 16,
    }, model.mtp != null);
    defer state.deinit();
    var sc = try nc.round.Scratch.initExFq2(device, &cfg, rows_max, max_ctx, model.has_exl3, model.has_fitq2);
    defer sc.deinit();

    var all_bufs: std.ArrayList(mtl.Buffer) = .empty;
    defer all_bufs.deinit(gpa);
    if (shards) |*sh| try sh.buffers(&all_bufs, gpa);
    try model.buffers(&all_bufs, gpa);
    try state.buffers(&all_bufs, gpa);
    try sc.buffers(&all_bufs, gpa);
    const res = device.residencySet(all_bufs.items.len) catch null;
    defer if (res) |r| {
        queue.removeResidencySet(r);
        r.deinit();
    };
    if (res) |r| {
        for (all_bufs.items) |b| r.add(b);
        r.commit();
        r.requestResidency();
        queue.addResidencySet(r);
    }

    if (verify_parity) try @import("check_verify_parity.zig").run(gpa, &model, &k, &state, &sc, queue);
    if (do_long) try check_long.runModelLongParity(gpa, &model, &k, &state, &sc, queue, eff_prefill);

    // --- 1. Exact Golden Parity Verification ---
    if (golden_path) |gp| {
        const gbytes = try std.Io.Dir.cwd().readFileAlloc(io, gp, gpa, .limited(64 * 1024 * 1024));
        defer gpa.free(gbytes);
        var off: usize = 0;
        const plen = readU32(gbytes, &off);
        const glen = readU32(gbytes, &off);
        const prompt = try gpa.alloc(u32, plen);
        defer gpa.free(prompt);
        for (prompt) |*p| p.* = readU32(gbytes, &off);
        const ref_gen = try gpa.alloc(u32, glen);
        defer gpa.free(ref_gen);
        for (ref_gen) |*g| g.* = readU32(gbytes, &off);
        const ref_mtp_top1 = readU32(gbytes, &off);
        _ = readU32(gbytes, &off);
        _ = readU32(gbytes, &off);
        const ref_embed = try readF32Slice(gpa, gbytes, &off);
        defer gpa.free(ref_embed);
        const blk_ids = [_]u32{ 0, 1, 2, 3, 4, cfg.num_blocks - 2, cfg.num_blocks - 1 };
        var blk_refs: [blk_ids.len][]f32 = undefined;
        defer for (blk_refs) |r| gpa.free(r);
        for (0..blk_ids.len) |bi| blk_refs[bi] = try readF32Slice(gpa, gbytes, &off);
        const ref_h_final = try readF32Slice(gpa, gbytes, &off);
        defer gpa.free(ref_h_final);
        const ref_logits = try readF32Slice(gpa, gbytes, &off);
        defer gpa.free(ref_logits);
        const ref_mtp_logits = try readF32Slice(gpa, gbytes, &off);
        defer gpa.free(ref_mtp_logits);
        const H: u32 = cfg.hidden;
        const V: u32 = cfg.vocab;

        state.reset(0);
        try sc.load(&state, &.{.{ .slot = 0, .rows = plen, .commit = true }}, prompt);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(&model, &k, &state, &sc, enc, .{ .logits_rows = 1 });
            enc.end();
            try runCmd(cb);
        }
        state.advance(0, plen, true, plen);

        const hf_bf16 = sc.h_final.slice(u16, @as(usize, plen) * H)[@as(usize, plen - 1) * H .. @as(usize, plen) * H];
        const ph = compareBf16ToF32(hf_bf16, ref_h_final);
        const logits = sc.logits.slice(f32, V);
        const pl = compareF32(logits, ref_logits);
        const top1 = sc.tokens.slice(u32, 1)[0];

        std.debug.print("\n--- Golden Parity (prompt_len={d}) ---\n", .{plen});
        std.debug.print("  h_final:   cos={d:.6}  max_abs={d:.4}  rmse={d:.5}\n", .{ ph.cos, ph.max_abs, ph.rmse });
        std.debug.print("  logits:    cos={d:.6}  max_abs={d:.4}  rmse={d:.5}  top1={d} (ref={d}, {s})\n", .{
            pl.cos, pl.max_abs, pl.rmse, top1, ref_gen[0], if (top1 == ref_gen[0]) "MATCH" else "DIFF",
        });

        if (ref_mtp_logits.len == V and model.mtp != null) {
            const mtp_ids = try gpa.alloc(u32, plen);
            defer gpa.free(mtp_ids);
            for (0..plen - 1) |idx| mtp_ids[idx] = prompt[idx + 1];
            mtp_ids[plen - 1] = top1;
            @memcpy(sc.ids.slice(u32, plen), mtp_ids);
            const mr = sc.mtp_mrows.slice(nc.kernels.DsaRow, plen);
            for (0..plen) |idx| mr[idx] = .{ .slot = 0, .pos = @intCast(idx) };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeMtp(&model, &k, &state, &sc, enc, sc.ref("ids"), sc.ref("h_final"), plen, plen - 1, true);
            enc.end();
            try runCmd(cb);
            const mlogits = sc.logits.slice(f32, V);
            const pm = compareF32(mlogits, ref_mtp_logits);
            const mtop1 = sc.tokens.slice(u32, 1)[0];
            std.debug.print("  mtp_step1: cos={d:.6}  max_abs={d:.4}  rmse={d:.5}  top1={d} (ref={d}, {s})\n", .{
                pm.cos, pm.max_abs, pm.rmse, mtop1, ref_mtp_top1, if (mtop1 == ref_mtp_top1) "MATCH" else "DIFF",
            });
        }

        var gen_out: [32]u32 = undefined;
        gen_out[0] = top1;
        var matched: u32 = if (top1 == ref_gen[0]) 1 else 0;
        for (1..glen) |step| {
            const next_in = [_]u32{gen_out[step - 1]};
            try sc.load(&state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &next_in);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(&model, &k, &state, &sc, enc, .{ .logits_rows = 1 });
            enc.end();
            try runCmd(cb);
            state.advance(0, 1, true, 1);
            gen_out[step] = sc.tokens.slice(u32, 1)[0];
            if (gen_out[step] == ref_gen[step]) matched += 1;
        }
        std.debug.print("  greedy {d}-tok match: {d}/{d} | got={any} ref={any}\n", .{
            glen, matched, glen, gen_out[0..glen], ref_gen,
        });
    }

    if (do_nax_parity) {
        try check_bench.checkPrefillNaxParity(gpa, &model, &k, &state, &sc, queue);
    }

    if (do_profile) {
        try check_profile.runProfile(gpa, io, &model, &k, &state, &sc, queue);
    }

    if (run_bench) {
        std.debug.print("\n--- Throughput Benchmark (prefill={d}, chunk={d}, decode={d}) ---\n", .{ prefill_len, chunk_size, decode_tokens });

        {
            const warm = [_]u32{ 1, 2599, 9056, 1398 };
            state.reset(0);
            try sc.load(&state, &.{.{ .slot = 0, .rows = 4, .commit = true }}, &warm);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(&model, &k, &state, &sc, enc, .{ .logits_rows = 1 });
            enc.end();
            try runCmd(cb);
        }

        const ptoks = try gpa.alloc(u32, prefill_len);
        defer gpa.free(ptoks);
        const seed = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
        for (ptoks, 0..) |*t, idx| t.* = seed[idx % seed.len];
        state.reset(0);
        const t_pf0 = nowNs(io);
        var pos: u32 = 0;
        while (pos < prefill_len) {
            const chunk = @min(rows_max, prefill_len - pos);
            const is_last = (pos + chunk == prefill_len);
            try sc.load(&state, &.{.{ .slot = 0, .rows = chunk, .commit = true }}, ptoks[pos .. pos + chunk]);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            queue.roundBegin("nemochonk prefill");
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(&model, &k, &state, &sc, enc, .{ .logits_rows = if (is_last) 1 else 0 });
            enc.end();
            try runCmd(cb);
            queue.roundEnd();
            state.advance(0, chunk, true, chunk);
            pos += chunk;
        }
        const pf_s = @as(f64, @floatFromInt(nowNs(io) - t_pf0)) / 1e9;
        std.debug.print("[MEASURED] Prefill {d} tok (chunk={d}): {d:.1} ms ({d:.1} tok/s)\n", .{
            prefill_len, chunk_size, pf_s * 1e3, @as(f64, @floatFromInt(prefill_len)) / pf_s,
        });

        const raw_prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460 };
        try check_bench.benchPrompt(gpa, io, "raw-text", &raw_prompt, decode_tokens, &model, &k, &state, &sc, queue);

        const code_prompt = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
        try check_bench.benchPrompt(gpa, io, "chat-code", &code_prompt, decode_tokens, &model, &k, &state, &sc, queue);
    }
}
