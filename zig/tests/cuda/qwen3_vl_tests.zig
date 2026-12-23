//! Qwen3-VL CUDA GPU tests: vision attention FP64 parity, DeepStack vision, BF16/FP8 decode, rolling-KV reuse.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const q3vl = @import("qwen3_vl_cuda");
const vision = q3vl.vision;
const check = @import("check.zig");

const Gpu = check.Gpu;

fn requireDir(cmd: []const u8, rest: []const [:0]const u8) ![]const u8 {
    if (rest.len > 0 and rest[0].len > 0) return rest[0];
    std.debug.print("usage: tf-cuda-test {s} <model_dir> [extra_args...]\n", .{cmd});
    return error.MissingArgument;
}

pub fn run(gpu: Gpu, cmd: []const u8, rest: []const [:0]const u8) !void {
    if (std.mem.eql(u8, cmd, "qwen3-vl-vision")) {
        const dir = try requireDir(cmd, rest);
        const dump_dir: ?[]const u8 = if (rest.len > 1) rest[1] else null;
        return runVision(gpu, dir, dump_dir);
    }
    if (std.mem.eql(u8, cmd, "qwen3-vl-forward")) {
        const dir = try requireDir(cmd, rest);
        return runForward(gpu, dir, rest);
    }
    if (std.mem.eql(u8, cmd, "qwen3-vl-prof")) {
        const dir = try requireDir(cmd, rest);
        return runProf(gpu, dir);
    }
    return error.UnknownCommand;
}

fn f32ToBf16(v: f32) u16 {
    var bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    bits +%= 0x7fff +% ((bits >> 16) & 1);
    return @truncate(bits >> 16);
}

fn bf16ToF64(raw: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, raw) << 16)));
}

fn checkAttentionFp64(gpu: Gpu) !void {
    const a = gpu.gpa;
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen_vision);
    defer mod.unload();
    const f = try mod.function("tf_qv_attention64");
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();

    const n: usize = 160;
    const heads: usize = 16;
    const d: usize = 64;
    const cu = [_]i32{ 0, 72, 160 };
    var prng = std.Random.DefaultPrng.init(0x5133564c);
    const rng = prng.random();

    const q = try a.alloc(u16, n * heads * d);
    defer a.free(q);
    const k = try a.alloc(u16, n * heads * d);
    defer a.free(k);
    const v = try a.alloc(u16, n * heads * d);
    defer a.free(v);
    const out = try a.alloc(u16, n * heads * d);
    defer a.free(out);
    for (q, k, v) |*qq, *kk, *vv| {
        qq.* = f32ToBf16((rng.float(f32) - 0.5) * 1.5);
        kk.* = f32ToBf16((rng.float(f32) - 0.5) * 1.5);
        vv.* = f32ToBf16((rng.float(f32) - 0.5) * 1.5);
    }

    var dq = try cuda.DeviceBuffer.alloc(gpu.d, q.len * 2);
    defer dq.free();
    var dk = try cuda.DeviceBuffer.alloc(gpu.d, k.len * 2);
    defer dk.free();
    var dv = try cuda.DeviceBuffer.alloc(gpu.d, v.len * 2);
    defer dv.free();
    var dout = try cuda.DeviceBuffer.alloc(gpu.d, out.len * 2);
    defer dout.free();
    try dq.upload(0, std.mem.sliceAsBytes(q));
    try dk.upload(0, std.mem.sliceAsBytes(k));
    try dv.upload(0, std.mem.sliceAsBytes(v));

    const sc32: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    for (0..2) |seg| {
        const s0: usize = @intCast(cu[seg]);
        const s1: usize = @intCast(cu[seg + 1]);
        const slen = s1 - s0;
        var args: cuda.Args = .{};
        args.add(dq.ptr);
        args.add(dk.ptr);
        args.add(dv.ptr);
        args.add(dout.ptr);
        args.add(@as(c_int, n));
        args.add(@as(c_int, heads));
        args.add(@as(c_int, @intCast(s0)));
        args.add(@as(c_int, @intCast(slen)));
        args.add(sc32);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast((slen + 63) / 64), .y = heads }, .block = .{ .x = 64 } }, s, &args);
    }
    try s.synchronize();
    try dout.download(0, std.mem.sliceAsBytes(out));

    var max_diff: f64 = 0.0;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
    const scores = try a.alloc(f64, 96);
    defer a.free(scores);
    for (0..2) |seg| {
        const s0: usize = @intCast(cu[seg]);
        const s1: usize = @intCast(cu[seg + 1]);
        const slen = s1 - s0;
        for (0..heads) |h| {
            for (s0..s1) |qi| {
                var mx: f64 = -1e30;
                for (0..slen) |kj_rel| {
                    const kj = s0 + kj_rel;
                    var dot: f64 = 0.0;
                    for (0..d) |x| {
                        dot += bf16ToF64(q[(h * n + qi) * d + x]) * bf16ToF64(k[(h * n + kj) * d + x]);
                    }
                    const sc = dot * scale;
                    scores[kj_rel] = sc;
                    if (sc > mx) mx = sc;
                }
                var sum: f64 = 0.0;
                for (0..slen) |kj_rel| {
                    scores[kj_rel] = @exp(scores[kj_rel] - mx);
                    sum += scores[kj_rel];
                }
                for (0..d) |x| {
                    var acc: f64 = 0.0;
                    for (0..slen) |kj_rel| {
                        const kj = s0 + kj_rel;
                        acc += (scores[kj_rel] / sum) * bf16ToF64(v[(h * n + kj) * d + x]);
                    }
                    const actual = bf16ToF64(out[(qi * heads + h) * d + x]);
                    try check.expect(std.math.isFinite(actual), "non-finite attention output", .{});
                    const diff = @abs(actual - acc);
                    max_diff = @max(max_diff, diff);
                }
            }
        }
    }
    try check.expect(max_diff <= 1.6e-2, "tf_qv_attention64 FP64 parity max_diff={d:.6}", .{max_diff});
    check.pass("tf_qv_attention64 vs FP64 max_abs_diff={d:.6}", .{max_diff});
}

fn fillDeterministicPixels(buf: []f32, gh: u32, gw: u32) void {
    _ = .{ gh, gw };
    for (buf, 0..) |*px, idx| {
        const m: f32 = @floatFromInt(idx % 251);
        px.* = (m / 125.0) - 1.0;
    }
}

fn runVision(gpu: Gpu, dir: []const u8, dump_dir: ?[]const u8) !void {
    try checkAttentionFp64(gpu);
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, cfg_path, a, .limited(1 << 20));
    defer a.free(cfg_bytes);
    const model_cfg = try q3vl.config.Config.parse(a, cfg_bytes);
    var v = try vision.Vision.openDeepStack(a, gpu.io, gpu.d, s, dir, model_cfg.hidden, .{ .image_tokens = 4096, .max_images = 4 });
    defer v.deinit();
    const n_taps = v.tower.c.deepstack_len;
    try check.expect(n_taps == model_cfg.deepstack_len and n_taps > 0, "unexpected deepstack tap count {d}", .{n_taps});

    const gh: u32 = 48;
    const gw: u32 = 28;
    const n_patches: usize = @as(usize, gh) * gw;
    const merged_rows: usize = n_patches / 4;
    const px = try a.alloc(f32, n_patches * vision.patch_width);
    defer a.free(px);
    fillDeterministicPixels(px, gh, gw);

    const out_bytes = merged_rows * v.tower.c.out_hidden * 2;
    var d_main = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
    defer d_main.free();
    var d_deep: [4]cuda.DeviceBuffer = undefined;
    var alloc_deep: usize = 0;
    defer for (d_deep[0..alloc_deep]) |*db| db.free();
    var d_ptrs_buf: [4]u64 = undefined;
    try check.expect(n_taps <= d_deep.len, "deepstack taps exceed buffer cap", .{});
    for (0..n_taps) |ti| {
        d_deep[ti] = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
        d_ptrs_buf[ti] = d_deep[ti].ptr;
        alloc_deep += 1;
    }

    const grid = [_]vision.Grid{.{ .h = gh, .w = gw }};
    const t0 = std.Io.Timestamp.now(gpu.io, .awake);
    try v.tower.encodeDeep(px, &grid, d_main.ptr, d_ptrs_buf[0..n_taps]);
    const t1 = std.Io.Timestamp.now(gpu.io, .awake);
    const elapsed_ns = t0.durationTo(t1).nanoseconds;

    const host = try a.alloc(u16, merged_rows * v.tower.c.out_hidden);
    defer a.free(host);
    try d_main.download(0, std.mem.sliceAsBytes(host));
    var nonzero: usize = 0;
    for (host) |w| {
        const f = bf16ToF64(w);
        try check.expect(std.math.isFinite(f), "non-finite main visual feature", .{});
        if (f != 0.0) nonzero += 1;
    }
    try check.expect(nonzero > 0, "all-zero main visual features", .{});

    if (dump_dir) |dd| {
        try dumpBin(a, gpu.io, dd, "pixels.f32", std.mem.sliceAsBytes(px));
        try dumpBin(a, gpu.io, dd, "main.bf16", std.mem.sliceAsBytes(host));
    }

    for (d_deep[0..n_taps], 0..) |*db, di| {
        try db.download(0, std.mem.sliceAsBytes(host));
        var dnz: usize = 0;
        for (host) |w| {
            const f = bf16ToF64(w);
            try check.expect(std.math.isFinite(f), "non-finite deepstack[{d}] feature", .{di});
            if (f != 0.0) dnz += 1;
        }
        try check.expect(dnz > 0, "all-zero deepstack[{d}] features", .{di});
        if (dump_dir) |dd| {
            var name_buf: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "deep{d}.bf16", .{di});
            try dumpBin(a, gpu.io, dd, name, std.mem.sliceAsBytes(host));
        }
    }
    check.pass("qwen3-vl-vision 768x448_hxw DeepStack smoke encode_ms={d:.2} tokens={d}", .{ @as(f64, @floatFromInt(elapsed_ns)) / 1e6, merged_rows });
}

fn dumpBin(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, data: []const u8) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    const p = try std.fs.path.join(a, &.{ dir, name });
    defer a.free(p);
    var f = try std.Io.Dir.cwd().createFile(io, p, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, data);
}

const PhaseMs = struct { prefill_ms: f64, decode15_ms: f64, total_ms: f64 };

fn decodeGreedyTimed(a: std.mem.Allocator, io: std.Io, be: lanes.backend.Backend, prompt: []const u32, images: []const lanes.stream.Image, max_new: u32, out_tokens: []u32, saved_reuse: ?*anyopaque, reuse_at: u32) !PhaseMs {
    var st = try lanes.Stream.init(a, .{ .id = "q3vl-check", .prompt = prompt, .images = images, .max_new = max_new, .drafts = false });
    defer st.deinit(a);
    st.reuse.saved = saved_reuse;
    st.reuse.at = reuse_at;
    const t0 = std.Io.Timestamp.now(io, .awake);
    try be.prefill(&st);
    defer be.release(&st);
    var h = try be.first(&st, prompt.len);
    out_tokens[0] = try be.read(h);
    const t1 = std.Io.Timestamp.now(io, .awake);
    var step: usize = 1;
    while (step < max_new) : (step += 1) {
        h = try be.queue(&st, .{ .handle = h }, prompt.len + step);
        out_tokens[step] = try be.read(h);
    }
    const t2 = std.Io.Timestamp.now(io, .awake);
    return .{
        .prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6,
        .decode15_ms = @as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1e6,
        .total_ms = @as(f64, @floatFromInt(t0.durationTo(t2).nanoseconds)) / 1e6,
    };
}

fn decodeGreedy(a: std.mem.Allocator, be: lanes.backend.Backend, prompt: []const u32, images: []const lanes.stream.Image, max_new: u32, out_tokens: []u32, saved_reuse: ?*anyopaque, reuse_at: u32) !void {
    var st = try lanes.Stream.init(a, .{ .id = "q3vl-check", .prompt = prompt, .images = images, .max_new = max_new, .drafts = false });
    defer st.deinit(a);
    st.reuse.saved = saved_reuse;
    st.reuse.at = reuse_at;
    try be.prefill(&st);
    defer be.release(&st);
    var h = try be.first(&st, prompt.len);
    out_tokens[0] = try be.read(h);
    var step: usize = 1;
    while (step < max_new) : (step += 1) {
        h = try be.queue(&st, .{ .handle = h }, prompt.len + step);
        out_tokens[step] = try be.read(h);
    }
}

fn buildPromptWithImage(a: std.mem.Allocator, gh: u32, gw: u32, prefix_len: usize, suffix_len: usize, px: []f32) !struct { prompt: []u32, img: lanes.stream.Image } {
    const img_tokens = (gh / 2) * (gw / 2);
    const total = prefix_len + 2 + img_tokens + suffix_len;
    const prompt = try a.alloc(u32, total);
    for (0..prefix_len) |i| prompt[i] = @intCast(100 + (i % 500));
    prompt[prefix_len] = 151652;
    for (0..img_tokens) |k| prompt[prefix_len + 1 + k] = 151655;
    prompt[prefix_len + 1 + img_tokens] = 151653;
    for (0..suffix_len) |i| prompt[prefix_len + 2 + img_tokens + i] = @intCast(2000 + (i % 500));
    fillDeterministicPixels(px, gh, gw);
    return .{
        .prompt = prompt,
        .img = .{ .pixels = px, .gh = gh, .gw = gw, .at = @intCast(prefix_len + 1), .tokens = img_tokens },
    };
}

fn benchFrame(a: std.mem.Allocator, io: std.Io, be: lanes.backend.Backend, label: []const u8, gh: u32, gw: u32) !f64 {
    const n_patches: usize = @as(usize, gh) * gw;
    const px = try a.alloc(f32, n_patches * vision.patch_width);
    defer a.free(px);
    const built = try buildPromptWithImage(a, gh, gw, 24, 16, px);
    defer a.free(built.prompt);
    const imgs = [_]lanes.stream.Image{built.img};
    var toks: [16]u32 = undefined;
    try decodeGreedy(a, be, built.prompt, &imgs, 16, &toks, null, 0);
    var best: PhaseMs = .{ .prefill_ms = 1e9, .decode15_ms = 1e9, .total_ms = 1e9 };
    var best_toks: [16]u32 = toks;
    for (0..5) |_| {
        const m = try decodeGreedyTimed(a, io, be, built.prompt, &imgs, 16, &toks, null, 0);
        try check.expect(std.mem.eql(u32, &toks, &best_toks), "non-deterministic greedy decode across benchmark reps", .{});
        if (m.total_ms < best.total_ms) best = m;
    }
    std.debug.print("BENCH {s} (H={d}xW={d}, tokens={d}, best_of_5): total={d:.2}ms (prefill+first={d:.2}ms decode15={d:.2}ms) first4={any}\n", .{
        label, gh * 16, gw * 16, (gh / 2) * (gw / 2), best.total_ms, best.prefill_ms, best.decode15_ms, best_toks[0..4],
    });
    return best.total_ms;
}

fn runForward(gpu: Gpu, dir: []const u8, rest: []const [:0]const u8) !void {
    _ = rest;
    const a = gpu.gpa;
    const opts: q3vl.native.Options = .{ .context = 8192, .drafts = false, .lanes = 2, .vision = .{ .image_tokens = 4096, .max_images = 4 } };
    var loaded = try q3vl.native.open(a, gpu.io, gpu.ctx, dir, null, opts);
    defer loaded.deinit(loaded.ctx);
    try q3vl.native.attach(loaded.ctx, 1, 64);

    // Rolling-KV trim & snapshot restore parity check
    const sys_len: u32 = 32;
    const px = try a.alloc(f32, 48 * 28 * vision.patch_width);
    defer a.free(px);
    const built = try buildPromptWithImage(a, 48, 28, sys_len, 24, px);
    defer a.free(built.prompt);
    const imgs = [_]lanes.stream.Image{built.img};

    var st_save = try lanes.Stream.init(a, .{ .id = "save", .prompt = built.prompt[0..sys_len], .max_new = 16, .drafts = false });
    defer st_save.deinit(a);
    try loaded.backend.prefill(&st_save);
    const snap = try q3vl.native.snap_save(loaded.target, &st_save, sys_len);
    defer q3vl.native.snap_drop(loaded.target, snap);
    loaded.backend.release(&st_save);

    var fresh_toks: [16]u32 = undefined;
    var reuse_toks: [16]u32 = undefined;
    try decodeGreedy(a, loaded.backend, built.prompt, &imgs, 16, &fresh_toks, null, 0);
    try decodeGreedy(a, loaded.backend, built.prompt, &imgs, 16, &reuse_toks, snap, sys_len);
    try check.expect(std.mem.eql(u32, &fresh_toks, &reuse_toks), "rolling-KV snap restore mismatch: {any} vs {any}", .{ fresh_toks, reuse_toks });

    // Multi-turn rolling-KV trim: restore snap + prefill new turns + image
    const built2 = try buildPromptWithImage(a, 48, 28, sys_len + 48, 20, px);
    defer a.free(built2.prompt);
    const imgs2 = [_]lanes.stream.Image{built2.img};
    var trim_fresh: [16]u32 = undefined;
    var trim_reuse: [16]u32 = undefined;
    try decodeGreedy(a, loaded.backend, built2.prompt, &imgs2, 16, &trim_fresh, null, 0);
    const t_inc0 = std.Io.Timestamp.now(gpu.io, .awake);
    try decodeGreedy(a, loaded.backend, built2.prompt, &imgs2, 16, &trim_reuse, snap, sys_len);
    const inc_ms = @as(f64, @floatFromInt(t_inc0.durationTo(std.Io.Timestamp.now(gpu.io, .awake)).nanoseconds)) / 1e6;
    try check.expect(std.mem.eql(u32, &trim_fresh, &trim_reuse), "rolling-KV trimmed history mismatch", .{});
    std.debug.print("PREFIX_REUSE saved=32 inc_16tok_ms={d:.2}\n", .{inc_ms});

    const ms_768 = try benchFrame(a, gpu.io, loaded.backend, "768x448_hxw", 48, 28);
    const ms_1280 = try benchFrame(a, gpu.io, loaded.backend, "1280x704_hxw", 80, 44);
    check.pass("qwen3-vl-forward snap_parity=ok 768x448_hxw={d:.2}ms 1280x704_hxw={d:.2}ms", .{ ms_768, ms_1280 });
}

fn runProf(gpu: Gpu, dir: []const u8) !void {
    const a = gpu.gpa;
    const opts: q3vl.native.Options = .{ .context = 8192, .drafts = false, .lanes = 2, .vision = .{ .image_tokens = 4096, .max_images = 4 } };
    var loaded = try q3vl.native.open(a, gpu.io, gpu.ctx, dir, null, opts);
    defer loaded.deinit(loaded.ctx);
    try q3vl.native.attach(loaded.ctx, 1, 64);

    const b = loaded.target;
    const m = &b.m.base;
    const k = b.e.k;
    const w = b.e.w;
    const s = b.e.s;
    const px = try a.alloc(f32, 48 * 28 * vision.patch_width);
    defer a.free(px);
    const built = try buildPromptWithImage(a, 48, 28, 24, 16, px);
    defer a.free(built.prompt);
    const imgs = [_]lanes.stream.Image{built.img};
    var toks: [16]u32 = undefined;
    try decodeGreedy(a, loaded.backend, built.prompt, &imgs, 16, &toks, null, 0);

    // Measure standalone single-token forward (with vs without head, and Vision.encodeDeep warm)
    var st = try lanes.Stream.init(a, .{ .id = "prof", .prompt = built.prompt, .images = &imgs, .max_new = 16, .drafts = false });
    defer st.deinit(a);
    try loaded.backend.prefill(&st);
    defer loaded.backend.release(&st);
    const h0 = try loaded.backend.first(&st, built.prompt.len);
    _ = try loaded.backend.read(h0);
    try s.synchronize();

    const reps: usize = 30;
    const p_cont: u32 = @intCast(built.prompt.len);
    const t0 = std.Io.Timestamp.now(gpu.io, .awake);
    for (0..reps) |_| {
        var step_tok = [_]u32{349};
        try q3vl.pass.forward(b.e, &.{.{ .slot = 0, .p0 = p_cont, .tokens = &step_tok }}, false, 0, 1);
    }
    try s.synchronize();
    const dt_pass = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(gpu.io, .awake)).nanoseconds)) / 1e6 / @as(f64, reps);

    const t1 = std.Io.Timestamp.now(gpu.io, .awake);
    for (0..reps) |_| {
        try k.lane.matmul(s, m.s.x, w.head.k, 1, w.head, m.s.logits, m.s.part);
    }
    try s.synchronize();
    const dt_head = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(gpu.io, .awake)).nanoseconds)) / 1e6 / @as(f64, reps);

    const t2 = std.Io.Timestamp.now(gpu.io, .awake);
    for (0..reps) |_| {
        try k.lane.matmul(s, m.s.x, w.layers[0].qkv.k, 1, w.layers[0].qkv, m.s.wide, m.s.part);
        try k.lane.matmul(s, m.s.y, w.layers[0].o.k, 1, w.layers[0].o, m.s.r, m.s.part);
        try k.lane.matmul(s, m.s.x, w.layers[0].gate_up.k, 1, w.layers[0].gate_up, m.s.wide, m.s.part);
        try k.lane.matmul(s, m.s.y, w.layers[0].down.k, 1, w.layers[0].down, m.s.r, m.s.part);
    }
    try s.synchronize();
    const dt_l0 = @as(f64, @floatFromInt(t2.durationTo(std.Io.Timestamp.now(gpu.io, .awake)).nanoseconds)) / 1e6 / @as(f64, reps);

    const grid = [_]vision.Grid{.{ .h = 48, .w = 28 }};
    const out_hidden = b.tower.?.tower.c.out_hidden;
    const n_taps = b.tower.?.tower.c.deepstack_len;
    var d_out = try cuda.DeviceBuffer.alloc(gpu.d, 336 * out_hidden * 2);
    defer d_out.free();
    var d_outs_buf: [4]u64 = undefined;
    try check.expect(n_taps <= d_outs_buf.len, "deepstack taps exceed buffer cap", .{});
    for (0..n_taps) |ti| d_outs_buf[ti] = b.feats.items[0].deep[ti].ptr;
    const t3 = std.Io.Timestamp.now(gpu.io, .awake);
    for (0..10) |_| try b.tower.?.tower.encodeDeep(px, &grid, d_out.ptr, d_outs_buf[0..n_taps]);
    const dt_vis = @as(f64, @floatFromInt(t3.durationTo(std.Io.Timestamp.now(gpu.io, .awake)).nanoseconds)) / 1e6 / 10.0;

    const n_layers: f64 = @floatFromInt(w.layers.len);
    std.debug.print("PROF: pass1_ms={d:.3} (layers={d} linears_est={d:.3} head_ms={d:.3}) warm_vis_768={d:.3}ms\n", .{
        dt_pass, w.layers.len, dt_l0 * n_layers, dt_head, dt_vis,
    });
}
