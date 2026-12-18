//! Engine literal harness, diagnostics (capture/trace/forced/profile/stateHash), draft_vocab and draftKv checks.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const glm_host = @import("glm_host");
const cfg = tf.glm.config;
const wts = tf.glm.weights;
const st = tf.glm.state;
const fwd = tf.glm.forward;
const kernels = tf.glm.kernels;
const eng_mod = tf.glm.engine;
const act32 = tf.glm.activation32;
const fix = @import("glm_activation32_fixture.zig");
const glm_run = @import("glm_run.zig");

pub const Stats = struct {
    cases: usize = 0,
    max_f32_err: f64 = 0,
    max_select_err: f64 = 0,
    max_pack_err: f64 = 0,
    drafted: usize = 0,
    accepted: usize = 0,
    rejected: usize = 0,
    cache_hits: usize = 0,
    tokens_reused: usize = 0,
    bf16_src_hash: u64 = 0,
    f32_src_hash: u64 = 0,
    bf16_digest_v2: u64 = 0,
    f32_digest: u64 = 0,
    controls_green: usize = 0,
    controls_red: usize = 0,
};

pub const RunCtx = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k_bf16: *kernels.Kernels,
    k_f32: *kernels.Kernels,
    seed: u64,
    pool_env: bool,
    stats: *Stats,
};

pub fn check(cond: bool, comptime fmt: []const u8, args: anytype) !void {
    if (!cond) {
        std.debug.print("FAIL: " ++ fmt ++ "\n", args);
        return error.CheckFailed;
    }
}

pub fn hashBytes(bytes: []const u8) u64 {
    return std.hash.Wyhash.hash(0x8402, bytes);
}

pub fn makeTempPath(buf: []u8, tag: []const u8, id: usize) ![:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "/tmp/tf-glm-l2-{s}-{d}-{d}.bin", .{ tag, platform.c.getpid(), id }, 0);
}

/// Real Engine backed by deterministic SynthModel weights and a single owned arena; never calls Engine.deinit.
pub const SynthEngine = struct {
    a: std.mem.Allocator,
    w: *wts.Weights,
    e: eng_mod.Engine,

    pub const Opts = struct {
        absorbed: bool = false,
        mixed: bool = true,
        eh_bf16: bool = false,
        draft_head: bool = false,
        draft_vocab: ?u32 = null,
        limit_bytes: usize = 16 << 30,
    };

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *kernels.Kernels, c: cfg.Config, cap: u32, seed: u64, o: Opts) !SynthEngine {
        var sm = try fix.SynthModel.init(a, device, c, cap, seed, o.absorbed, o.mixed, o.eh_bf16, o.draft_head);
        errdefer sm.deinit();
        const ev = try device.sharedEvent();
        errdefer ev.deinit();
        var arena = st.Arena{ .device = device, .gpa = a };
        errdefer arena.deinit();
        const both = try st.init(&arena, &c, cap);
        const prompt_ids = try arena.buffer(@as(usize, cap) * 4);
        const pick_ring = try arena.buffer(256);
        const dv = try act32.normalizeDraftVocab(&c, o.draft_vocab orelse c.vocab);
        sm.arena.deinit();
        const w = sm.w;
        var se = SynthEngine{
            .a = a,
            .w = w,
            .e = .{
                .gpa = a,
                .device = device,
                .queue = queue,
                .event = ev,
                .ev = 0,
                .c = c,
                .k = k,
                .w = w,
                .arena = arena,
                .s = both.state,
                .sc = both.scratch,
                .prompt_ids = prompt_ids,
                .pick_ring = pick_ring,
                .pr = null,
                .ep = null,
                .ep_arena = .init(a),
                .chunk_rows = if (c.isF32()) st.max_rows else 64,
                .keepalive_target = .{ .queue = queue },
                .limit = .{ .bytes = o.limit_bytes, .default = o.limit_bytes },
                .draft_vocab = dv,
            },
        };
        se.e.s.reset();
        return se;
    }

    pub fn deinit(se: *SynthEngine) void {
        se.e.sync() catch {};
        if (se.e.round_fence) |f| f.deinit();
        se.e.ep_arena.deinit();
        se.e.arena.deinit();
        se.e.event.deinit();
        se.w.deinit();
        se.a.destroy(se.w);
    }
};

pub const Collect = struct {
    a: std.mem.Allocator,
    toks: std.ArrayList(u32) = .empty,
    prefill_calls: usize = 0,
    cancel_after: usize = std.math.maxInt(usize),
    checks: usize = 0,

    pub fn deinit(c: *Collect) void {
        c.toks.deinit(c.a);
    }
    pub fn out(c: *Collect) eng_mod.Out {
        return .{ .ctx = c, .prefilled = prefilled, .tokens = tokens, .cancelled = cancelled };
    }
    fn prefilled(ctx: *anyopaque) void {
        const c: *Collect = @ptrCast(@alignCast(ctx));
        c.prefill_calls += 1;
    }
    fn tokens(ctx: *anyopaque, ts: []const u32) bool {
        const c: *Collect = @ptrCast(@alignCast(ctx));
        c.toks.appendSlice(c.a, ts) catch {};
        return false;
    }
    fn cancelled(ctx: *anyopaque) bool {
        const c: *Collect = @ptrCast(@alignCast(ctx));
        c.checks += 1;
        return c.checks > c.cancel_after;
    }
};

fn readAllFile(a: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const f = try mtl.MappedFile.open(path);
    defer f.deinit();
    return a.dupe(u8, f.bytes[0..f.size]);
}

/// Independently run one window with explicit per-plane scratch capture to compare against Engine.capture/trace.
fn assembleCallBytes(a: std.mem.Allocator, e: *eng_mod.Engine, ids: []const u32, at: u32, reset_state: bool) ![]u8 {
    const n: u32 = @intCast(ids.len);
    const want_len = eng_mod.Engine.captureBytes(&e.c, n);
    try e.sync();
    if (reset_state) e.s.reset();
    @memcpy(eng_mod.Engine.u32s(e.prompt_ids.at(@as(usize, at) * 4), n), ids);
    const dump = try e.arena.buffer(want_len);
    var x = e.ctx();
    x.dump = dump;
    var b = e.begin();
    fwd.backbone(&x, &b, e.prompt_ids.at(@as(usize, at) * 4), n, at);
    fwd.head(&x, &b, e.sc.hidden, dump.at(x.dump_at), e.sc.picks, n);
    try e.finish(b.cb, b.enc);
    fwd.flipKda(&x);
    try check(x.dump_at + @as(usize, n) * @as(usize, e.c.vocab) * e.c.actBytes() == want_len, "assembled byte len mismatch", .{});
    return a.dupe(u8, dump.addr()[0..want_len]);
}

fn testDraftVocabAndMetadata(rc: *RunCtx) !void {
    const c_bf = fix.baselineBf16Config();
    const c_f32 = fix.synthConfig(.f32);
    const cases = [_]struct { req: u32, bf: u32, f32_ok: ?u32 }{
        .{ .req = 0, .bf = 256, .f32_ok = 256 },
        .{ .req = 1, .bf = 0, .f32_ok = null },
        .{ .req = 2, .bf = 0, .f32_ok = null },
        .{ .req = 3, .bf = 0, .f32_ok = null },
        .{ .req = 4, .bf = 4, .f32_ok = 4 },
        .{ .req = 7, .bf = 4, .f32_ok = 4 },
        .{ .req = 252, .bf = 252, .f32_ok = 252 },
        .{ .req = 255, .bf = 252, .f32_ok = 252 },
        .{ .req = 256, .bf = 256, .f32_ok = 256 },
        .{ .req = 257, .bf = 256, .f32_ok = 256 },
    };
    for (cases) |tc| {
        try check((try act32.normalizeDraftVocab(&c_bf, tc.req)) == tc.bf, "bf16 draft_vocab {d} mismatch", .{tc.req});
        if (tc.f32_ok) |want| {
            try check((try act32.normalizeDraftVocab(&c_f32, tc.req)) == want, "f32 draft_vocab {d} mismatch", .{tc.req});
        } else {
            if (act32.normalizeDraftVocab(&c_f32, tc.req)) |_| return error.ExpectedInvalidDraftVocab else |err| {
                try check(err == error.InvalidDraftVocabulary, "f32 draft_vocab {d} wrong error {s}", .{ tc.req, @errorName(err) });
            }
        }
    }
    var se_bf = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, c_bf, 64, rc.seed, .{ .mixed = false });
    defer se_bf.deinit();
    try check(glm_host.draftKv(&se_bf.e) == null, "absent MTP must report null draftKv", .{});
    var c_bf_mtp = fix.synthConfig(.bf16);
    c_bf_mtp.mtp = 1;
    var se_bf_m = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, c_bf_mtp, 64, rc.seed, .{ .mixed = false });
    defer se_bf_m.deinit();
    const dkv_bf = glm_host.draftKv(&se_bf_m.e) orelse return error.MissingBf16DraftKv;
    try check(dkv_bf.dtype == .bf16 and dkv_bf.scope == .stream_limit and dkv_bf.bytes == 64 * c_bf_mtp.kv_lora * 2, "bf16 draftKv metadata mismatch", .{});
    var se_f32_m = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c_f32, 64, rc.seed, .{});
    defer se_f32_m.deinit();
    const dkv_f32 = glm_host.draftKv(&se_f32_m.e) orelse return error.MissingF32DraftKv;
    try check(dkv_f32.dtype == .f32 and dkv_f32.scope == .stream_limit and dkv_f32.bytes == 64 * c_f32.kv_lora * 4, "f32 draftKv metadata mismatch", .{});
    var c_f32_no = c_f32;
    c_f32_no.mtp = 0;
    var se_f32_no = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c_f32_no, 64, rc.seed, .{});
    defer se_f32_no.deinit();
    try check(glm_host.draftKv(&se_f32_no.e) == null, "f32 absent MTP must report null draftKv", .{});
    rc.stats.cases += 14;
}

fn testBf16Digests(rc: *RunCtx) !void {
    const c_bf = fix.baselineBf16Config();
    var se = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_bf16, c_bf, 64, rc.seed + 10, .{ .mixed = false });
    defer se.deinit();
    const prompt = [_]u32{ 3, 17, 42, 99, 128, 7, 19 };
    const dump = try assembleCallBytes(rc.a, &se.e, &prompt, 0, true);
    defer rc.a.free(dump);
    const log_bytes = prompt.len * @as(usize, c_bf.vocab) * 2;
    const picks = eng_mod.Engine.u32s(se.e.sc.picks, prompt.len);
    const log_u16 = std.mem.bytesAsSlice(u16, dump[dump.len - log_bytes ..]);
    for (0..prompt.len) |r| {
        var best: f32 = -std.math.inf(f32);
        var at: u32 = std.math.maxInt(u32);
        for (0..c_bf.vocab) |i| {
            const v: f32 = @bitCast(@as(u32, log_u16[r * c_bf.vocab + i]) << 16);
            if (v > best) {
                best = v;
                at = @intCast(i);
            }
        }
        try check(picks[r] == at, "bf16 argmax pick[{d}] mismatch: got={d} want={d}", .{ r, picks[r], at });
    }
    se.e.s.pos = @intCast(prompt.len);
    const sh = glm_run.stateHash(&se.e);
    const key_last = se.e.s.mla[0].keys.addr() + prompt.len * c_bf.kv_lora * 2 - 1;
    key_last[0] ^= 0x5a;
    const sh_flip = glm_run.stateHash(&se.e);
    key_last[0] ^= 0x5a;
    try check(sh_flip[2] != sh[2], "bf16 stateHash must cover last live MLA key byte", .{});
    var h = std.hash.Wyhash.init(0xbf16);
    h.update(std.mem.asBytes(&rc.k_bf16.source_hash));
    h.update(dump);
    h.update(std.mem.sliceAsBytes(picks));
    h.update(std.mem.asBytes(&sh));
    rc.stats.bf16_src_hash = rc.k_bf16.source_hash;
    rc.stats.f32_src_hash = rc.k_f32.source_hash;
    rc.stats.bf16_digest_v2 = h.final();
    rc.stats.cases += 1;
}

fn testDiagnosticsAndGenerate(rc: *RunCtx) !void {
    const c = fix.synthConfig(.f32);
    var se = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 96, rc.seed + 20, .{ .eh_bf16 = true, .draft_head = true });
    defer se.deinit();
    var prompt: [20]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % c.vocab);
    if (se.e.profile(0, 1, false, false)) |_| return error.ExpectedProfileRefusal else |err| {
        try check(err == error.UnsupportedFloat32Combination, "f32 Engine.profile must refuse, got {s}", .{@errorName(err)});
    }
    var pbuf: [160]u8 = undefined;
    if (se.e.capture(&.{}, try makeTempPath(&pbuf, "empty", 0))) |_| return error.ExpectedEmptyCapture else |err| {
        try check(err == error.EmptyPrompt, "empty capture wrong error {s}", .{@errorName(err)});
    }
    se.e.s.cap = 4;
    if (se.e.capture(prompt[0..5], try makeTempPath(&pbuf, "cap", 1))) |_| return error.ExpectedCapCapture else |err| {
        try check(err == error.ContextFull, "n>cap capture wrong error {s}", .{@errorName(err)});
    }
    se.e.s.cap = 96;
    for ([_]usize{ 1, 3, 16 }) |rows| {
        const path = try makeTempPath(&pbuf, "cap", rows);
        defer _ = platform.c.unlink(path);
        try se.e.capture(prompt[0..rows], path);
        const got = try readAllFile(rc.a, path);
        defer rc.a.free(got);
        const want = try assembleCallBytes(rc.a, &se.e, prompt[0..rows], 0, true);
        defer rc.a.free(want);
        try check(std.mem.eql(u8, got, want), "capture({d}) bytes differ from independent assembly", .{rows});
    }
    var col = Collect{ .a = rc.a };
    defer col.deinit();
    const trace_bytes = (2 + 4 * @as(usize, c.run)) * @as(usize, c.hidden) * c.actBytes();
    se.e.trace_last = try se.e.arena.buffer(trace_bytes);
    defer se.e.trace_last = null;
    const res = try se.e.generate(prompt[0..17], 4, &.{}, 0, col.out());
    try check(col.prefill_calls == 1 and res.generated == 4 and col.toks.items.len == 4, "plain_rounds generate mismatch", .{});
    const last_tr = try rc.a.dupe(u8, se.e.trace_last.?.addr()[0..trace_bytes]);
    defer rc.a.free(last_tr);
    const tr_path = try makeTempPath(&pbuf, "trace", 17);
    defer _ = platform.c.unlink(tr_path);
    try se.e.trace(prompt[0..17], col.toks.items, 2, tr_path);
    const tr_got = try readAllFile(rc.a, tr_path);
    defer rc.a.free(tr_got);
    var tr_want: std.ArrayList(u8) = .empty;
    defer tr_want.deinit(rc.a);
    const c0 = try assembleCallBytes(rc.a, &se.e, prompt[0..16], 0, true);
    defer rc.a.free(c0);
    const c1 = try assembleCallBytes(rc.a, &se.e, prompt[16..17], 16, false);
    defer rc.a.free(c1);
    const c2 = try assembleCallBytes(rc.a, &se.e, col.toks.items[0..1], 17, false);
    defer rc.a.free(c2);
    const c3 = try assembleCallBytes(rc.a, &se.e, col.toks.items[1..2], 18, false);
    defer rc.a.free(c3);
    try tr_want.appendSlice(rc.a, c0);
    try tr_want.appendSlice(rc.a, c1);
    try tr_want.appendSlice(rc.a, c2);
    try tr_want.appendSlice(rc.a, c3);
    try check(std.mem.eql(u8, tr_got, tr_want.items), "trace(17+2) bytes differ from assembled calls", .{});
    const plane_bytes = @as(usize, c.hidden) * c.actBytes();
    const planes = 2 + 4 * @as(usize, c.run);
    try check(std.mem.eql(u8, last_tr, c1[0 .. planes * plane_bytes]), "trace_last differs from slicing full last prompt plane", .{});
    const frc = try se.e.forced(prompt[0..17], col.toks.items);
    try check(frc.same == col.toks.items.len and frc.first == null, "forced agreement failed: same={d}/{d}", .{ frc.same, col.toks.items.len });
    const log16_off = planes * 16 * plane_bytes;
    const penult = c0[log16_off + 14 * c.vocab * 4 ..][0 .. c.vocab * 4];
    const last16 = c0[log16_off + 15 * c.vocab * 4 ..][0 .. c.vocab * 4];
    try check(!std.mem.eql(u8, penult, last16), "penultimate and last logits must be distinct", .{});
    var se_sh = try SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, 96, rc.seed + 20, .{ .eh_bf16 = true, .draft_head = true });
    defer se_sh.deinit();
    var col_sh = Collect{ .a = rc.a };
    defer col_sh.deinit();
    _ = try se_sh.e.generate(prompt[0..9], 1, &.{}, 1, col_sh.out());
    try se_sh.e.sync();
    const sh0 = glm_run.stateHash(&se_sh.e);
    rc.stats.f32_digest = hashBytes(std.mem.asBytes(&sh0));
    const cs_hi = se_sh.e.s.kda[0].cs[se_sh.e.s.kda[0].cur].addr() + (c.conv - 1) * 3 * c.kdaWidth() * 4 - 1;
    cs_hi[0] ^= 0x5a;
    const sh_cs = glm_run.stateHash(&se_sh.e);
    cs_hi[0] ^= 0x5a;
    try check(sh_cs[1] != sh0[1], "f32 stateHash must cover high-half KDA cs bytes", .{});
    const key_hi = se_sh.e.s.mla[0].keys.addr() + 9 * c.kv_lora * 4 - 1;
    key_hi[0] ^= 0x3c;
    const sh_k = glm_run.stateHash(&se_sh.e);
    key_hi[0] ^= 0x3c;
    try check(sh_k[2] != sh0[2], "f32 stateHash must cover high-half MLA key bytes", .{});
    const pool_hi = se_sh.e.s.mla[0].pool.addr() + (9 / c.kpool) * c.i_dim * 4 - 1;
    pool_hi[0] ^= 0xa5;
    const sh_p = glm_run.stateHash(&se_sh.e);
    pool_hi[0] ^= 0xa5;
    try check(sh_p[3] != sh0[3], "f32 stateHash must cover high-half completed pool bytes", .{});
    const partial_p = se_sh.e.s.mla[0].pool.addr() + (9 / c.kpool) * c.i_dim * 4;
    partial_p[0] ^= 0xff;
    const sh_unw = glm_run.stateHash(&se_sh.e);
    partial_p[0] ^= 0xff;
    try check(sh_unw[3] == sh0[3], "f32 stateHash must ignore unwritten partial pool row", .{});
    rc.stats.cases += 12;
}

pub fn run(rc: *RunCtx) !void {
    try testDraftVocabAndMetadata(rc);
    try testBf16Digests(rc);
    try testDiagnosticsAndGenerate(rc);
    std.debug.print("PASS engine/diagnostics (bf16_digest_v2={x:0>16}, f32_digest={x:0>16})\n", .{ rc.stats.bf16_digest_v2, rc.stats.f32_digest });
}
