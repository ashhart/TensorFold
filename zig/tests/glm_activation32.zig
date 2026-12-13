//! Loop 1 end-to-end verification for GLM-5.3-Flash opt-in float32 activations on real Metal + host oracles.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lanes = @import("lanes");
const cfg = tf.glm.config;
const st = tf.glm.state;
const fwd = tf.glm.forward;
const mtp = tf.glm.mtp;
const kernels = tf.glm.kernels;
const act32 = tf.glm.activation32;
const lin32 = tf.glm.linear32;
const ranks = tf.glm.ranks;
const draw32 = tf.glm.draw32;
const draw_rule = tf.glm.draw_rule;
const snapshot = tf.glm.snapshot;
const snap_mod = tf.glm.snapshot;
const fix = @import("glm_activation32_fixture.zig");
const ref = @import("glm_activation32_ref.zig");

const Pass = struct { cb: mtl.CommandBuffer, enc: mtl.ComputeEncoder };

fn check(cond: bool, comptime fmt: []const u8, args: anytype) !void {
    if (!cond) {
        std.debug.print("FAIL: " ++ fmt ++ "\n", args);
        return error.CheckFailed;
    }
}

fn beginPass(queue: mtl.Queue) Pass {
    const cb = queue.commandBuffer();
    return .{ .cb = cb, .enc = cb.compute(.serial) };
}

fn finishPass(p: Pass) !void {
    p.enc.end();
    p.cb.commit();
    p.cb.wait();
    if (p.cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailed;
    }
}

fn countLowMantissa(ptr: [*]const u8, count: usize) usize {
    const words: [*]const u32 = @ptrCast(@alignCast(ptr));
    var n: usize = 0;
    for (0..count) |i| if ((words[i] & 0xffff) != 0) {
        n += 1;
    };
    return n;
}

fn testConfigTable(a: std.mem.Allocator) !void {
    const base = try cfg.textConfig(a, 45, 3, &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 }, 288, 154880, 4096);
    defer a.free(base);
    const c_miss = try cfg.parseMetal(a, base);
    try check(!c_miss.isF32() and c_miss.actBytes() == 2, "missing dtype must be bf16", .{});
    const bf_nested = try std.mem.replaceOwned(u8, a, base, "\"text_config\": {", "\"text_config\": {\"tensorfold_activation_dtype\": \"bfloat16\", ");
    defer a.free(bf_nested);
    const c_bf = try cfg.parseMetal(a, bf_nested);
    try check(std.meta.eql(c_miss, c_bf), "missing and explicit bfloat16 configs must match", .{});
    const f32_nested = try std.mem.replaceOwned(u8, a, base, "\"text_config\": {", "\"text_config\": {\"tensorfold_activation_dtype\": \"float32\", ");
    defer a.free(f32_nested);
    if (cfg.parse(a, f32_nested)) |_| return error.ExpectedStrictParseFailure else |err| try check(err == error.UnsupportedActivationDtype, "strict parse wrong error {s}", .{@errorName(err)});
    const c_f32 = try cfg.parseMetal(a, f32_nested);
    try check(c_f32.isF32() and c_f32.actBytes() == 4, "parseMetal must accept float32", .{});
    const f32_root = try std.mem.replaceOwned(u8, a, base, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"float32\", \"model_type\"");
    defer a.free(f32_root);
    try check((try cfg.parseMetal(a, f32_root)).isF32(), "root float32 must parseMetal", .{});
    const dup = try std.mem.replaceOwned(u8, a, f32_nested, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"float32\", \"model_type\"");
    defer a.free(dup);
    try check((try cfg.parseMetal(a, dup)).isF32(), "matching duplicates must parseMetal", .{});
    const conflict = try std.mem.replaceOwned(u8, a, f32_nested, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"bfloat16\", \"model_type\"");
    defer a.free(conflict);
    if (cfg.parseMetal(a, conflict)) |_| return error.ExpectedConflict else |err| try check(err == error.ConflictingActivationDtype, "conflict wrong error {s}", .{@errorName(err)});
    for ([_][]const u8{ "\"float16\"", "\"fp32\"", "\"f32\"", "\"Float32\"", "\"BF16\"", "\"\"", "null", "32", "true", "false" }) |raw| {
        const rep = try std.fmt.allocPrint(a, "\"text_config\": {{\"tensorfold_activation_dtype\": {s}, ", .{raw});
        defer a.free(rep);
        const bad = try std.mem.replaceOwned(u8, a, base, "\"text_config\": {", rep);
        defer a.free(bad);
        if (cfg.parseMetal(a, bad)) |_| return error.ExpectedBadDtype else |err| try check(err == error.UnsupportedActivationDtype, "bad dtype {s} wrong error {s}", .{ raw, @errorName(err) });
    }
    try act32.admitConfig(&c_f32, false, false, false);
    if (act32.admitConfig(&c_f32, true, false, false)) |_| return error.ExpectedEpRefusal else |_| {}
    if (act32.admitConfig(&c_f32, false, true, false)) |_| return error.ExpectedVisionRefusal else |_| {}
    if (act32.admitConfig(&c_f32, false, false, true)) |_| return error.ExpectedDflashRefusal else |_| {}
    std.debug.print("PASS config table & admission gates\n", .{});
}

fn runBf16Trace(queue: mtl.Queue, k: *const kernels.Kernels, m: *fix.SynthModel, prompt: []const u32, dump_out: []u8, logits_out: []u8, picks_out: []u32) !void {
    m.s.reset();
    const ids_ptr: [*]u32 = @ptrCast(@alignCast(m.ids.addr()));
    @memcpy(ids_ptr[0..prompt.len], prompt);
    const dump_buf = try m.arena.buffer(dump_out.len);
    var x = m.ctx(k);
    x.dump = dump_buf;
    const p = beginPass(queue);
    const PassT = @TypeOf(@as(*tf.glm.engine.Engine, undefined).begin());
    var bp = PassT{ .cb = p.cb, .enc = p.enc };
    fwd.backbone(&x, &bp, m.ids, @intCast(prompt.len), 0);
    fwd.flipKda(&x);
    fwd.head(&x, &bp, m.sc.hidden, m.sc.logits, m.sc.picks, @intCast(prompt.len));
    try finishPass(p);
    @memcpy(dump_out, dump_buf.addr()[0..dump_out.len]);
    @memcpy(logits_out, m.sc.logits.addr()[0..logits_out.len]);
    @memcpy(picks_out, @as([*]const u32, @ptrCast(@alignCast(m.sc.picks.addr())))[0..prompt.len]);
}

fn testBf16Isolation(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k_bf16: *kernels.Kernels, k_f32: *kernels.Kernels) !void {
    try check(k_bf16.f32 == null and k_f32.f32 != null, "f32 pipes must load only on f32 instance", .{});
    try check(k_bf16.source_hash != k_f32.source_hash, "f32 source_hash must differ from bf16", .{});
    const c_base = fix.baselineBf16Config();
    var c_exp = c_base;
    c_exp.activation = .bf16;
    var m0 = try fix.SynthModel.init(a, device, c_base, 32, 0x1111, false, false, false, false);
    defer m0.deinit();
    var m1 = try fix.SynthModel.init(a, device, c_exp, 32, 0x1111, false, false, false, false);
    defer m1.deinit();
    const prompt = [_]u32{ 3, 17, 42, 99, 128 };
    const dump_bytes = prompt.len * @as(usize, c_base.hidden) * 2 * (2 + 4 * c_base.run);
    const log_bytes = prompt.len * @as(usize, c_base.vocab) * 2;
    const d0 = try a.alloc(u8, dump_bytes);
    defer a.free(d0);
    const d1 = try a.alloc(u8, dump_bytes);
    defer a.free(d1);
    const d2 = try a.alloc(u8, dump_bytes);
    defer a.free(d2);
    const l0 = try a.alloc(u8, log_bytes);
    defer a.free(l0);
    const l1 = try a.alloc(u8, log_bytes);
    defer a.free(l1);
    const l2 = try a.alloc(u8, log_bytes);
    defer a.free(l2);
    var p0: [prompt.len]u32 = undefined;
    var p1: [prompt.len]u32 = undefined;
    var p2: [prompt.len]u32 = undefined;
    try runBf16Trace(queue, k_bf16, &m0, &prompt, d0, l0, &p0);
    try runBf16Trace(queue, k_bf16, &m1, &prompt, d1, l1, &p1);
    try check(std.mem.eql(u8, d0, d1) and std.mem.eql(u8, l0, l1) and std.mem.eql(u32, &p0, &p1), "default vs explicit bfloat16 raw bytes differ", .{});
    var mf = try fix.SynthModel.init(a, device, fix.synthConfig(.f32), 64, 0x2222, false, true, false, false);
    defer mf.deinit();
    const f_ids: [*]u32 = @ptrCast(@alignCast(mf.ids.addr()));
    @memcpy(f_ids[0..prompt.len], &prompt);
    var xf = mf.ctx(k_f32);
    const PassT = @TypeOf(@as(*tf.glm.engine.Engine, undefined).begin());
    const pf = beginPass(queue);
    var bpf = PassT{ .cb = pf.cb, .enc = pf.enc };
    fwd.backbone(&xf, &bpf, mf.ids, prompt.len, 0);
    fwd.flipKda(&xf);
    fwd.head(&xf, &bpf, mf.sc.hidden, mf.sc.logits, mf.sc.picks, prompt.len);
    try finishPass(pf);
    try runBf16Trace(queue, k_bf16, &m0, &prompt, d2, l2, &p2);
    try check(std.mem.eql(u8, d0, d2) and std.mem.eql(u8, l0, l2) and std.mem.eql(u32, &p0, &p2), "bf16 -> f32 -> bf16 raw bytes differ", .{});
    const sn_bf = snap_mod.bytes(&c_base, 16, false);
    var c_f32_full = c_base;
    c_f32_full.activation = .f32;
    const sn_f32 = snap_mod.bytes(&c_f32_full, 16, false);
    try check(sn_f32 > sn_bf, "f32 snapshot bytes must exceed bf16", .{});
    const ds_bf = snap_mod.diskShape(&c_base);
    const ds_f32 = snap_mod.diskShape(&c_f32_full);
    try check(ds_f32.key_row == ds_bf.key_row * 2 and ds_f32.i_row == ds_bf.i_row * 2, "diskShape f32 row width mismatch", .{});
    var dry_bf = st.Arena{ .device = device, .gpa = a, .dry = true };
    _ = try st.init(&dry_bf, &c_base, 64);
    var dry_f32 = st.Arena{ .device = device, .gpa = a, .dry = true };
    _ = try st.init(&dry_f32, &c_f32_full, 64);
    try check(dry_f32.bytes > dry_bf.bytes, "f32 arena bytes must exceed bf16", .{});
    if (st.initState(&dry_f32, &c_f32_full, 64, &m0.s)) |_| return error.ExpectedIncompatibleShare else |err| try check(err == error.IncompatibleStateShare, "wrong share error {s}", .{@errorName(err)});
    std.debug.print("PASS bf16 isolation, raw byte-exactness & bf16->f32->bf16 ({d} trace bytes, {d} logit bytes)\n", .{ dump_bytes, log_bytes });
}

fn runF32Windows(queue: mtl.Queue, k: *const kernels.Kernels, m: *fix.SynthModel, toks: []const u32, widths: []const u32, last_logits: []f32, trace_out: ?[]u8) !void {
    m.s.reset();
    const ids_ptr: [*]u32 = @ptrCast(@alignCast(m.ids.addr()));
    @memcpy(ids_ptr[0..toks.len], toks);
    const PassT = @TypeOf(@as(*tf.glm.engine.Engine, undefined).begin());
    var x = m.ctx(k);
    var at: u32 = 0;
    const dump_buf = if (trace_out) |tr| try m.arena.buffer(tr.len) else null;
    for (widths) |w_req| {
        if (at >= toks.len) break;
        const n: u32 = @intCast(@min(@as(usize, w_req), toks.len - at));
        const last = at + n == toks.len;
        if (last and dump_buf != null) {
            x.dump = dump_buf;
            x.dump_at = 0;
            x.dump_row = n - 1;
        }
        const p = beginPass(queue);
        var bp = PassT{ .cb = p.cb, .enc = p.enc };
        fwd.backbone(&x, &bp, m.ids.at(@as(usize, at) * 4), n, at);
        fwd.flipKda(&x);
        if (last) fwd.head(&x, &bp, m.sc.hidden.at(@as(usize, n - 1) * m.c.hidden * 4), m.sc.logits, m.sc.picks, 1);
        try finishPass(p);
        x.dump = null;
        at += n;
    }
    if (trace_out) |tr| @memcpy(tr, dump_buf.?.addr()[0..tr.len]);
    @memcpy(last_logits, @as([*]const f32, @ptrCast(@alignCast(m.sc.logits.addr())))[0..m.c.vocab]);
}

fn testF32EndToEnd(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k_f32: *const kernels.Kernels) !void {
    const c = fix.synthConfig(.f32);
    var m = try fix.SynthModel.init(a, device, c, 64, 0x3333, false, true, true, true);
    defer m.deinit();
    try act32.admitWeights(m.w, &c);
    var toks40: [40]u32 = undefined;
    for (&toks40, 0..) |*t, i| t.* = @intCast((i * 19 + 7) % c.vocab);
    const trace_bytes = @as(usize, c.hidden) * 4 * (2 + 4 * c.run);
    const tr_pref = try a.alloc(u8, trace_bytes);
    defer a.free(tr_pref);
    const tr_dec = try a.alloc(u8, trace_bytes);
    defer a.free(tr_dec);
    var log_pref9: [256]f32 = undefined;
    var log_dec9: [256]f32 = undefined;
    var log_grp9: [256]f32 = undefined;
    const ones9: [9]u32 = @splat(1);
    try runF32Windows(queue, k_f32, &m, toks40[0..9], &.{9}, &log_pref9, tr_pref);
    const kda_st_bytes = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
    const st_pref9 = try a.dupe(u8, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]);
    defer a.free(st_pref9);
    const keys_pref9 = try a.dupe(u8, m.s.mla[0].keys.addr()[0 .. 9 * c.kv_lora * 4]);
    defer a.free(keys_pref9);
    try runF32Windows(queue, k_f32, &m, toks40[0..9], &ones9, &log_dec9, tr_dec);
    const st_dec9 = m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes];
    const keys_dec9 = m.s.mla[0].keys.addr()[0 .. 9 * c.kv_lora * 4];
    try check(std.mem.eql(u8, std.mem.sliceAsBytes(&log_pref9), std.mem.sliceAsBytes(&log_dec9)), "9-token prefill vs 1-row decode logits differ", .{});
    try check(std.mem.eql(u8, st_pref9, st_dec9) and std.mem.eql(u8, keys_pref9, keys_dec9), "9-token prefill vs decode state differs", .{});
    try check(std.mem.eql(u8, tr_pref, tr_dec), "9-token prefill vs decode trace differs", .{});
    try runF32Windows(queue, k_f32, &m, toks40[0..9], &.{ 3, 5, 1 }, &log_grp9, null);
    try check(std.mem.eql(u8, std.mem.sliceAsBytes(&log_pref9), std.mem.sliceAsBytes(&log_grp9)), "9-token grouped decode differs", .{});
    const low_trace = countLowMantissa(tr_pref.ptr, trace_bytes / 4);
    const low_logits = countLowMantissa(std.mem.sliceAsBytes(&log_pref9).ptr, c.vocab);
    const low_keys = countLowMantissa(keys_pref9.ptr, 9 * c.kv_lora);
    const low_pool = countLowMantissa(m.s.mla[0].pool.addr(), 2 * c.i_dim);
    try check(low_trace > 0 and low_logits > 0 and low_keys > 0 and low_pool > 0, "nonzero low mantissa bits missing (trace={d} logits={d} keys={d} pool={d})", .{ low_trace, low_logits, low_keys, low_pool });
    var log_pref40: [256]f32 = undefined;
    var log_dec40: [256]f32 = undefined;
    var log_grp40: [256]f32 = undefined;
    const ones40: [40]u32 = @splat(1);
    try runF32Windows(queue, k_f32, &m, &toks40, &.{ 16, 16, 8 }, &log_pref40, null);
    const st_pref40 = try a.dupe(u8, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]);
    defer a.free(st_pref40);
    const keys_pref40 = try a.dupe(u8, m.s.mla[0].keys.addr()[0 .. 40 * c.kv_lora * 4]);
    defer a.free(keys_pref40);
    try runF32Windows(queue, k_f32, &m, &toks40, &ones40, &log_dec40, null);
    try check(std.mem.eql(u8, std.mem.sliceAsBytes(&log_pref40), std.mem.sliceAsBytes(&log_dec40)), "40-token sparse prefill vs 1-row decode logits differ", .{});
    try check(std.mem.eql(u8, st_pref40, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]), "40-token KDA state differs", .{});
    try check(std.mem.eql(u8, keys_pref40, m.s.mla[0].keys.addr()[0 .. 40 * c.kv_lora * 4]), "40-token MLA keys differ", .{});
    try runF32Windows(queue, k_f32, &m, &toks40, &.{ 7, 13, 16, 4 }, &log_grp40, null);
    try check(std.mem.eql(u8, std.mem.sliceAsBytes(&log_pref40), std.mem.sliceAsBytes(&log_grp40)), "40-token grouped decode differs", .{});
    var rs_f64 = try ref.RefState.init(a, &c, 64);
    defer rs_f64.deinit();
    var rs_bf = try ref.RefState.init(a, &c, 64);
    defer rs_bf.deinit();
    var hid64: [256]f64 = undefined;
    var log64: [256]f64 = undefined;
    var hid_bf: [256]f64 = undefined;
    var log_bf: [256]f64 = undefined;
    for (toks40) |tok| {
        ref.stepBackboneAndHead(&c, m.w, &rs_f64, tok, &hid64, &log64, false);
        ref.stepBackboneAndHead(&c, m.w, &rs_bf, tok, &hid_bf, &log_bf, true);
    }
    var max_f32: f64 = 0;
    var max_bf: f64 = 0;
    var sq_f32: f64 = 0;
    var sq_bf: f64 = 0;
    for (0..c.vocab) |i| {
        const ef = @abs(@as(f64, log_pref40[i]) - log64[i]);
        const eb = @abs(log_bf[i] - log64[i]);
        max_f32 = @max(max_f32, ef);
        max_bf = @max(max_bf, eb);
        sq_f32 += ef * ef;
        sq_bf += eb * eb;
    }
    const rms_f32 = @sqrt(sq_f32 / @as(f64, @floatFromInt(c.vocab)));
    const rms_bf = @sqrt(sq_bf / @as(f64, @floatFromInt(c.vocab)));
    try check(max_f32 < 1e-3 and rms_f32 < rms_bf, "f32 must beat bf16 vs f64 oracle (rms_f32={e}, rms_bf={e}, max_f32={e})", .{ rms_f32, rms_bf, max_f32 });
    const PassT = @TypeOf(@as(*tf.glm.engine.Engine, undefined).begin());
    var x = m.ctx(k_f32);
    x.draft_vocab = 192;
    const next_ptr: [*]u32 = @ptrCast(@alignCast(m.next.addr()));
    next_ptr[0] = toks40[39];
    const pm = beginPass(queue);
    var bpm = PassT{ .cb = pm.cb, .enc = pm.enc };
    mtp.run(&x, &bpm, m.sc.hidden.at(3 * @as(usize, c.hidden) * 4), m.next, 1, 0, m.sc.m_picks);
    try finishPass(pm);
    var mx64: [256]f64 = undefined;
    var mlog64: [192]f64 = undefined;
    ref.stepMtp(&c, m.w, &rs_f64, &hid64, toks40[39], 192, &mx64, &mlog64);
    const mlog_gpu = @as([*]const f32, @ptrCast(@alignCast(m.sc.m_logits.addr())))[0..192];
    var max_mtp: f64 = 0;
    for (0..192) |i| max_mtp = @max(max_mtp, @abs(@as(f64, mlog_gpu[i]) - mlog64[i]));
    try check(max_mtp < 1e-3 and countLowMantissa(m.sc.m_logits.addr(), 192) > 0, "MTP f32 vs f64 mismatch max={e}", .{max_mtp});
    var m_abs = try fix.SynthModel.init(a, device, c, 32, 0x4444, true, false, false, false);
    defer m_abs.deinit();
    var log_abs: [256]f32 = undefined;
    try runF32Windows(queue, k_f32, &m_abs, toks40[0..9], &.{9}, &log_abs, null);
    var rs_abs = try ref.RefState.init(a, &c, 32);
    defer rs_abs.deinit();
    for (toks40[0..9]) |tok| ref.stepBackboneAndHead(&c, m_abs.w, &rs_abs, tok, &hid64, &log64, false);
    var max_abs: f64 = 0;
    for (0..c.vocab) |i| max_abs = @max(max_abs, @abs(@as(f64, log_abs[i]) - log64[i]));
    try check(max_abs < 1e-3, "absorbed-pair f32 vs f64 mismatch max={e}", .{max_abs});
    std.debug.print("PASS f32 E2E (9 & 40-tok bit-exact prefill==decode==grouped, rms_f32={e:.3} < rms_bf={e:.3}, max_f32={e:.3}, max_mtp={e:.3}, max_abs={e:.3}, low_mantissa: trace={d} logits={d} keys={d} pool={d})\n", .{ rms_f32, rms_bf, max_f32, max_mtp, max_abs, low_trace, low_logits, low_keys, low_pool });
}

fn testKdaKeepAndRanksAndStress(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k_f32: *const kernels.Kernels) !void {
    const c = fix.synthConfig(.f32);
    var m = try fix.SynthModel.init(a, device, c, 32, 0x5555, false, false, false, false);
    defer m.deinit();
    const kda_st_bytes = @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim * 4;
    const toks = [_]u32{ 5, 11, 23, 47, 71 };
    var log_2: [256]f32 = undefined;
    try runF32Windows(queue, k_f32, &m, toks[0..2], &.{2}, &log_2, null);
    const st_at2 = try a.dupe(u8, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]);
    defer a.free(st_at2);
    const ids_ptr: [*]u32 = @ptrCast(@alignCast(m.ids.addr()));
    @memcpy(ids_ptr[0..5], &toks);
    const PassT = @TypeOf(@as(*tf.glm.engine.Engine, undefined).begin());
    m.s.reset();
    var x = m.ctx(k_f32);
    const p1 = beginPass(queue);
    var bp1 = PassT{ .cb = p1.cb, .enc = p1.enc };
    fwd.backbone(&x, &bp1, m.ids, 5, 0);
    fwd.keepKdaAt(&x, p1.enc, 0, 5, 2);
    fwd.flipKda(&x);
    try finishPass(p1);
    try check(std.mem.eql(u8, st_at2, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]), "keepKdaAt(keep=2) state mismatch", .{});
    const p0 = beginPass(queue);
    var bp0 = PassT{ .cb = p0.cb, .enc = p0.enc };
    fwd.backbone(&x, &bp0, m.ids, 3, 2);
    fwd.keepKdaAt(&x, p0.enc, 0, 3, 0);
    fwd.flipKda(&x);
    try finishPass(p0);
    try check(std.mem.eql(u8, st_at2, m.s.kda[0].st[m.s.kda[0].cur].addr()[0..kda_st_bytes]), "keepKdaAt(keep=0) must preserve entry state across flip", .{});
    const logits = @as([*]f32, @ptrCast(@alignCast(m.sc.logits.addr())))[0..c.vocab];
    @memset(logits, -5.0);
    logits[10] = 1.0;
    logits[11] = 1.0 + 0x1p-16;
    try check(fix.toBf(logits[10]) == fix.toBf(logits[11]), "near-tie logits must collide in bf16", .{});
    try check(ranks.rankAt(&c, c.vocab, m.sc.logits, 0, 10) == 1, "ranks.rankAt f32 must distinguish near-tie", .{});
    try check(@abs(ranks.margin(&c, m.sc.logits, 0) - 0x1p-16) < 1e-8, "ranks.margin f32 must report exact gap", .{});
    var mask_buf = try device.buffer(32, mtl.ResourceOptions.shared);
    defer mask_buf.deinit();
    var pick_buf = try device.buffer(16, mtl.ResourceOptions.shared);
    defer pick_buf.deinit();
    @memset(mask_buf.slice(u32, 8), 0);
    mask_buf.slice(u32, 8)[0] = (@as(u32, 1) << 10) | (@as(u32, 1) << 11);
    const MaskView = struct { bits: mtl.Buffer, words: usize };
    const MaskRows = struct { bits: MaskView, row: usize };
    const mr: ?MaskRows = .{ .bits = .{ .bits = mask_buf, .words = 8 }, .row = 0 };
    const pd = beginPass(queue);
    draw32.maskAndDraw(pd.enc, &k_f32.f32.?, mr, m.sc.logits.buf, m.sc.logits.off, pick_buf, 0, null, 1, c.vocab, c.vocab);
    try finishPass(pd);
    try check(pick_buf.slice(u32, 1)[0] == 11, "draw32 greedy + grammar mask must pick 11, got {d}", .{pick_buf.slice(u32, 1)[0]});
    const d_samp = draw_rule.promptDraws(.{ .temperature = 0.7, .top_k = 2, .top_p = 0.9, .seed = 42 }, 0, c.vocab);
    const pd2 = beginPass(queue);
    draw32.maskAndDraw(pd2.enc, &k_f32.f32.?, @as(?MaskRows, null), m.sc.logits.buf, m.sc.logits.off, pick_buf, 0, &d_samp, 1, c.vocab, c.vocab);
    try finishPass(pd2);
    const spick = pick_buf.slice(u32, 1)[0];
    try check(spick == 10 or spick == 11, "draw32 sampled must respect masked support, got {d}", .{spick});
    const snap_n = snapshot.bytes(&c, 2, false);
    const snap_buf = try device.buffer(snap_n, mtl.ResourceOptions.shared);
    defer snap_buf.deinit();
    var snap_f32 = snapshot.Snap{ .id = 1, .at = 2, .buf = snap_buf, .bytes = snap_n, .activation = .f32 };
    const psnap = beginPass(queue);
    try snapshot.copy(&x, psnap.enc, &m.s, .{ .buf = snap_buf }, 2, true, null);
    try finishPass(psnap);
    var path_buf: [160]u8 = undefined;
    const snap_path = try std.fmt.bufPrintSentinel(&path_buf, "/tmp/tf-glm-act32-snap-{d}-{d}.bin", .{ std.c.getpid(), @intFromPtr(&snap_f32) }, 0);
    try snapshot.writeFile(&snap_f32, snap_path);
    defer _ = std.c.unlink(snap_path);
    const rt_buf = try device.buffer(snap_n, mtl.ResourceOptions.shared);
    defer rt_buf.deinit();
    var snap_bf = snapshot.Snap{ .id = 2, .at = 2, .buf = rt_buf, .bytes = snap_n, .activation = .bf16 };
    try check(snapshot.readFile(&snap_bf, snap_path) == error.SnapshotRead, "cross-dtype snapshot.readFile must fail", .{});
    var snap_rt = snapshot.Snap{ .id = 3, .at = 2, .buf = rt_buf, .bytes = snap_n, .activation = .f32 };
    try snapshot.readFile(&snap_rt, snap_path);
    try check(std.mem.eql(u8, snap_f32.buf.contents()[0..snap_n], snap_rt.buf.contents()[0..snap_n]), "f32 snapshot file round-trip mismatch", .{});
    var st_mat = try fix.buildCancellingStress(device, a);
    defer {
        st_mat.x_f32.deinit();
        st_mat.x_bf16.deinit();
        st_mat.w_bf16.deinit();
        st_mat.out_f32.deinit();
    }
    const ps = beginPass(queue);
    lin32.bf16Dense(&k_f32.f32.?, ps.enc, .{ .buf = st_mat.w_bf16 }, .{ .buf = st_mat.x_f32 }, 256, .{ .buf = st_mat.out_f32 }, 32, 32, 256, 1);
    try finishPass(ps);
    const got = st_mat.out_f32.slice(f32, 32);
    const xf = st_mat.x_f32.slice(f32, 256);
    const xb = st_mat.x_bf16.slice(u16, 256);
    const wb = st_mat.w_bf16.slice(u16, 32 * 256);
    var err_f32: f64 = 0;
    var err_bf: f64 = 0;
    var err_planted_trunc: f64 = 0;
    for (0..32) |r| {
        var want: f64 = 0;
        var bf_sum: f64 = 0;
        for (0..256) |col| {
            const wv = ref.fromBf16(wb[r * 256 + col]);
            want += @as(f64, xf[col]) * wv;
            bf_sum += ref.fromBf16(xb[col]) * wv;
        }
        err_f32 = @max(err_f32, @abs(@as(f64, got[r]) - want));
        err_bf = @max(err_bf, @abs(bf_sum - want));
        err_planted_trunc = @max(err_planted_trunc, @abs(ref.toBf16F64(got[r]) - want));
    }
    try check(err_f32 < 1e-5 and err_bf > 0.01, "cancelling stress: f32={e}, bf16={e}", .{ err_f32, err_bf });
    try check(err_planted_trunc > 1e-4, "planted bf16 truncation control MUST fail f32 tolerance", .{});
    const rbytes = @as(usize, c.hidden) * 4;
    try check(!std.mem.eql(u8, m.sc.hidden.at(@as(usize, c.hidden) * 2).addr()[0..rbytes], m.sc.hidden.at(rbytes).addr()[0..rbytes]), "planted wrong-stride control MUST disagree with row 1", .{});
    std.debug.print("PASS KDA keep(2 & 0), draw32/mask/sample, cross-dtype snap refusal, ranks, stress (f32={e:.3} vs bf16={e:.3}) & controls RED\n", .{ err_f32, err_bf });
}

pub fn main() !void {
    const a = std.heap.page_allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    try testConfigTable(a);
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const k_bf16 = try kernels.load(a, device);
    defer {
        k_bf16.deinit();
        a.destroy(k_bf16);
    }
    const k_f32 = try kernels.load(a, device);
    defer {
        k_f32.deinit();
        a.destroy(k_f32);
    }
    try k_f32.enableF32(device);
    try testBf16Isolation(a, device, queue, k_bf16, k_f32);
    try testF32EndToEnd(a, device, queue, k_f32);
    try testKdaKeepAndRanksAndStress(a, device, queue, k_f32);
    std.debug.print("ALL GLM activation32 checks PASSED\n", .{});
}
