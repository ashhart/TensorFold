//! Host tests for Loop4-HC v3.0 config admission, 76-tensor header checks, schedules and strict-FP32 reference math.
const std = @import("std");
const config = @import("loop4hc_config.zig");
const adapter = @import("loop4hc_adapter.zig");
const ref = @import("loop4hc_reference.zig");
const safetensors = @import("safetensors");
const bf16 = @import("bf16_round");
const t = std.testing;

const sidecar_json =
    \\{"version":"loop4-hc-v3.0-zero-lora","base_model_id":"Qwen/Qwen4-35B-A3B",
    \\ "num_hidden_layers":40,"hidden_size":2048,"hc_count":4,"num_experts":256,
    \\ "core_start":12,"core_end":28,"coda_lora_layers":8,"mixer_layers":[15,19,23,27],
    \\ "entry_rank":128,"mixer_rank":128,"query_dim":64,"max_trained_passes":4,
    \\ "anchor_logit_init":-1.1,"lora_rank":0,"lora_alpha":32.0,"coda_lora_rank":0,
    \\ "router_lora_rank":0,"router_lora_alpha":16.0,"per_pass_conditioning":true,"rms_eps":1e-6}
;

const bundle_json =
    \\{"version":"loop4-hc-v3.0-zero-lora","base_model_id":"Qwen/Qwen4-35B-A3B",
    \\ "core_start":12,"core_end":28,"mixer_layers":[15,19,23,27],"num_passes":3,
    \\ "entry_rank":128,"mixer_rank":128,"query_dim":64,"lora_rank":0,
    \\ "prompt_split":false,"loop_cd_omega":0.0,
    \\ "sidecar_bf16":"loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
    \\ "sidecar_fp32":"loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
    \\ "sidecar_repo":"0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B"}
;

var logged: [256]u8 = undefined;
var logged_len: usize = 0;

fn capture(msg: []const u8) void {
    logged_len = @min(msg.len, logged.len);
    @memcpy(logged[0..logged_len], msg[0..logged_len]);
}

fn parseJson(text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
}

fn expectSidecarRefusal(want: anyerror, from: []const u8, to: []const u8, contains: []const u8) !void {
    const text = try std.mem.replaceOwned(u8, t.allocator, sidecar_json, from, to);
    defer t.allocator.free(text);
    try t.expect(!std.mem.eql(u8, text, sidecar_json));
    const p = try parseJson(text);
    defer p.deinit();
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    logged_len = 0;
    try t.expectError(want, config.parseSidecar(p.value));
    try t.expect(std.mem.indexOf(u8, logged[0..logged_len], contains) != null);
}

test "Loop4-HC config: published sidecar and bundle metadata pass and compute schedule geometry" {
    const ps = try parseJson(sidecar_json);
    defer ps.deinit();
    const a = try config.parseSidecar(ps.value);
    try t.expectEqual(@as(usize, 16), a.coreLen());
    try t.expectEqual(@as(usize, 8192), a.streamDim());
    try t.expectEqual(@as(usize, 3), a.maxExtraPasses());
    for ([_]usize{ 40, 56, 72, 88 }, 1..) |want, n| try t.expectEqual(want, a.logicalLayers(n));

    const pb = try parseJson(bundle_json);
    defer pb.deinit();
    const b = try config.parseBundleBlock(pb.value);
    try t.expectEqual(@as(usize, 3), b.default_passes);
    try t.expect(!b.prompt_split);
    try t.expectEqual(@as(f32, 0.0), b.loop_cd_omega);

    const s1 = try config.buildSchedule(a, 1);
    try t.expectEqual(@as(usize, 40), s1.len);
    try t.expectEqual(@as(usize, 30), s1.gdn_slots);
    try t.expectEqual(@as(usize, 10), s1.qsa_slots);
    for (s1.slice()) |st| {
        try t.expect(!st.core_entry);
        try t.expect(st.mixer_index == null);
    }

    const s3 = try config.buildSchedule(a, 3);
    try t.expectEqual(@as(usize, 72), s3.len);
    try t.expectEqual(@as(usize, 54), s3.gdn_slots);
    try t.expectEqual(@as(usize, 18), s3.qsa_slots);
    var entries: usize = 0;
    var mixers: usize = 0;
    for (s3.slice(), 0..) |st, idx| {
        try t.expectEqual(idx, st.state_slot);
        if (st.core_entry) entries += 1;
        if (st.mixer_index != null) {
            try t.expect(st.is_qsa and st.pass_index > 0);
            mixers += 1;
        }
    }
    try t.expectEqual(@as(usize, 2), entries);
    try t.expectEqual(@as(usize, 8), mixers);
}

test "Loop4-HC config: unsupported layouts, non-zero LoRA, bad eps and out-of-range passes refuse" {
    const L = error.UnsupportedAdapterLayout;
    const M = error.UnsupportedAdapterMode;
    const B = error.BadAdapterConfig;
    try expectSidecarRefusal(M, "loop4-hc-v3.0-zero-lora", "loop4-hc-v2.1-lora", "version");
    try expectSidecarRefusal(M, "\"lora_rank\":0", "\"lora_rank\":16", "lora_rank");
    try expectSidecarRefusal(M, "\"coda_lora_rank\":0", "\"coda_lora_rank\":8", "coda_lora_rank");
    try expectSidecarRefusal(M, "\"router_lora_rank\":0", "\"router_lora_rank\":8", "router_lora_rank");
    try expectSidecarRefusal(M, "\"per_pass_conditioning\":true", "\"per_pass_conditioning\":false", "per_pass_conditioning");
    try expectSidecarRefusal(L, "\"core_start\":12", "\"core_start\":16", "core_start");
    try expectSidecarRefusal(L, "\"core_end\":28", "\"core_end\":32", "core_end");
    try expectSidecarRefusal(L, "[15,19,23,27]", "[15,19,23,26]", "mixer_layers[3]");
    try expectSidecarRefusal(L, "\"max_trained_passes\":4", "\"max_trained_passes\":5", "max_trained_passes");
    try expectSidecarRefusal(B, "\"entry_rank\":128", "\"entry_rank\":0", "entry_rank");
    try expectSidecarRefusal(B, "\"rms_eps\":1e-6", "\"rms_eps\":1e-100", "rms_eps");
    try expectSidecarRefusal(B, "\"rms_eps\":1e-6", "\"rms_eps\":1e-40", "rms_eps");
    try expectSidecarRefusal(B, "\"rms_eps\":1e-6", "\"rms_eps\":1e39", "rms_eps");

    const ps = try parseJson(sidecar_json);
    defer ps.deinit();
    const a = try config.parseSidecar(ps.value);
    const sink = config.report;
    config.report = capture;
    defer config.report = sink;
    try t.expectError(error.BadLoopCount, config.passes(a, 0));
    try t.expectError(error.BadLoopCount, config.passes(a, 5));

    const f1 = try config.fit(a, 1, 34_815_176, 100, 200);
    try t.expectEqual(@as(u64, 0), f1.weights);
    try t.expectEqual(@as(u64, 0), f1.extra_state_per_stream);
    const f3 = try config.fit(a, 3, 34_815_176, 100, 200);
    try t.expectEqual(@as(u64, 2400), f3.extra_state_per_stream);
    try t.expectEqual(@as(u64, 1600), f3.extra_kv_per_stream);
    try t.expectEqual(@as(u64, 1000 + 34_815_176 + 4000 * 4), try f3.required(1000, 4));
    try t.expectError(error.BadLoopSlots, f3.required(0, 0));
    try t.expectError(error.Overflow, f3.required(std.math.maxInt(u64), 1));
}

const Entry = struct { dtype: adapter.TensorDType, rank: u8, shape: [4]usize };
const FakeHeader = struct {
    map: std.StringHashMapUnmanaged(Entry) = .empty,

    pub fn get(f: *const FakeHeader, name: []const u8) ?Entry {
        return f.map.get(name);
    }
    pub fn count(f: *const FakeHeader) usize {
        return f.map.count();
    }
    pub fn visit(f: *FakeHeader, name: []const u8, dt: adapter.TensorDType, shape: []const usize) !void {
        var e: Entry = .{ .dtype = dt, .rank = @intCast(shape.len), .shape = @splat(1) };
        @memcpy(e.shape[0..shape.len], shape);
        try f.map.put(t.allocator, try t.allocator.dupe(u8, name), e);
    }
    fn deinit(f: *FakeHeader) void {
        var it = f.map.keyIterator();
        while (it.next()) |k| t.allocator.free(k.*);
        f.map.deinit(t.allocator);
    }
};

const real_bf16_header = @embedFile("loop4hc_tensors_bf16.txt");

fn headerJson(w: *std.Io.Writer, f: *const FakeHeader, stray: bool) !usize {
    var at: usize = 0;
    try w.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    var it = f.map.iterator();
    while (it.next()) |kv| {
        const dt_str: []const u8 = if (kv.value_ptr.dtype == .f32) "F32" else "BF16";
        var n: usize = if (kv.value_ptr.dtype == .f32) 4 else 2;
        try w.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ kv.key_ptr.*, dt_str });
        for (kv.value_ptr.shape[0..kv.value_ptr.rank], 0..) |dim, i| {
            try w.print("{s}{d}", .{ if (i == 0) "" else ",", dim });
            n *= dim;
        }
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + n });
        at += n;
    }
    if (stray) {
        try w.print(",\"stray\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{d},{d}]}}", .{ at, at + 4 });
        at += 4;
    }
    try w.writeAll("}");
    return at;
}

test "Loop4-HC tensors: real 76-tensor BF16 header, FP32 header, byte sizes and negative controls" {
    const a: config.Adapter = .{};
    try t.expectEqual(@as(usize, 76), adapter.count(a));
    try t.expectEqual(@as(u64, 34_815_176), adapter.payloadBytes(a, .bf16_mixed));
    try t.expectEqual(@as(u64, 69_630_272), adapter.payloadBytes(a, .fp32));
    _ = try adapter.parseDigest(adapter.bf16_sha256);
    _ = try adapter.parseDigest(adapter.fp32_sha256);
    try t.expectError(error.BadLoopDigest, adapter.parseDigest("1234"));
    try t.expectError(error.NonfiniteLoopWeight, adapter.checkFiniteF32(&.{ 1.0, std.math.nan(f32) }));

    var real: FakeHeader = .{};
    defer real.deinit();
    var lines = std.mem.tokenizeScalar(u8, real_bf16_header, '\n');
    while (lines.next()) |line| {
        var it = std.mem.tokenizeScalar(u8, line, ' ');
        const name = it.next().?;
        const dt_tok = it.next().?;
        const dt: adapter.TensorDType = if (std.mem.eql(u8, dt_tok, "F32")) .f32 else .bf16;
        var e: Entry = .{ .dtype = dt, .rank = 0, .shape = @splat(1) };
        while (it.next()) |dim| : (e.rank += 1) e.shape[e.rank] = try std.fmt.parseInt(usize, dim, 10);
        try real.map.put(t.allocator, try t.allocator.dupe(u8, name), e);
    }
    try t.expectEqual(@as(usize, 76), real.count());
    try adapter.check(a, .bf16_mixed, &real);
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, .fp32, &real));

    // Flipping anchor_logit_bias from F32 to BF16 must refuse under bf16_mixed.
    const bias_name = "workspace_entry.anchor_logit_bias";
    real.map.getPtr(bias_name).?.dtype = .bf16;
    try t.expectError(error.WrongAdapterTensor, adapter.check(a, .bf16_mixed, &real));
    real.map.getPtr(bias_name).?.dtype = .f32;
    try adapter.check(a, .bf16_mixed, &real);

    // Round-trip both BF16-mixed and FP32 headers through core's real safetensors.parseHeader.
    for ([_]adapter.Precision{ .bf16_mixed, .fp32 }) |prec| {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        var fh: FakeHeader = .{};
        defer fh.deinit();
        try adapter.expected(a, prec, &fh);
        var json: std.Io.Writer.Allocating = .init(t.allocator);
        defer json.deinit();
        const data_len = try headerJson(&json.writer, &fh, false);
        try t.expectEqual(@as(usize, @intCast(adapter.payloadBytes(a, prec))), data_len);
        const hdr = try safetensors.parseHeader(arena.allocator(), json.written(), data_len);
        try adapter.check(a, prec, &hdr);

        json.clearRetainingCapacity();
        const stray_len = try headerJson(&json.writer, &fh, true);
        const stray_hdr = try safetensors.parseHeader(arena.allocator(), json.written(), stray_len);
        try t.expectError(error.UnexpectedAdapterTensor, adapter.check(a, prec, &stray_hdr));
    }
}

fn detAlloc(len: usize, seed_offset: usize, scale: f32) ![]f32 {
    const buf = try t.allocator.alloc(f32, len);
    for (buf, 0..) |*dst, i| {
        const v: i32 = @as(i32, @intCast((i * 37 + seed_offset * 13 + 7) % 29)) - 14;
        dst.* = @as(f32, @floatFromInt(v)) * scale / 14.0;
    }
    return buf;
}

fn detBf16(len: usize, seed_offset: usize, scale: f32) ![]u16 {
    const f = try detAlloc(len, seed_offset, scale);
    defer t.allocator.free(f);
    const out = try t.allocator.alloc(u16, len);
    for (out, f) |*dst, v| dst.* = bf16.bits(v);
    return out;
}

test "Loop4-HC reference: WorkspaceEntry, CrossPassMixer and LoopCD match independent golden vectors" {
    const d: ref.Dims = .{ .hc_count = 4, .hidden = 4, .rank = 3, .query_dim = 2, .max_extra_passes = 3 };
    const s = d.streamDim();
    const m = d.max_extra_passes;
    const hq = d.hc_count * d.query_dim;

    const anchor = try detBf16(s, 20, 1.2);
    defer t.allocator.free(anchor);
    const s0 = try detBf16(s, 21, 1.5);
    defer t.allocator.free(s0);
    const s1 = try detBf16(s, 22, 0.9);
    defer t.allocator.free(s1);

    const w_q = try detAlloc(s * d.query_dim, 1, 0.5);
    defer t.allocator.free(w_q);
    const w_k = try detAlloc(s * d.query_dim, 2, 0.5);
    defer t.allocator.free(w_k);
    const w_qp = try detAlloc(m * hq, 3, 0.2);
    defer t.allocator.free(w_qp);
    const w_qr = try detAlloc(m * hq, 4, 0.2);
    defer t.allocator.free(w_qr);
    const w_sb = try detAlloc(m * d.hc_count, 5, 0.3);
    defer t.allocator.free(w_sb);
    const w_ns = try detAlloc(s, 6, 0.2);
    defer t.allocator.free(w_ns);
    const w_na = try detAlloc(s, 7, 0.2);
    defer t.allocator.free(w_na);
    const w_ea = try detAlloc(d.rank * 2 * s, 8, 0.4);
    defer t.allocator.free(w_ea);
    const w_eb = try detAlloc(s * d.rank, 9, 0.4);
    defer t.allocator.free(w_eb);
    const w_gob = try detAlloc(s, 10, 0.3);
    defer t.allocator.free(w_gob);
    const w_gop = try detAlloc(m * s, 11, 0.15);
    defer t.allocator.free(w_gop);
    const w_gor = try detAlloc(m * s, 12, 0.15);
    defer t.allocator.free(w_gor);
    const w_gmb = try detAlloc(s, 13, 0.25);
    defer t.allocator.free(w_gmb);
    const w_gmp = try detAlloc(m * s, 14, 0.15);
    defer t.allocator.free(w_gmp);
    const w_gmr = try detAlloc(m * s, 15, 0.15);
    defer t.allocator.free(w_gmr);

    const we_w: ref.EntryWeights = .{
        .q_proj = w_q,
        .k_proj = w_k,
        .q_pass_emb = w_qp,
        .q_rem_emb = w_qr,
        .anchor_logit_bias = &.{ -1.1, -0.8, -1.2, -0.9 },
        .slot_bias = w_sb,
        .norm_s_weight = w_ns,
        .norm_a_weight = w_na,
        .entry_a = w_ea,
        .entry_b = w_eb,
        .g_open_base = w_gob,
        .g_open_pass = w_gop,
        .g_open_rem = w_gor,
        .g_mix_base = w_gmb,
        .g_mix_pass = w_gmp,
        .g_mix_rem = w_gmr,
    };
    var we_out: [16]u16 = undefined;
    try ref.workspaceEntry(t.allocator, d, we_w, anchor, &.{ s0, s1 }, 1, 1, 1e-6, &we_out);
    const want_we = [_]u16{ 0xbf19, 0x3de5, 0x3f59, 0xbf5e, 0xbf12, 0x3eb9, 0x3f81, 0xbf04, 0xbdd9, 0x3f32, 0x3fac, 0xbf08, 0x3d7c, 0x3f33, 0xbf3d, 0xbf03 };
    try t.expectEqualSlices(u16, &want_we, &we_out);

    // Zero gates guarantee bit-exact identity including signed negative zero.
    const zeros_s = try t.allocator.alloc(f32, s);
    defer t.allocator.free(zeros_s);
    @memset(zeros_s, 0);
    const zeros_ms = try t.allocator.alloc(f32, m * s);
    defer t.allocator.free(zeros_ms);
    @memset(zeros_ms, 0);
    var zero_w = we_w;
    zero_w.g_open_base = zeros_s;
    zero_w.g_open_pass = zeros_ms;
    zero_w.g_open_rem = zeros_ms;
    zero_w.g_mix_base = zeros_s;
    zero_w.g_mix_pass = zeros_ms;
    zero_w.g_mix_rem = zeros_ms;
    var neg_zero_anchor: [16]u16 = undefined;
    @memcpy(&neg_zero_anchor, anchor);
    neg_zero_anchor[0] = 0x8000;
    try ref.workspaceEntry(t.allocator, d, zero_w, &neg_zero_anchor, &.{ s0, s1 }, 1, 1, 1e-6, &we_out);
    try t.expectEqualSlices(u16, &neg_zero_anchor, &we_out);

    const c_q = try detAlloc(s * d.query_dim, 31, 0.5);
    defer t.allocator.free(c_q);
    const c_k = try detAlloc(s * d.query_dim, 32, 0.5);
    defer t.allocator.free(c_k);
    const c_qp = try detAlloc(m * hq, 33, 0.2);
    defer t.allocator.free(c_qp);
    const c_qr = try detAlloc(m * hq, 34, 0.2);
    defer t.allocator.free(c_qr);
    const c_sb = try detAlloc(m * d.hc_count, 35, 0.3);
    defer t.allocator.free(c_sb);
    const c_nw = try detAlloc(s, 36, 0.2);
    defer t.allocator.free(c_nw);
    const c_ma = try detAlloc(d.rank * s, 37, 0.4);
    defer t.allocator.free(c_ma);
    const c_mb = try detAlloc(s * d.rank, 38, 0.4);
    defer t.allocator.free(c_mb);
    const c_gsb = try detAlloc(s, 39, 0.3);
    defer t.allocator.free(c_gsb);
    const c_gsp = try detAlloc(m * s, 40, 0.15);
    defer t.allocator.free(c_gsp);
    const c_gsr = try detAlloc(m * s, 41, 0.15);
    defer t.allocator.free(c_gsr);
    const c_gab = try detAlloc(s, 42, 0.25);
    defer t.allocator.free(c_gab);
    const c_gap = try detAlloc(m * s, 43, 0.15);
    defer t.allocator.free(c_gap);
    const c_gar = try detAlloc(m * s, 44, 0.15);
    defer t.allocator.free(c_gar);

    const cm_w: ref.MixerWeights = .{
        .q_proj = c_q,
        .k_proj = c_k,
        .q_pass_emb = c_qp,
        .q_rem_emb = c_qr,
        .self_logit_bias = &.{ -1.1, -0.7, -1.0, -0.6 },
        .slot_bias = c_sb,
        .norm_weight = c_nw,
        .mix_a = c_ma,
        .mix_b = c_mb,
        .g_state_base = c_gsb,
        .g_state_pass = c_gsp,
        .g_state_rem = c_gsr,
        .gamma_base = c_gab,
        .gamma_pass = c_gap,
        .gamma_rem = c_gar,
    };
    var cm_out: [16]u16 = undefined;
    try ref.crossPassMixer(t.allocator, d, cm_w, s1, &.{ anchor, s0 }, 1, 1, 1e-6, &cm_out);
    const want_cm = [_]u16{ 0xbf3c, 0xbea4, 0x3e42, 0x3f00, 0xbefb, 0x3d1d, 0x3f0c, 0xbf52, 0xbd49, 0x3e3d, 0x3f34, 0xbf20, 0xbe75, 0x3f02, 0x3eed, 0xbece };
    try t.expectEqualSlices(u16, &want_cm, &cm_out);

    var cd_out: [16]u16 = undefined;
    try ref.loopCdHidden(t.allocator, 4, 4, s1, s0, 0.0, 1e-6, &cd_out);
    try t.expectEqualSlices(u16, s1, &cd_out);
    try ref.loopCdHidden(t.allocator, 4, 4, s1, s0, 0.15, 1e-6, &cd_out);
    const want_cd = [_]u16{ 0xbf34, 0xbead, 0x3ec9, 0x3f42, 0xbf10, 0x3e26, 0x3f06, 0xbf49, 0xbed3, 0x3e93, 0x3f23, 0xbf22, 0xbe95, 0x3ede, 0x3f4c, 0xbf04 };
    try t.expectEqualSlices(u16, &want_cd, &cd_out);

    try t.expectError(error.BadLoopPassIndex, ref.workspaceEntry(t.allocator, d, we_w, anchor, &.{}, 0, 0, 1e-6, &we_out));
    try t.expectError(error.NonfiniteLoopValue, ref.loopCdHidden(t.allocator, 4, 4, s1, s0, -0.1, 1e-6, &cd_out));
}
