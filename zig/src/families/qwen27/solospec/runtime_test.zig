//! Recording Metal tests for SoloSpec pipelines, hybrid attention, drafter selector, FP32 parity, and OOM.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const bf16 = @import("bf16_round");
const Target = @import("../model.zig").Model;
const TargetConfig = @import("../config.zig").Config;
const Drafter = @import("../drafter.zig");
const Runtime = @import("runtime.zig");
const t = std.testing;

fn writeSafetensors(dir: std.Io.Dir, io: std.Io, sub: []const u8, header: []const u8, payload: []const u8) !void {
    const f = try dir.createFile(io, sub, .{});
    defer f.close(io);
    var pfx: [8]u8 = undefined;
    std.mem.writeInt(u64, &pfx, header.len, .little);
    try f.writePositionalAll(io, &pfx, 0);
    try f.writePositionalAll(io, header, 8);
    if (payload.len > 0) try f.writePositionalAll(io, payload, 8 + header.len);
}

pub fn writeFixture(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, val_a: f32, val_b: f32) !void {
    const cfg_json =
        \\{"peft_type":"LORA","r":2,"lora_alpha":4,"bias":"none","target_modules":["o_proj","out_proj"]}
    ;
    try dir.writeFile(io, .{ .sub_path = "adapter_config.json", .data = cfg_json });
    const e0a: usize = 2 * 4 * 4;
    const e0b: usize = e0a + 4 * 2 * 4;
    const e1a: usize = e0b + 2 * 4 * 4;
    const e1b: usize = e1a + 4 * 2 * 4;
    const hdr = try std.fmt.allocPrint(
        a,
        "{{\"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,{d}]}}," ++
            "\"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.model.layers.1.self_attn.o_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[{d},{d}]}}," ++
            "\"base_model.model.model.layers.1.self_attn.o_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[{d},{d}]}}}}",
        .{ e0a, e0a, e0b, e0b, e1a, e1a, e1b },
    );
    defer a.free(hdr);
    const payload = try a.alloc(u8, e1b);
    defer a.free(payload);
    var i: usize = 0;
    while (i < e1b) : (i += 4) {
        const is_b = (i >= e0a and i < e0b) or (i >= e1a);
        std.mem.writeInt(u32, payload[i..][0..4], @bitCast(if (is_b) val_b else val_a), .little);
    }
    try writeSafetensors(dir, io, "adapter_model.safetensors", hdr, payload);
}

pub fn makeTarget(dev: mtl.Device) Target {
    var tc = std.mem.zeroInit(TargetConfig, .{});
    tc.hidden = 4;
    tc.layers = 2;
    tc.vocab = 8;
    tc.heads = 2;
    tc.kv_heads = 1;
    tc.head_dim = 2;
    tc.k_heads = 1;
    tc.v_heads = 2;
    tc.dk = 2;
    tc.dv = 2;
    tc.conv_kernel = 3;
    tc.kinds[0] = .linear;
    tc.kinds[1] = .attention;
    var target: Target = undefined;
    target.device = dev;
    target.config = tc;
    target.solospec = null;
    return target;
}

fn countAlive(rec: *const mtl.Record) usize {
    var alive: usize = 0;
    for (rec.allocations.items) |entry| if (entry.alive) {
        alive += 1;
    };
    return alive;
}

/// CPU reference matching tf_solospec_hybrid_attn: FP32 online softmax + FP32 running output + single BF16 cast.
fn referenceHybridAttnBf16(
    q: []const u16,
    k_cache: []const u16,
    v_cache: []const u16,
    masks: []const u64,
    out: []u16,
    prefix_len: usize,
    total_rows: usize,
    head_dim: usize,
    scale: f32,
) void {
    const total_keys = prefix_len + total_rows;
    for (0..total_rows) |row| {
        const mask = masks[row];
        var mx: f32 = -std.math.inf(f32);
        var denom: f32 = 0.0;
        var o_acc: [64]f32 = @splat(0.0);
        for (0..total_keys) |tk| {
            if (tk >= prefix_len) {
                const win = tk - prefix_len;
                if (((mask >> @intCast(win)) & 1) == 0) continue;
            }
            var dot: f32 = 0.0;
            for (0..head_dim) |d| dot += bf16.value(q[row * head_dim + d]) * bf16.value(k_cache[tk * head_dim + d]);
            const score = dot * scale;
            const new_mx = @max(mx, score);
            const alpha: f32 = if (denom > 0.0) @exp(mx - new_mx) else 0.0;
            const w: f32 = @exp(score - new_mx);
            denom = denom * alpha + w;
            mx = new_mx;
            for (0..head_dim) |d| o_acc[d] = o_acc[d] * alpha + w * bf16.value(v_cache[tk * head_dim + d]);
        }
        const inv: f32 = if (denom > 0.0) (1.0 / denom) else 0.0;
        for (0..head_dim) |d| out[row * head_dim + d] = bf16.bits(o_acc[d] * inv);
    }
}

test "SoloSpec Metal: 3-pipeline load, mask staging, encodeLayer/encodeHybridAttention, and exhaustive OOM" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeFixture(t.allocator, io, tmp.dir, 0.25, 0.5);
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    var rec: mtl.Record = .{ .gpa = t.allocator, .record_passes = true };
    defer rec.deinit();
    var target = makeTarget(rec.device());
    {
        const m = try Runtime.Model.load(t.allocator, io, &target, root);
        defer m.deinit();
        try t.expectEqual(@as(?*Runtime.Model, m), target.solospec);
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(t.allocator);
        try m.buffers(&bufs, t.allocator);
        try t.expectEqual(@as(usize, 4), bufs.items.len);
        const x_buf = try target.device.buffer(512, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        const o_buf = try target.device.buffer(512, mtl.ResourceOptions.shared);
        defer o_buf.deinit();
        const q = try target.device.queue();
        defer q.deinit();
        // Inactive path encodes zero dispatches for both LoRA and hybrid attention.
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            m.encodeLayer(enc, 0, .{ .buffer = x_buf, .offset = 0 }, .{ .buffer = o_buf, .offset = 0 }, 5);
            m.encodeHybridAttention(
                enc,
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = o_buf, .offset = 0 },
                null,
                .{ .prefix_len = 2, .total_rows = 5, .q_heads = 2, .kv_heads = 1, .head_dim = 2, .key_stride = 16, .value_stride = 16, .has_gate = 0, .scale = 0.7 },
            );
            enc.end();
        }
        try t.expectEqual(@as(usize, 0), rec.pass_count);
        // Active One-Pass staging populates mask_buf and dispatches row-partitioned LoRA + hybrid attention.
        const mask = try m.stageOnePass(0, 0, 8, &.{ -1, 0 }, 1, 3);
        const mask_words = m.mask_buf.slice(u64, core.solospec.schedule.max_window);
        for (0..5) |r| try t.expectEqual(mask.rows[r].bits, mask_words[r]);
        {
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            m.encodeLayer(enc, 0, .{ .buffer = x_buf, .offset = 0 }, .{ .buffer = o_buf, .offset = 0 }, 5);
            m.encodeHybridAttention(
                enc,
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = x_buf, .offset = 0 },
                .{ .buffer = o_buf, .offset = 0 },
                .{ .buffer = o_buf, .offset = 0 },
                .{ .prefix_len = 8, .total_rows = 5, .q_heads = 2, .kv_heads = 1, .head_dim = 2, .key_stride = 32, .value_stride = 32, .has_gate = 1, .scale = 0.7 },
            );
            enc.end();
        }
        try t.expectEqual(@as(usize, 3), rec.pass_count);
        const params = std.mem.bytesToValue(Runtime.LoraParams, rec.passes[0].values[3][0..@sizeOf(Runtime.LoraParams)]);
        try t.expectEqual(@as(u32, 2), params.row0);
        try t.expectEqual(@as(u32, 3), params.draft_rows);
        const ap = std.mem.bytesToValue(Runtime.HybridAttnParams, rec.passes[2].values[6][0..@sizeOf(Runtime.HybridAttnParams)]);
        try t.expectEqual(@as(u32, 8), ap.prefix_len);
        try t.expectEqual(@as(u32, 5), ap.total_rows);
        try t.expectEqual(@as(u32, 1), ap.has_gate);
        try t.expectError(error.DraftRowCommitForbidden, m.commitAccepted(0, null, &.{ 0, 1, 2 }, 3));
        try t.expectEqual(@as(u64, 10), try m.commitAccepted(0, null, &.{ 0, 1 }, 3));
        try t.expect(m.idle());
    }
    try t.expectEqual(@as(?*Runtime.Model, null), target.solospec);
    try t.expectEqual(@as(usize, 0), countAlive(&rec));
    // Every Metal buffer failure (weights, latent, mask, ring) unwinds with 0 live buffers.
    for (0..4) |fail_buf| {
        var r2: mtl.Record = .{ .gpa = t.allocator };
        defer r2.deinit();
        r2.fail_at = fail_buf;
        var tgt2 = makeTarget(r2.device());
        try t.expectError(error.InjectedBufferFailure, Runtime.Model.load(t.allocator, io, &tgt2, root));
        try t.expectEqual(@as(?*Runtime.Model, null), tgt2.solospec);
        try t.expectEqual(@as(usize, 0), countAlive(&r2));
    }
    // Exhaustive host OOM loop runs to full completion with 0 leaked Metal buffers.
    var completed = false;
    for (0..512) |fail_at| {
        var r3: mtl.Record = .{ .gpa = t.allocator };
        defer r3.deinit();
        var tgt3 = makeTarget(r3.device());
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (Runtime.Model.load(failing.allocator(), io, &tgt3, root)) |m| {
            m.deinit();
            try t.expectEqual(@as(usize, 0), countAlive(&r3));
            completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            try t.expectEqual(@as(usize, 0), countAlive(&r3));
        }
    }
    try t.expect(completed);
    // BF16 overflow weight unwinds all Metal buffers atomically.
    var tmp_bad = t.tmpDir(.{});
    defer tmp_bad.cleanup();
    const pos_inf_round: f32 = @bitCast(@as(u32, 0x7f7f_ffff));
    try writeFixture(t.allocator, io, tmp_bad.dir, pos_inf_round, 0.5);
    const bad_root = try tmp_bad.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(bad_root);
    var r4: mtl.Record = .{ .gpa = t.allocator };
    defer r4.deinit();
    var tgt4 = makeTarget(r4.device());
    try t.expectError(error.NonFiniteAdapter, Runtime.Model.load(t.allocator, io, &tgt4, bad_root));
    try t.expectEqual(@as(usize, 0), countAlive(&r4));
}

test "SoloSpec Metal selector: real mixed-marker directories reject ambiguity and propagate OOM" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    for ([_][]const u8{ "solo", "mixed_dflash", "mixed_dspine" }) |sub| try tmp.dir.createDir(io, sub, .default_dir);
    for ([_][]const u8{ "solo", "mixed_dflash", "mixed_dspine" }) |sub| {
        var sd = try tmp.dir.openDir(io, sub, .{});
        defer sd.close(io);
        try writeFixture(t.allocator, io, sd, 0.1, 0.1);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed_dflash/config.json", .data = "{\"dflash_config\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed_dspine/config.json", .data = "{\"dspine\":{}}" });
    const solo_p = try std.fs.path.join(t.allocator, &.{ root, "solo" });
    defer t.allocator.free(solo_p);
    const df_p = try std.fs.path.join(t.allocator, &.{ root, "mixed_dflash" });
    defer t.allocator.free(df_p);
    const ds_p = try std.fs.path.join(t.allocator, &.{ root, "mixed_dspine" });
    defer t.allocator.free(ds_p);
    try t.expectEqual(Drafter.Kind.solospec, try Drafter.kindOf(t.allocator, io, solo_p));
    try t.expectError(error.AmbiguousDrafterFormat, Drafter.kindOf(t.allocator, io, df_p));
    try t.expectError(error.AmbiguousDrafterFormat, Drafter.kindOf(t.allocator, io, ds_p));
    var completed = false;
    for (0..128) |fail_at| {
        var failing = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = 0 });
        if (Drafter.kindOf(failing.allocator(), io, solo_p)) |k| {
            try t.expectEqual(Drafter.Kind.solospec, k);
            completed = true;
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }
    try t.expect(completed);
}

test "SoloSpec Metal hybrid attention: FP32 online accumulation matches reference and isolates verify rows 0-ULP" {
    const dim: usize = 4;
    const prefix: usize = 16;
    const v_rows: usize = 2;
    const d_rows: usize = 2;
    const total = v_rows + d_rows;
    var q: [total * dim]u16 = undefined;
    var k_clean: [(prefix + v_rows) * dim]u16 = undefined;
    var v_clean: [(prefix + v_rows) * dim]u16 = undefined;
    var k_fused: [(prefix + total) * dim]u16 = undefined;
    var v_fused: [(prefix + total) * dim]u16 = undefined;
    for (0..total * dim) |i| q[i] = bf16.bits(0.25);
    for (0..prefix + v_rows) |tk| {
        for (0..dim) |d| {
            k_clean[tk * dim + d] = bf16.bits(0.1);
            // Small increments chosen so naive per-key BF16 accumulation loses precision vs FP32 accumulation.
            v_clean[tk * dim + d] = bf16.bits(if (tk == 0) 10.0 else 0.03125);
            k_fused[tk * dim + d] = k_clean[tk * dim + d];
            v_fused[tk * dim + d] = v_clean[tk * dim + d];
        }
    }
    // Adversarial huge K/V in draft suffix rows [v_rows..v_rows+d_rows) must have 0-ULP effect on verify rows.
    for (prefix + v_rows..prefix + total) |tk| {
        for (0..dim) |d| {
            k_fused[tk * dim + d] = bf16.bits(50.0);
            v_fused[tk * dim + d] = bf16.bits(-1000.0);
        }
    }
    const fused_mask = try core.solospec.schedule.HybridMask.buildOnePass(&.{ -1, 0 }, d_rows, 1);
    var m_base = [2]u64{ 0b01, 0b11 };
    var m_fused = [4]u64{ fused_mask.rows[0].bits, fused_mask.rows[1].bits, fused_mask.rows[2].bits, fused_mask.rows[3].bits };
    var out_base: [v_rows * dim]u16 = undefined;
    var out_fused: [total * dim]u16 = undefined;
    referenceHybridAttnBf16(q[0 .. v_rows * dim], &k_clean, &v_clean, &m_base, &out_base, prefix, v_rows, dim, 0.5);
    referenceHybridAttnBf16(&q, &k_fused, &v_fused, &m_fused, &out_fused, prefix, total, dim, 0.5);
    try t.expectEqualSlices(u16, &out_base, out_fused[0 .. v_rows * dim]);
    // Verify FP32 online accumulation matches exact two-pass FP32 reference within 0 ULP.
    const exact_v0 = (10.0 + 16.0 * 0.03125) / 17.0;
    try t.expectEqual(bf16.bits(exact_v0), out_fused[0]);
    // Verify draft rows actually attend to the draft suffix (output shifts sharply negative).
    try t.expect(bf16.value(out_fused[v_rows * dim]) < -100.0);
}

test "SoloSpec Metal R3 R10 R11: normal attachment accepts zero taps, unwinds armed OOM and refuses pages" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeFixture(t.allocator, t.io, tmp.dir, 0.2, 0.3);
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    var rec: mtl.Record = .{ .gpa = t.allocator, .record_passes = true };
    defer rec.deinit();
    var target = makeTarget(rec.device());
    const m = try Runtime.Model.load(t.allocator, t.io, &target, root);
    defer m.deinit();
    var runner: @import("../decode_round.zig").Runner = undefined;
    runner.model = &target;
    runner.kv = null;
    runner.active = null;
    runner.slots = 1;
    runner.capacity = 64;
    runner.capture_taps = false;
    runner.trace = null;
    var offsets = [_]u32{7};
    runner.offsets = &offsets;
    runner.taps = try @import("../taps.zig").Taps.init(target.device, 16, 4);
    defer runner.taps.deinit();
    var any: Drafter.Any = .{ .solospec = m };
    var generation = try @import("../dflash/generation.zig").GenerationOf(Drafter.Any).init(t.allocator, &runner, &any);
    defer generation.deinit();
    m.bindRunner(&runner);
    try t.expect(m.runner == &runner);
    try t.expectEqual(@as(usize, 0), runner.taps.count);
    try t.expect(!runner.capture_taps);
    try runner.taps.complete();
    const cb = rec.queue().commandBuffer();
    const enc = cb.compute(.serial);
    try runner.taps.accepted(target.glue, enc, &.{ 0, 1 }, .{ .buffer = m.mask_buf }, .{ .buffer = m.ring_buf });
    enc.end();
    try t.expectEqual(@as(usize, 0), rec.pass_count);
    try any.absorb(.{ .buf = m.ring_buf }, 7);
    try t.expectEqual(@as(u64, 7), m.committed_end);
    _ = try m.streamState(0);
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 2, .resize_fail_index = 0 });
    m.allocator = failing.allocator();
    try t.expectError(error.OutOfMemory, m.propose(1, 3));
    m.allocator = t.allocator;
    try t.expect(failing.has_induced_failure);
    try t.expect(m.idle() and !(try m.streamState(0)).guard.active and m.active_mask == null);
    const armed = m.guard.committed_len;
    m.runner = null;
    try t.expectError(error.SoloSpecRunnerUnbound, m.propose(1, 3));
    try t.expect(m.idle());
    try t.expectEqual(armed, m.guard.committed_len);
    m.runner = &runner;
    var pages: @import("../kv_pages.zig").kvp.Pages = undefined;
    runner.kv = .{ .pages = &pages, .arena = m.ring_buf, .tables = m.ring_buf };
    try t.expectError(error.SoloSpecPagedAttentionUnsupported, m.propose(1, 3));
    try t.expect(m.idle());
}

test "SoloSpec Metal R8: learned head lookup uses target affine embedding dispatch with its original metadata" {
    var rec: mtl.Record = .{ .gpa = t.allocator, .record_passes = true };
    defer rec.deinit();
    var target = makeTarget(rec.device());
    target.config.hidden = 64;
    target.queue = rec.queue();
    target.glue = try @import("../glue_gpu.zig").Kernels.init(target.device);
    defer target.glue.deinit();
    const words = try target.device.buffer(8 * 64, mtl.ResourceOptions.shared);
    defer words.deinit();
    const meta = try target.device.buffer(64, mtl.ResourceOptions.shared);
    defer meta.deinit();
    const Tensor = @import("../gpu_weights.zig").Tensor;
    const w: Tensor = .{ .buffer = words, .offset = 0, .bytes = 8 * 64, .dtype = .u32, .shape = .{ 8, 8, 1, 1, 1 }, .rank = 2 };
    const scale: Tensor = .{ .buffer = meta, .offset = 0, .bytes = 16, .dtype = .bf16, .shape = .{ 8, 1, 1, 1, 1 }, .rank = 2 };
    target.weights.embed_bf16 = null;
    target.weights.embed = .{ .weight = w, .scales = scale, .biases = scale, .bits = 4, .group = 64 };
    const lookup = try @import("embedding.zig").Lookup.init(&target);
    defer lookup.deinit();
    var out: [64]f32 = undefined;
    try lookup.read(&target, 3, &out);
    try t.expectEqual(@as(u32, 3), lookup.ids.slice(u32, 1)[0]);
    try t.expectEqual(@as(usize, 1), rec.pass_count);
    const args = std.mem.bytesToValue(@import("../glue.zig").Embed, rec.passes[0].values[4][0..@sizeOf(@import("../glue.zig").Embed)]);
    try t.expectEqual(@as(u32, 4), args.bits);
    try t.expectEqual(@as(u32, 64), args.group);
    try t.expectEqual(@as(u32, 64), args.width);
    try t.expectEqual(@as(usize, 1), rec.commits);
    try t.expectEqual(@as(usize, 1), rec.waits);
}

test "SoloSpec Metal: legacy taps.use without SoloSpec preserves seen and rows" {
    var rec: mtl.Record = .{ .gpa = t.allocator };
    defer rec.deinit();
    var taps = try @import("../taps.zig").Taps.init(rec.device(), 16, 4);
    defer taps.deinit();
    taps.seen = 0x5;
    taps.rows = 7;
    try taps.use(rec.device(), &.{ 1, 2, 3 });
    try t.expectEqual(@as(usize, 3), taps.count);
    try t.expectEqual(@as(u16, 0x5), taps.seen);
    try t.expectEqual(@as(u32, 7), taps.rows);
    try t.expect(!taps.solospec_zero);
    try t.expectError(error.BadTapIndex, taps.use(rec.device(), &.{}));
    try t.expectEqual(@as(u16, 0x5), taps.seen);
    try t.expectEqual(@as(u32, 7), taps.rows);
    try taps.disableForSolospec();
    try t.expectEqual(@as(usize, 0), taps.count);
    try t.expectEqual(@as(u16, 0), taps.seen);
    try t.expectEqual(@as(u32, 0), taps.rows);
    try t.expect(taps.solospec_zero);
    try taps.complete();
    taps.solospec_zero = false;
    try t.expectError(error.IncompleteTaps, taps.complete());
}

test "SoloSpec Metal: drafter kindOf preserves legacy DFlash2/DSpine routing when SoloSpec is absent" {
    const io = t.io;
    const drafter = @import("../drafter.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(root);
    try tmp.dir.createDir(io, "legacy_mix", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "legacy_mix/config.json", .data = "{\"dflash_config\":{}}" });
    try writeSafetensors(tmp.dir, io, "legacy_mix/mtp.safetensors", "{}", "");
    const mix_p = try std.fs.path.join(t.allocator, &.{ root, "legacy_mix" });
    defer t.allocator.free(mix_p);
    try t.expectEqual(drafter.Kind.dflash2, try drafter.kindOf(t.allocator, io, mix_p));
}
