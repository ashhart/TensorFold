//! Shared configs, safetensors writers, and stream runners for Dory Metal parity tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const testing = std.testing;
const Config = dory.Config;

pub const tiny_prompt = [_]u32{ 1, 7, 30, 2, 19, 4, 4, 25, 11, 0, 31, 8 };

pub fn tinyConfig(loops: usize) Config {
    var c: Config = .{
        .hidden = 64,
        .intermediate = 96,
        .vocab = 32,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 16,
        .sublayers = 8,
        .input = 2,
        .recurrent = 4,
        .output = 2,
        .loops = loops,
        .window = 3,
        .theta_sliding = 1e4,
        .theta_full = 1e6,
        .std = 0.0177,
        .alpha_init = 0.05,
        .gate_init = 8,
        .positions = 64,
        .quant = .bf16,
    };
    for (0..8) |i| c.kinds[i] = if (i % 2 == 1) .mlp else if (i == 4) .full else .sliding;
    return c;
}

pub fn dh256Config(loops: usize) Config {
    var c: Config = .{
        .hidden = 256,
        .intermediate = 512,
        .vocab = 128,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 256,
        .sublayers = 8,
        .input = 2,
        .recurrent = 4,
        .output = 2,
        .loops = loops,
        .window = 6,
        .theta_sliding = 1e4,
        .theta_full = 1e7,
        .std = 0.0177,
        .alpha_init = 0.05,
        .gate_init = @sqrt(@as(f64, 256)),
        .positions = 256,
        .quant = .bf16,
    };
    for (0..8) |i| c.kinds[i] = if (i % 2 == 1) .mlp else if (i == 4) .full else .sliding;
    return c;
}

pub fn argmaxF32(row: []const f32) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return best;
}

pub fn argmaxF64(row: []const f64) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return best;
}

pub fn checkVsRef(gpa: std.mem.Allocator, c: Config, tokens: []const u32, force_decode: bool, tol: f64, tie_margin: f64) !struct { max_abs: f64, argmax_mismatches: usize } {
    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed);
    defer rw.deinit();

    var ref_st = try dory.ref.State.init(gpa, c, tokens.len + 16, .per_loop);
    defer ref_st.deinit();
    const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, tokens, 0, .{ .round = true });
    defer gpa.free(ref_logits);

    const m = try dory.Model.fromRef(gpa, c, &rw);
    defer m.deinit();

    var cache = try dory.state.Cache.init(m.device, c, m.sched, tokens.len + 16, m.sliding_ring);
    defer cache.deinit();
    var scratch = try dory.state.Scratch.init(m.device, c, tokens.len, tokens.len, 0);
    defer scratch.deinit();

    const gpu_logits = try gpa.alloc(f32, tokens.len * c.vocab);
    defer gpa.free(gpu_logits);
    try dory.run.forward(m, &cache, &scratch, tokens, 0, true, force_decode, gpu_logits);

    var max_abs: f64 = 0;
    var mismatches: usize = 0;
    for (0..tokens.len) |r| {
        const ref_row = ref_logits[r * c.vocab ..][0..c.vocab];
        const gpu_row = gpu_logits[r * c.vocab ..][0..c.vocab];
        const ri = argmaxF64(ref_row);
        const gi = argmaxF32(gpu_row);
        if (ri != gi) {
            const margin = ref_row[ri] - ref_row[gi];
            if (margin > tie_margin) {
                mismatches += 1;
                std.debug.print("  [argmax mismatch row={d}] ref_id={d} ({e:.6}, gpu={e:.6}) vs gpu_id={d} (ref={e:.6}, gpu={e:.6}) margin={e:.4}\n", .{
                    r, ri, ref_row[ri], gpu_row[ri], gi, ref_row[gi], gpu_row[gi], margin,
                });
            }
        }
        for (ref_row, gpu_row) |rv, gv| {
            try testing.expect(std.math.isFinite(gv));
            const diff = @abs(rv - @as(f64, gv));
            if (diff > max_abs) max_abs = diff;
        }
    }
    if (mismatches > 0 or max_abs > tol) {
        std.debug.print("[dory-metal FAIL loops={d} dh={d} rows={d} force_dec={}] max_abs={e:.4} tol={e:.4} mismatches={d}\n", .{
            c.loops, c.head_dim, tokens.len, force_decode, max_abs, tol, mismatches,
        });
    }
    try testing.expectEqual(@as(usize, 0), mismatches);
    try testing.expect(max_abs <= tol);
    return .{ .max_abs = max_abs, .argmax_mismatches = mismatches };
}

pub fn writeBf16Safetensors(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: Config, rw: *const dory.ref.Weights) !void {
    const Entry = struct { name: []const u8, shape: []const usize, data: []const f64 };
    var list: std.ArrayList(Entry) = .empty;
    try list.append(a, .{ .name = "backbone.embeddings.weight", .shape = try a.dupe(usize, &.{ c.vocab, c.hidden }), .data = rw.embed });
    for (rw.subs, 0..) |sub, i| {
        const pre = try std.fmt.allocPrint(a, "backbone.layers.{d}.", .{i});
        switch (sub) {
            .mlp => |pm| {
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mlp_alpha", .{pre}), .shape = try a.dupe(usize, &.{c.hidden}), .data = pm.alpha });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.gate_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pm.gate.n, pm.gate.k }), .data = pm.gate.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.up_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pm.up.n, pm.up.k }), .data = pm.up.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.down_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pm.down.n, pm.down.k }), .data = pm.down.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_gate", .{pre}), .shape = try a.dupe(usize, &.{c.intermediate}), .data = pm.suv_gate });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.suv_up", .{pre}), .shape = try a.dupe(usize, &.{c.intermediate}), .data = pm.suv_up });
            },
            .attn => |pa| {
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}attn_alpha", .{pre}), .shape = try a.dupe(usize, &.{c.hidden}), .data = pa.alpha });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.q_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pa.q.n, pa.q.k }), .data = pa.q.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.k_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pa.k.n, pa.k.k }), .data = pa.k.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.v_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pa.v.n, pa.v.k }), .data = pa.v.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.g_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pa.g.n, pa.g.k }), .data = pa.g.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.o_proj.weight", .{pre}), .shape = try a.dupe(usize, &.{ pa.o.n, pa.o.k }), .data = pa.o.w });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.sqk", .{pre}), .shape = try a.dupe(usize, &.{c.qDim()}), .data = pa.sqk });
                try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}mixer.s_gate", .{pre}), .shape = try a.dupe(usize, &.{c.qDim()}), .data = pa.s_gate });
            },
        }
    }
    try list.append(a, .{ .name = "lm_head.weight", .shape = try a.dupe(usize, &.{ c.vocab, c.hidden }), .data = rw.head });
    try list.append(a, .{ .name = "lm_head.logit_scale", .shape = try a.dupe(usize, &.{c.vocab}), .data = rw.logit_scale });

    var hdr: std.Io.Writer.Allocating = .init(a);
    try hdr.writer.writeAll("{");
    var off: usize = 0;
    for (list.items, 0..) |e, j| {
        const bytes = e.data.len * 2;
        try hdr.writer.print("{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{ if (j == 0) "" else ",", e.name });
        for (e.shape, 0..) |d, i| try hdr.writer.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try hdr.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ off, off + bytes });
        off += bytes;
    }
    try hdr.writer.writeAll("}");
    while (hdr.written().len % 8 != 0) try hdr.writer.writeByte(' ');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + off);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    var pos: usize = 8 + h.len;
    for (list.items) |e| {
        for (e.data) |v| {
            std.mem.writeInt(u16, out[pos..][0..2], bfr.bits(@floatCast(v)), .little);
            pos += 2;
        }
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = out });

    var cfg_w: std.Io.Writer.Allocating = .init(a);
    try cfg_w.writer.print(
        \\{{"model_type":"dory","vocab_size":{d},"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},
        \\"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"n_input_layers":{d},"n_recurrent_layers":{d},
        \\"n_output_layers":{d},"n_recurrent_loops":{d},"sliding_window":{d},"max_position_embeddings":{d},
        \\"initializer_range":{d},"ngpt_alpha_init":{d},"attention_output_gate_logit_scale_init":null,
        \\"tie_word_embeddings":false,"mlp_bias":false,"attention_bias":false,"hidden_act":"silu",
        \\"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}},
        \\"full_attention":{{"rope_type":"default","rope_theta":{d},"partial_rotary_factor":1.0}}}},
        \\"layer_types":[
    , .{
        c.vocab,      c.hidden,   c.intermediate, c.sublayers,
        c.heads,      c.kv_heads, c.head_dim,     c.input,
        c.recurrent,  c.output,   c.loops,        c.window,
        c.positions,  c.std,      c.alpha_init,   c.theta_sliding,
        c.theta_full,
    });
    for (c.kinds[0..c.sublayers], 0..) |k, i| {
        const nm = switch (k) {
            .sliding => "sliding_attention",
            .full => "full_attention",
            .mlp => "mlp",
        };
        try cfg_w.writer.print("{s}\"{s}\"", .{ if (i == 0) "" else ",", nm });
    }
    try cfg_w.writer.writeAll("]}");
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_w.written() });
}

pub const RawEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    raw: []const u8,
};

pub fn writeRawSafetensors(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, entries: []const RawEntry) !void {
    var hdr: std.Io.Writer.Allocating = .init(a);
    try hdr.writer.writeAll("{");
    var off: usize = 0;
    for (entries, 0..) |e, j| {
        off = std.mem.alignForward(usize, off, 8);
        try hdr.writer.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (j == 0) "" else ",", e.name, e.dtype });
        for (e.shape, 0..) |dim, i| try hdr.writer.print("{s}{d}", .{ if (i == 0) "" else ",", dim });
        try hdr.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.raw.len });
        off += e.raw.len;
    }
    try hdr.writer.writeAll("}");
    while ((8 + hdr.written().len) % 8 != 0) try hdr.writer.writeByte(0x20);
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + off);
    @memset(out, 0);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    var rel: usize = 0;
    for (entries) |e| {
        rel = std.mem.alignForward(usize, rel, 8);
        @memcpy(out[8 + h.len + rel ..][0..e.raw.len], e.raw);
        rel += e.raw.len;
    }
    try dir.writeFile(io, .{ .sub_path = filename, .data = out });
}

pub fn bf16BytesFromF64(a: std.mem.Allocator, vals: []const f64) ![]u8 {
    const out = try a.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], bfr.bits(@floatCast(v)), .little);
    return out;
}

pub fn f16Bytes(a: std.mem.Allocator, vals: []const f16) ![]u8 {
    const out = try a.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], @bitCast(v), .little);
    return out;
}

pub fn i16Bytes(a: std.mem.Allocator, vals: []const i16) ![]u8 {
    const out = try a.alloc(u8, vals.len * 2);
    for (vals, 0..) |v, i| std.mem.writeInt(u16, out[2 * i ..][0..2], @bitCast(v), .little);
    return out;
}

pub fn mcgScalarBytes(a: std.mem.Allocator) ![]u8 {
    const out = try a.alloc(u8, 4);
    std.mem.writeInt(u32, out[0..4], tf.exl3_format.McgMul, .little);
    return out;
}

pub fn randF16Vec(a: std.mem.Allocator, rng: std.Random, len: usize, lo: f32, hi: f32, signed: bool) ![]f16 {
    const out = try a.alloc(f16, len);
    for (out) |*v| {
        const mag = lo + rng.float(f32) * (hi - lo);
        const sgn: f32 = if (signed and rng.boolean()) -1.0 else 1.0;
        v.* = @floatCast(mag * sgn);
    }
    return out;
}

pub fn scalarI32Bytes(a: std.mem.Allocator, val: u32) ![]u8 {
    const out = try a.alloc(u8, 4);
    std.mem.writeInt(u32, out[0..4], val, .little);
    return out;
}

pub fn makeExl3LinearWith(
    a: std.mem.Allocator,
    rng: std.Random,
    dst: *std.ArrayList(RawEntry),
    prefix: []const u8,
    n: usize,
    k: usize,
    halves: u16,
    codebook: tf.exl3_format.Codebook,
    shared_suh: ?[]const f16,
    deq_out: []f64,
) !void {
    const tk = k / 16;
    const tn = n / 16;
    const w_fmt: tf.exl3_format.Width = .{ .halves = halves };
    const tile_words = w_fmt.tileWords();
    const trellis = try a.alloc(i16, tk * tn * tile_words);
    for (trellis) |*t| t.* = rng.int(i16);

    const suh = shared_suh orelse try randF16Vec(a, rng, k, 0.75, 1.25, true);
    const scale_hi: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(k)));
    const svh = try randF16Vec(a, rng, n, 0.5 * scale_hi, 1.1 * scale_hi, true);

    try dst.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.trellis", .{prefix}),
        .dtype = "I16",
        .shape = try a.dupe(usize, &.{ tk, tn, tile_words }),
        .raw = try i16Bytes(a, trellis),
    });
    try dst.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.suh", .{prefix}),
        .dtype = "F16",
        .shape = try a.dupe(usize, &.{k}),
        .raw = try f16Bytes(a, suh),
    });
    try dst.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.svh", .{prefix}),
        .dtype = "F16",
        .shape = try a.dupe(usize, &.{n}),
        .raw = try f16Bytes(a, svh),
    });
    switch (codebook) {
        .mcg => try dst.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.mcg", .{prefix}),
            .dtype = "I32",
            .shape = &.{},
            .raw = try scalarI32Bytes(a, 0xCBAC1FED),
        }),
        .mul1 => try dst.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.mul1", .{prefix}),
            .dtype = "I32",
            .shape = &.{},
            .raw = try scalarI32Bytes(a, 0x83DCD12D),
        }),
        .inst3 => {},
    }

    const w_kn = try a.alloc(f64, k * n);
    const scratch = try a.alloc(f64, 2 * k * n);
    tf.exl3_format.dequantize(w_fmt, codebook, trellis, tk, tn, suh, svh, w_kn, scratch);
    for (0..n) |row| {
        for (0..k) |col| {
            deq_out[row * k + col] = w_kn[col * n + row];
        }
    }
}

pub fn makeExl3LinearWithHalves(
    a: std.mem.Allocator,
    rng: std.Random,
    dst: *std.ArrayList(RawEntry),
    prefix: []const u8,
    n: usize,
    k: usize,
    halves: u16,
    shared_suh: ?[]const f16,
    deq_out: []f64,
) !void {
    return makeExl3LinearWith(a, rng, dst, prefix, n, k, halves, .mcg, shared_suh, deq_out);
}

pub fn makeExl3Linear(
    a: std.mem.Allocator,
    rng: std.Random,
    dst: *std.ArrayList(RawEntry),
    prefix: []const u8,
    n: usize,
    k: usize,
    shared_suh: ?[]const f16,
    deq_out: []f64,
) !void {
    return makeExl3LinearWith(a, rng, dst, prefix, n, k, 8, .mcg, shared_suh, deq_out);
}

pub fn runStream(
    gpa: std.mem.Allocator,
    io: std.Io,
    facts: tf.lanes.Model,
    backend: tf.lanes.backend.Backend,
    prompt: []const u32,
    max_new: u32,
    sampling: ?tf.lanes.Sampling,
    out_drafted: ?*u64,
) ![]u32 {
    var lcfg = try tf.lanes.Config.init(gpa, facts, dory.state.window_rows, dory.state.window_rows - 1);
    defer lcfg.deinit(gpa);
    var clock: tf.lanes.backend.WallClock = .{ .io = io };
    var eng = tf.lanes.Engine.init(gpa, &lcfg, backend, clock.clock());
    defer eng.deinit();
    var stream = try tf.lanes.Stream.init(gpa, .{
        .id = "dory-test",
        .prompt = prompt,
        .max_new = max_new,
        .sampling = sampling,
    });
    defer stream.deinit(gpa);
    try eng.addStream(&stream);
    while (eng.activeCount() > 0) try eng.step();
    if (out_drafted) |d| d.* = stream.drafted;
    return try gpa.dupe(u32, stream.emitted());
}

pub fn runGreedyStream(
    gpa: std.mem.Allocator,
    io: std.Io,
    facts: tf.lanes.Model,
    backend: tf.lanes.backend.Backend,
    prompt: []const u32,
    max_new: u32,
    out_drafted: ?*u64,
) ![]u32 {
    return runStream(gpa, io, facts, backend, prompt, max_new, null, out_drafted);
}
