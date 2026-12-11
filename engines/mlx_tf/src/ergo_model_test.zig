//! End-to-end synthetic Ergo model tests: TFQ5 shared-expert loading and multi-row verify parity.
const std = @import("std");
const ergo = @import("ergo.zig");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tfq5 = @import("tfq5.zig");
const tables = @import("tfq5_tables.zig");

const f32ToBf16 = ergo.f32ToBf16;
const bf16ToF32 = ergo.bf16ToF32;

const StEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [2]usize,
    rank: u8,
    bytes: []const u8,
};

fn writeSafetensors(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, entries: []const StEntry) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape[0..e.rank], 0..) |d, j| {
            if (j > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.bytes.len });
        off += e.bytes.len;
    }
    try hdr.append(a, '}');

    const total = 8 + hdr.items.len + off;
    const out = try a.alloc(u8, total);
    defer a.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (entries) |e| {
        @memcpy(out[cur .. cur + e.bytes.len], e.bytes);
        cur += e.bytes.len;
    }
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = out });
}

const Tfp5Spec = struct {
    name: []const u8,
    R: u32,
    C: u32,
    rate_x2: u32,
    words: []const u32,
    scales: []const u16,
};

fn writeTfp5Shard(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, specs: []const Tfp5Spec) !void {
    var total_sc: u64 = 0;
    var total_w: u64 = 0;
    for (specs) |s| {
        total_sc += s.scales.len;
        total_w += s.words.len;
    }
    const off_meta: u64 = @sizeOf(tfq5.Tfp5Header);
    const meta_end: u64 = off_meta + @as(u64, specs.len) * @sizeOf(tfq5.Tfp5TensorMeta);
    const off_scales: u64 = tfq5.align16K(meta_end);
    const off_su_sv: u64 = tfq5.align16K(off_scales + total_sc * 2);
    const off_weights: u64 = tfq5.align16K(off_su_sv);
    const total_bytes: usize = @intCast(tfq5.align16K(off_weights + total_w * 4));

    const buf = try a.alloc(u8, total_bytes);
    defer a.free(buf);
    @memset(buf, 0);

    const hdr = tfq5.Tfp5Header{
        .magic = tfq5.magic_tfp5,
        .version = tfq5.format_version,
        .num_tensors = @intCast(specs.len),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = total_sc,
        .total_weight_words = total_w,
    };
    @memcpy(buf[0..@sizeOf(tfq5.Tfp5Header)], std.mem.asBytes(&hdr));

    var sc_cur: u32 = 0;
    var w_cur: u64 = 0;
    for (specs, 0..) |s, i| {
        var meta = std.mem.zeroes(tfq5.Tfp5TensorMeta);
        @memcpy(meta.name[0..s.name.len], s.name);
        meta.R = s.R;
        meta.C = s.C;
        meta.orig_R = s.R;
        meta.orig_C = s.C;
        meta.rate_x2 = s.rate_x2;
        meta.flags = 0;
        meta.sc_off = sc_cur;
        meta.su_off = tfq5.no_vec;
        meta.sv_off = tfq5.no_vec;
        meta.word_off = w_cur;
        meta.word_count = s.words.len;
        meta.weight_xxh64 = tfq5.xxh64(std.mem.sliceAsBytes(s.words), 0);

        const m_off: usize = @intCast(off_meta + @as(u64, i) * @sizeOf(tfq5.Tfp5TensorMeta));
        @memcpy(buf[m_off .. m_off + @sizeOf(tfq5.Tfp5TensorMeta)], std.mem.asBytes(&meta));

        const sc_byte_off: usize = @intCast(off_scales + @as(u64, sc_cur) * 2);
        @memcpy(buf[sc_byte_off .. sc_byte_off + s.scales.len * 2], std.mem.sliceAsBytes(s.scales));
        const w_byte_off: usize = @intCast(off_weights + w_cur * 4);
        @memcpy(buf[w_byte_off .. w_byte_off + s.words.len * 4], std.mem.sliceAsBytes(s.words));

        sc_cur += @intCast(s.scales.len);
        w_cur += s.words.len;
    }

    try dir.writeFile(io, .{ .sub_path = sub_path, .data = buf });
}

fn dequantTfq5ToBf16RowMajor(a: std.mem.Allocator, words: []const u32, scales: []const u16, R: u32, C: u32, rate_x2: u8) ![]u16 {
    const out = try a.alloc(u16, @as(usize, R) * C);
    const x = try a.alloc(f32, C);
    defer a.free(x);
    const y = try a.alloc(f32, R);
    defer a.free(y);
    // Recover column c via W @ e_c (exact CPU reference matvec)
    for (0..C) |c| {
        @memset(x, 0.0);
        x[c] = 1.0;
        tfq5.matvecCpu(words, scales, null, null, &tables.canonical_lut_fp16, null, null, R, C, rate_x2, x, y);
        for (0..R) |r| out[r * C + c] = f32ToBf16(y[r]);
    }
    return out;
}

pub const SyntheticFixtureOpts = struct {
    shared_in_tfq5: bool = true,
    bad_shared_shape: bool = false,
};
pub fn buildSyntheticErgoDir(a: std.mem.Allocator, io: std.Io, parent: std.Io.Dir, sub_dir: []const u8, opts: SyntheticFixtureOpts) !void {
    const H: usize = 128;
    const S: usize = 128;
    const Im: usize = 128;
    const I0: usize = 128;
    const V: usize = 256;
    const L: usize = 4;
    const E: usize = 4;
    const top_k: usize = 2;
    const n_heads: usize = 2;
    const n_kv: usize = 1;
    const hd: usize = 128;
    const qkv_out: usize = (n_heads + 2 * n_kv) * hd;

    try parent.createDirPath(io, sub_dir);
    var dir = try parent.openDir(io, sub_dir, .{});
    defer dir.close(io);

    try dir.writeFile(io, .{
        .sub_path = "config.json",
        .data =
        \\{
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "model_type": "ergo",
        \\  "hidden_size": 128,
        \\  "num_hidden_layers": 4,
        \\  "vocab_size": 256,
        \\  "max_position_embeddings": 256,
        \\  "num_attention_heads": 2,
        \\  "num_key_value_heads": 1,
        \\  "head_dim": 128,
        \\  "first_dense_intermediate_size": 128,
        \\  "global_attention_every_n_layers": 4,
        \\  "local_attention_window": 8,
        \\  "num_routed_experts": 4,
        \\  "num_experts_per_tok": 2,
        \\  "moe_intermediate_size": 128,
        \\  "shared_intermediate_size": 128,
        \\  "moe_routed_scaling_factor": 2.8284271247461903,
        \\  "moe_expert_output_rms_norm": true,
        \\  "num_dense_blocks": 1,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "bos_token_id": 2,
        \\  "eos_token_id": 1
        \\}
        ,
    });

    // Write canonical PWV5 tables
    const pw = tfq5.buildCanonicalPwV5();
    try dir.writeFile(io, .{ .sub_path = tfq5.tables_filename, .data = std.mem.asBytes(&pw) });

    var prng = std.Random.DefaultPrng.init(0xE605A11D);
    const rand = prng.random();

    var owned_u8: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_u8.items) |b| a.free(b);
        owned_u8.deinit(a);
    }
    var owned_str: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_str.items) |s| a.free(s);
        owned_str.deinit(a);
    }
    var st_entries: std.ArrayList(StEntry) = .empty;
    defer st_entries.deinit(a);

    const pushBf16 = struct {
        fn call(al: std.mem.Allocator, r: std.Random, list: *std.ArrayList(StEntry), bufs: *std.ArrayList([]u8), name: []const u8, shape: []const usize, scale: f32) !void {
            var n: usize = 1;
            var sh = [2]usize{ 0, 0 };
            for (shape, 0..) |d, idx| {
                n *= d;
                sh[idx] = d;
            }
            const raw = try al.alloc(u8, n * 2);
            try bufs.append(al, raw);
            const vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (vals) |*v| v.* = f32ToBf16((r.float(f32) * 2.0 - 1.0) * scale);
            try list.append(al, .{ .name = name, .dtype = "BF16", .shape = sh, .rank = @intCast(shape.len), .bytes = raw });
        }
    }.call;

    const pushF32Ones = struct {
        fn call(al: std.mem.Allocator, list: *std.ArrayList(StEntry), bufs: *std.ArrayList([]u8), name: []const u8, shape: []const usize, val: f32) !void {
            var n: usize = 1;
            var sh = [2]usize{ 0, 0 };
            for (shape, 0..) |d, idx| {
                n *= d;
                sh[idx] = d;
            }
            const raw = try al.alloc(u8, n * 4);
            try bufs.append(al, raw);
            const vals: []f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            @memset(vals, val);
            try list.append(al, .{ .name = name, .dtype = "F32", .shape = sh, .rank = @intCast(shape.len), .bytes = raw });
        }
    }.call;

    try pushBf16(a, rand, &st_entries, &owned_u8, "tok_embeddings.weight", &.{ V, H }, 0.15);
    try pushBf16(a, rand, &st_entries, &owned_u8, "output.weight", &.{ V, H }, 0.15);
    try pushF32Ones(a, &st_entries, &owned_u8, "norm.weight", &.{H}, 1.0);

    var dense_specs: std.ArrayList(Tfp5Spec) = .empty;
    defer dense_specs.deinit(a);
    var owned_u32: std.ArrayList([]u32) = .empty;
    defer {
        for (owned_u32.items) |u| a.free(u);
        owned_u32.deinit(a);
    }
    var owned_u16: std.ArrayList([]u16) = .empty;
    defer {
        for (owned_u16.items) |u| a.free(u);
        owned_u16.deinit(a);
    }

    const sh_words_len: usize = @intCast(tfq5.tensorU32Words(S, H, 9));
    const moe_words_len: usize = @intCast(tfq5.tensorU32Words(Im, H, 6));

    for (0..L) |li| {
        const nm = struct {
            fn f(al: std.mem.Allocator, strs: *std.ArrayList([]u8), comptime fmt: []const u8, args: anytype) ![]const u8 {
                const s = try std.fmt.allocPrint(al, fmt, args);
                try strs.append(al, s);
                return s;
            }
        }.f;

        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.attention_norm.weight", .{li}), &.{H}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.attention.q_norm.weight", .{li}), &.{hd}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.attention.k_norm.weight", .{li}), &.{hd}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.post_attention_norm.weight", .{li}), &.{H}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.post_attention_residual.scale", .{li}), &.{H}, 0.1);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.ffn_norm.weight", .{li}), &.{H}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.post_ffn_norm.weight", .{li}), &.{H}, 1.0);
        try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.post_ffn_residual.scale", .{li}), &.{H}, 0.1);
        try pushBf16(a, rand, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.attention.wqkv.weight", .{li}), &.{ qkv_out, H }, 0.08);
        try pushBf16(a, rand, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.attention.wo.weight", .{li}), &.{ H, n_heads * hd }, 0.08);

        if (li == 0) {
            try pushBf16(a, rand, &st_entries, &owned_u8, "layers.0.feed_forward.up.weight", &.{ I0, H }, 0.08);
            try pushBf16(a, rand, &st_entries, &owned_u8, "layers.0.feed_forward.down.weight", &.{ H, I0 }, 0.08);
        } else {
            try pushBf16(a, rand, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.feed_forward.gate_kernel", .{li}), &.{ H, E }, 0.1);
            try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.feed_forward.router_bias", .{li}), &.{E}, 0.0);
            try pushBf16(a, rand, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.feed_forward.expert_output_norm.scale", .{li}), &.{ E, H }, 1.0);
            try pushF32Ones(a, &st_entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.feed_forward.shared_expert_output_norm.scale", .{li}), &.{H}, 1.0);

            // Generate deterministic TFQ5 payloads for shared_up and shared_down
            const up_w = try a.alloc(u32, sh_words_len);
            try owned_u32.append(a, up_w);
            for (up_w) |*w| w.* = rand.int(u32);
            const up_sc = try a.alloc(u16, 1);
            try owned_u16.append(a, up_sc);
            up_sc[0] = @bitCast(@as(f16, 0.08));

            const dn_w = try a.alloc(u32, sh_words_len);
            try owned_u32.append(a, dn_w);
            for (dn_w) |*w| w.* = rand.int(u32);
            const dn_sc = try a.alloc(u16, 1);
            try owned_u16.append(a, dn_sc);
            dn_sc[0] = @bitCast(@as(f16, 0.08));

            if (opts.shared_in_tfq5) {
                try dense_specs.append(a, .{
                    .name = try nm(a, &owned_str, "layers.{d}.feed_forward.shared_up_proj", .{li}),
                    .R = S,
                    .C = H,
                    .rate_x2 = 9,
                    .words = up_w,
                    .scales = up_sc,
                });
                try dense_specs.append(a, .{
                    .name = try nm(a, &owned_str, "layers.{d}.feed_forward.shared_down_proj", .{li}),
                    .R = H,
                    .C = S,
                    .rate_x2 = 9,
                    .words = dn_w,
                    .scales = dn_sc,
                });
            } else {
                // Dequantize exact TFQ5 shared weights and transpose [out, in] -> [in, out] as Ergo BF16 stores them
                const up_rm = try dequantTfq5ToBf16RowMajor(a, up_w, up_sc, S, H, 9);
                defer a.free(up_rm);
                const dn_rm = try dequantTfq5ToBf16RowMajor(a, dn_w, dn_sc, H, S, 9);
                defer a.free(dn_rm);

                const up_bad_rows: usize = if (opts.bad_shared_shape and li == 1) H / 2 else H;
                const up_raw = try a.alloc(u8, up_bad_rows * S * 2);
                try owned_u8.append(a, up_raw);
                const up_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, up_raw));
                for (0..up_bad_rows) |r| {
                    for (0..S) |c| up_dst[r * S + c] = up_rm[c * H + r];
                }
                try st_entries.append(a, .{
                    .name = try nm(a, &owned_str, "layers.{d}.feed_forward.shared_up_proj", .{li}),
                    .dtype = "BF16",
                    .shape = .{ up_bad_rows, S },
                    .rank = 2,
                    .bytes = up_raw,
                });

                const dn_raw = try a.alloc(u8, S * H * 2);
                try owned_u8.append(a, dn_raw);
                const dn_dst: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dn_raw));
                for (0..S) |r| {
                    for (0..H) |c| dn_dst[r * H + c] = dn_rm[c * S + r];
                }
                try st_entries.append(a, .{
                    .name = try nm(a, &owned_str, "layers.{d}.feed_forward.shared_down_proj", .{li}),
                    .dtype = "BF16",
                    .shape = .{ S, H },
                    .rank = 2,
                    .bytes = dn_raw,
                });
            }

            // Build moe_L{li:02}.tffp5 with E=4 2-proj experts
            var moe_specs: [E * 2]Tfp5Spec = undefined;
            for (0..E) |e| {
                const ew_u = try a.alloc(u32, moe_words_len);
                try owned_u32.append(a, ew_u);
                for (ew_u) |*w| w.* = rand.int(u32);
                const es_u = try a.alloc(u16, 1);
                try owned_u16.append(a, es_u);
                es_u[0] = @bitCast(@as(f16, 0.08));

                const ew_d = try a.alloc(u32, moe_words_len);
                try owned_u32.append(a, ew_d);
                for (ew_d) |*w| w.* = rand.int(u32);
                const es_d = try a.alloc(u16, 1);
                try owned_u16.append(a, es_d);
                es_d[0] = @bitCast(@as(f16, 0.08));

                moe_specs[e * 2 + 0] = .{
                    .name = try nm(a, &owned_str, "e{d:0>3}.up", .{e}),
                    .R = Im,
                    .C = H,
                    .rate_x2 = 6,
                    .words = ew_u,
                    .scales = es_u,
                };
                moe_specs[e * 2 + 1] = .{
                    .name = try nm(a, &owned_str, "e{d:0>3}.down", .{e}),
                    .R = H,
                    .C = Im,
                    .rate_x2 = 6,
                    .words = ew_d,
                    .scales = es_d,
                };
            }
            const moe_name = try std.fmt.allocPrint(a, "moe_L{d:0>2}.tffp5", .{li});
            defer a.free(moe_name);
            try writeTfp5Shard(a, io, dir, moe_name, &moe_specs);
        }
    }

    _ = top_k;
    if (dense_specs.items.len > 0) {
        try writeTfp5Shard(a, io, dir, "shared.tffp5", dense_specs.items);
    }

    try writeSafetensors(a, io, dir, "model.safetensors", st_entries.items);
}

test "Ergo TFQ5 shared experts load without BF16 tensors and match BF16-dequantized shared reference" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const dir_tfq5 = try std.fmt.allocPrint(a, "{s}/ergo_tfq5_sh", .{root});
    defer a.free(dir_tfq5);
    const dir_bf16 = try std.fmt.allocPrint(a, "{s}/ergo_bf16_sh", .{root});
    defer a.free(dir_bf16);
    const dir_bad = try std.fmt.allocPrint(a, "{s}/ergo_bad_sh", .{root});
    defer a.free(dir_bad);

    try buildSyntheticErgoDir(a, io, tmp.dir, "ergo_tfq5_sh", .{ .shared_in_tfq5 = true });
    try buildSyntheticErgoDir(a, io, tmp.dir, "ergo_bf16_sh", .{ .shared_in_tfq5 = false });
    try buildSyntheticErgoDir(a, io, tmp.dir, "ergo_bad_sh", .{ .shared_in_tfq5 = false, .bad_shared_shape = true });

    // 1. Malformed BF16 shared expert shape must be refused cleanly
    try std.testing.expectError(
        error.InvalidShape,
        model_mod.Model.init(a, &ctx, dir_bad, .{ .max_context = 64, .max_rows = 16 }),
    );

    // 2. Load both TFQ5-shared and BF16-dequantized-shared models and compare logits + greedy picks
    var m_tfq5 = try model_mod.Model.init(a, &ctx, dir_tfq5, .{ .max_context = 64, .max_rows = 16 });
    defer m_tfq5.deinit();
    var m_bf16 = try model_mod.Model.init(a, &ctx, dir_bf16, .{ .max_context = 64, .max_rows = 16 });
    defer m_bf16.deinit();

    const prompt = [_]u32{ 2, 11, 27, 43, 59 };
    const t_tfq5 = try m_tfq5.prefill(&prompt, 16);
    const t_bf16 = try m_bf16.prefill(&prompt, 16);
    try std.testing.expectEqual(t_bf16, t_tfq5);

    // Cosine similarity across full 256-entry vocab logits > 0.9999
    var dot: f64 = 0.0;
    var n1: f64 = 0.0;
    var n2: f64 = 0.0;
    for (0..256) |v| {
        const l1: f64 = m_tfq5.readLogit(v);
        const l2: f64 = m_bf16.readLogit(v);
        dot += l1 * l2;
        n1 += l1 * l1;
        n2 += l2 * l2;
    }
    const cos = dot / (@sqrt(n1) * @sqrt(n2));
    try std.testing.expect(cos > 0.9999);

    // 4 greedy decode steps match token-for-token
    var cur = t_tfq5;
    for (0..4) |_| {
        const nt1 = try m_tfq5.step(cur);
        const nt2 = try m_bf16.step(cur);
        try std.testing.expectEqual(nt2, nt1);
        cur = nt1;
    }
}

test "Ergo 9-row verifyChain matches 9 sequential 1-row steps bit-for-bit across sliding-window wrap and partial commitKeep" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const dir_path = try std.fmt.allocPrint(a, "{s}/ergo_verify9", .{root});
    defer a.free(dir_path);
    try buildSyntheticErgoDir(a, io, tmp.dir, "ergo_verify9", .{ .shared_in_tfq5 = true });

    var m_step = try model_mod.Model.init(a, &ctx, dir_path, .{ .max_context = 64, .max_rows = 16 });
    defer m_step.deinit();
    var m_ver = try model_mod.Model.init(a, &ctx, dir_path, .{ .max_context = 64, .max_rows = 16 });
    defer m_ver.deinit();

    // Prefill 20 tokens (window = 8, ring_size = 24), so 9-row verify at pos 20..28 wraps modulo 24 cleanly!
    const prefix = [_]u32{ 2, 7, 13, 29, 41, 53, 3, 19, 31, 43, 59, 67, 73, 79, 89, 103, 107, 109, 113, 127 };
    const p1 = try m_step.prefill(&prefix, 16);
    const p2 = try m_ver.prefill(&prefix, 16);
    try std.testing.expectEqual(p1, p2);

    const chain = [_]u32{ p1, 17, 23, 31, 37, 47, 61, 71, 79 };
    var ref_picks: [9]u32 = undefined;
    var ref_logits: [9][256]u16 = undefined;
    for (0..9) |r| {
        ref_picks[r] = try m_step.step(chain[r]);
        @memcpy(&ref_logits[r], m_step.logits_buf.slice(u16, 256));
    }

    const got_picks = try m_ver.verifyChain(&chain);
    const got_logits = m_ver.logits_buf.slice(u16, 9 * 256);
    for (0..9) |r| {
        try std.testing.expectEqual(ref_picks[r], got_picks[r]);
        for (0..256) |v| {
            try std.testing.expectEqual(ref_logits[r][v], got_logits[r * 256 + v]);
        }
    }
    // Partial acceptance: keep first 3 of 8 rows, then verify next 3 single steps match fresh unrolled model bit-for-bit
    try m_ver.commitKeep(&.{ 0, 1, 2 });
    try std.testing.expectEqual(@as(u32, 23), m_ver.pos);

    var m_clean = try model_mod.Model.init(a, &ctx, dir_path, .{ .max_context = 64, .max_rows = 16 });
    defer m_clean.deinit();
    _ = try m_clean.prefill(&prefix, 16);
    for (0..3) |r| _ = try m_clean.step(chain[r]);
    try std.testing.expectEqual(@as(u32, 23), m_clean.pos);

    const cont = [_]u32{ 83, 97, 101 };
    for (cont) |tok| {
        const t_clean = try m_clean.step(tok);
        const t_ver = try m_ver.step(tok);
        try std.testing.expectEqual(t_clean, t_ver);
        const lc = m_clean.logits_buf.slice(u16, 256);
        const lv = m_ver.logits_buf.slice(u16, 256);
        try std.testing.expectEqualSlices(u16, lc, lv);
    }
}
