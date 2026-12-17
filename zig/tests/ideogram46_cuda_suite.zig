//! 4-prompt end-to-end suite runner for tf-ideogram46.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const id46 = @import("ideogram46");
const metrics = @import("diffusion_metrics.zig");

fn readAllocExact(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
}

pub fn cosineSimF32(a: []align(1) const f32, b: []align(1) const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-12);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const SuiteMeta = struct {
    id: []const u8,
    kind: []const u8,
    text_len: usize,
    num_ref: usize,
    ref_start: usize,
    cond_len: usize,
    num_image_tokens: usize,
    L: usize,
    grid_h: usize,
    grid_w: usize,
    height: usize,
    width: usize,
    ref_png: ?[]const u8 = null,
    t_pairs: []const [2]f32,
};

const PromptFixture = struct {
    meta: SuiteMeta,
    parsed: std.json.Parsed(SuiteMeta),
    text_ids: []align(1) const i32,
    ind: []align(1) const i32,
    pos: []align(1) const i32,
    z0: []align(1) const f32,
    raw_bytes: [4][]u8,
};

fn loadFixture(gpa: std.mem.Allocator, io: std.Io, fix_dir: []const u8, pid: []const u8) !PromptFixture {
    const pdir = try std.fs.path.join(gpa, &.{ fix_dir, pid });
    defer gpa.free(pdir);
    const meta_p = try std.fs.path.join(gpa, &.{ pdir, "meta.json" });
    defer gpa.free(meta_p);
    const ids_p = try std.fs.path.join(gpa, &.{ pdir, "text_ids.i32" });
    defer gpa.free(ids_p);
    const ind_p = try std.fs.path.join(gpa, &.{ pdir, "indicator.i32" });
    defer gpa.free(ind_p);
    const pos_p = try std.fs.path.join(gpa, &.{ pdir, "position_ids.i32" });
    defer gpa.free(pos_p);
    const z0_p = try std.fs.path.join(gpa, &.{ pdir, "z0.f32" });
    defer gpa.free(z0_p);

    const meta_b = try readAllocExact(io, gpa, meta_p);
    defer gpa.free(meta_b);
    const parsed = try std.json.parseFromSlice(SuiteMeta, gpa, meta_b, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
    const ids_b = try readAllocExact(io, gpa, ids_p);
    const ind_b = try readAllocExact(io, gpa, ind_p);
    const pos_b = try readAllocExact(io, gpa, pos_p);
    const z0_b = try readAllocExact(io, gpa, z0_p);
    return .{
        .meta = parsed.value,
        .parsed = parsed,
        .text_ids = std.mem.bytesAsSlice(i32, ids_b),
        .ind = std.mem.bytesAsSlice(i32, ind_b),
        .pos = std.mem.bytesAsSlice(i32, pos_b),
        .z0 = std.mem.bytesAsSlice(f32, z0_b),
        .raw_bytes = .{ ids_b, ind_b, pos_b, z0_b },
    };
}

fn freeFixture(gpa: std.mem.Allocator, f: *PromptFixture) void {
    for (f.raw_bytes) |b| gpa.free(b);
    f.parsed.deinit();
}

const RunItem = struct {
    id: []const u8,
    kind: []const u8,
    vae_encode_s: f64,
    text_encode_s: f64,
    hoist_prep_s: f64,
    dit_total_s: f64,
    dit_ms_step: f64,
    vae_decode_s: f64,
    e2e_s: f64,
    out_png: []u8,
};

fn runOnePrompt(
    gpa: std.mem.Allocator,
    io: std.Io,
    enc: *id46.Encoder,
    m: *id46.Model,
    vae: *id46.Vae,
    f: *const PromptFixture,
    out_png_path: []const u8,
    write_png: bool,
) !RunItem {
    const meta = f.meta;
    const t0_e2e = id46.seconds();

    var ref_lat: ?[]f32 = null;
    defer if (ref_lat) |rl| gpa.free(rl);
    var vae_enc_s: f64 = 0.0;
    if (meta.ref_png) |rp| {
        const tv0 = id46.seconds();
        const png_b = try readAllocExact(io, gpa, rp);
        defer gpa.free(png_b);
        const samples = try core.picture.png.decode(gpa, png_b);
        defer gpa.free(samples.data);
        ref_lat = try vae.encodeReference(gpa, samples.data, samples.width, samples.height, samples.channels);
        vae_enc_s = id46.seconds() - tv0;
    }

    const tt0 = id46.seconds();
    const te_ptr = try enc.encodeIdsDevice(gpa, f.text_ids);
    const txt_s = id46.seconds() - tt0;

    const th0 = id46.seconds();
    try m.prepareStatic(te_ptr, null, meta.text_len, if (ref_lat) |rl| rl else null, meta.ref_start, f.ind, f.pos, meta.cond_len, meta.L);
    const hoist_s = id46.seconds() - th0;

    const zf_got = try gpa.alloc(f32, meta.num_image_tokens * id46.config.in_channels);
    defer gpa.free(zf_got);
    const td0 = id46.seconds();
    try m.runDiffusion(f.z0, meta.t_pairs, meta.cond_len, meta.L, null, zf_got, null);
    const dit_s = id46.seconds() - td0;

    const tvd0 = id46.seconds();
    const rgb = try vae.decodeRgb(gpa, zf_got, meta.grid_h, meta.grid_w);
    defer gpa.free(rgb);
    if (write_png) {
        const png_bytes = try id46.png.encode(gpa, rgb, meta.width, meta.height);
        defer gpa.free(png_bytes);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = out_png_path, .data = png_bytes });
    }
    const vae_dec_s = id46.seconds() - tvd0;
    const e2e_s = id46.seconds() - t0_e2e;

    return .{
        .id = meta.id,
        .kind = meta.kind,
        .vae_encode_s = vae_enc_s,
        .text_encode_s = txt_s,
        .hoist_prep_s = hoist_s,
        .dit_total_s = dit_s,
        .dit_ms_step = dit_s * 1000.0 / @as(f64, @floatFromInt(meta.t_pairs.len)),
        .vae_decode_s = vae_dec_s,
        .e2e_s = e2e_s,
        .out_png = try gpa.dupe(u8, out_png_path),
    };
}

pub fn runSuite(
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    ckpt_dir: []const u8,
    fix_dir: []const u8,
    out_dir: []const u8,
    precision: id46.Precision,
) !void {
    const te_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "text_encoder" });
    defer gpa.free(te_dir);
    const tok_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "tokenizer" });
    defer gpa.free(tok_dir);
    const dit_dir = try std.fs.path.join(gpa, &.{ ckpt_dir, "transformer" });
    defer gpa.free(dit_dir);
    const vae_path = try std.fs.path.join(gpa, &.{ ckpt_dir, "vae/diffusion_pytorch_model.safetensors" });
    defer gpa.free(vae_path);

    const tl0 = id46.seconds();
    var enc = try id46.Encoder.load(gpa, io, ctx, te_dir, tok_dir);
    defer enc.deinit();
    var m = try id46.Model.load(gpa, io, ctx, dit_dir, precision);
    defer m.deinit();
    var vae = try id46.Vae.load(gpa, io, ctx, vae_path);
    defer vae.deinit();
    const load_s = id46.seconds() - tl0;
    const total_gib = @as(f64, @floatFromInt(enc.bytes + m.w.bytes + vae.bytes)) / @as(f64, 1 << 30);

    const ids = [_][]const u8{ "t2i-typo-de", "t2i-typo-en", "t2i-scene", "edit-step1" };
    var fixtures: [4]PromptFixture = undefined;
    var loaded_fx: usize = 0;
    defer for (fixtures[0..loaded_fx]) |*fx| freeFixture(gpa, fx);
    for (ids, 0..) |pid, idx| {
        fixtures[idx] = try loadFixture(gpa, io, fix_dir, pid);
        loaded_fx += 1;
    }

    // Edit Parity Gate before timed suite: verify VAE encode & Edit cond_bias match PyTorch!
    {
        const ef = fixtures[3];
        const ed_dir = try std.fs.path.join(gpa, &.{ fix_dir, "edit-step1" });
        defer gpa.free(ed_dir);
        const rl_ref_p = try std.fs.path.join(gpa, &.{ ed_dir, "ref_latents_ref.f32" });
        defer gpa.free(rl_ref_p);
        const cb_ref_p = try std.fs.path.join(gpa, &.{ ed_dir, "cond_bias_ref.bf16" });
        defer gpa.free(cb_ref_p);
        const rl_ref_b = try readAllocExact(io, gpa, rl_ref_p);
        defer gpa.free(rl_ref_b);
        const cb_ref_b = try readAllocExact(io, gpa, cb_ref_p);
        defer gpa.free(cb_ref_b);

        const png_b = try readAllocExact(io, gpa, ef.meta.ref_png.?);
        defer gpa.free(png_b);
        const samples = try core.picture.png.decode(gpa, png_b);
        defer gpa.free(samples.data);
        const rl_got = try vae.encodeReference(gpa, samples.data, samples.width, samples.height, samples.channels);
        defer gpa.free(rl_got);
        const enc_cos = try metrics.requireCosine(rl_got, std.mem.bytesAsSlice(f32, rl_ref_b), 0.999);

        const te_ptr = try enc.encodeIdsDevice(gpa, ef.text_ids);
        try m.prepareStatic(te_ptr, null, ef.meta.text_len, rl_got, ef.meta.ref_start, ef.ind, ef.pos, ef.meta.cond_len, ef.meta.L);
        const cb_got_u16 = try gpa.alloc(u16, ef.meta.L * id46.config.hidden);
        defer gpa.free(cb_got_u16);
        try cuda.memory.download(ctx.d, m.cond_bias_dev.ptr, std.mem.sliceAsBytes(cb_got_u16));
        const cb_ref_u16 = std.mem.bytesAsSlice(u16, cb_ref_b);
        const cb_got_f = try gpa.alloc(f32, cb_got_u16.len);
        defer gpa.free(cb_got_f);
        const cb_ref_f = try gpa.alloc(f32, cb_ref_u16.len);
        defer gpa.free(cb_ref_f);
        for (cb_got_u16, cb_got_f) |u, *f| f.* = bf16ToF32(u);
        for (cb_ref_u16, cb_ref_f) |u, *f| f.* = bf16ToF32(u);
        const edit_cb_cos = try metrics.requireCosine(cb_got_f, cb_ref_f, 0.999);
        std.debug.print("EDIT PARITY GATE: vae_enc_cos={d:.6} | edit_cond_bias_cos={d:.6}\n", .{ enc_cos, edit_cb_cos });
    }

    // 2-shape warmup (matching bench_ideogram.py: T2I + Edit shapes, plus fp4 autotune & cublasLt workspace setup)
    const tw0 = id46.seconds();
    const w0_p = try std.fs.path.join(gpa, &.{ out_dir, "_warmup_t2i.png" });
    defer gpa.free(w0_p);
    const w1_p = try std.fs.path.join(gpa, &.{ out_dir, "_warmup_edit.png" });
    defer gpa.free(w1_p);
    const wi0 = try runOnePrompt(gpa, io, enc, m, vae, &fixtures[0], w0_p, false);
    gpa.free(wi0.out_png);
    const wi1 = try runOnePrompt(gpa, io, enc, m, vae, &fixtures[3], w1_p, false);
    gpa.free(wi1.out_png);
    const warmup_s = id46.seconds() - tw0;
    std.debug.print("[tf-{s}] load={d:.3}s ({d:.2} GiB weights) | warmup(tune+2shapes)={d:.3}s\n", .{
        @tagName(precision), load_s, total_gib, warmup_s,
    });

    var items_list: [4]RunItem = undefined;
    var ran_items: usize = 0;
    defer for (items_list[0..ran_items]) |*it| gpa.free(it.out_png);
    for (&fixtures, 0..) |*fx, idx| {
        const fname = if (std.mem.eql(u8, fx.meta.kind, "edit"))
            try std.fmt.allocPrint(gpa, "{s}_raw.png", .{fx.meta.id})
        else
            try std.fmt.allocPrint(gpa, "{s}.png", .{fx.meta.id});
        defer gpa.free(fname);
        const out_p = try std.fs.path.join(gpa, &.{ out_dir, fname });
        defer gpa.free(out_p);
        items_list[idx] = try runOnePrompt(gpa, io, enc, m, vae, fx, out_p, true);
        ran_items += 1;
        const it = items_list[idx];
        std.debug.print("[tf-{s}] {s:<12} | e2e={d:.3}s | dit={d:.3}s ({d:.1} ms/step) | txt={d:.3}s | vae_enc={d:.3}s | hoist={d:.3}s | vae_dec={d:.3}s\n", .{
            @tagName(precision), it.id, it.e2e_s, it.dit_total_s, it.dit_ms_step, it.text_encode_s, it.vae_encode_s, it.hoist_prep_s, it.vae_decode_s,
        });
    }

    // Write tf_timings.json
    const json_p = try std.fs.path.join(gpa, &.{ out_dir, "tf_timings.json" });
    defer gpa.free(json_p);
    var out_buf: std.Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();
    const w = &out_buf.writer;
    try w.print("{{\n  \"name\": \"tf-{s}\",\n  \"precision\": \"{s}\",\n  \"load_s\": {d:.3},\n  \"weights_gib\": {d:.2},\n  \"warmup_s\": {d:.3},\n  \"items\": [\n", .{
        @tagName(precision), @tagName(precision), load_s, total_gib, warmup_s,
    });
    for (items_list, 0..) |it, idx| {
        const comma: []const u8 = if (idx + 1 < items_list.len) "," else "";
        try w.print("    {{\"id\": \"{s}\", \"kind\": \"{s}\", \"vae_encode_s\": {d:.4}, \"text_encode_s\": {d:.4}, \"hoist_prep_s\": {d:.4}, \"dit_total_s\": {d:.4}, \"dit_ms_step\": {d:.2}, \"vae_decode_s\": {d:.4}, \"e2e_s\": {d:.4}, \"out_png\": \"{s}\"}}{s}\n", .{
            it.id, it.kind, it.vae_encode_s, it.text_encode_s, it.hoist_prep_s, it.dit_total_s, it.dit_ms_step, it.vae_decode_s, it.e2e_s, it.out_png, comma,
        });
    }
    try w.writeAll("  ]\n}\n");
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = json_p, .data = out_buf.written() });
}
