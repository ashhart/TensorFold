//! tf-xpu-vision-run: Inkling 2's image tower on the card against the HF rows.
const std = @import("std");
const xpu = @import("xpu");
const images = @import("xpu_contract_images");
const ink = @import("inkling2_vision_run");
const Xv = ink.plan.vision;
const host = ink.host;
const shim = @import("contract_inkling2_dev.zig");

const V = Xv.Vision(shim);
const Ptr = Xv.Ptr;
const Io = std.Io;
const Buf = xpu.DeviceBuffer;

fn readAll(io: Io, a: std.mem.Allocator, path: []const u8) ![]u8 {
    return Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 31));
}

/// The data of an .npy file and its shape.
fn npy(bytes: []const u8, shape: ?*[4]usize) []const u8 {
    const hl = std.mem.readInt(u16, bytes[8..10], .little);
    const head = bytes[10 .. 10 + hl];
    if (shape) |sh| {
        sh.* = @splat(1);
        const at = std.mem.indexOf(u8, head, "'shape': (").? + 10;
        const end = std.mem.indexOfScalarPos(u8, head, at, ')').?;
        var it = std.mem.tokenizeAny(u8, head[at..end], ", ");
        var r: usize = 0;
        while (it.next()) |t| : (r += 1) sh[r] = try_int(t);
    }
    return bytes[10 + hl ..];
}

fn try_int(t: []const u8) usize {
    return std.fmt.parseInt(usize, t, 10) catch 1;
}

const Safe = struct {
    bytes: []u8,
    header: std.json.Parsed(std.json.Value),
    base: usize,

    fn open(io: Io, a: std.mem.Allocator, path: []const u8) !Safe {
        const bytes = try readAll(io, a, path);
        const n = std.mem.readInt(u64, bytes[0..8], .little);
        return .{ .bytes = bytes, .header = try std.json.parseFromSlice(std.json.Value, a, bytes[8 .. 8 + n], .{}), .base = 8 + n };
    }

    fn get(s: *const Safe, name: []const u8, count: usize) ![]const u8 {
        const e = s.header.value.object.get(name) orelse {
            std.debug.print("no tensor {s}\n", .{name});
            return error.NoTensor;
        };
        const off = e.object.get("data_offsets").?.array.items;
        const lo: usize = @intCast(off[0].integer);
        const hi: usize = @intCast(off[1].integer);
        if (hi - lo != count * 2) {
            std.debug.print("tensor {s}: {d} bytes, wanted {d}\n", .{ name, hi - lo, count * 2 });
            return error.TensorShape;
        }
        return s.bytes[s.base + lo ..][0 .. hi - lo];
    }
};

const Layer = struct { ln1_w: Ptr, ln1_b: Ptr, ln2_w: Ptr, ln2_b: Ptr, ls1: Ptr, ls2: Ptr, w: [4]Ptr, b: [4]Ptr, fc1_w: Ptr, fc1_b: Ptr, fc2_w: Ptr, fc2_b: Ptr };

const Mem = struct {
    ctx: *const xpu.Context,
    s: xpu.Stream,
    a: std.mem.Allocator,
    bufs: std.ArrayList(Buf) = .empty,

    fn alloc(m: *Mem, n: usize) !Buf {
        var b = try Buf.alloc(m.ctx, @max(n, 256));
        errdefer b.free();
        try m.bufs.append(m.a, b);
        return b;
    }

    fn up(m: *Mem, bytes: []const u8) !Ptr {
        const b = try m.alloc(bytes.len);
        try b.upload(m.s, 0, bytes);
        return b.ptr;
    }

    fn freeAll(m: *Mem) void {
        for (m.bufs.items) |*b| b.free();
        m.bufs.clearRetainingCapacity();
    }
};

/// A picture's rows against the HF dump (fp32 holding bf16 values): how many differ, the worst and the top differences.
fn compare(out: *Io.Writer, name: []const u8, got: []const u16, ref: []const u8, detail: bool) !usize {
    var differ: usize = 0;
    var worst: f64 = 0;
    var worst_at: usize = 0;
    const Top = struct { i: usize, d: f64 };
    var top: [3]Top = @splat(.{ .i = 0, .d = 0 });
    for (got, 0..) |gv, i| {
        const r: f32 = @bitCast(std.mem.readInt(u32, ref[4 * i ..][0..4], .little));
        const x: f32 = @bitCast(@as(u32, gv) << 16);
        if (@as(u32, gv) << 16 == @as(u32, @bitCast(r))) continue;
        differ += 1;
        const d: f64 = @abs(@as(f64, x) - @as(f64, r));
        if (d > worst) {
            worst = d;
            worst_at = i;
        }
        var cand: Top = .{ .i = i, .d = d };
        for (&top) |*t| if (cand.d > t.d) std.mem.swap(Top, t, &cand);
    }
    try out.print("  {s}: {d} of {d} differ", .{ name, differ, got.len });
    if (differ > 0) {
        const wr: f32 = @bitCast(std.mem.readInt(u32, ref[4 * worst_at ..][0..4], .little));
        try out.print(", max |diff| {e} at {d} (got {e}, hf {e})", .{ worst, worst_at, @as(f32, @bitCast(@as(u32, got[worst_at]) << 16)), wr });
        if (detail) for (top) |t| if (t.d > 0) try out.print("; top {d}: {e}", .{ t.i, t.d });
    }
    try out.print("\n", .{});
    return differ;
}

fn refRows(io: Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]const u8 {
    return npy(try readAll(io, a, try std.fmt.allocPrint(a, "{s}/{s}.npy", .{ dir, name })), null);
}

fn loadBits(io: Io, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]u16 {
    const rows = npy(try readAll(io, a, try std.fmt.allocPrint(a, "{s}/{s}.npy", .{ dir, name })), null);
    const o = try a.alloc(u16, rows.len / 4);
    for (o, 0..) |*x, i| x.* = @intCast(std.mem.readInt(u32, rows[4 * i ..][0..4], .little) >> 16);
    return o;
}

/// Bits a device output holds against the reference's: elements apart.
fn stepDiff(out: *Io.Writer, tag: []const u8, op: []const u8, got: []const u16, ref: []const u16) !void {
    var apart: usize = 0;
    var over: usize = 0;
    var worst: f64 = 0;
    var worst_ulp: f64 = 0;
    for (got, ref) |g, r| {
        if (g == r) continue;
        apart += 1;
        const x: f64 = @as(f32, @bitCast(@as(u32, g) << 16));
        const y: f64 = @as(f32, @bitCast(@as(u32, r) << 16));
        const d = @abs(x - y);
        const big: u32 = @max(@as(u32, r) & 0x7fff, @as(u32, g) & 0x7fff);
        const e: f64 = @floatFromInt(@as(i32, @intCast(big >> 7)) - 127 - 7);
        const ulp = d / std.math.pow(f64, 2, @max(e, -133));
        if (ulp > 1.0001) over += 1;
        if (d > worst) worst = d;
        if (ulp > worst_ulp) worst_ulp = ulp;
    }
    try out.print("{s} {s}: {d} of {d} apart, {d} over one step, max |diff| {e} ({d:.1} steps)\n", .{ tag, op, apart, got.len, over, worst, worst_ulp });
}

/// The exact (float64) rows of a bias Linear on bf16 inputs.
fn exactLinear(a: std.mem.Allocator, x: []const u16, w: []const u8, b: []const u8, rows: usize, n: usize, kk: usize) ![]u16 {
    const o = try a.alloc(u16, rows * n);
    const f = struct {
        fn at(bytes: []const u8, i: usize) f64 {
            return @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16));
        }
    }.at;
    for (0..rows) |r| for (0..n) |c| {
        var acc: f64 = f(b, c);
        for (0..kk) |j| acc += @as(f64, @as(f32, @bitCast(@as(u32, x[r * kk + j]) << 16))) * f(w, c * kk + j);
        const v: f32 = @floatCast(acc);
        var u: u32 = @bitCast(v);
        u += 0x7fff + ((u >> 16) & 1);
        o[r * n + c] = @intCast(u >> 16);
    };
    return o;
}

pub fn main(init: std.process.Init) !u8 {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var rest = args[1..];
    var ordinal: ?u32 = null;
    if (rest.len >= 2 and std.mem.eql(u8, rest[0], "--device")) {
        ordinal = try std.fmt.parseInt(u32, rest[1], 10);
        rest = rest[2..];
    }
    if (rest.len < 2) {
        std.debug.print("usage: tf-xpu-vision-run [--device N] REFDIR PICTURE...\n", .{});
        return 2;
    }
    var ops_mode = false;
    if (std.mem.eql(u8, rest[0], "--ops")) {
        ops_mode = true;
        rest = rest[1..];
    }
    const ref_dir = rest[0];
    var out_buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &out_buf);
    const out = &stdout.interface;
    defer out.flush() catch {};

    var drv = try xpu.Driver.open();
    var ctx = try xpu.Context.init(&drv, ordinal);
    const s = try xpu.Stream.init(&ctx);
    var mem: Mem = .{ .ctx = &ctx, .s = s, .a = a };
    defer mem.freeAll();

    const mf = try std.json.parseFromSlice(std.json.Value, a, try readAll(io, a, try std.fmt.allocPrint(a, "{s}/manifest.json", .{ref_dir})), .{});
    const vc = mf.value.object.get("vision_config").?.object;
    const geti = struct {
        fn f(o: std.json.ObjectMap, k: []const u8) u32 {
            return @intCast(o.get(k).?.integer);
        }
    }.f;
    const cfg: Xv.Cfg = .{
        .hidden = geti(vc, "hidden_size"),
        .layers = geti(vc, "num_hidden_layers"),
        .heads = geti(vc, "num_attention_heads"),
        .patch = geti(vc, "patch_size"),
        .merge = geti(vc, "spatial_merge_size"),
        .grid = geti(vc, "posemb_grid_size"),
        .mlp_ratio = @intFromFloat(vc.get("mlp_ratio").?.float),
        .proj_hidden = geti(vc, "projection_hidden_dim"),
        .text_hidden = geti(vc, "text_hidden_size"),
        .eps = @floatCast(vc.get("layer_norm_eps").?.float),
    };
    const g = try Xv.Geometry.fromConfig(cfg, 3 * cfg.patch * cfg.patch);
    const sf = try Safe.open(io, a, try std.fmt.allocPrint(a, "{s}/vision.safetensors", .{ref_dir}));
    const H = g.hidden;
    const hd = g.headDim();
    var k = try V.Kernels.load(&ctx, &images.inkling2_vision);
    defer k.unload();

    // weights, once
    const pre = "model.visual.backbone.";
    const patch_w = try mem.up(try sf.get(pre ++ "embeddings.patch_embedding.weight", H * g.patch_width));
    const table = try mem.up(try sf.get(pre ++ "embeddings.position_embedding", cfg.grid * cfg.grid * H));
    const cls = try mem.up(try sf.get(pre ++ "embeddings.class_embedding", H));
    const cls_pos = try mem.up(try sf.get(pre ++ "embeddings.cls_position_embedding", H));
    const pre_w = try mem.up(try sf.get(pre ++ "ln_pre.weight", H));
    const pre_b = try mem.up(try sf.get(pre ++ "ln_pre.bias", H));
    const mm = g.merge * g.merge;
    const proj_in = try mem.up(try sf.get("model.visual.proj_in.weight", g.proj_hidden * mm * H));
    const proj_out = try mem.up(try sf.get("model.visual.proj_out.weight", g.text_hidden * g.proj_hidden));
    const layers = try a.alloc(Layer, g.layers);
    for (layers, 0..) |*l, i| {
        var nb: [160]u8 = undefined;
        const n = struct {
            fn f(buf: *[160]u8, li: usize, comptime rel: []const u8) []const u8 {
                return std.fmt.bufPrint(buf, pre ++ "layers.{d}." ++ rel, .{li}) catch unreachable;
            }
        }.f;
        l.ln1_w = try mem.up(try sf.get(n(&nb, i, "ln_1.weight"), H));
        l.ln1_b = try mem.up(try sf.get(n(&nb, i, "ln_1.bias"), H));
        l.ln2_w = try mem.up(try sf.get(n(&nb, i, "ln_2.weight"), H));
        l.ln2_b = try mem.up(try sf.get(n(&nb, i, "ln_2.bias"), H));
        l.ls1 = try mem.up(try sf.get(n(&nb, i, "ls_1.gamma"), H));
        l.ls2 = try mem.up(try sf.get(n(&nb, i, "ls_2.gamma"), H));
        inline for (.{ "q", "k", "v", "out" }, 0..) |w, j| {
            l.w[j] = try mem.up(try sf.get(n(&nb, i, "self_attn." ++ w ++ "_proj.weight"), H * H));
            l.b[j] = try mem.up(try sf.get(n(&nb, i, "self_attn." ++ w ++ "_proj.bias"), H));
        }
        l.fc1_w = try mem.up(try sf.get(n(&nb, i, "mlp.c_fc.weight"), g.ff * H));
        l.fc1_b = try mem.up(try sf.get(n(&nb, i, "mlp.c_fc.bias"), g.ff));
        l.fc2_w = try mem.up(try sf.get(n(&nb, i, "mlp.c_proj.weight"), H * g.ff));
        l.fc2_b = try mem.up(try sf.get(n(&nb, i, "mlp.c_proj.bias"), H));
    }
    const weight_bufs = mem.bufs.items.len;
    var bad: usize = 0;

    for (rest[1..]) |pic| {
        const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ ref_dir, pic });
        var sh: [4]usize = undefined;
        const rgb = npy(try readAll(io, a, try std.fmt.allocPrint(a, "{s}/rgb.npy", .{dir})), &sh);
        const pixels = try host.vision_image.patchify(a, rgb, sh[1], sh[0]);
        const gh: u32 = @intCast((sh[0] + 39) / 40);
        const gw: u32 = @intCast((sh[1] + 39) / 40);
        const tokens: u32 = gh * gw;
        const P: u32 = tokens * g.merge * g.merge;
        const S = P + 1;
        try out.print("{s}: {d}x{d} pixels, {d} tokens, {d} sequence rows\n", .{ pic, sh[1], sh[0], tokens, S });

        // the host's patch rows against the HF processor's pixel_values (a token's 40 x 40 x 3 square)
        var hs: [4]usize = undefined;
        const hf_pix = npy(try readAll(io, a, try std.fmt.allocPrint(a, "{s}/pixel_values.npy", .{dir})), &hs);
        var pdiff: usize = 0;
        for (0..tokens) |tk| for (0..4) |q| for (0..20) |py| for (0..20) |px| for (0..3) |c| {
            const mine = pixels[(tk * 4 + q) * 1200 + (py * 20 + px) * 3 + c];
            const y = (q / 2) * 20 + py;
            const x = (q % 2) * 20 + px;
            const theirs: f32 = @bitCast(std.mem.readInt(u32, hf_pix[4 * (((tk * 40 + y) * 40 + x) * 3 + c) ..][0..4], .little));
            if (@as(u32, @bitCast(mine)) != @as(u32, @bitCast(theirs))) pdiff += 1;
        };
        try out.print("  pixels: {d} of {d} values differ from the HF processor's\n", .{ pdiff, pixels.len });
        bad += pdiff;

        const taps = try a.alloc(u32, P * 4);
        const wts = try a.alloc(f32, P * 4);
        const cs1 = try a.alloc(f32, S * hd);
        const sn1 = try a.alloc(f32, S * hd);
        host.vision_tables.fill(gh, gw, hd, taps, wts, cs1, sn1);

        const px_f = try mem.up(std.mem.sliceAsBytes(pixels));
        const px_b = try mem.alloc(P * g.patch_width * 2);
        const pe = try mem.alloc(P * H * 2);
        var res = try mem.alloc(S * H * 2);
        var nrm = try mem.alloc(S * H * 2);
        const acc = try mem.alloc(@as(usize, S) * @max(3 * H, g.ff) * 4);
        const q = try mem.alloc(g.heads * S * hd * 2);
        const kk = try mem.alloc(g.heads * S * hd * 2);
        const v = try mem.alloc(g.heads * S * hd * 2);
        const att = try mem.alloc(S * H * 2);
        const mid = try mem.alloc(S * g.ff * 2);
        const qc = try g.queryChunk(S);
        const scores = try mem.alloc(@as(usize, g.heads) * qc * S * 2);
        const p1 = try mem.alloc(tokens * g.proj_hidden * 2);
        const proj = try mem.alloc(tokens * g.text_hidden * 2);
        const d_taps = try mem.up(std.mem.sliceAsBytes(taps));
        const d_wts = try mem.up(std.mem.sliceAsBytes(wts));
        const d_cs = try mem.up(std.mem.sliceAsBytes(cs1));
        const d_sn = try mem.up(std.mem.sliceAsBytes(sn1));
        const hb = try a.alloc(u16, @as(usize, S) * @max(H, g.ff));
        const grab = struct {
            fn f(m: *Mem, b: Buf, n: usize, dst: []u16) ![]const u16 {
                try b.download(m.s, 0, std.mem.sliceAsBytes(dst[0..n]));
                return dst[0..n];
            }
        }.f;

        if (ops_mode) {
            const SH: usize = @as(usize, S) * H;
            const ff: usize = @as(usize, S) * g.ff;
            const bits = try a.alloc(u16, @max(SH * 3, ff));
            const odir = try std.fmt.allocPrint(a, "{s}/ops", .{dir});
            _ = odir;
            for (layers, 0..) |l, li| {
                var tb: [8]u8 = undefined;
                const tag = try std.fmt.bufPrint(&tb, "L{d:0>2}", .{li + 1});
                const nm = struct {
                    fn f(al: std.mem.Allocator, t: []const u8, o: []const u8) ![]const u8 {
                        return std.fmt.allocPrint(al, "ops/{s}_{s}", .{ t, o });
                    }
                }.f;
                const x_in = try loadBits(io, a, dir, try nm(a, tag, "in"));
                const hf_ln1 = try loadBits(io, a, dir, try nm(a, tag, "ln1"));
                const hf_q = try loadBits(io, a, dir, try nm(a, tag, "q"));
                const hf_k = try loadBits(io, a, dir, try nm(a, tag, "k"));
                const hf_v = try loadBits(io, a, dir, try nm(a, tag, "v"));
                const hf_att = try loadBits(io, a, dir, try nm(a, tag, "att"));
                const hf_h1 = try loadBits(io, a, dir, try nm(a, tag, "h1"));
                const hf_ln2 = try loadBits(io, a, dir, try nm(a, tag, "ln2"));
                const hf_act = try loadBits(io, a, dir, try nm(a, tag, "act"));
                var sbuf: [16]u8 = undefined;
                const hf_out = try loadBits(io, a, dir, try std.fmt.bufPrint(&sbuf, "stage_{d:0>2}", .{li + 1}));
                const nh = g.heads;
                // HF q and k are [rows][heads][dim]; the card's are [heads][rows][dim]
                const hm = try a.alloc(u16, SH);
                const toHead = struct {
                    fn f(src: []const u16, dst: []u16, rows: usize, heads: usize, dim: usize) void {
                        for (0..rows) |r| for (0..heads) |h| @memcpy(dst[(h * rows + r) * dim ..][0..dim], src[(r * heads + h) * dim ..][0..dim]);
                    }
                }.f;
                const upBits = struct {
                    fn f(m: *Mem, b: Buf, x: []const u16) !void {
                        try b.upload(m.s, 0, std.mem.sliceAsBytes(x));
                    }
                }.f;
                // ln1 on HF's layer input
                try upBits(&mem, res, x_in);
                try V.layerNorm(&k, s, res.ptr, l.ln1_w, l.ln1_b, nrm.ptr, S, H, g.eps);
                try stepDiff(out, tag, "ln1", try grab(&mem, nrm, SH, hb), hf_ln1);
                // q, k (rotated) and v from HF's ln1 rows
                try upBits(&mem, nrm, hf_ln1);
                for (0..3) |wi| try V.gemm(&k, s, nrm.ptr, l.w[wi], Xv.at(acc.ptr, wi * H * 4), S, H, H, H, 3 * H, false);
                try V.qkv(&k, s, acc.ptr, .{ l.b[0], l.b[1], l.b[2] }, d_cs, d_sn, .{ q.ptr, kk.ptr, v.ptr }, S, S, 0, g);
                toHead(hf_q, hm, S, nh, hd);
                try stepDiff(out, tag, "q(rope)", try grab(&mem, q, SH, hb), hm);
                toHead(hf_k, hm, S, nh, hd);
                try stepDiff(out, tag, "k(rope)", try grab(&mem, kk, SH, hb), hm);
                toHead(hf_v, hm, S, nh, hd);
                const dev_v = try grab(&mem, v, SH, hb);
                try stepDiff(out, tag, "v", dev_v, hm);
                var wn: [96]u8 = undefined;
                var bn: [96]u8 = undefined;
                const ex_v = try exactLinear(a, hf_ln1, try sf.get(try std.fmt.bufPrint(&wn, pre ++ "layers.{d}.self_attn.v_proj.weight", .{li}), H * H), try sf.get(try std.fmt.bufPrint(&bn, pre ++ "layers.{d}.self_attn.v_proj.bias", .{li}), H), S, H, H);
                toHead(ex_v, hm, S, nh, hd);
                try stepDiff(out, tag, "v: device against exact float64", dev_v, hm);
                try stepDiff(out, tag, "v: HF against exact float64", hf_v, ex_v);
                // attention on HF's rotated q, k and v
                toHead(hf_q, hm, S, nh, hd);
                try upBits(&mem, q, hm);
                toHead(hf_k, hm, S, nh, hd);
                try upBits(&mem, kk, hm);
                toHead(hf_v, hm, S, nh, hd);
                try upBits(&mem, v, hm);
                var q0: u32 = 0;
                while (q0 < S) : (q0 += qc) try V.attend(&k, s, q.ptr, kk.ptr, v.ptr, scores.ptr, att.ptr, S, @min(qc, S - q0), q0, g);
                try stepDiff(out, tag, "attention", try grab(&mem, att, SH, hb), hf_att);
                // out projection and the first residual from HF's attention rows and layer input
                try upBits(&mem, att, hf_att);
                try upBits(&mem, res, x_in);
                try V.gemm(&k, s, att.ptr, l.w[3], acc.ptr, S, H, H, H, H, false);
                try V.residual(&k, s, acc.ptr, l.b[3], l.ls1, res.ptr, S, H);
                try stepDiff(out, tag, "out_proj+residual", try grab(&mem, res, SH, hb), hf_h1);
                try upBits(&mem, res, hf_h1);
                try V.layerNorm(&k, s, res.ptr, l.ln2_w, l.ln2_b, nrm.ptr, S, H, g.eps);
                try stepDiff(out, tag, "ln2", try grab(&mem, nrm, SH, hb), hf_ln2);
                try upBits(&mem, nrm, hf_ln2);
                try V.gemm(&k, s, nrm.ptr, l.fc1_w, acc.ptr, S, g.ff, H, H, g.ff, false);
                try V.biasGelu(&k, s, acc.ptr, l.fc1_b, mid.ptr, S, g.ff);
                const dev_act = try grab(&mem, mid, ff, hb);
                try stepDiff(out, tag, "fc1+gelu", dev_act, hf_act);
                if (li + 1 == layers.len) try Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/ops/{s}_dev_act.bf16", .{ dir, tag }), .data = std.mem.sliceAsBytes(dev_act) });
                try upBits(&mem, mid, hf_act);
                try V.gemm(&k, s, mid.ptr, l.fc2_w, acc.ptr, S, H, g.ff, g.ff, H, false);
                try V.residual(&k, s, acc.ptr, l.fc2_b, l.ls2, res.ptr, S, H);
                try stepDiff(out, tag, "fc2+residual", try grab(&mem, res, SH, hb), hf_out);
                _ = bits;
            }
            try out.flush();
            while (mem.bufs.items.len > weight_bufs) {
                var b = mem.bufs.pop().?;
                b.free();
            }
            continue;
        }
        try V.pack(&k, s, px_f, px_b.ptr, P * g.patch_width);
        try V.gemm(&k, s, px_b.ptr, patch_w, pe.ptr, P, H, g.patch_width, g.patch_width, H, true);
        try V.embed(&k, s, pe.ptr, table, d_taps, d_wts, cls, cls_pos, res.ptr, P, H);
        bad += try compare(out, "embed", try grab(&mem, res, S * H, hb), try refRows(io, a, dir, "embed"), false);
        try V.layerNorm(&k, s, res.ptr, pre_w, pre_b, nrm.ptr, S, H, g.eps);
        std.mem.swap(Buf, &res, &nrm);
        bad += try compare(out, "stage 00 (ln_pre)", try grab(&mem, res, S * H, hb), try refRows(io, a, dir, "stage_00"), false);
        for (layers, 0..) |l, li| {
            try V.layerNorm(&k, s, res.ptr, l.ln1_w, l.ln1_b, nrm.ptr, S, H, g.eps);
            for (0..3) |wi| try V.gemm(&k, s, nrm.ptr, l.w[wi], Xv.at(acc.ptr, wi * H * 4), S, H, H, H, 3 * H, false);
            try V.qkv(&k, s, acc.ptr, .{ l.b[0], l.b[1], l.b[2] }, d_cs, d_sn, .{ q.ptr, kk.ptr, v.ptr }, S, S, 0, g);
            var q0: u32 = 0;
            while (q0 < S) : (q0 += qc) try V.attend(&k, s, q.ptr, kk.ptr, v.ptr, scores.ptr, att.ptr, S, @min(qc, S - q0), q0, g);
            try V.gemm(&k, s, att.ptr, l.w[3], acc.ptr, S, H, H, H, H, false);
            try V.residual(&k, s, acc.ptr, l.b[3], l.ls1, res.ptr, S, H);
            try V.layerNorm(&k, s, res.ptr, l.ln2_w, l.ln2_b, nrm.ptr, S, H, g.eps);
            try V.gemm(&k, s, nrm.ptr, l.fc1_w, acc.ptr, S, g.ff, H, H, g.ff, false);
            try V.biasGelu(&k, s, acc.ptr, l.fc1_b, mid.ptr, S, g.ff);
            try V.gemm(&k, s, mid.ptr, l.fc2_w, acc.ptr, S, H, g.ff, g.ff, H, false);
            try V.residual(&k, s, acc.ptr, l.fc2_b, l.ls2, res.ptr, S, H);
            var nb: [32]u8 = undefined;
            const stage = try std.fmt.bufPrint(&nb, "stage_{d:0>2}", .{li + 1});
            var lb: [48]u8 = undefined;
            const label = try std.fmt.bufPrint(&lb, "layer {d}", .{li + 1});
            bad += try compare(out, label, try grab(&mem, res, S * H, hb), try refRows(io, a, dir, stage), li + 1 == layers.len);
        }
        const merged: u32 = @intCast(mm * H);
        // the merger reads the patch rows (not the class row) as tokens of 4 patches each
        try V.gemm(&k, s, Xv.at(res.ptr, H * 2), proj_in, p1.ptr, tokens, g.proj_hidden, merged, merged, g.proj_hidden, true);
        bad += try compare(out, "merger linear_1", try grab(&mem, p1, tokens * g.proj_hidden, hb), try refRows(io, a, dir, "merger_mid_pre"), true);
        try V.geluRows(&k, s, p1.ptr, tokens * g.proj_hidden);
        bad += try compare(out, "merger gelu", try grab(&mem, p1, tokens * g.proj_hidden, hb), try refRows(io, a, dir, "merger_mid_post"), true);
        try V.gemm(&k, s, p1.ptr, proj_out, proj.ptr, tokens, g.text_hidden, g.proj_hidden, g.proj_hidden, g.text_hidden, true);
        const rows = try grab(&mem, proj, tokens * g.text_hidden, hb);
        bad += try compare(out, "projector rows", rows, try refRows(io, a, dir, "proj_out"), true);
        var sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(rows), &sha, .{});
        try out.print("  sha256 of the {d} bf16 rows: {x}\n", .{ tokens, &sha });
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fmt.allocPrint(a, "{s}/device_proj_out.bf16", .{dir}), .data = std.mem.sliceAsBytes(rows) });
        try out.flush();
        // free this picture's scratch, keep the weights
        while (mem.bufs.items.len > weight_bufs) {
            var b = mem.bufs.pop().?;
            b.free();
        }
    }
    try out.print("pixel mismatches: {d}\n", .{bad});
    return 0;
}
