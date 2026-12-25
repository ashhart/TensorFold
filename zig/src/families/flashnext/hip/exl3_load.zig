//! An EXL3 checkpoint of Flash Next onto one HIP device: trellis matrices as stored, fp16 linears, float tensors.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const model = @import("model.zig");
const weights = @import("load.zig");

const quant = core.quant;
const Tensor = core.checkpoint.Tensor;
const Projection = model.Projection;
const Allocator = std.mem.Allocator;
const Set = hip.moe_exl3.Set;
const prefix = tensors.transformers;

/// One stored trellis matrix (n, k): its words, suh and svh as the checkpoint holds them, and its width.
const Stored = struct { trellis: Tensor, suh: Tensor, svh: Tensor, halves: u8, n: usize, k: usize };

fn flat(bytes: []const u8) Tensor {
    var shape: [core.safetensors.max_rank]usize = @splat(1);
    shape[0] = bytes.len;
    return .{ .dtype = .u8, .rank = 1, .shape = shape, .bytes = bytes };
}

/// Validates and reads one mul1 trellis matrix `stem` from `ck`: whole-bit tiles, 128-wide blocks, no bias.
fn readStored(a: Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8) !Stored {
    const mul1 = try std.fmt.allocPrint(a, "{s}.mul1", .{stem});
    const mcg = try std.fmt.allocPrint(a, "{s}.mcg", .{stem});
    if (!ck.has(mul1) or ck.has(mcg)) return error.UnsupportedExl3Codebook;
    const marker = try ck.get(mul1);
    if ((marker.dtype != .i32 and marker.dtype != .u32) or marker.numel() != 1 or marker.bytes.len != 4) {
        return error.UnsupportedExl3Codebook;
    }
    if (std.mem.readInt(u32, marker.bytes[0..4], .little) != core.exl3_format.Mul1Mul) {
        return error.UnsupportedExl3Codebook;
    }
    if (ck.has(try std.fmt.allocPrint(a, "{s}.bias", .{stem}))) return error.UnsupportedExl3Bias;
    const tr = try ck.get(try std.fmt.allocPrint(a, "{s}.trellis", .{stem}));
    if (tr.dtype != .i16 or tr.rank != 3) return error.UnexpectedExl3Tensor;
    const halves = quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
    if (hip.launches.exl3.widthIndex(halves) == null) return error.UnsupportedExl3Width;
    const k = tr.shape[0] * 16;
    const n = tr.shape[1] * 16;
    if (!hip.launches.exl3.fits(1, k, n)) return error.UnexpectedExl3Tensor;
    const suh = try ck.get(try std.fmt.allocPrint(a, "{s}.suh", .{stem}));
    const svh = try ck.get(try std.fmt.allocPrint(a, "{s}.svh", .{stem}));
    if (suh.dtype != .f16 or suh.numel() != k or svh.dtype != .f16 or svh.numel() != n) return error.UnexpectedExl3Tensor;
    return .{ .trellis = tr, .suh = suh, .svh = svh, .halves = halves, .n = n, .k = k };
}

const Loader = struct {
    a: Allocator,
    ck: *core.checkpoint.Checkpoint,
    up: hip.Upload,
    /// The checkpoint stores centred norms as gamma (true) or as gamma - 1 (false).
    around_one: bool,

    fn named(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}", .{ stem, name });
    }

    fn weight(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ stem, name });
    }

    fn put(l: *const Loader, t: Tensor) !u64 {
        return (try l.up.uploader().tensor(t)).ptr;
    }

    fn stored(l: *const Loader, stem: []const u8) !Stored {
        return readStored(l.a, l.ck, stem);
    }

    /// The trellis matrix `stem` on the device.
    fn exl3(l: *const Loader, stem: []const u8) !Projection {
        const m = try l.stored(stem);
        return .{ .n = @intCast(m.n), .k = @intCast(m.k), .exl3 = .{
            .trellis = try l.put(m.trellis),
            .suh = try l.put(m.suh),
            .svh = try l.put(m.svh),
            .halves = m.halves,
        } };
    }

    /// Experts 0..count of a layer's `which` projection as one stack: one shape and width, each expert's in order.
    fn stack(l: *const Loader, layer_stem: []const u8, which: []const u8, count: usize) !Projection {
        var buf: [256]u8 = undefined;
        const first = try l.stored(try tensors.expert(&buf, layer_stem, 0, which));
        const tw = first.trellis.bytes.len;
        const words = try l.a.alloc(u8, count * tw);
        const suh = try l.a.alloc(u8, count * first.k * 2);
        const svh = try l.a.alloc(u8, count * first.n * 2);
        for (0..count) |e| {
            const m = if (e == 0) first else try l.stored(try tensors.expert(&buf, layer_stem, e, which));
            if (m.halves != first.halves or m.k != first.k or m.n != first.n) return error.UnevenExl3Experts;
            @memcpy(words[e * tw ..][0..tw], m.trellis.bytes);
            @memcpy(suh[e * first.k * 2 ..][0 .. first.k * 2], m.suh.bytes);
            @memcpy(svh[e * first.n * 2 ..][0 .. first.n * 2], m.svh.bytes);
        }
        return .{ .n = @intCast(first.n), .k = @intCast(first.k), .exl3 = .{
            .trellis = try l.put(flat(words)),
            .suh = try l.put(flat(suh)),
            .svh = try l.put(flat(svh)),
            .halves = first.halves,
            .experts = @intCast(count),
        } };
    }

    /// An fp16 matrix (n, k) as stored, with `under`'s rows stacked below it (one product for both) when given.
    fn plain(l: *const Loader, name: []const u8, under: ?[]const u8) !Projection {
        const w = try l.ck.get(name);
        if (w.dtype != .f16 or w.rank != 2) return error.UnexpectedExl3Tensor;
        var t = w;
        if (under) |u| {
            const v = try l.ck.get(u);
            if (v.dtype != .f16 or v.rank != 2 or v.shape[1] != w.shape[1]) return error.UnexpectedExl3Tensor;
            const bytes = try l.a.alloc(u8, w.bytes.len + v.bytes.len);
            @memcpy(bytes[0..w.bytes.len], w.bytes);
            @memcpy(bytes[w.bytes.len..], v.bytes);
            t.shape[0] += v.shape[0];
            t.bytes = bytes;
        }
        const handle: quant.Handle = .{ .dense = .{ .weight = try l.put(t), .dtype = .f16 } };
        return .{ .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .handle = handle };
    }

    /// A float tensor widened to fp32 values.
    fn floats(l: *const Loader, name: []const u8) ![]f32 {
        const t = try quant.convert.float32(l.a, try l.ck.get(name));
        const v = try l.a.alloc(f32, t.bytes.len / 4);
        @memcpy(std.mem.sliceAsBytes(v), t.bytes);
        return v;
    }

    /// A float tensor on the device as fp32 (a conv's taps, A_log, dt_bias, the gated norm's weight).
    fn vector(l: *const Loader, name: []const u8) !u64 {
        return l.put(flat(std.mem.sliceAsBytes(try l.floats(name))));
    }

    /// A centred RMSNorm's fp32 scale from its stored value (tensors.centred).
    fn scale(l: *const Loader, name: []const u8) !u64 {
        const v = try l.floats(name);
        for (v) |*x| x.* = tensors.centred(x.*, l.around_one);
        return l.put(flat(std.mem.sliceAsBytes(v)));
    }

    fn hc(l: *const Loader, base: []const u8, inject: bool) !model.Hc {
        const t = tensors.hc;
        return .{
            .scale = try l.scale(try l.named(base, t.norm)),
            .down = try l.plain(try l.weight(base, t.down), if (inject) try l.weight(base, t.inject) else null),
            .up = try l.plain(try l.weight(base, t.up), null),
        };
    }

    fn linear(l: *const Loader, base: []const u8) !model.Linear {
        const t = tensors.linear;
        return .{
            .qkv = try l.exl3(try l.named(base, t.qkv)),
            .z = try l.exl3(try l.named(base, t.z)),
            .a = try l.plain(try l.weight(base, t.a), null),
            .b = try l.plain(try l.weight(base, t.b), null),
            .out = try l.exl3(try l.named(base, t.out)),
            // [C, 1, taps] as stored: the same bytes as the device's (channels, taps)
            .conv = try l.vector(try l.named(base, t.conv)),
            .a_log = try l.vector(try l.named(base, t.a_log)),
            .dt_bias = try l.vector(try l.named(base, t.dt_bias)),
            .norm = try l.vector(try l.named(base, t.norm)),
        };
    }

    fn sparse(l: *const Loader, base: []const u8) !model.Sparse {
        const t = tensors.sparse;
        return .{
            .q = try l.exl3(try l.named(base, t.q)),
            .k = try l.exl3(try l.named(base, t.k)),
            .v = try l.exl3(try l.named(base, t.v)),
            .o = try l.exl3(try l.named(base, t.o)),
            .index = try l.exl3(try l.named(base, t.index)),
            .q_norm = try l.scale(try l.named(base, t.q_norm)),
            .k_norm = try l.scale(try l.named(base, t.k_norm)),
            .iq_norm = try l.scale(try l.named(base, t.iq_norm)),
            .ik_norm = try l.scale(try l.named(base, t.ik_norm)),
        };
    }

    /// The router's rows in fp32 with the shared expert's gate last, the routed stacks and the shared expert.
    fn moe(l: *const Loader, base: []const u8, c: *const config.Config) !model.Routed {
        const t = tensors.moe;
        const gate = try l.floats(try l.weight(base, t.gate));
        const shared_gate = try l.floats(try l.weight(base, t.shared_gate));
        if (gate.len != c.experts * c.hidden or shared_gate.len != c.hidden) return error.UnexpectedExl3Tensor;
        const rows = try std.mem.concat(l.a, f32, &.{ gate, shared_gate });
        const routed: Set = .{
            .gate = try l.stack(base, "gate_proj", c.experts),
            .up = try l.stack(base, "up_proj", c.experts),
            .down = try l.stack(base, "down_proj", c.experts),
        };
        const shared: Set = .{
            .gate = try l.exl3(try l.named(base, t.shared[0])),
            .up = try l.exl3(try l.named(base, t.shared[1])),
            .down = try l.exl3(try l.named(base, t.shared[2])),
        };
        if (routed.gate.n != c.expert_width or routed.down.n != c.hidden or shared.down.n != c.hidden) {
            return error.UnexpectedExl3Tensor;
        }
        return .{
            .rows32 = try l.put(flat(std.mem.sliceAsBytes(rows))),
            .top_k = c.topk,
            .rows = c.experts + 1,
            .exact = true,
            .experts = .{
                .fused = routed.gate,
                .down = routed.down,
                .count = c.experts,
                .width = c.expert_width,
                .dims = c.hidden,
                .exl3 = .{ .routed = routed, .shared = shared },
            },
        };
    }

    fn layer(l: *const Loader, base: []const u8, c: *const config.Config, kind: config.Kind) !model.Layer {
        return .{
            .ahc = try l.hc(try l.named(base, tensors.hc.attn), true),
            .mhc = try l.hc(try l.named(base, tensors.hc.mlp), true),
            .mixer = switch (kind) {
                .linear_attention => .{ .linear = try l.linear(base) },
                .sparse_attention => .{ .sparse = try l.sparse(base) },
            },
            .moe = try l.moe(base, c),
        };
    }

    fn ple(l: *const Loader, base: []const u8, index: usize) !model.Ple {
        const t = tensors.ple;
        return .{
            .layer = index,
            .kv = try l.plain(try l.weight(base, t.key), try l.weight(base, t.value)),
            .key_scale = try l.scale(try l.named(base, t.norm_key)),
            .query_scale = try l.scale(try l.named(base, t.norm_query)),
            .conv_scale = try l.scale(try l.named(base, t.norm_conv)),
            .conv = try l.vector(try l.named(base, t.conv)),
        };
    }
};

/// Whether the centred norms are stored as gamma, from every layer's attention hc norm mean (tensors.normsAroundOne).
fn aroundOne(a: Allocator, ck: *core.checkpoint.Checkpoint, layers: usize) !bool {
    const means = try a.alloc(f64, layers);
    for (means, 0..) |*m, i| {
        var buf: [128]u8 = undefined;
        const stem = try prefix.layerName(&buf, i);
        const name = try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ stem, tensors.hc.attn, tensors.hc.norm });
        const t = try quant.convert.float32(a, try ck.get(name));
        const n = t.bytes.len / 4;
        var sum: f64 = 0;
        for (0..n) |j| sum += @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[j * 4 ..][0..4], .little)));
        m.* = sum / @as(f64, @floatFromInt(n));
    }
    return tensors.normsAroundOne(means);
}

/// The whole model on one device from `ck` (EXL3 under transformers' names), with optional MTP under `mtp_root`.
pub fn load(
    gpa: Allocator,
    d: *const hip.Runtime,
    ck: *core.checkpoint.Checkpoint,
    c: *const config.Config,
    act: model.Kind,
    mtp_root: ?[]const u8,
) !weights.Weights {
    var w: weights.Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const around_one = try aroundOne(a, ck, c.layers);
    var l: Loader = .{
        .a = a,
        .ck = ck,
        .up = hip.Upload.init(d, &w.buffers, gpa),
        .around_one = around_one,
    };
    defer l.up.deinit();
    w.layers = try gpa.alloc(model.Layer, c.layers);
    var ple: ?model.Ple = null;
    // each layer read past the page cache by threads, the next while one uploads; the n-gram layer stays mapped
    var direct = core.checkpoint.direct.Layers.init(gpa, ck, try core.checkpoint.loadReaders());
    defer direct.deinit();
    for (0..c.layers) |i| {
        _ = arena.reset(.retain_capacity);
        var buf: [128]u8 = undefined;
        var at: [2][136]u8 = undefined;
        const here = try std.fmt.bufPrint(&at[0], "{s}.", .{try prefix.layerName(&buf, i)});
        const next = if (i + 1 < c.layers and !c.ple[i + 1])
            try std.fmt.bufPrint(&at[1], "{s}.", .{try prefix.layerName(&buf, i + 1)})
        else
            null;
        if (c.ple[i]) direct.mapped() else try direct.enter(here, next);
        const base = try prefix.layerName(&buf, i);
        w.layers[i] = try l.layer(base, c, try c.kind(i));
        if (c.ple[i]) ple = try l.ple(base, i);
    }
    direct.mapped();
    _ = arena.reset(.retain_capacity);
    const embed = try ck.get(try std.fmt.allocPrint(a, "{s}.weight", .{prefix.embedName()}));
    if (embed.dtype != .bf16 or embed.rank != 2 or embed.shape[0] != c.vocab or embed.shape[1] != c.hidden) {
        return error.UnexpectedExl3Tensor;
    }
    const head = try l.exl3(prefix.headName());
    if (head.n != c.vocab or head.k != c.hidden) return error.UnexpectedExl3Tensor;
    const table: quant.Handle = .{ .dense = .{ .weight = try l.put(embed), .dtype = .bf16 } };
    w.model = .{
        .dims = try model.Dims.of(c, 1),
        .act = act,
        .embed = .{ .n = @intCast(c.vocab), .k = @intCast(c.hidden), .handle = table },
        .layers = w.layers,
        .mix = try l.hc(prefix.mixerName(), false),
        .head = head,
        .ple = ple orelse return error.NoPleLayer,
    };
    if (c.mtp.layers > 0) if (mtp_root) |root| {
        _ = arena.reset(.retain_capacity);
        const nm = try weights.mtpNames(a, root);
        w.model.mtp = .{
            .e_norm = try l.scale(nm.norm_embedding),
            .h_norm = try l.scale(nm.norm_hidden),
            .fc_e = try l.exl3(nm.fc_embedding),
            .fc_h = try l.exl3(nm.fc_hidden),
            .layer = try l.layer(nm.layer0, c, c.mtp.kinds[0]),
            .mix = try l.hc(nm.mixer, false),
            .dims = w.model.dims,
            // the trellis mixes rows in 128-wide blocks: the engine reads the draft rows out of it (draft_head.zig)
            .draft = head,
        };
    };
    return w;
}

test "readStored accepts mul1 whole-bit 128-aligned tensors and refuses mul24, mcg, bias, or bad widths" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const build = struct {
        fn write(dir: std.Io.Dir, io: std.Io, alloc: Allocator, file: []const u8, magic: ?u32, extra: []const u8, last: usize) !void {
            const tr_len = 8 * 8 * last * 2;
            const su_len = 128 * 2;
            const sv_len = 128 * 2;
            var off: usize = 0;
            var hdr: std.ArrayList(u8) = .empty;
            try hdr.append(alloc, '{');
            var data: std.ArrayList(u8) = .empty;
            if (magic) |mv| {
                try hdr.print(alloc, "\"p.mul1\":{{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[{d},{d}]}},", .{ off, off + 4 });
                var mb: [4]u8 = undefined;
                std.mem.writeInt(u32, &mb, mv, .little);
                try data.appendSlice(alloc, &mb);
                off += 4;
            }
            if (extra.len > 0) {
                try hdr.print(alloc, "\"{s}\":{{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[{d},{d}]}},", .{ extra, off, off + 4 });
                try data.appendNTimes(alloc, 0, 4);
                off += 4;
            }
            try hdr.print(alloc, "\"p.trellis\":{{\"dtype\":\"I16\",\"shape\":[8,8,{d}],\"data_offsets\":[{d},{d}]}},", .{ last, off, off + tr_len });
            try data.appendNTimes(alloc, 0, tr_len);
            off += tr_len;
            try hdr.print(alloc, "\"p.suh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}},", .{ off, off + su_len });
            try data.appendNTimes(alloc, 0, su_len);
            off += su_len;
            try hdr.print(alloc, "\"p.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}}}", .{ off, off + sv_len });
            try data.appendNTimes(alloc, 0, sv_len);
            const raw = try alloc.alloc(u8, 8 + hdr.items.len + data.items.len);
            std.mem.writeInt(u64, raw[0..8], hdr.items.len, .little);
            @memcpy(raw[8..][0..hdr.items.len], hdr.items);
            @memcpy(raw[8 + hdr.items.len ..], data.items);
            try dir.writeFile(io, .{ .sub_path = file, .data = raw });
        }
    }.write;

    try build(tmp.dir, t.io, a, "good.safetensors", core.exl3_format.Mul1Mul, "", 64);
    try build(tmp.dir, t.io, a, "mul24.safetensors", core.exl3_format.Mul24Mul, "", 64);
    try build(tmp.dir, t.io, a, "mcg.safetensors", core.exl3_format.Mul1Mul, "p.mcg", 64);
    try build(tmp.dir, t.io, a, "bias.safetensors", core.exl3_format.Mul1Mul, "p.bias", 64);
    try build(tmp.dir, t.io, a, "half.safetensors", core.exl3_format.Mul1Mul, "", 72);
    const dir_path = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    const open = struct {
        fn run(alloc: Allocator, io: std.Io, dir: []const u8, file: []const u8) !Stored {
            var ck: core.checkpoint.Checkpoint = .{ .gpa = alloc, .io = io };
            defer ck.close();
            try ck.add(dir, file);
            return readStored(alloc, &ck, "p");
        }
    }.run;

    const ok = try open(a, t.io, dir_path, "good.safetensors");
    try t.expectEqual(@as(u8, 8), ok.halves);
    try t.expectEqual(@as(usize, 128), ok.k);
    try t.expectEqual(@as(usize, 128), ok.n);
    try t.expectError(error.UnsupportedExl3Codebook, open(a, t.io, dir_path, "mul24.safetensors"));
    try t.expectError(error.UnsupportedExl3Codebook, open(a, t.io, dir_path, "mcg.safetensors"));
    try t.expectError(error.UnsupportedExl3Bias, open(a, t.io, dir_path, "bias.safetensors"));
    try t.expectError(error.UnsupportedExl3Width, open(a, t.io, dir_path, "half.safetensors"));
}
