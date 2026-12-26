//! A rank's weights planned from the pack's headers alone: group TP parts, routed layouts, byte totals, coverage.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const log = std.log.scoped(.dsv41);
const Config = @import("config.zig").Config;
const exl3 = @import("core").exl3_layout;
const names = @import("names.zig");
const Pack = @import("pack.zig").Pack;
const Info = @import("pack.zig").Info;
const partition = @import("partition.zig");
const testing = std.testing;
const release = @import("plan_release.zig");

/// An EXL3 group as stored and the rank's part of it.
pub const Exl3Form = struct {
    full: exl3.Group,
    part: exl3.Part,
    /// marker tensor (mul1 / mcg) whose value picks the codebook at load; null: the 3-instruction default
    marker: ?[]const u8,
};

/// The release's FP8 matrix [N][K] (E4M3, one E8M0 scale a 32x32 block) and the rank's rows and columns of it.
pub const Fp8Form = struct { weight: Info, scale: Info, n: u32, k: u32, rows: partition.Share, cols: partition.Share };

/// The release's BF16 matrix [N][K] as stored and the rank's rows and columns of it.
pub const Bf16Form = struct { weight: Info, n: u32, k: u32, rows: partition.Share, cols: partition.Share };

/// How a planned projection stores its weights.
pub const Form = union(enum) { exl3: Exl3Form, fp8_block: Fp8Form, bf16: Bf16Form };

/// One projection of the rank: its stored name, split and form.
pub const GroupPlan = struct {
    proj: names.Proj,
    prefix: []const u8,
    split: exl3.Split,
    form: Form,
    /// wo_a: the global group index this slice is
    slice: u32 = 0,

    /// The rank's bytes of this projection as stored.
    pub fn bytes(g: *const GroupPlan) u64 {
        return switch (g.form) {
            .exl3 => |f| f.part.bytes(),
            .fp8_block => |f| @as(u64, f.rows.len) * f.cols.len + @as(u64, f.rows.len / 32) * (f.cols.len / 32),
            .bf16 => |f| 2 * @as(u64, f.rows.len) * f.cols.len,
        };
    }
};

pub const NativePlan = struct {
    name: []const u8,
    info: Info,
    slice: names.Slice,
    /// bytes of the rank's slice as stored
    bytes: u64,
};

/// Routed EXL3 experts: each expert's group part, their layout on the device, and the stored prefixes.
pub const Exl3Experts = struct {
    parts: []exl3.Part,
    prefixes: [][]const u8,
    layout: exl3.Layout,
};

/// The release's routed experts [E][N][K/2] (E2M1 pairs, one E8M0 scale per 32 of K) and the rank's rows and columns.
pub const Mx4Experts = struct {
    /// the layer's experts in all
    count: u32,
    /// the expert ids this rank holds, in local slot order (all of them at expert degree 1)
    ids: partition.Share,
    n: u32,
    k: u32,
    rows: partition.Share,
    cols: partition.Share,

    /// The rank's bytes of every expert: codes, then one scale per 32 of its columns.
    pub fn bytes(x: Mx4Experts) u64 {
        const one = @as(u64, x.rows.len) * x.cols.len;
        return @as(u64, x.ids.len) * (one / 2 + one / 32);
    }
};

/// TFQ routed experts loaded from shard files directly into CUDA TFQ storage.
pub const Tfq6Experts = struct { count: u32, n: u32, k: u32 };

/// How a routed projection's experts are stored.
pub const ExpertsForm = union(enum) { exl3: Exl3Experts, mxfp4: Mx4Experts, tfq6: Tfq6Experts };

/// One routed projection of the rank.
pub const ExpertsPlan = struct {
    proj: names.ExpertProj,
    form: ExpertsForm,
};

pub const LayerPlan = struct {
    index: u32,
    prefix: []const u8,
    mode: @import("config.zig").Mode,
    groups: []GroupPlan,
    natives: []NativePlan,
    experts: [3]ExpertsPlan,
    /// experts whose gate (w1) and up (w3) widths differ: x3gm cannot fuse them, the block goes to x3pf / grouped
    gate_up_mismatch: u32,

    /// Routed trellis bytes plus the shared expert's: the quant repo's `rank_bytes`.
    pub fn expertBytes(l: *const LayerPlan) u64 {
        var n: u64 = 0;
        for (l.experts) |e| n += switch (e.form) {
            .exl3 => |x| x.layout.trellisBytes(),
            .mxfp4 => |x| x.bytes(),
            .tfq6 => 0,
        };
        for (l.groups) |*g| switch (g.proj) {
            .shared_w1, .shared_w2, .shared_w3 => n += switch (g.form) {
                .exl3 => |f| f.part.trellis.bytes(),
                else => g.bytes(),
            },
            else => {},
        };
        return n;
    }

    /// Everything the rank holds for the block as stored: trellises, suh/svh, natives.
    pub fn bytes(l: *const LayerPlan) u64 {
        var n: u64 = 0;
        for (l.groups) |*g| n += g.bytes();
        for (l.natives) |v| n += v.bytes;
        for (l.experts) |e| switch (e.form) {
            .exl3 => |x| {
                n += x.layout.trellisBytes();
                for (x.parts) |p| n += p.suh.bytes() + p.svh.bytes();
            },
            .mxfp4 => |x| n += x.bytes(),
            .tfq6 => {},
        };
        return n;
    }
};

pub const Dspark = struct {
    main_proj: GroupPlan,
    natives: []NativePlan,
    confidence: ?NativePlan,
};

pub const Plan = struct {
    arena: std.heap.ArenaAllocator,
    rank: u32,
    world: u32,
    layers: []LayerPlan,
    top: []NativePlan,
    /// null when only some blocks were planned
    head: ?GroupPlan,
    dspark: ?Dspark,
    /// stored names neither planned nor on the ignore list (the loader refuses a pack with any)
    leftovers: [][]const u8,

    pub fn deinit(p: *Plan) void {
        p.arena.deinit();
        p.* = undefined;
    }

    pub fn bytes(p: *const Plan) u64 {
        var n: u64 = if (p.head) |*h| h.bytes() else 0;
        for (p.top) |v| n += v.bytes;
        for (p.layers) |*l| n += l.bytes();
        if (p.dspark) |d| {
            n += d.main_proj.bytes();
            for (d.natives) |v| n += v.bytes;
            if (d.confidence) |c| n += c.bytes;
        }
        return n;
    }
};

pub const Options = struct {
    rank: u32,
    world: u32,
    /// plan only these blocks (single-layer runs, header dumps): no top tensors, head, DSpark or coverage; null: all
    blocks: ?[]const u32 = null,
    /// with `blocks`: also the vocabulary rows, the final norm and the head (a window's finish)
    top: bool = false,
    /// with `blocks`: only the vocabulary embedding rows (no final norm, head, or DSpark; used by front stages)
    embed_only: bool = false,
    /// with `blocks` and `top`: also DSpark's heads (main_proj, its norms, the Markov and confidence heads)
    dspark: bool = false,
    /// TF_DSV41_FLOAT_LINEAR: a backbone projection the pack keeps as a float matrix alone is a native, not a group
    float_linear: bool = false,
};

pub const Builder = struct {
    a: std.mem.Allocator,
    c: *const Config,
    pack: *const Pack,
    o: Options,
    used: std.StringHashMapUnmanaged(void) = .empty,
    buf: [256]u8 = undefined,

    pub fn mark(b: *Builder, name: []const u8) !void {
        try b.used.put(b.a, b.pack.names.getKey(name) orelse {
            if (!quiet) log.warn("pack has no tensor {s}", .{name});
            return error.MissingTensor;
        }, {});
    }

    pub fn dupe(b: *Builder, s: []const u8) ![]const u8 {
        return b.a.dupe(u8, s);
    }

    fn group(b: *Builder, proj: names.Proj, prefix: []const u8, split: exl3.Split, k: u32, n: u32) !GroupPlan {
        const g = try b.pack.group(prefix, &b.buf);
        if ((k != 0 and g.k() != k) or (n != 0 and g.n() != n)) {
            if (!quiet) log.warn("{s}: K={d} N={d}, expected K={d} N={d}", .{ prefix, g.k(), g.n(), k, n });
            return error.UnexpectedShape;
        }
        inline for (.{ "trellis", "suh", "svh" }) |part| try b.mark(try std.fmt.bufPrint(&b.buf, "{s}." ++ part, .{prefix}));
        const marker = try b.pack.marker(prefix, &b.buf);
        if (marker) |m| try b.mark(m);
        const form: Exl3Form = .{ .full = g, .part = try b.partOf(proj, g, split), .marker = if (marker) |m| try b.dupe(m) else null };
        return .{ .proj = proj, .prefix = try b.dupe(prefix), .split = split, .form = .{ .exl3 = form } };
    }

    /// The rank's part of a group: `wq_b` and `wo_b` follow the output groups, everything else whole blocks.
    fn partOf(b: *const Builder, proj: names.Proj, g: exl3.Group, split: exl3.Split) !exl3.Part {
        if (proj == .wq_b or proj == .wo_b) return partition.outputGroup(g, split, b.c.o_groups, b.o.rank, b.o.world);
        return partition.group(g, split, b.o.rank, b.o.world);
    }

    pub fn native(b: *Builder, name: []const u8, spec: names.NativeSpec) !NativePlan {
        const info = try b.pack.need(name);
        const want = spec.dims();
        var ok = spec.store.accepts(info.dtype) and info.rank == want.len;
        if (ok) for (want, info.dims()) |w, d| {
            ok = ok and w == d;
        };
        if (!ok) {
            if (!quiet) log.warn("{s}: {t} {any}, expected {t} storage of {any}", .{ name, info.dtype, info.dims(), spec.store, want });
            return error.UnexpectedTensor;
        }
        try b.mark(name);
        const bytes = switch (spec.slice) {
            .whole => info.nbytes,
            .vocab_rows => info.nbytes / info.shape[0] * (try partition.share(@intCast(info.shape[0]), b.o.rank, b.o.world)).len,
            .heads => blk: {
                const s = partition.outputShare(@intCast(info.shape[0]), b.c.o_groups, b.o.rank, b.o.world) catch return error.SplitNotEven;
                break :blk info.nbytes / info.shape[0] * s.len;
            },
        };
        return .{ .name = try b.dupe(name), .info = info, .slice = spec.slice, .bytes = bytes };
    }

    fn experts(b: *Builder, block: []const u8, index: u32, proj: names.ExpertProj) !ExpertsPlan {
        const count = b.c.expertsOf(index).count;
        const parts = try b.a.alloc(exl3.Part, count);
        const prefixes = try b.a.alloc([]const u8, count);
        const kn = proj.kn(b.c);
        var codebook_marker: ?bool = null;
        for (parts, prefixes, 0..) |*p, *pre, e| {
            var nb: [128]u8 = undefined;
            const name = try names.expertName(block, @intCast(e), proj, &nb);
            const g = try b.group(.wq_a, name, proj.split(), kn[0], kn[1]);
            // the codebook is one a projection; here the marker's presence, its value at load
            const has = g.form.exl3.marker != null;
            if (codebook_marker) |m| if (m != has) return error.CodebooksDiffer;
            codebook_marker = has;
            p.* = g.form.exl3.part;
            pre.* = g.prefix;
        }
        return .{ .proj = proj, .form = .{ .exl3 = .{ .parts = parts, .prefixes = prefixes, .layout = try exl3.Layout.of(b.a, parts) } } };
    }

    /// Whether the pack stores `prefix` as a float `.weight` alone: no trellis, and no rotation scales to apply.
    fn plainOnly(b: *Builder, prefix: []const u8) !bool {
        inline for (.{ "trellis", "suh", "svh", "su", "sv" }) |part|
            if (b.pack.has(try std.fmt.bufPrint(&b.buf, "{s}." ++ part, .{prefix}))) return false;
        return b.pack.has(try std.fmt.bufPrint(&b.buf, "{s}.weight", .{prefix}));
    }

    /// The float matrix `s` is kept as instead of its EXL3 group; null when the setting is off or the group stands.
    fn plainSpec(b: *Builder, s: names.GroupSpec, index: u32, name: []const u8) !?names.NativeSpec {
        if (!b.o.float_linear or !b.c.isBackbone(index)) return null;
        const spec = names.plainOf(s) orelse return null;
        return if (try b.plainOnly(name)) spec else null;
    }

    fn layer(b: *Builder, index: u32) !LayerPlan {
        if (b.c.format == .release_fp8) return release.layer(b, index);
        var pb: [32]u8 = undefined;
        const block = try b.dupe(try names.blockPrefix(b.c, index, &pb));
        const has_shared = b.pack.has(try std.fmt.bufPrint(&b.buf, "{s}.ffn.shared_experts.w1.trellis", .{block}));
        const specs = try names.blockGroups(b.c, index, b.o.rank, b.o.world, has_shared);
        var nspecs = try names.blockNatives(b.c, index);
        var kept: std.ArrayList(GroupPlan) = try .initCapacity(b.a, specs.len);
        for (specs.items()) |s| {
            var nb: [128]u8 = undefined;
            const name = try names.groupName(s, block, &nb);
            if (try b.plainSpec(s, index, name)) |spec| {
                try nspecs.push(spec);
                continue;
            }
            var g = try b.group(s.proj, name, s.split, s.k, s.n);
            g.slice = s.slice;
            kept.appendAssumeCapacity(g);
        }
        const groups = kept.items;
        const natives = try b.a.alloc(NativePlan, nspecs.len);
        for (nspecs.items(), natives) |s, *v| {
            var nb: [128]u8 = undefined;
            v.* = try b.native(try std.fmt.bufPrint(&nb, "{s}.{s}", .{ block, s.suffix }), s);
        }
        // the other ranks' wo_a groups are theirs to read: mark them so coverage holds on every rank
        var g: u32 = 0;
        while (g < b.c.o_groups) : (g += 1) {
            var nb: [128]u8 = undefined;
            const pre = try std.fmt.bufPrint(&nb, "{s}.attn.wo_a.slice.{d}", .{ block, g });
            inline for (.{ "trellis", "suh", "svh" }) |part| try b.mark(try std.fmt.bufPrint(&b.buf, "{s}." ++ part, .{pre}));
            if (try b.pack.marker(pre, &b.buf)) |m| try b.mark(m);
        }
        var out: LayerPlan = .{ .index = index, .prefix = block, .mode = b.c.mode(index), .groups = groups, .natives = natives, .experts = undefined, .gate_up_mismatch = 0 };
        inline for (.{ .w1, .w2, .w3 }, 0..) |p, i| out.experts[i] = try b.experts(block, index, p);
        for (out.experts[0].form.exl3.layout.words, out.experts[2].form.exl3.layout.words) |w1, w3| out.gate_up_mismatch += @intFromBool(w1 != w3);
        return out;
    }

    /// The latest mtp.i holding `suffix` (as a tensor, a group or a .weight).
    fn findDspark(b: *Builder, suffix: []const u8, buf: []u8) !?[]const u8 {
        var i = b.c.mtp_layers;
        while (i > 0) {
            i -= 1;
            const base = try std.fmt.bufPrint(buf, "mtp.{d}.{s}", .{ i, suffix });
            for ([_][]const u8{ "", ".trellis", ".weight" }) |ext| {
                var nb: [160]u8 = undefined;
                if (b.pack.has(try std.fmt.bufPrint(&nb, "{s}{s}", .{ base, ext }))) return base;
            }
        }
        return null;
    }

    fn dspark(b: *Builder) !?Dspark {
        if (b.c.mtp_layers == 0) return null;
        var fb: [160]u8 = undefined;
        const mp = (try b.findDspark(names.dspark_main_proj, &fb)) orelse return null;
        const main_proj = if (b.c.format == .release_fp8) try release.group(b, .wq_a, mp, .whole, null, null, .{ b.c.hidden, 3 * b.c.hidden }) else try b.group(.wq_a, mp, .whole, 3 * b.c.hidden, b.c.hidden);
        const specs = try names.dsparkNatives(b.c);
        const natives = try b.a.alloc(NativePlan, specs.len);
        for (specs.items(), natives) |s, *v| {
            const stem = s.suffix[0 .. s.suffix.len - ".weight".len];
            const base = (try b.findDspark(stem, &fb)) orelse (if (names.dsparkAlias(stem)) |alt| try b.findDspark(alt, &fb) else null) orelse {
                if (!quiet) log.warn("no mtp block holds {s}", .{stem});
                return error.MissingTensor;
            };
            var nb: [160]u8 = undefined;
            v.* = try b.native(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), s);
        }
        var confidence: ?NativePlan = null;
        if (try b.findDspark("confidence_head.proj", &fb)) |base| {
            var nb: [160]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
            const info = try b.pack.need(name);
            var n: u64 = 1;
            for (info.dims()) |d| n *= d;
            if (info.dtype != .f32 and info.dtype != .bf16 and info.dtype != .f16 or n != b.c.hidden + b.c.dspark_markov_rank)
                return error.UnexpectedTensor;
            try b.mark(name);
            confidence = .{ .name = try b.dupe(name), .info = info, .slice = .whole, .bytes = info.nbytes };
        }
        return .{ .main_proj = main_proj, .natives = natives, .confidence = confidence };
    }
};

/// Heads split by whole output groups; expert and vocabulary slices keep whole 128-column blocks.
pub fn build(gpa: std.mem.Allocator, c: *const Config, pack: *const Pack, o: Options) !Plan {
    if (o.world == 0 or o.rank >= o.world) return error.BadWorld;
    if (o.world != 3 and (c.heads % o.world != 0 or c.o_groups % o.world != 0)) return error.BadWorld;
    _ = partition.outputGroups(c.o_groups, o.rank, o.world) catch return error.BadWorld;
    _ = partition.share(c.vocab, o.rank, o.world) catch return error.BadWorld;
    _ = partition.expertShare(c, o.rank, o.world) catch return error.BadWorld;
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    var b: Builder = .{ .a = arena.allocator(), .c = c, .pack = pack, .o = o };
    const full = o.blocks == null;
    if (o.embed_only and (full or o.top or o.dspark)) return error.BadStagePlan;
    const layers = try b.a.alloc(LayerPlan, if (o.blocks) |bl| bl.len else c.allLayers());
    for (layers, 0..) |*l, i| {
        const index: u32 = if (o.blocks) |bl| bl[i] else @intCast(i);
        if (index >= c.allLayers()) return error.LayerOutOfBounds;
        l.* = try b.layer(index);
    }
    var top: []NativePlan = &.{};
    var head: ?GroupPlan = null;
    var ds: ?Dspark = null;
    if (full or o.top) {
        const tspecs = try names.topNatives(c);
        top = try b.a.alloc(NativePlan, tspecs.len);
        for (tspecs.items(), top) |s, *v| v.* = try b.native(s.suffix, s);
        head = if (c.format == .release_fp8) try release.head(&b) else try b.group(.wq_a, names.head.suffix, .col, c.hidden, c.vocab);
        if (full or o.dspark) ds = try b.dspark();
    } else if (o.embed_only) {
        const embed = names.embedding(c);
        top = try b.a.alloc(NativePlan, 1);
        top[0] = try b.native(embed.suffix, embed);
    }
    // coverage: every stored name was planned or is knowingly left (vision, image routing, bf16 copies of groups)
    var left: std.ArrayList([]const u8) = .empty;
    if (full) for (pack.names.keys()) |k| {
        if (b.used.contains(k) or names.ignored(k, pack)) continue;
        try left.append(b.a, try b.dupe(k));
    };
    return .{ .arena = arena, .rank = o.rank, .world = o.world, .layers = layers, .top = top, .head = head, .dspark = ds, .leftovers = left.items };
}

const stage = @import("stage_range.zig");

/// A CUDA stage holds its complete layer range. The first owns the embedding and neither owns the output head.
pub fn buildStage(a: std.mem.Allocator, c: *const Config, local: *const Pack, rank: stage.Rank) !Plan {
    if (rank == .studio) return error.UnsupportedCudaStage;
    try stage.validate(c);
    const range = stage.ranges[@backingInt(rank)];
    var buf: [stage.front_end]u32 = undefined;
    const layers = buf[0 .. range.end - range.first];
    for (layers, range.first..) |*l, i| l.* = @intCast(i);
    return build(a, c, local, .{ .rank = 0, .world = 1, .blocks = layers, .embed_only = rank == .spark_a });
}

/// TP=2 (or TP=1) front stage: layers 0..31 with embedding, no final norm, head, or DSpark.
pub fn buildFrontTp(a: std.mem.Allocator, c: *const Config, local: *const Pack, rank: u32, world: u32, float_linear: bool) !Plan {
    try stage.validate(c);
    var layers: [stage.front_end]u32 = undefined;
    for (&layers, 0..) |*l, i| l.* = @intCast(i);
    return build(a, c, local, .{ .rank = rank, .world = world, .blocks = &layers, .embed_only = true, .float_linear = float_linear });
}

/// Shared storage owners borrow the Pack; the plan owns its list and prefixes. Backends check capabilities explicitly.
pub const CheckpointPlan = struct {
    arena: std.heap.ArenaAllocator,
    projections: []const Item,
    pub const Item = struct { prefix: []const u8, storage: Pack.Projection };
    pub fn init(a: std.mem.Allocator, pack: *const Pack, prefixes: []const []const u8) !CheckpointPlan {
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const items = try arena.allocator().alloc(Item, prefixes.len);
        for (items, prefixes) |*item, prefix| item.* = .{ .prefix = try arena.allocator().dupe(u8, prefix), .storage = try pack.projection(prefix) };
        return .{ .arena = arena, .projections = items };
    }
    pub fn deinit(p: *CheckpointPlan) void {
        p.arena.deinit();
        p.* = undefined;
    }
};

test "an F16 router bias plans as its stored slice; an F16 sink is still refused" {
    const a = testing.allocator;
    const c: Config = .{};
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const count = c.expertsOf(42).count;
    const data = try @import("pack.zig").image(a, &.{
        .{ .name = "mtp.0.ffn.gate.bias", .dtype = "F16", .shape = &.{count} },
        .{ .name = "mtp.0.attn.attn_sink", .dtype = "F16", .shape = &.{c.heads} },
    });
    defer a.free(data);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = data });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, testing.io, dir);
    defer p.deinit();
    var b: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 0, .world = 1 } };
    var bias: ?names.NativeSpec = null;
    var sink: ?names.NativeSpec = null;
    for ((try names.blockNatives(&c, 42)).items()) |s| {
        if (std.mem.eql(u8, s.suffix, "ffn.gate.bias")) bias = s;
        if (std.mem.eql(u8, s.suffix, "attn.attn_sink")) sink = s;
    }
    const v = try b.native("mtp.0.ffn.gate.bias", bias.?);
    try testing.expectEqual(@as(u64, 2 * count), v.bytes);
    try testing.expectError(error.UnexpectedTensor, b.native("mtp.0.attn.attn_sink", sink.?));
}

test "CUDA rank planning selects EXL3 over a kept dense sibling from headers alone" {
    const a = testing.allocator;
    const prefix = "layers.2.attn.compressor.wkv";
    var p = Pack.init(a);
    defer p.deinit();
    const dense = "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}";
    const quant = "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]}," ++
        "\"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[1638400,1648640]}," ++
        "\"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[1648640,1649664]}}";
    try p.addHeader("native.safetensors", dense, 5242880);
    try p.addHeader("layer-02.safetensors", quant, 1649664);
    const c: Config = .{};
    for ([_]u32{ 0, 1 }) |rank| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var b: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = rank, .world = 2 } };
        const g = try b.group(.wq_a, prefix, .whole, 5120, 512);
        try testing.expectEqual(@as(u32, 10), g.form.exl3.full.k2());
        try testing.expectEqual(@as(u64, 1638400), g.form.exl3.part.trellis.bytes());
        try testing.expect(!b.used.contains("layers.2.attn.compressor.wkv.weight"));
        try testing.expect(names.ignored("layers.2.attn.compressor.wkv.weight", &p));
    }
    try testing.expect((try p.projection(prefix)) == .dense);
    var reversed = Pack.init(a);
    defer reversed.deinit();
    try reversed.addHeader("layer-02.safetensors", quant, 1649664);
    try reversed.addHeader("native.safetensors", dense, 5242880);
    var buf: [256]u8 = undefined;
    try testing.expectEqual(@as(u32, 10), (try reversed.group(prefix, &buf)).k2());
    reversed.names.getPtr("layers.2.attn.compressor.wkv.trellis").?.dtype = .f16;
    try testing.expectError(error.BadTrellis, reversed.group(prefix, &buf));
    _ = p.names.swapRemove("layers.2.attn.compressor.wkv.weight");
    try testing.expectEqual(@as(u32, 10), (try p.group(prefix, &buf)).k2());
    _ = p.names.swapRemove("layers.2.attn.compressor.wkv.trellis");
    try testing.expectError(error.MissingTensor, p.group(prefix, &buf));
    try p.addHeader("dense-only.safetensors", dense, 5242880);
    try testing.expectError(error.UnsupportedDenseProjection, p.group(prefix, &buf));
}

test "TF_DSV41_FLOAT_LINEAR off refuses a float-only projection; on, it plans as a native matrix" {
    const a = testing.allocator;
    const prefix = "layers.2.attn.compressor.wkv";
    const c: Config = .{};
    var p = Pack.init(a);
    defer p.deinit();
    try p.addHeader("float.safetensors", "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}", 5242880);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const spec: names.GroupSpec = .{ .proj = .comp_wkv, .suffix = "attn.compressor.wkv", .split = .whole, .k = c.hidden, .n = c.head_dim };
    // off (the default): the groups are planned as before, and a projection with no trellis is refused as before
    var off: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 1, .world = 2 } };
    try testing.expect(try off.plainSpec(spec, 2, prefix) == null);
    try testing.expectError(error.MissingTensor, off.group(spec.proj, prefix, spec.split, spec.k, spec.n));
    var on: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 1, .world = 2, .float_linear = true } };
    const v = try on.native("layers.2.attn.compressor.wkv.weight", (try on.plainSpec(spec, 2, prefix)).?);
    try testing.expectEqual(@as(u64, 5242880), v.bytes);
    try testing.expect(on.used.contains("layers.2.attn.compressor.wkv.weight"));
    // these keep their group: a DSpark block, a rank-split or unlisted projection, one also stored as EXL3
    try testing.expect(try on.plainSpec(spec, c.layers, prefix) == null);
    try testing.expect(names.plainOf(.{ .proj = .comp_wkv, .suffix = "attn.compressor.wkv", .split = .col, .k = c.hidden, .n = c.head_dim }) == null);
    try testing.expect(names.plainOf(.{ .proj = .wkv, .suffix = "attn.wkv", .split = .whole, .k = c.hidden, .n = c.head_dim }) == null);
    try p.addHeader("layer-02.safetensors", "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]}}", 1638400);
    try testing.expect(try on.plainSpec(spec, 2, prefix) == null);
}

test "TF_DSV41_FLOAT_LINEAR leaves a dense projection with rotation scales refused, on or off" {
    const a = testing.allocator;
    const prefix = "layers.2.attn.compressor.wkv";
    const c: Config = .{};
    var p = Pack.init(a);
    defer p.deinit();
    try p.addHeader("dense.safetensors", "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}," ++
        "\"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[5242880,5253120]}," ++
        "\"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[5253120,5254144]}}", 5254144);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const spec: names.GroupSpec = .{ .proj = .comp_wkv, .suffix = "attn.compressor.wkv", .split = .whole, .k = c.hidden, .n = c.head_dim };
    for ([_]bool{ false, true }) |on| {
        var b: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 1, .world = 2, .float_linear = on } };
        try testing.expect(try b.plainSpec(spec, 2, prefix) == null);
        try testing.expectError(error.UnsupportedDenseProjection, b.group(spec.proj, prefix, spec.split, spec.k, spec.n));
    }
}

test "TF_DSV41_FLOAT_LINEAR plans a dense F16 or BF16 engram.wkv as a native; off, it is refused as before" {
    const a = testing.allocator;
    const c: Config = .{};
    const prefix = "layers.14.engram.wkv";
    var spec: names.GroupSpec = undefined;
    for ((try names.blockGroups(&c, 14, 0, 1, false)).items()) |s| if (s.proj == .engram_wkv) {
        spec = s;
    };
    // off: F16 and BF16 alike reach the trellis loader, which wants rotation scales; F32 is no dense class at all
    const Case = struct { dtype: []const u8, size: u64, rows: u32, off: anyerror, on: ?anyerror };
    for ([_]Case{
        .{ .dtype = "F16", .size = 2, .rows = spec.n, .off = error.MissingTensor, .on = null },
        .{ .dtype = "BF16", .size = 2, .rows = spec.n, .off = error.MissingTensor, .on = null },
        .{ .dtype = "F32", .size = 4, .rows = spec.n, .off = error.UnsupportedProjection, .on = error.UnexpectedTensor },
        .{ .dtype = "F16", .size = 2, .rows = spec.n / 2, .off = error.MissingTensor, .on = error.UnexpectedTensor },
    }) |case| {
        var p = Pack.init(a);
        defer p.deinit();
        const bytes = case.size * case.rows * spec.k;
        const json = "{{\"{s}.weight\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}}}";
        const header = try std.fmt.allocPrint(a, json, .{ prefix, case.dtype, case.rows, spec.k, bytes });
        defer a.free(header);
        try p.addHeader("float.safetensors", header, bytes);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var off: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 0, .world = 1 } };
        try testing.expect(try off.plainSpec(spec, 14, prefix) == null);
        try testing.expectError(case.off, off.group(spec.proj, prefix, spec.split, spec.k, spec.n));
        var on: Builder = .{ .a = arena.allocator(), .c = &c, .pack = &p, .o = .{ .rank = 0, .world = 1, .float_linear = true } };
        const native = (try on.plainSpec(spec, 14, prefix)) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("engram.wkv.weight", native.suffix);
        const planned = on.native(prefix ++ ".weight", native);
        if (case.on) |refused| try testing.expectError(refused, planned) else try testing.expectEqual(bytes, (try planned).bytes);
    }
}
