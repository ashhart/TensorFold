//! TFQ6 packs: TFP6 shards beside the safetensors, read as whole tensors or as a TP rank's 128-wide blocks.
const std = @import("std");
const cuda = @import("cuda");
const cuts = @import("weights_cut.zig");
const proj = @import("weights_proj.zig");

const tfq6 = cuda.tfq6_format;
const Span = cuts.Span;
const Cut = cuts.Cut;
const Meta = *align(1) const tfq6.Tfp6TensorMeta;
const Shard = tfq6.Tfp6Shard;
const MoeLayer = cuda.tfq6.MoeLayer;

/// Whether `dir` holds a TFQ6 pack. Its config.json is the source's, so the shards decide, not the config.
pub fn detect(io: std.Io, dir: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |e| if (e.kind == .file and std.mem.endsWith(u8, e.name, ".tffp6")) return true;
    return false;
}

/// Host lists a cut lands in: weight words, block scales, and S_u and S_v back to back.
pub const Lists = struct {
    words: std.ArrayList(u32) = .empty,
    scales: std.ArrayList(u16) = .empty,
    susv: std.ArrayList(u16) = .empty,

    pub fn deinit(l: *Lists, gpa: std.mem.Allocator) void {
        l.words.deinit(gpa);
        l.scales.deinit(gpa);
        l.susv.deinit(gpa);
    }
};

/// Where a cut landed in its Lists (words in u32s, the rest in halves) and the matrix it makes.
pub const Placed = struct {
    words: u64,
    scales: u32,
    su: ?u32 = null,
    sv: ?u32 = null,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    rate: u8,
};

fn whole(s: Span, limit: u32) !void {
    if (s.lo % 128 != 0 or s.hi % 128 != 0 or s.hi <= s.lo or s.hi > limit) return error.TpCut;
}

/// `v` (a shard's unaligned words or halves) appended to `l`.
fn put(comptime T: type, gpa: std.mem.Allocator, l: *std.ArrayList(T), v: []align(1) const T) !void {
    @memcpy(std.mem.sliceAsBytes(try l.addManyAsSlice(gpa, v.len)), std.mem.sliceAsBytes(v));
}

fn halves(gpa: std.mem.Allocator, l: *std.ArrayList(u16), v: []align(1) const u16) !u32 {
    const at: u32 = @intCast(l.items.len);
    try put(u16, gpa, l, v);
    return at;
}

/// Tensor `m` of `sh` into `l`, whole or cut on 128-blocks; a cut copies each super-block's words and scale as stored.
pub fn place(gpa: std.mem.Allocator, l: *Lists, sh: Shard, m: Meta, c: Cut, su_at: ?u32) !Placed {
    // A8 keeps the weight bytes; its activations scale per 128 columns, so a cut on that grid keeps the math
    if (m.isMixed()) {
        std.log.warn("{s}: mixed row-block rates are not read yet", .{m.nameSlice()});
        return error.Tfq6Format;
    }
    const cut = c.out.len > 0 or c.in != null;
    if (cut and (m.origR() != m.r or m.origC() != m.c)) return error.TpCut; // a padded matrix is not split
    const bw: usize = (try tfq6.rateSpec(m.rate_x2)).block128Words();
    const nbc: usize = m.c / 128;
    const w = sh.tensorWords(m);
    const sc = sh.tensorScales(m);
    var p: Placed = .{
        .words = l.words.items.len,
        .scales = @intCast(l.scales.items.len),
        .n = m.r,
        .k = m.c,
        .orig_n = m.origR(),
        .orig_k = m.origC(),
        .rate = @intCast(m.rate_x2),
    };
    if (c.in) |s| {
        if (c.out.len > 0) return error.TpCut;
        try whole(s, m.c);
        const c0 = s.lo / 128;
        const c1 = s.hi / 128;
        for (0..m.r / 128) |br| {
            try put(u32, gpa, &l.words, w[(br * nbc + c0) * bw .. (br * nbc + c1) * bw]);
            try put(u16, gpa, &l.scales, sc[br * nbc + c0 .. br * nbc + c1]);
        }
        p.k = @intCast(s.len());
        p.orig_k = p.k;
        if (sh.tensorSu(m)) |v| p.su = try halves(gpa, &l.susv, v[s.lo..s.hi]);
        if (sh.tensorSv(m)) |v| p.sv = try halves(gpa, &l.susv, v);
        return p;
    }
    if (c.out.len == 0) {
        try put(u32, gpa, &l.words, w);
        try put(u16, gpa, &l.scales, sc);
    } else {
        p.n = 0;
        for (c.out) |s| {
            try whole(s, m.r);
            try put(u32, gpa, &l.words, w[(s.lo / 128) * nbc * bw .. (s.hi / 128) * nbc * bw]);
            try put(u16, gpa, &l.scales, sc[(s.lo / 128) * nbc .. (s.hi / 128) * nbc]);
            p.n += @intCast(s.len());
        }
        p.orig_n = p.n;
    }
    // gate and up share one S_u in a pack written with shared groups; a row cut keeps it whole
    if (sh.tensorSu(m)) |v| p.su = su_at orelse try halves(gpa, &l.susv, v);
    if (sh.tensorSv(m)) |v| {
        if (c.out.len == 0) p.sv = try halves(gpa, &l.susv, v) else {
            p.sv = @intCast(l.susv.items.len);
            for (c.out) |s| try put(u16, gpa, &l.susv, v[s.lo..s.hi]);
        }
    }
    return p;
}

/// A mapped shard: the file stays open so its pages can be dropped once read.
const Mapped = struct {
    file: std.Io.File,
    map: std.Io.File.MemoryMap,
    sh: Shard,

    fn open(io: std.Io, path: []const u8) !Mapped {
        var f = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer f.close(io);
        const len = std.math.cast(usize, (try f.stat(io)).size) orelse return error.InvalidTfq6Shard;
        var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false } });
        errdefer map.destroy(io);
        const sh = tfq6.validateTfp6Shard(map.memory) catch |err| {
            std.log.warn("{s}: not a valid TFP6 shard ({t})", .{ path, err });
            return err;
        };
        return .{ .file = f, .map = map, .sh = sh };
    }

    /// The shard's pages out of memory: the GPU shares it.
    fn drop(m: *Mapped) void {
        if (@import("builtin").os.tag != .linux) return;
        _ = std.os.linux.madvise(m.map.memory.ptr, m.map.memory.len, std.os.linux.MADV.DONTNEED);
        _ = std.os.linux.fadvise(m.file.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
    }

    fn close(m: *Mapped, io: std.Io) void {
        m.drop();
        m.map.destroy(io);
        m.file.close(io);
    }
};

/// A pack open for one load: the dense shards, and the MoE shard of the layer being read.
pub const Pack = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    dense: std.ArrayList(Mapped) = .empty,
    moe: ?Mapped = null,
    moe_layer: u32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Pack {
        var p: Pack = .{ .gpa = gpa, .io = io, .dir = dir };
        errdefer p.deinit();
        var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |e| {
            const dense = std.mem.endsWith(u8, e.name, ".tffp6") and !std.mem.startsWith(u8, e.name, "moe_L");
            if (e.kind != .file or !dense) continue;
            const path = try std.fs.path.join(gpa, &.{ dir, e.name });
            defer gpa.free(path);
            try p.dense.append(gpa, try Mapped.open(io, path));
        }
        return p;
    }

    pub fn deinit(p: *Pack) void {
        for (p.dense.items) |*m| m.close(p.io);
        p.dense.deinit(p.gpa);
        if (p.moe) |*m| m.close(p.io);
        p.* = undefined;
    }

    /// Every page read so far dropped (each layer's tensors are read once).
    pub fn release(p: *Pack) void {
        for (p.dense.items) |*m| m.drop();
    }

    /// Layer i's MoE shard, mapped until the next layer's.
    pub fn layer(p: *Pack, i: u32) !*const Shard {
        if (p.moe) |*m| {
            if (p.moe_layer == i) return &m.sh;
            m.close(p.io);
            p.moe = null;
        }
        const path = (try cuda.tfq6.findMoeShard(p.gpa, p.io, p.dir, i)) orelse {
            std.log.warn("{s}: no moe_L{d:0>2}.tffp6 for layer {d}'s experts", .{ p.dir, i, i });
            return error.MissingTfq6MoeShard;
        };
        defer p.gpa.free(path);
        p.moe = try Mapped.open(p.io, path);
        p.moe_layer = i;
        return &p.moe.?.sh;
    }

    /// Linear `module` (an HF name without `.weight`) if the pack holds it; shared experts sit in their layer's shard.
    pub fn find(p: *Pack, module: []const u8) !?struct { sh: *const Shard, m: Meta } {
        const tag = ".mlp.shared_experts.";
        if (std.mem.indexOf(u8, module, tag)) |at| {
            const i = try std.fmt.parseInt(u32, module["model.layers.".len..at], 10);
            const sh = try p.layer(i);
            var b: [32]u8 = undefined;
            const rest = module[at + tag.len ..];
            const stem = rest[0 .. std.mem.indexOf(u8, rest, "_proj") orelse rest.len];
            const m = sh.find(try std.fmt.bufPrint(&b, "shared.{s}", .{stem})) orelse return null;
            return .{ .sh = sh, .m = m };
        }
        for (p.dense.items) |*d| if (d.sh.find(module)) |m| return .{ .sh = &d.sh, .m = m };
        return null;
    }
};

/// Linear `module` [n, k] cut by `c`, uploaded, if the pack holds it.
pub fn linear(r: *proj.Reader, p: *Pack, module: []const u8, n: usize, k: usize, c: Cut) !?proj.Proj {
    const f = (try p.find(module)) orelse return null;
    if (f.m.origR() != n or f.m.origC() != k) {
        const held = .{ module, n, k, f.m.origR(), f.m.origC() };
        std.log.err("{s}: the config makes it [{d}, {d}], the pack holds [{d}, {d}]", held);
        return error.UnexpectedTensor;
    }
    var l: Lists = .{};
    defer l.deinit(r.gpa);
    const at = try place(r.gpa, &l, f.sh.*, f.m, c, null);
    var b: [256]u8 = undefined;
    const w = try r.store.keep(std.mem.sliceAsBytes(l.words.items), module);
    const sc_name = try std.fmt.bufPrint(&b, "{s}.scales", .{module});
    const sc = try r.store.keep(std.mem.sliceAsBytes(l.scales.items), sc_name);
    const sv = try r.store.keep(std.mem.sliceAsBytes(l.susv.items), try std.fmt.bufPrint(&b, "{s}.su_sv", .{module}));
    var d: cuda.tfq6.DenseWeight = .{
        .words = w,
        .scales = sc,
        .n = at.n,
        .k = at.k,
        .orig_n = at.orig_n,
        .orig_k = at.orig_k,
        .rate_x2 = at.rate,
        .flags = f.m.flags,
    };
    if (at.su) |o| d.su = sv + @as(u64, o) * 2;
    if (at.sv) |o| d.sv = sv + @as(u64, o) * 2;
    @memcpy(d.name[0..f.m.name.len], &f.m.name);
    return .{ .tfq = d };
}

/// Layer i's routed experts 0..count from its moe_L shard, each width cut to `cut`: gate and up rows, down columns.
pub fn experts(r: *proj.Reader, p: *Pack, i: u32, count: usize, width: usize, dims: usize, cut: ?Span) !MoeLayer {
    const sh = try p.layer(i);
    const s = cut orelse Span{ .lo = 0, .hi = width };
    var l: Lists = .{};
    defer l.deinit(r.gpa);
    const metas = try r.gpa.alloc(tfq6.ExpertMeta, count);
    defer r.gpa.free(metas);
    var nb: [32]u8 = undefined;
    var a8: ?bool = null; // the kernels take a layer's experts all A8 or all A16
    for (metas, 0..) |*em, e| {
        var got: [3]Meta = undefined;
        for (&got, [_][]const u8{ "gate", "up", "down" }, 0..) |*g, role, j| {
            const name = try std.fmt.bufPrint(&nb, "e{d:0>3}.{s}", .{ e, role });
            g.* = sh.find(name) orelse return error.MissingTfq6Expert;
            const nk = if (j < 2) [2]usize{ width, dims } else [2]usize{ dims, width };
            if (g.*.origR() != nk[0] or g.*.origC() != nk[1] or g.*.r != nk[0] or g.*.c != nk[1]) {
                const what = .{ i, e, role, g.*.r, g.*.c, nk[0], nk[1] };
                std.log.err("layer {d} expert {d} {s}: [{d}, {d}], expected [{d}, {d}]", what);
                return error.UnexpectedTensor;
            }
            sameA8(&a8, g.*) catch |err| {
                std.log.err("layer {d} expert {d} {s}: A8 and A16 experts in one layer", .{ i, e, role });
                return err;
            };
        }
        const pg = try place(r.gpa, &l, sh.*, got[0], .{ .out = &.{s} }, null);
        const shared_su = got[0].hasSu() and got[1].hasSu() and got[0].su_off == got[1].su_off;
        const pu = try place(r.gpa, &l, sh.*, got[1], .{ .out = &.{s} }, if (shared_su) pg.su else null);
        const pd = try place(r.gpa, &l, sh.*, got[2], .{ .in = s }, null);
        em.* = expertMeta(pg, pu, pd);
        if (a8 == true) em.flags |= 64;
    }
    var b: [96]u8 = undefined;
    const pre = "model.layers.{d}.mlp.experts.";
    return .{
        .words = try r.store.keep(std.mem.sliceAsBytes(l.words.items), try std.fmt.bufPrint(&b, pre ++ "words", .{i})),
        .scales = try r.store.keep(std.mem.sliceAsBytes(l.scales.items), try std.fmt.bufPrint(&b, pre ++ "sc", .{i})),
        .su_sv = try r.store.keep(std.mem.sliceAsBytes(l.susv.items), try std.fmt.bufPrint(&b, pre ++ "su_sv", .{i})),
        .metas = try r.store.keep(std.mem.sliceAsBytes(metas), try std.fmt.bufPrint(&b, pre ++ "metas", .{i})),
        .dims = @intCast(dims),
        .inter = @intCast(s.len()),
        .experts = @intCast(count),
        .total_experts = @intCast(count),
        .prefers_a8 = a8 orelse false,
    };
}

/// `m`'s A8 flag against the layer's so far (`a8`): the MoE kernels take a layer all A8 or all A16.
pub fn sameA8(a8: *?bool, m: Meta) !void {
    if ((a8.* orelse m.hasA8()) != m.hasA8()) return error.Tfq6MixedA8Group;
    a8.* = m.hasA8();
}

/// One expert's descriptor in the MoE kernels' form, from where its three cuts landed.
pub fn expertMeta(g: Placed, u: Placed, d: Placed) tfq6.ExpertMeta {
    var em = std.mem.zeroes(tfq6.ExpertMeta);
    em.gate_word_off = g.words;
    em.up_word_off = u.words;
    em.down_word_off = d.words;
    em.gate_sc_off = g.scales;
    em.up_sc_off = u.scales;
    em.down_sc_off = d.scales;
    em.gate_su_off = g.su orelse 0;
    em.gate_sv_off = g.sv orelse 0;
    em.up_su_off = u.su orelse 0;
    em.up_sv_off = u.sv orelse 0;
    em.down_su_off = d.su orelse 0;
    em.down_sv_off = d.sv orelse 0;
    em.gate_rate_x2 = g.rate;
    em.up_rate_x2 = u.rate;
    em.down_rate_x2 = d.rate;
    const bits = [6]bool{ g.su != null, g.sv != null, u.su != null, u.sv != null, d.su != null, d.sv != null };
    for (bits, 0..) |on, j| em.flags |= @as(u32, @intFromBool(on)) << @intCast(j);
    return em;
}
