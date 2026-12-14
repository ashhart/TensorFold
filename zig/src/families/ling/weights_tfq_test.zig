//! TFQ6 pack reading on the host: finding tensors, a rank's 128-block cuts against the whole product, refusals.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tq = @import("weights_tfq.zig");
const cuts = @import("weights_cut.zig");
const proj = @import("weights_proj.zig");
const fake = @import("fake_driver.zig");

const tfq6 = cuda.tfq6_format;
const t = std.testing;

/// A 256 x 256 tensor at 2 bpw with random words and finite scales, S_u and S_v, as one shard holds it.
const Fixture = struct {
    words: [4 * 1024]u32,
    scales: [4]u16,
    susv: [512]u16,
    metas: [1]tfq6.Tfp6TensorMeta,

    fn init(f: *Fixture, seed: u64) void {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        for (&f.words) |*w| w.* = r.int(u32);
        for (&f.scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + r.float(f32))));
        for (&f.susv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + r.float(f32))));
        var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        @memcpy(m.name[0..4], "proj");
        m.r = 256;
        m.c = 256;
        m.rate_x2 = 4;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
        m.su_off = 0;
        m.sv_off = 256;
        m.word_count = f.words.len;
        f.metas = .{m};
    }

    fn shard(f: *const Fixture) tfq6.Tfp6Shard {
        return .{
            .bytes = &.{},
            .header = undefined,
            .metas = &f.metas,
            .scales = &f.scales,
            .su_sv = &f.susv,
            .weights = &f.words,
        };
    }
};

/// The A16 reference product of what `place` put in `l`: n outputs of x.
fn product(l: *const tq.Lists, p: tq.Placed, x: []const f32, y: []f64) !void {
    const su: ?[]align(1) const u16 = if (p.su) |o| l.susv.items[o..][0..p.k] else null;
    const sv: ?[]align(1) const u16 = if (p.sv) |o| l.susv.items[o..][0..p.n] else null;
    try tfq6.matvecRef(l.words.items[p.words..], l.scales.items[p.scales..], p.n, p.k, p.rate, su, sv, x, false, y);
}

test "a rank's row cut computes the whole tensor's rows bit for bit, column cuts sum to its product" {
    var f: Fixture = undefined;
    f.init(7);
    const sh = f.shard();
    var x: [256]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(3);
    for (&x) |*v| v.* = rng.random().floatNorm(f32);
    var whole: tq.Lists = .{};
    defer whole.deinit(t.allocator);
    var full: [256]f64 = undefined;
    try product(&whole, try tq.place(t.allocator, &whole, sh, &f.metas[0], .{}, null), &x, &full);

    var rows: tq.Lists = .{};
    defer rows.deinit(t.allocator);
    const pr = try tq.place(t.allocator, &rows, sh, &f.metas[0], .{ .out = &.{.{ .lo = 128, .hi = 256 }} }, null);
    try t.expectEqual(@as(u32, 128), pr.n);
    try t.expectEqual(@as(usize, 2 * 1024), rows.words.items.len); // two of the four blocks, words as stored
    var half: [128]f64 = undefined;
    try product(&rows, pr, &x, &half);
    try t.expectEqualSlices(f64, full[128..], &half);

    var sum: [256]f64 = @splat(0);
    for ([_]usize{ 0, 128 }) |lo| {
        var cols: tq.Lists = .{};
        defer cols.deinit(t.allocator);
        const pc = try tq.place(t.allocator, &cols, sh, &f.metas[0], .{ .in = .{ .lo = lo, .hi = lo + 128 } }, null);
        try t.expectEqual(@as(u32, 128), pc.k);
        var y: [256]f64 = undefined;
        try product(&cols, pc, x[lo..][0..128], &y);
        for (&sum, y) |*s, v| s.* += v;
    }
    for (full, sum) |a, b| try t.expectApproxEqRel(a, b, 1e-9);
}

test "cuts off the 128 grid, cuts of padded tensors, mixed rates and A8 tensors are refused" {
    var f: Fixture = undefined;
    f.init(1);
    var l: tq.Lists = .{};
    defer l.deinit(t.allocator);
    const m = &f.metas[0];
    const off: cuts.Span = .{ .lo = 64, .hi = 192 };
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .out = &.{off} }, null));
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .in = .{ .lo = 128, .hi = 384 } }, null));
    f.metas[0].orig_r = 200;
    const first: cuts.Span = .{ .lo = 0, .hi = 128 };
    try t.expectError(error.TpCut, tq.place(t.allocator, &l, f.shard(), m, .{ .out = &.{first} }, null));
    f.metas[0].orig_r = 0;
    for ([_]u32{ tfq6.flag_a8_hadamard, tfq6.flag_per_rowblk_rate }) |flag| {
        f.metas[0].flags = tfq6.flag_has_su | tfq6.flag_has_sv | flag;
        try t.expectError(error.Tfq6Format, tq.place(t.allocator, &l, f.shard(), m, .{}, null));
    }
}

test "an expert's descriptor points at its three cuts and flags each S_u and S_v it has" {
    const gu: tq.Placed = .{ .words = 0, .scales = 0, .su = 0, .sv = 4096, .n = 640, .k = 4096, .orig_n = 640, .orig_k = 4096, .rate = 5 };
    var u = gu;
    u.words = 51200;
    u.scales = 160;
    u.sv = 4736;
    const d: tq.Placed = .{ .words = 112640, .scales = 320, .su = 5376, .n = 4096, .k = 640, .orig_n = 4096, .orig_k = 640, .rate = 4 };
    const g = gu;
    const em = tq.expertMeta(g, u, d);
    try t.expectEqual(@as(u32, 0b011111), em.flags);
    try t.expectEqual(em.gate_su_off, em.up_su_off); // gate and up read one S_u
    try t.expectEqual(@as(u64, 112640), em.down_word_off);
    try t.expectEqual(@as(u32, 5376), em.down_su_off);
}

/// One tensor of a shard file: 128-wide blocks of random words, unit scales, S_u and S_v of ones.
const Part = struct { name: []const u8, n: u32, k: u32 };

/// A valid TFP6 shard of `parts` at 1 bpw as file bytes.
fn shardFile(a: std.mem.Allocator, parts: []const Part) ![]u8 {
    const metas = try a.alloc(tfq6.Tfp6TensorMeta, parts.len);
    defer a.free(metas);
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(a);
    var scales: u32 = 0;
    var susv: u32 = 0;
    for (parts, metas, 0..) |p, *m, i| {
        const wc: usize = @intCast(try tfq6.tensorU32Words(p.n, p.k, 2));
        const at = words.items.len;
        for (try words.addManyAsSlice(a, wc), 0..) |*w, j| w.* = @truncate((j + i) *% 2654435761);
        m.* = std.mem.zeroes(tfq6.Tfp6TensorMeta);
        @memcpy(m.name[0..p.name.len], p.name);
        m.r = p.n;
        m.c = p.k;
        m.rate_x2 = 2;
        m.flags = tfq6.flag_has_su | tfq6.flag_has_sv;
        m.sc_off = scales;
        m.su_off = susv;
        m.sv_off = susv + p.k;
        m.word_off = at;
        m.word_count = wc;
        m.weight_xxh64 = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(words.items[at..]));
        scales += @intCast(tfq6.matScales(p.n, p.k));
        susv += p.k + p.n;
    }
    var h = std.mem.zeroes(tfq6.Tfp6Header);
    h.magic = tfq6.magic_tfp6;
    h.version = tfq6.format_version;
    h.num_tensors = @intCast(parts.len);
    h.off_meta = @sizeOf(tfq6.Tfp6Header);
    h.off_scales = tfq6.alignUp16k(h.off_meta + parts.len * @sizeOf(tfq6.Tfp6TensorMeta));
    h.off_su_sv = tfq6.alignUp16k(h.off_scales + @as(u64, scales) * 2);
    h.off_weights = tfq6.alignUp16k(h.off_su_sv + @as(u64, susv) * 2);
    h.total_scale_halfs = scales;
    h.total_weight_words = words.items.len;
    const out = try a.alloc(u8, @intCast(tfq6.alignUp16k(h.off_weights + words.items.len * 4)));
    @memset(out, 0);
    @memcpy(out[0..@sizeOf(tfq6.Tfp6Header)], std.mem.asBytes(&h));
    @memcpy(out[@intCast(h.off_meta)..][0 .. metas.len * @sizeOf(tfq6.Tfp6TensorMeta)], std.mem.sliceAsBytes(metas));
    const one: u16 = @bitCast(@as(f16, 1));
    @memset(std.mem.bytesAsSlice(u16, out[@intCast(h.off_scales)..][0 .. @as(usize, scales) * 2]), one);
    @memset(std.mem.bytesAsSlice(u16, out[@intCast(h.off_su_sv)..][0 .. @as(usize, susv) * 2]), one);
    @memcpy(out[@intCast(h.off_weights)..][0 .. words.items.len * 4], std.mem.sliceAsBytes(words.items));
    return out;
}

fn write(dir: std.Io.Dir, name: []const u8, parts: []const Part) !void {
    const b = try shardFile(t.allocator, parts);
    defer t.allocator.free(b);
    try dir.writeFile(t.io, .{ .sub_path = name, .data = b });
}

const q0 = "model.layers.0.attention.q_proj";
const g72 = "model.layers.72.attention.g_proj";

test "a pack finds dense tensors in any shard and shared experts in their layer's; a name in two shards is refused" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try t.expect(!cuda.tfq6.hasDense(t.allocator, t.io, dir));
    try write(tmp.dir, "tfq6-1.tffp6", &.{.{ .name = q0, .n = 256, .k = 128 }});
    try write(tmp.dir, "tfq6-2.tffp6", &.{.{ .name = "lm_head", .n = 128, .k = 256 }});
    try write(tmp.dir, "moe_L04.tffp6", &.{ .{ .name = "e000.gate", .n = 128, .k = 128 }, .{ .name = "shared.down", .n = 256, .k = 128 } });
    try t.expect(cuda.tfq6.hasDense(t.allocator, t.io, dir));
    {
        var p = try tq.Pack.open(t.allocator, t.io, dir);
        defer p.deinit();
        try t.expectEqual(@as(usize, 2), p.dense.items.len);
        try t.expectEqual(@as(u32, 256), (try p.find(q0)).?.m.r);
        try t.expectEqual(@as(u32, 256), (try p.find("lm_head")).?.m.c);
        try t.expectEqual(@as(u32, 256), (try p.find("model.layers.4.mlp.shared_experts.down_proj")).?.m.r);
        try t.expect(try p.find("model.layers.4.mlp.shared_experts.up_proj") == null);
        try t.expect(try p.find(g72) == null);
        try t.expectError(error.MissingTfq6MoeShard, p.find("model.layers.5.mlp.shared_experts.up_proj"));
    }
    try write(tmp.dir, "tfq6-3.tffp6", &.{.{ .name = q0, .n = 256, .k = 128 }});
    try t.expectError(error.DuplicateTfq6Tensor, tq.Pack.open(t.allocator, t.io, dir));
}

test "an FP8 linear the pack leaves out is refused by name, whole and cut, before anything is uploaded" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try write(tmp.dir, "tfq6-1.tffp6", &.{.{ .name = q0, .n = 128, .k = 128 }});
    const head = "{\"" ++ g72 ++ ".weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,128],\"data_offsets\":[0,16384]}}";
    const file = try t.allocator.alloc(u8, 8 + head.len + 16384);
    defer t.allocator.free(file);
    @memset(file, 0);
    std.mem.writeInt(u64, file[0..8], head.len, .little);
    @memcpy(file[8..][0..head.len], head);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = file });
    var ck = try core.Checkpoint.openModel(t.allocator, t.io, dir);
    defer ck.close();
    var p = try tq.Pack.open(t.allocator, t.io, dir);
    defer p.deinit();
    var r: proj.Reader = .{ .gpa = t.allocator, .stream = undefined, .pack = undefined, .ck = &ck, .c = undefined, .store = undefined, .tfq = &p };
    try t.expectError(error.Tfq6MissingLinear, r.linear(g72, 128, 128));
    const half: cuts.Span = .{ .lo = 0, .hi = 128 };
    try t.expectError(error.Tfq6MissingLinear, cuts.linear(&r, g72, 128, 128, .{ .out = &.{half} }));
}

/// What a store on the fake driver uploaded under `name`, as `T`s.
fn held(comptime T: type, s: *const proj.Store, name: []const u8) []const T {
    const n = s.find(name).?;
    return @as([*]const T, @ptrFromInt(n.ptr))[0 .. n.len / @sizeOf(T)];
}

test "a linear and a layer's experts upload the shard's own words, whole or as a rank's half" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try write(tmp.dir, "tfq6-1.tffp6", &.{.{ .name = q0, .n = 256, .k = 128 }});
    var parts: [6]Part = undefined;
    for (&parts, [_][]const u8{ "e000.gate", "e000.up", "e000.down", "e001.gate", "e001.up", "e001.down" }, 0..) |*x, name, i|
        x.* = .{ .name = name, .n = if (i % 3 == 2) 128 else 256, .k = if (i % 3 == 2) 256 else 128 };
    try write(tmp.dir, "moe_L04.tffp6", &parts);
    var p = try tq.Pack.open(t.allocator, t.io, dir);
    defer p.deinit();
    const d = fake.driver();
    fake.reset(null, 2);
    var store: proj.Store = .{ .gpa = t.allocator, .d = &d };
    defer store.deinit();
    var r: proj.Reader = .{ .gpa = t.allocator, .stream = undefined, .pack = undefined, .ck = undefined, .c = undefined, .store = &store, .tfq = &p };
    const f = (try p.find(q0)).?;
    const block = f.sh.tensorWords(f.m).len / 2;
    const upper: cuts.Span = .{ .lo = 128, .hi = 256 };
    const half = (try cuts.linear(&r, q0, 256, 128, .{ .out = &.{upper} })).tfq;
    try t.expectEqual(@as(u32, 128), half.n);
    for (f.sh.tensorWords(f.m)[block..], held(u32, &store, q0)) |a, b| try t.expectEqual(a, b);
    try t.expectEqual(@as(usize, 256), (try r.linear(q0, 256, 128)).outputs());

    const l = try tq.experts(&r, &p, 4, 2, 256, 128, upper);
    try t.expectEqual([3]u32{ 128, 128, 2 }, [3]u32{ l.dims, l.inter, l.experts });
    const sh = try p.layer(4);
    const words = held(u32, &store, "model.layers.4.mlp.experts.words");
    const metas = held(tfq6.ExpertMeta, &store, "model.layers.4.mlp.experts.metas");
    try t.expectEqual(@as(usize, 6 * block), words.len); // one of the two blocks of each projection
    for (metas, 0..) |m, e| for ([_]u64{ m.gate_word_off, m.up_word_off, m.down_word_off }, 0..) |at, j| {
        const w = sh.tensorWords(sh.find(parts[3 * e + j].name).?);
        for (w[block..], words[@intCast(at)..][0..block]) |a, b| try t.expectEqual(a, b);
    };
}
