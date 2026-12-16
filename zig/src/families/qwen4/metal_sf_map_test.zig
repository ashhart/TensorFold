//! Zero-copy map and plan-driven forward tests over serialized safetensors shards for the Metal routed experts.
const std = @import("std");
const sf = @import("safetensors_moe.zig");
const lay = @import("metal_sf_layout.zig");
const ref = @import("metal_sf_reference.zig");
const st = @import("core").safetensors;

const a = std.testing.allocator;
const ns = "model.language_model.";
const page: u64 = 4096;

const Tensor = struct { name: []const u8, dtype: st.DType, dims: []const usize, bytes: []const u8, layer: usize, pad: usize = 0 };

fn dtypeName(d: st.DType) []const u8 {
    return switch (d) {
        .u8 => "U8",
        .f8_e4m3 => "F8_E4M3",
        .f32 => "F32",
        .bf16 => "BF16",
        else => unreachable,
    };
}

const File = struct { bytes: []u8, shard: lay.Shard };

/// Serialize tensors as one safetensors file, zero-padded to a whole Apple page as mmap maps it; parse its header.
fn writeFile(mem: std.mem.Allocator, tensors: []const Tensor) !File {
    var json: std.Io.Writer.Allocating = .init(mem);
    try json.writer.writeAll("{");
    var at: usize = 0;
    for (tensors, 0..) |t, i| {
        at += t.pad;
        if (i != 0) try json.writer.writeAll(",");
        try json.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, dtypeName(t.dtype) });
        for (t.dims, 0..) |d, j| try json.writer.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try json.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + t.bytes.len });
        at += t.bytes.len;
    }
    try json.writer.writeAll("}");
    while ((8 + json.written().len) % 8 != 0) try json.writer.writeAll(" ");
    const text = json.written();
    const header = try st.parseHeader(mem, text, at);
    const len = 8 + text.len + at;
    const bytes = try mem.alloc(u8, std.mem.alignForward(usize, len, lay.apple_page));
    @memset(bytes, 0);
    std.mem.writeInt(u64, bytes[0..8], text.len, .little);
    @memcpy(bytes[8..][0..text.len], text);
    var off: usize = 8 + text.len;
    for (tensors) |t| {
        off += t.pad;
        @memcpy(bytes[off..][0..t.bytes.len], t.bytes);
        off += t.bytes.len;
    }
    return .{ .bytes = bytes, .shard = .{ .header = header, .data = 8 + text.len, .len = len } };
}

fn randomScaleBytes(rng: std.Random, dst: []u8) void {
    rng.bytes(dst);
    for (dst) |*b| if (b.* & 0x7f == 0x7f) {
        b.* ^= 1;
    };
}

/// Every routed-expert tensor of `g` in `fmt`, random but finite, plus one unrelated tensor per layer among them.
fn model(mem: std.mem.Allocator, rng: std.Random, fmt: sf.Format, g: lay.Geometry, scale: st.DType) !std.ArrayList(Tensor) {
    var out: std.ArrayList(Tensor) = .empty;
    for (0..g.layers) |layer| {
        for (0..g.experts) |e| for (0..3) |proj| for (lay.roles(fmt)) |role| {
            const s = lay.stored(fmt, g, proj, role, scale);
            const n = try lay.tensorBytes(fmt, g, proj, role, scale);
            const bytes = try mem.alloc(u8, n);
            switch (role) {
                .weight => if (fmt == .nvfp4) rng.bytes(bytes) else randomScaleBytes(rng, bytes),
                .scale => if (fmt == .nvfp4) randomScaleBytes(rng, bytes) else for (0..n / s.dtype.size()) |i| {
                    const v: f32 = (1 + rng.float(f32)) * (1.0 / 256.0);
                    const bits: u32 = @bitCast(v);
                    if (s.dtype == .f32) std.mem.writeInt(u32, bytes[4 * i ..][0..4], bits, .little) else std.mem.writeInt(u16, bytes[2 * i ..][0..2], @intCast(bits >> 16), .little);
                },
                .global => std.mem.writeInt(u32, bytes[0..4], @bitCast(0.25 + rng.float(f32)), .little),
            }
            const dims: []const usize = if (role == .global) (if (e % 2 == 0) &.{} else &.{1}) else try mem.dupe(usize, s.dims[0..s.rank]);
            const name = try std.fmt.allocPrint(mem, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ ns, layer, e, sf.projections[proj], lay.tail(fmt, role) });
            try out.append(mem, .{ .name = name, .dtype = s.dtype, .dims = dims, .bytes = bytes, .layer = layer });
            if (e == 1 and proj == 0 and role == .weight) {
                const other = try std.fmt.allocPrint(mem, "{s}layers.{d}.self_attn.q_proj.weight", .{ ns, layer });
                const ob = try mem.alloc(u8, 2 * 64 * 64);
                @memset(ob, 0);
                try out.append(mem, .{ .name = other, .dtype = .bf16, .dims = &.{ 64, 64 }, .bytes = ob, .layer = layer });
            }
        };
    }
    return out;
}

/// Split by layer parity into two shards; shard 1 opens with a 3-page tensor, so its window starts past offset 0.
fn shards(mem: std.mem.Allocator, tensors: []const Tensor) !struct { files: [2]File, list: [2]lay.Shard } {
    var parts: [2]std.ArrayList(Tensor) = .{ .empty, .empty };
    const filler = try mem.alloc(u8, 3 * page);
    @memset(filler, 0);
    try parts[1].append(mem, .{ .name = ns ++ "embed_tokens.weight", .dtype = .bf16, .dims = &.{ 96, 64 }, .bytes = filler, .layer = 1 });
    for (tensors) |t| try parts[t.layer % 2].append(mem, t);
    const f0 = try writeFile(mem, parts[0].items);
    const f1 = try writeFile(mem, parts[1].items);
    return .{ .files = .{ f0, f1 }, .list = .{ f0.shard, f1.shard } };
}

fn find(tensors: []const Tensor, name: []const u8) usize {
    for (tensors, 0..) |t, i| if (std.mem.eql(u8, t.name, name)) return i;
    unreachable;
}

fn checkMap(m: *const lay.Map, files: []const File, tensors: []const Tensor) !void {
    var bases: [2][]const u8 = undefined;
    for (m.windows, 0..) |w, i| {
        try std.testing.expect(w.lo % m.page == 0 and w.len % m.page == 0 and w.len > 0);
        try std.testing.expect(w.lo + w.len <= files[i].bytes.len);
        bases[i] = files[i].bytes[@intCast(w.lo)..][0..@intCast(w.len)];
    }
    const staging = try a.alloc(u8, @intCast(m.staged));
    defer a.free(staging);
    var whole: [2][]const u8 = .{ files[0].bytes, files[1].bytes };
    try m.stage(whole[0..m.windows.len], staging);
    var in_place: u64 = 0;
    var copied: u64 = 0;
    var nb: [320]u8 = undefined;
    for (0..m.geometry.layers) |layer| for (0..m.geometry.experts) |e| for (0..3) |proj| for (lay.roles(m.fmt)) |role| {
        const s = m.slot(layer, e, proj, role);
        try std.testing.expectEqual(s.file % lay.word != 0, s.copied);
        if (s.copied) {
            try std.testing.expect(s.offset % lay.section == 0);
            copied += s.bytes;
        } else in_place += s.bytes;
        const name = try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ ns, layer, e, sf.projections[proj], lay.tail(m.fmt, role) });
        try std.testing.expectEqualSlices(u8, tensors[find(tensors, name)].bytes, try m.view(bases[0..m.windows.len], staging, s));
    };
    try std.testing.expectEqual(in_place, m.in_place);
    try std.testing.expectEqual(copied, m.copied);
    try std.testing.expectEqual((try lay.routedBytes(m.fmt, m.geometry, m.fp8_scale)).total, in_place + copied);
    try std.testing.expect(m.staged >= copied and m.staged % lay.section == 0);
    try std.testing.expect(m.mapped >= in_place);
}

test "Qwen4 Metal safetensors experts: the zero-copy map wraps aligned tensors in page windows and stages the rest" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(0x3e7a1);
    const rng = prng.random();
    const g: lay.Geometry = .{ .layers = 2, .experts = 8, .top = 2, .hidden = 64, .intermediate = 32 };
    var list = try model(mem, rng, .nvfp4, g, .f32);
    list.items[5].pad = 1;
    list.items[40].pad = 3;
    list.items[77].pad = 2;
    const set = try shards(mem, list.items);
    var m = try lay.mapPlan(a, .nvfp4, g, ns, &set.list, page);
    defer m.deinit(a);
    try std.testing.expect(m.copied > 0 and m.in_place > 0);
    try std.testing.expect(m.windows[0].lo != m.windows[1].lo);
    try checkMap(&m, &set.files, list.items);
    const b = try lay.budget(&m, try lay.planLayout(16, g.experts, g.top));
    try std.testing.expectEqual(m.mapped + m.staged + b.plan, b.total);
    try std.testing.expect(lay.fits(b, b.total) and !lay.fits(b, b.total - 1));

    for ([_]st.DType{ .f32, .bf16 }) |dt| {
        const g8: lay.Geometry = .{ .layers = 2, .experts = 4, .top = 2, .hidden = 128, .intermediate = 128 };
        const l8 = try model(mem, rng, .fp8_block128, g8, dt);
        const s8 = try shards(mem, l8.items);
        var m8 = try lay.mapPlan(a, .fp8_block128, g8, ns, &s8.list, lay.apple_page);
        defer m8.deinit(a);
        try std.testing.expectEqual(dt, m8.fp8_scale);
        // F32 tables keep every tensor word-aligned; 2-byte BF16 tables shift those after them, which get staged.
        if (dt == .f32) try std.testing.expectEqual(@as(u64, 0), m8.copied) else try std.testing.expect(m8.copied > 0);
        try checkMap(&m8, &s8.files, l8.items);
    }
}

test "Qwen4 Metal safetensors experts: the zero-copy map refuses missing, duplicated, misshapen and mixed tensors" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const rng = prng.random();
    const g: lay.Geometry = .{ .layers = 2, .experts = 4, .top = 2, .hidden = 64, .intermediate = 32 };
    const base = try model(mem, rng, .nvfp4, g, .f32);
    const gone = ns ++ "layers.1.mlp.experts.3.down_proj.weight_scale_2";
    var missing = try base.clone(mem);
    _ = missing.orderedRemove(find(missing.items, gone));
    const s_missing = try shards(mem, missing.items);
    try std.testing.expectError(error.Qwen4MetalExpertTensor, lay.mapPlan(a, .nvfp4, g, ns, &s_missing.list, page));
    var dup = try base.clone(mem);
    var copy = dup.items[find(dup.items, gone)];
    copy.layer = 0;
    try dup.append(mem, copy);
    const s_dup = try shards(mem, dup.items);
    try std.testing.expectError(error.Qwen4MetalExpertShard, lay.mapPlan(a, .nvfp4, g, ns, &s_dup.list, page));
    var bent = try base.clone(mem);
    const at = find(bent.items, ns ++ "layers.0.mlp.experts.2.up_proj.weight_scale");
    bent.items[at].dims = &.{ 64, 2 };
    const s_bent = try shards(mem, bent.items);
    try std.testing.expectError(error.Qwen4MetalExpertTensor, lay.mapPlan(a, .nvfp4, g, ns, &s_bent.list, page));
    const ok = try shards(mem, base.items);
    try std.testing.expectError(error.Qwen4MetalExpertShard, lay.mapPlan(a, .nvfp4, g, ns, &ok.list, 3000));
    try std.testing.expectError(error.Qwen4MetalExpertTensor, lay.mapPlan(a, .nvfp4, g, ns, ok.list[0..1], page));
    try std.testing.expectError(error.Qwen4MetalExpertFormat, lay.mapPlan(a, .bf16_per_expert, g, ns, &ok.list, page));
    var short = ok.list;
    short[1].len = short[1].data + 16;
    try std.testing.expectError(error.Qwen4MetalExpertShard, lay.mapPlan(a, .nvfp4, g, ns, &short, page));
    short = ok.list;
    short[1].len -= 1;
    try std.testing.expectError(error.Qwen4MetalExpertShard, lay.mapPlan(a, .nvfp4, g, ns, &short, page));
    short = ok.list;
    short[0].data = short[0].len + 1;
    try std.testing.expectError(error.Qwen4MetalExpertShard, lay.mapPlan(a, .nvfp4, g, ns, &short, page));

    const g8: lay.Geometry = .{ .layers = 2, .experts = 2, .top = 1, .hidden = 128, .intermediate = 128 };
    var mixed = try model(mem, rng, .fp8_block128, g8, .f32);
    const bf = try model(mem, rng, .fp8_block128, g8, .bf16);
    const swap = find(mixed.items, ns ++ "layers.1.mlp.experts.1.gate_proj.weight_scale_inv");
    mixed.items[swap] = bf.items[find(bf.items, mixed.items[swap].name)];
    const s_mixed = try shards(mem, mixed.items);
    try std.testing.expectError(error.Qwen4MetalExpertTensor, lay.mapPlan(a, .fp8_block128, g8, ns, &s_mixed.list, page));
}

fn projView(m: *const lay.Map, bases: []const []const u8, layer: usize, e: usize, p: usize) !ref.Proj {
    const d = m.geometry.dims(p);
    var out: ref.Proj = .{ .fmt = m.fmt, .n = d.n, .k = d.k, .weight = try m.view(bases, &.{}, m.slot(layer, e, p, .weight)), .scale = try m.view(bases, &.{}, m.slot(layer, e, p, .scale)) };
    if (m.fmt == .nvfp4) {
        out.global = @bitCast(std.mem.readInt(u32, (try m.view(bases, &.{}, m.slot(layer, e, p, .global)))[0..4], .little));
    } else out.scale_dtype = m.fp8_scale;
    return out;
}

/// One expert recomputed from dense dequantized matrices with its own loops, against `ref.expertForward`.
fn denseExpert(mem: std.mem.Allocator, e: ref.Expert, x: []const f64, scratch: []f64, y: []f64) !void {
    const inter = e.gate.n;
    const k = x.len;
    const wg = try mem.alloc(f64, inter * k);
    const wu = try mem.alloc(f64, inter * k);
    const wd = try mem.alloc(f64, k * inter);
    try e.gate.dequant(wg);
    try e.up.dequant(wu);
    try e.down.dequant(wd);
    const h = try mem.alloc(f64, inter);
    for (h, 0..) |*v, j| {
        var gs: f64 = 0;
        var us: f64 = 0;
        for (0..k) |c| gs += wg[j * k + c] * x[c];
        for (0..k) |c| us += wu[j * k + c] * x[c];
        v.* = gs / (1 + @exp(-gs)) * us;
    }
    try ref.expertForward(e, x, scratch, y);
    for (y, 0..) |got, r| {
        var acc: f64 = 0;
        for (h, 0..) |v, j| acc += wd[r * inter + j] * v;
        try std.testing.expectEqual(@as(u64, @bitCast(acc)), @as(u64, @bitCast(got)));
    }
}

test "Qwen4 Metal safetensors experts: the plan-driven forward over mapped views equals the naive row loop bit for bit" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var prng: std.Random.DefaultPrng = .init(0xf0a4);
    const rng = prng.random();
    const shapes = [_]struct { fmt: sf.Format, g: lay.Geometry }{
        .{ .fmt = .nvfp4, .g = .{ .layers = 2, .experts = 8, .top = 4, .hidden = 64, .intermediate = 32 } },
        .{ .fmt = .fp8_block128, .g = .{ .layers = 2, .experts = 4, .top = 3, .hidden = 128, .intermediate = 128 } },
    };
    for (shapes) |sh| {
        const g = sh.g;
        const list = try model(mem, rng, sh.fmt, g, .f32);
        const set = try shards(mem, list.items);
        var m = try lay.mapPlan(a, sh.fmt, g, ns, &set.list, page);
        defer m.deinit(a);
        try std.testing.expectEqual(@as(u64, 0), m.copied);
        var bases: [2][]const u8 = undefined;
        for (m.windows, 0..) |w, i| bases[i] = set.files[i].bytes[@intCast(w.lo)..][0..@intCast(w.len)];
        const experts = try mem.alloc(ref.Expert, g.experts);
        for (experts, 0..) |*e, i| e.* = .{ .gate = try projView(&m, &bases, 1, i, 0), .up = try projView(&m, &bases, 1, i, 1), .down = try projView(&m, &bases, 1, i, 2) };
        const rows = 5;
        const ids = try mem.alloc(u32, rows * g.top);
        for (0..rows) |r| for (0..g.top) |s| {
            ids[r * g.top + s] = @intCast((r * 3 + s * 5 + 1) % g.experts);
        };
        const route = try mem.alloc(f64, ids.len);
        for (route) |*w| w.* = rng.float(f64);
        const x = try mem.alloc(f64, rows * g.hidden);
        for (x) |*v| v.* = rng.float(f64) * 2 - 1;
        const l = try lay.planLayout(rows, g.experts, g.top);
        var plan: ref.Plan = .{ .counts = try mem.alloc(u32, g.experts), .offsets = try mem.alloc(u32, g.experts + 1), .members = try mem.alloc(u32, l.pairs), .items = try mem.alloc(ref.Item, l.item_cap) };
        try ref.buildPlan(ids, rows, g.top, g.experts, &plan);
        const scratch = try mem.alloc(f64, 2 * g.intermediate);
        const pair_out = try mem.alloc(f64, l.pairs * g.hidden);
        const got = try mem.alloc(f64, rows * g.hidden);
        try ref.routedForward(&plan, experts, g.top, route, x, g.hidden, scratch, pair_out, got);

        const want = try mem.alloc(f64, rows * g.hidden);
        @memset(want, 0);
        const y = try mem.alloc(f64, g.hidden);
        for (0..rows) |r| for (0..g.top) |s| {
            const p = r * g.top + s;
            try ref.expertForward(experts[ids[p]], x[r * g.hidden ..][0..g.hidden], scratch, y);
            for (want[r * g.hidden ..][0..g.hidden], y) |*o, v| o.* += route[p] * v;
        };
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(want)));
        try denseExpert(mem, experts[0], x[0..g.hidden], scratch, y);
        var nonzero: usize = 0;
        for (got) |v| nonzero += @intFromBool(v != 0 and std.math.isFinite(v));
        try std.testing.expect(nonzero > got.len / 2);
        try std.testing.expectError(error.Qwen4RouterShape, ref.routedForward(&plan, experts, g.top, route[1..], x, g.hidden, scratch, pair_out, got));
    }
}
