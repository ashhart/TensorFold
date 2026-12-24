//! Page skipping on Metal under gates 1-4: every output byte of the dense split it replaces, at three reaches.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const attention = tf.shared_attention;
const page_skip = tf.page_skip_metal;
const Ref = page_skip.Ref;
const base = "core skip ";

const heads = 4;
const kv_heads = 2;
const D = 64;
const outputs = heads * D;
const capacity = 131_072;
const page_keys = page_skip.page_keys;
const scale: f32 = 0.125; // 1 / sqrt(D)

/// The served reach, one that leaves the ties' pushing page unread, and one that refuses most heads.
const reaches = [_]f32{ 30, 12, 4 };

/// Rows, outputs a row, keys. The last two fill a 131,072-key cache and the 16 rows a call takes.
const served_shapes = [_]c.Shape{
    .{ .rows = 5, .n = outputs, .k = 1100 },
    .{ .rows = 3, .n = outputs, .k = 4096 },
    .{ .rows = 1, .n = outputs, .k = capacity },
    .{ .rows = 16, .n = outputs, .k = 40_000 },
};

/// peaked: each head leans on one page. window: the newest keys and 8 sinks. ties: bf16 ties. flat: equal scores.
const Scene = enum { peaked, window, ties, flat };

/// A control's edit of the kernels' text, which gate 3 must catch.
const Fault = enum { none, quarter_ulp_alone, unread_owes_nothing };

const Edit = struct { from: []const u8, to: []const u8 };

fn edit(f: Fault) ?Edit {
    return switch (f) {
        .none => null,
        .quarter_ulp_alone => .{ .from = "    sure = sure && TF_OUT(least) == TF_OUT(most);\n", .to = "" },
        .unread_owes_nothing => .{ .from = "const float mass = w * 256.25f,", .to = "const float mass = w * 0.0f," },
    };
}

fn none(_: c.Shape) usize {
    return 0;
}

const Entry = struct { scene: Scene, out: attention.Output = .bf16, fault: Fault = .none, name: []const u8 };

pub const Skip = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    entry: Entry,
    dense: attention.Attention,
    skip: page_skip.PageSkip,
    env: page_skip.Envelopes,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    q: Ref = undefined,
    k: Ref = undefined,
    v: Ref = undefined,
    mask: Ref = undefined,
    outs: [reaches.len]Ref = undefined,
    plain: Ref = undefined, // the dense split's outputs
    tallies: [reaches.len]page_skip.Tally = @splat(.{}),
    want: []u8 = &.{},
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, entry: Entry) !Skip {
        const shape: page_skip.Shape = .{ .query_heads = heads, .kv_heads = kv_heads, .head_dim = D, .capacity = capacity, .output = entry.out };
        const dense = try attention.Attention.init(a, device, shape);
        errdefer dense.deinit();
        const text = try page_skip.source(a, shape);
        defer a.free(text);
        var skip = if (edit(entry.fault)) |x| blk: {
            if (std.mem.count(u8, text, x.from) != 1) return error.ControlEditMissing;
            const planted = try std.mem.replaceOwned(u8, a, text, x.from, x.to);
            defer a.free(planted);
            break :blk try page_skip.PageSkip.fromText(device, dense, planted);
        } else try page_skip.PageSkip.fromText(device, dense, text);
        errdefer skip.deinit();
        const env = try page_skip.Envelopes.init(device, shape);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .entry = entry, .dense = dense, .skip = skip, .env = env };
    }

    pub fn deinit(p: *Skip) void {
        p.a.free(p.want);
        p.env.deinit();
        p.skip.deinit();
        p.dense.deinit();
        p.rig.deinit();
    }

    fn elem(p: *const Skip) c.Elem {
        return if (p.entry.out == .f32) .f32 else .bf16;
    }

    pub fn kernel(p: *Skip) g.Kernel {
        const spec: c.Spec = .{
            .name = p.entry.name,
            .accum = .none,
            .depth = none,
            .out = p.elem(),
            .replaces = "tf_shared_lane_attention_split and its merge",
            .nan = .{ .stated = "a page holding a NaN or an infinity is always read: the dense split's outputs, NaN for NaN" },
            .tiles = .{ .{}, .{}, .{ .size = page_keys } },
            .served = &served_shapes,
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "the dense split's own bits; it has no sums of its own" },
        };
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = if (p.entry.fault == .none) null else .shapes };
    }

    const vt = g.hooks(Skip);

    fn stride(p: *const Skip) usize {
        return p.shape.k + 3;
    }

    fn outBytes(p: *const Skip) usize {
        return p.shape.rows * outputs * c.size(p.elem());
    }

    pub fn prepare(p: *Skip, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != outputs or shape.k == 0 or shape.k > capacity) return false;
        p.rig.reset();
        p.shape = shape;
        p.fill = fill;
        var arena: std.heap.ArenaAllocator = .init(p.a);
        defer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const keys = shape.k;
        const centres = try a.alloc(f32, (keys + page_keys - 1) / page_keys * kv_heads * D);
        for (0..centres.len / D) |i| direction(r, centres[i * D ..][0..D]);
        const k = try a.alloc(u16, keys * kv_heads * D);
        const v = try a.alloc(u16, keys * kv_heads * D);
        const q = try a.alloc(u16, shape.rows * outputs);
        try cache(a, r, centres, k, v);
        p.queries(r, centres, q);
        if (p.tied()) ties(centres, k, v);
        if (fill == .nonfinite) { // KV head 0 loses every output, KV head 1 one query head's
            k[keys / 2 * kv_heads * D + 5] = 0x7fc0;
            v[keys / 3 * kv_heads * D + 7] = 0x7f80;
            q[(shape.rows - 1) * outputs + 3 * D + 2] = 0xff80;
        }
        p.q = ref(try p.rig.input(std.mem.sliceAsBytes(q)));
        p.k = ref(try p.rig.input(std.mem.sliceAsBytes(k)));
        p.v = ref(try p.rig.input(std.mem.sliceAsBytes(v)));
        p.mask = ref(try p.rig.input(try p.visible(a)));
        for (&p.outs) |*o| o.* = ref(try p.rig.output(p.outBytes()));
        p.plain = ref(try p.rig.scratch(p.outBytes()));
        return true;
    }

    fn tied(p: *const Skip) bool {
        return p.entry.scene == .ties and p.shape.k >= 1100;
    }

    /// Keys a window scene's row sees besides the 8 sinks.
    fn window(p: *const Skip) usize {
        return @min(20_000, p.shape.k / 2);
    }

    /// Decode rows: each sees one key more than the row before it.
    fn visible(p: *const Skip, a: std.mem.Allocator) ![]u8 {
        const keys = p.shape.k;
        const mask = try a.alloc(u8, p.shape.rows * p.stride());
        for (0..p.shape.rows) |row| {
            const end = keys - @min(keys - 1, p.shape.rows - 1 - row);
            for (mask[row * p.stride() ..][0..p.stride()], 0..) |*on, key| {
                on.* = @intFromBool(key < end and (p.entry.scene != .window or key < 8 or key + p.window() >= end));
            }
        }
        return mask;
    }

    /// Each query leans on one page's centre: page 1 for ties, one of the newest in a window, any page otherwise.
    fn queries(p: *const Skip, r: std.Random, centres: []const f32, q: []u16) void {
        const pages = centres.len / (kv_heads * D);
        const gain: f32 = switch (p.entry.scene) {
            .peaked, .ties => 11,
            .window => 2,
            .flat => 0,
        };
        for (0..p.shape.rows * heads) |i| {
            const kh = i % heads / (heads / kv_heads);
            const newest = @min(pages, 1 + p.window() / (2 * page_keys));
            const page = if (p.tied()) 1 else if (p.entry.scene == .window) pages - 1 - r.uintLessThan(usize, newest) else r.uintLessThan(usize, pages);
            for (q[i * D ..][0..D], centres[(page * kv_heads + kh) * D ..][0..D]) |*w, x| w.* = c.toBf16(gain * x);
        }
    }

    pub fn run(p: *Skip) !void {
        p.env.truncate(0);
        for (reaches, p.outs, &p.tallies, 0..) |reach, out, *tally, i| {
            const pass = p.rig.begin();
            p.encode(pass.e, reach, out, i == 0) catch |err| return p.rig.cancel(pass, err);
            try p.rig.finish(pass);
            tally.* = p.skip.tally(p.shape.rows, p.shape.k);
        }
    }

    /// The first pass also seals, in two steps, as a growing cache does.
    fn encode(p: *Skip, e: mtl.ComputeEncoder, reach: f32, out: Ref, first: bool) !void {
        if (first) {
            for ([_]usize{ p.shape.k / 2, p.shape.k }) |keys| try p.skip.seal(e, &p.env, keys, p.k, p.v);
            try p.moved(e, out);
        }
        p.skip.reach = reach;
        try p.skip.encode(e, p.env, p.shape.rows, p.shape.k, p.stride(), scale, p.q, p.k, p.v, p.mask, out);
    }

    /// A view starting one key on holds other rows than the sealed pages': refused before anything is encoded.
    fn moved(p: *Skip, e: mtl.ComputeEncoder, out: Ref) !void {
        if (p.env.sealed == 0) return;
        const k: Ref = .{ .buf = p.k.buf, .off = p.k.off + kv_heads * D * 2 };
        if (p.skip.encode(e, p.env, p.shape.rows, p.shape.k - 1, p.stride(), scale, p.q, k, p.v, p.mask, out)) |_| {
            return error.MovedViewTaken;
        } else |err| if (err != error.StalePageEnvelopes) return err;
    }

    /// A run that left nothing unread, or was never refused where a tie is due, would prove nothing.
    fn exercised(p: *const Skip) !void {
        if (p.fill != .random or p.shape.k < 4096) return;
        const far = p.tallies[0];
        switch (p.entry.scene) {
            .peaked => if (far.unread == 0) return error.NothingSkipped,
            .window => if (far.blind == 0) return error.NothingSkipped,
            .ties => {
                if (far.unread == 0) return error.NothingSkipped;
                if (p.entry.fault == .none and p.tallies[1].refused == 0) return error.NothingRefused;
            },
            .flat => if (far.unread > 0) return error.FlatPageSkipped,
        }
    }

    /// The dense split's outputs once for each reach.
    pub fn replaced(p: *Skip) ![]const u8 {
        try p.exercised();
        const pass = p.rig.begin();
        p.dense.encodeSplit(pass.e, p.shape.rows, p.shape.k, p.stride(), scale, p.q, p.k, p.v, p.mask, p.plain) catch |err| return p.rig.cancel(pass, err);
        try p.rig.finish(pass);
        const once = p.plain.buf.contents()[p.plain.off..][0..p.outBytes()];
        p.a.free(p.want);
        p.want = &.{};
        p.want = try p.a.alloc(u8, reaches.len * once.len);
        for (0..reaches.len) |i| @memcpy(p.want[i * once.len ..][0..once.len], once);
        return p.want;
    }

    pub fn count(p: *Skip) usize {
        return reaches.len * p.shape.rows * outputs;
    }

    pub fn reference(_: *Skip, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(p: *Skip, _: g.Gate) !?[]const u8 {
        const want = try p.replaced();
        const got = try p.rig.outputBytes();
        var finite: usize = 0;
        for (0..p.count()) |i| {
            const w = c.read(p.elem(), want, i);
            const h = c.read(p.elem(), got, i);
            finite += @intFromBool(std.math.isFinite(w));
            if (w == h or (std.math.isNan(w) and std.math.isNan(h))) continue;
            return try std.fmt.bufPrint(&p.msg, "output {d} is {e}, the dense split gives {e}", .{ i, h, w });
        }
        if (finite == 0 or finite == p.count()) return try std.fmt.bufPrint(&p.msg, "{d} of {d} outputs are finite: no proof", .{ finite, p.count() });
        return null;
    }
};

fn ref(r: rig_.Ref) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

/// A random direction of length sqrt(D).
fn direction(r: std.Random, out: *[D]f32) void {
    var size: f32 = 0;
    for (out) |*x| {
        x.* = r.float(f32) * 2 - 1;
        size += x.* * x.*;
    }
    const to = @sqrt(@as(f32, D) / size);
    for (out) |*x| x.* *= to;
}

/// Keys within 0.05 of their page's centre a channel, and values up to 1.7, from slices of one noise table.
fn cache(a: std.mem.Allocator, r: std.Random, centres: []const f32, k: []u16, v: []u16) !void {
    const noise = try a.alloc(f32, 1 << 16);
    for (noise) |*x| x.* = r.float(f32) * 2 - 1;
    for (0..k.len / D) |i| { // a KV head of a key
        const page = i / (page_keys * kv_heads);
        const centre = centres[(page * kv_heads + i % kv_heads) * D ..][0..D];
        const away = noise[r.uintLessThan(usize, noise.len - D)..][0..D];
        const held = noise[r.uintLessThan(usize, noise.len - D)..][0..D];
        for (k[i * D ..][0..D], v[i * D ..][0..D], centre, away, held) |*kw, *vw, x, n, h| {
            kw.* = c.toBf16(x + 0.05 * n);
            vw.* = c.toBf16(1.7 * h);
        }
    }
}

/// Page 1 averages 1 or, in the even channels, a bf16 tie above it; page 3, 14 nats down, pushes each tie over.
fn ties(centres: []const f32, k: []u16, v: []u16) void {
    for (0..page_keys * kv_heads) |i| for (0..D) |d| {
        const key = i / kv_heads;
        const x = centres[(kv_heads + i % kv_heads) * D + d];
        const tie = (page_keys * kv_heads + i) * D + d;
        const push = (3 * page_keys * kv_heads + i) * D + d;
        k[tie] = c.toBf16(x);
        v[tie] = if (d % 2 == 0 and key % 2 == 1) 0x3f81 else 0x3f80;
        k[push] = c.toBf16(x * (1 - 14.0 / 88.0)); // 11 |x|^2 / sqrt(D) = 88
        if (d % 2 == 0) v[push] = 0x4000;
    };
}

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Skip) = .empty,

    const list = [_]Entry{
        .{ .scene = .peaked, .name = base ++ "peaked heads" },
        .{ .scene = .peaked, .out = .f32, .name = base ++ "peaked heads, fp32 outputs" },
        .{ .scene = .window, .name = base ++ "sliding window" },
        .{ .scene = .ties, .name = base ++ "bf16 ties" },
        .{ .scene = .flat, .name = base ++ "flat heads" },
        .{ .scene = .ties, .fault = .quarter_ulp_alone, .name = base ++ "control: under a quarter of a bf16 step, no more" },
        .{ .scene = .window, .fault = .unread_owes_nothing, .name = base ++ "control: unread pages owe nothing" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy(); // a later entry's failure frees the probes already registered
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Skip);
            errdefer a.destroy(p);
            p.* = try Skip.init(a, device, queue, entry);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
