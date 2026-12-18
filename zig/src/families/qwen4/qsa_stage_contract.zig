//! Staged prep Cases: its five stores against binary64 nodes, the blits' raw bytes, its ring slots and launch bounds.
const std = @import("std");
const stage = @import("metal_attention_stage.zig");
pub const reference = @import("qsa_norm_reference.zig");
pub const Control = @import("qsa_control_source.zig").Control;
const g = reference.geometry;
pub const Part = enum { query, key, index, value, index_key };
/// Cache rings hold `slots` rows; a dispatch writes rows from `start` and every other slot keeps `sentinel`'s bytes.
pub const slots: usize = 136;
pub const start: usize = 5;
pub const sentinel: u16 = 0xc0a5;
pub const max_rows: usize = 128;

/// The staged dispatch the engine encodes for `rows`: threadgroups (x, y, z), then threads per group.
pub fn launch(rows: usize) [4]usize {
    return .{ 1, g.heads + g.kv + g.index_heads + stage.extraGroups(g), rows, stage.threads };
}

/// BF16 elements of a store's buffer: rows for Q and the index query, every ring slot for K, V and the index key.
pub fn elements(part: Part, rows: usize) usize {
    return switch (part) {
        .query => rows * g.heads * 256,
        .index => rows * g.index_heads * g.index_dim,
        .key, .value => slots * g.kv * 256,
        .index_key => slots * g.index_dim,
    };
}

/// Byte offset the engine binds a store at: slot `start` of a ring, zero for the per-row stores.
pub fn offset(part: Part) usize {
    return switch (part) {
        .query, .index => 0,
        .key, .value => start * g.kv * 256 * 2,
        .index_key => start * g.index_dim * 2,
    };
}

fn decode(bits: u16) f64 {
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

pub const Fixture = struct {
    part: Part,
    rows: usize,
    norm: reference.Fixture,
    want: []f64,
    errors: []f64,
    bits: []u16,
    exact: []bool,
    /// The prep's binary64 nodes for Q, K and the index query; the blits' bytes for V and the index key, by slot.
    pub fn make(a: std.mem.Allocator, part: Part, rows: usize, fill: @import("core").contract.gates.Fill, seed: u64) !Fixture {
        const copy = part == .value or part == .index_key;
        const inner: reference.Part = switch (part) {
            .query => .query,
            .index => .index,
            else => .key,
        };
        const norm = try reference.Fixture.make(a, inner, rows, if (copy and fill == .nonfinite) .random else fill, seed);
        const x = std.mem.bytesAsSlice(u16, norm.inputs[0]);
        const pw = g.projectionWidth();
        const v_col = (2 * g.heads + g.kv) * 256;
        const ik_col = 2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim;
        if (copy and fill == .nonfinite) {
            const at = (rows - 1) * pw + if (part == .value) v_col else ik_col;
            for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }, 0..) |v, i| x[at + i] = v;
        }
        const n = elements(part, rows);
        var f: Fixture = .{ .part = part, .rows = rows, .norm = norm, .want = try a.alloc(f64, n), .errors = try a.alloc(f64, n), .bits = try a.alloc(u16, n), .exact = try a.alloc(bool, n) };
        @memset(f.want, decode(sentinel));
        @memset(f.errors, 0);
        @memset(f.bits, sentinel);
        @memset(f.exact, true);
        const base = offset(part) / 2;
        switch (part) {
            .query, .key, .index => for (norm.want, norm.errors, base..) |w, e, i| {
                f.want[i] = w;
                f.errors[i] = e;
                f.exact[i] = false;
            },
            .value => for (0..rows) |r| for (0..g.kv) |h| for (0..256) |d| {
                f.bits[base + (r * g.kv + h) * 256 + d] = x[r * pw + v_col + h * 256 + d];
            },
            .index_key => for (0..rows) |r| for (0..g.index_dim) |d| {
                f.bits[base + r * g.index_dim + d] = x[r * pw + ik_col + d];
            },
        }
        if (copy) for (f.bits, f.want) |b, *w| {
            w.* = decode(b);
        };
        return f;
    }
    /// The normed nodes recomputed under `acc` and `order`; exact nodes keep their bytes.
    pub fn simulate(f: Fixture, a: std.mem.Allocator, acc: @import("core").contract.spec.Accum, order: @import("core").contract.rows.Order, out: []f64) !void {
        @memcpy(out, f.want);
        if (f.part == .value or f.part == .index_key) return;
        const errors = try a.alloc(f64, f.norm.want.len);
        defer a.free(errors);
        const base = offset(f.part) / 2;
        try f.norm.compute(acc, order, out[base..][0..f.norm.want.len], errors);
    }
    /// The first output that misses: exact nodes by their bytes, normed nodes by class and then their bound.
    pub fn compare(f: Fixture, out: []const u8, why: []u8) ?[]const u8 {
        const c = @import("core").contract.spec;
        if (out.len != 2 * f.want.len) return std.fmt.bufPrint(why, "{d} output bytes where the oracle has {d}", .{ out.len, 2 * f.want.len }) catch why;
        for (f.want, f.errors, f.bits, f.exact, 0..) |w, e, b, exact, i| {
            const got = std.mem.readInt(u16, out[2 * i ..][0..2], .little);
            if (exact) {
                if (got != b) return std.fmt.bufPrint(why, "element {d} is 0x{x:0>4} where the oracle's bytes are 0x{x:0>4}", .{ i, got, b }) catch why;
                continue;
            }
            const v = decode(got);
            if (c.classOf(v) != c.classOf(w)) return std.fmt.bufPrint(why, "element {d} is {t} where float64 gives {t}", .{ i, c.classOf(v), c.classOf(w) }) catch why;
            if (c.classOf(w) == .finite and v != w and !(@abs(v - w) <= e)) return std.fmt.bufPrint(why, "element {d} is {e:.6} where float64 gives {e:.6} within {e:.3}", .{ i, v, w, e }) catch why;
        }
        return null;
    }
    /// Non-finite oracle outputs among the stores the dispatch writes; the gate needs some and not all.
    pub fn planted(f: Fixture) [2]usize {
        var count: usize = 0;
        var written: usize = 0;
        const base = offset(f.part) / 2;
        const len = if (f.part == .query or f.part == .index) f.want.len else f.rows * @divExact(f.want.len, slots);
        for (f.want[base..][0..len]) |w| {
            written += 1;
            if (!std.math.isFinite(w)) count += 1;
        }
        return .{ count, written };
    }
};

/// A Case per store and control; `B` binds the fixture, dispatches and reports the launch it made.
pub fn Case(comptime ct: type, comptime B: type) type {
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        part: Part = .query,
        control: Control = .production,
        label: [160]u8 = undefined,
        why: [200]u8 = undefined,
        arena: ?std.heap.ArenaAllocator = null,
        fixture: Fixture = undefined,
        repeat: u32 = 0,
        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            if (s.arena) |*a| a.deinit();
        }
        fn depth(_: ct.spec.Shape) usize {
            return 256;
        }
        pub fn copies(part: Part) bool {
            return part == .value or part == .index_key;
        }
        pub fn kernel(s: *Self) ct.gates.Kernel {
            const name = std.fmt.bufPrint(&s.label, "{s} Qwen4 QSA stage {t} {t}", .{ B.name, s.part, s.control }) catch unreachable;
            return .{ .ctx = s, .vt = &vt, .control = switch (s.control) {
                .production => null,
                .nan => .nonfinite,
                .repeat => .repeat,
                .tail => .shapes,
                .sums => .sums,
            }, .spec = .{
                .name = name,
                .accum = if (copies(s.part)) .none else .f32,
                .out = .bf16,
                .depth = depth,
                .tiles = .{ .{ .size = 16 }, .{}, .{} },
                .served = B.served,
                .sums = .{ .bf16 = 0, .exact = false, .why = "BF16 normalization can mask BF16 sums; the fixture separates F16 square-sum overflow." },
            } };
        }
        const vt = ct.gates.hooks(Self);
        pub fn prepare(s: *Self, shape: ct.spec.Shape, fill: ct.gates.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > max_rows or shape.n != 24 or shape.k != 4) return false;
            s.rig.reset();
            if (s.arena) |*a| a.deinit();
            s.arena = .init(s.a);
            s.repeat = 0;
            s.fixture = try Fixture.make(s.arena.?.allocator(), s.part, shape.rows, fill, seed);
            try s.backend.bind(&s.rig, s.fixture);
            return true;
        }
        pub fn count(s: *Self) usize {
            return s.fixture.want.len;
        }
        pub fn run(s: *Self) !void {
            try s.backend.launch(&s.rig, s.fixture, s.control, s.repeat);
            s.repeat += 1;
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            @memcpy(want, s.fixture.want);
            for (want, mag) |v, *m| m.* = @abs(v);
        }
        pub fn bounds(s: *Self, _: []const f64, _: []const f64, out: []f64) !void {
            @memcpy(out, s.fixture.errors);
        }
        pub fn simulate(s: *Self, acc: ct.spec.Accum, order: ct.rows.Order, out: []f64) !void {
            try s.fixture.simulate(s.a, acc, order, out);
        }
        /// Gates 1 and 3: the bytes against the oracle, then the dispatch against the staged launch record.
        pub fn check(s: *Self, gate: ct.gates.Gate) !?[]const u8 {
            if (gate == .nonfinite) {
                const p = s.fixture.planted();
                if (p[0] == 0 or p[0] == p[1]) return std.fmt.bufPrint(&s.why, "{d} of {d} written outputs non-finite: no proof", .{ p[0], p[1] }) catch &s.why;
            }
            if (s.fixture.compare(try s.rig.outputBytes(), &s.why)) |why| return why;
            const want = launch(s.fixture.rows);
            if (!std.mem.eql(usize, &s.backend.launched, &want)) return std.fmt.bufPrint(&s.why, "launched {any} where the staged prep's record is {any}", .{ s.backend.launched, want }) catch &s.why;
            return null;
        }
    };
}
