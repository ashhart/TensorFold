//! Host probe for issue #3622: drives the Ling CPU exact forward (`families/ling/cpu_forward.zig`)
//! over a fabricated F32 weight source twice — once pinned to the per-(row, pick) dispatch and once
//! grouped — and prints wall time, expert-call counts and whether the two outputs are byte-identical.
//! Weight bytes come from a name-seeded PRNG, so both paths see the same model.
//!
//! usage: tf-ling-cpu-moe-probe [rows=8] [iters=10]

const std = @import("std");
const cpu = @import("ling_cpu");
const Config = @typeInfo(@typeInfo(@TypeOf(cpu.gguf.File.config)).@"fn".return_type.?).error_union.payload;
const op = cpu.rows;

const hidden: usize = 256;

/// Deterministic F32 tensors keyed by name, mirroring cpu_forward_test.zig's Synthetic.
/// `calls`/`call_rows` count expert projections so the dispatch shape is visible.
fn Source(comptime serial: bool) type {
    return struct {
        const S = @This();
        pub const moe_serial = serial;
        arena: std.heap.ArenaAllocator,
        made: std.StringHashMapUnmanaged([]f32) = .empty,
        calls: usize = 0,
        call_rows: usize = 0,

        fn deinit(s: *S) void {
            s.arena.deinit();
        }

        fn tensor(s: *S, name: []const u8, n: usize) ![]f32 {
            if (s.made.get(name)) |v| {
                if (v.len != n) return error.SyntheticShape;
                return v;
            }
            const a = s.arena.allocator();
            const v = try a.alloc(f32, n);
            var rng = std.Random.DefaultPrng.init(std.hash.Wyhash.hash(7, name));
            const r = rng.random();
            const norm = std.mem.endsWith(u8, name, "norm.weight");
            const rate = std.mem.endsWith(u8, name, "A_log");
            for (v) |*x| {
                const u = r.float(f32) * 2 - 1;
                x.* = if (norm) 1 + u / 8 else if (rate) 0.5 + (u + 1) / 2 else u / 8;
            }
            try s.made.put(a, try a.dupe(u8, name), v);
            return v;
        }

        pub fn values(s: *S, a: std.mem.Allocator, name: []const u8, shape: []const usize) ![]f32 {
            var n: usize = 1;
            for (shape) |d| n *= d;
            return a.dupe(f32, try s.tensor(name, n));
        }

        pub fn project(s: *S, name: []const u8, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
            if (std.mem.indexOf(u8, name, "experts.") != null) {
                s.calls += 1;
                s.call_rows += rows;
            }
            const w = std.mem.sliceAsBytes(try s.tensor(name, outputs * width));
            const dense = op.Tensor{ .dtype = .f32, .rank = 2, .shape = .{ outputs, width, 1, 1, 1 }, .bytes = w };
            try op.projectOn(dense, x, y, rows, width, outputs, rounded, threads);
        }

        pub fn embed(s: *S, ids: []const u32, out: []f32) !void {
            const table = try s.tensor("model.word_embeddings.weight", dims().vocab * hidden);
            for (ids, 0..) |id, row| @memcpy(out[row * hidden ..][0..hidden], table[id * hidden ..][0..hidden]);
        }
    };
}

/// tiny()'s shape with a wider MoE block so expert projections dominate the forward.
fn dims() Config {
    var c = std.mem.zeroes(Config);
    c.hidden = hidden;
    c.layers = 4;
    c.vocab = 48;
    c.eps = 0.000001;
    c.rope_theta = 6000000;
    c.rope_dim = 64;
    c.rope_style = .gptj;
    c.group = 4;
    c.dense_layers = 1;
    c.dense_inter = 128;
    c.kda_heads = 1;
    c.kda_dim = 128;
    c.conv = 4;
    c.lower_bound = -5;
    c.mla_heads = 2;
    c.q_lora = 32;
    c.kv_lora = 512;
    c.nope = 128;
    c.v_dim = 128;
    c.head_gate = true;
    c.experts = 32;
    c.topk = 8;
    c.n_group = 1;
    c.topk_group = 1;
    c.routed_scale = 2.5;
    c.norm_topk = true;
    c.expert_bias = true;
    c.moe_inter = 1024;
    c.shared_inter = 256;
    c.eos_n = 1;
    return c;
}

fn run(comptime serial: bool, a: std.mem.Allocator, source: *Source(serial), c: *const Config, ids: []const u32, io: std.Io) !struct { ns: i128, bytes: []const u8 } {
    const F = cpu.forward.Forward(Source(serial));
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const t0 = std.Io.Clock.awake.now(io);
    var r = try F.run(arena.allocator(), source, c, ids, 1, null, null);
    defer r.deinit();
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return .{ .ns = ns, .bytes = try a.dupe(u8, std.mem.sliceAsBytes(r.logits)) };
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const rows: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 8;
    const iters: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 10;
    var out_buf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(init.io, &out_buf);
    const w = &out.interface;

    const c = dims();
    const ids = try a.alloc(u32, rows);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7 + 3) % c.vocab);

    var serial = Source(true){ .arena = std.heap.ArenaAllocator.init(a) };
    var grouped = Source(false){ .arena = std.heap.ArenaAllocator.init(a) };

    const first_s = try run(true, a, &serial, &c, ids, init.io);
    const first_g = try run(false, a, &grouped, &c, ids, init.io);
    const identical = std.mem.eql(u8, first_s.bytes, first_g.bytes);

    var s_ns: i128 = first_s.ns;
    var g_ns: i128 = first_g.ns;
    for (1..iters) |_| {
        const r = try run(true, a, &serial, &c, ids, init.io);
        s_ns += r.ns;
        const g = try run(false, a, &grouped, &c, ids, init.io);
        g_ns += g.ns;
    }

    try w.print("ling cpu moe probe: {d} rows x {d} iters, topk {d} of {d} experts\n", .{ rows, iters, c.topk, c.experts });
    try w.print("  serial : {d:.2} ms/iter, expert projections {d} over {d} rows\n", .{ @as(f64, @floatFromInt(s_ns)) / 1e6 / @as(f64, @floatFromInt(iters)), serial.calls, serial.call_rows });
    try w.print("  grouped: {d:.2} ms/iter, expert projections {d} over {d} rows\n", .{ @as(f64, @floatFromInt(g_ns)) / 1e6 / @as(f64, @floatFromInt(iters)), grouped.calls, grouped.call_rows });
    try w.print("  logits byte-identical: {s}; speedup {d:.3}x\n", .{ if (identical) "yes" else "NO", @as(f64, @floatFromInt(s_ns)) / @as(f64, @floatFromInt(g_ns)) });
    try w.flush();
    if (!identical) return error.Mismatch;
}
