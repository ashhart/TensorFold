//! Looped Qwen3.8-27B on the Qwen CUDA engine: the adapter's device weights and the steps it adds between layers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const looped = @import("looped_config.zig");
const adapter_dims = @import("looped_adapter.zig");
const schedule = @import("looped_schedule.zig");
const fold = @import("looped_fold.zig");
const identity = @import("looped_identity.zig");
const sig = cuda.kernels.loop_sig;
const serial = @import("looped_serial.zig");

const eps: f32 = 1e-5;
const match_eps: f32 = 1e-6;
const core_layers = looped.core_end - looped.core_start;
const max_extra = looped.max_passes - 1;
const coda_layers = 12;
/// The projections a layer's LoRA touches, in `adapter_dims.projections` order: mixer's four, then up and down.
pub const targets = 6;

pub const Fns = struct { down: cuda.Function, entry: cuda.Function, mix: cuda.Function, lora_down: cuda.Function, lora_up: cuda.Function, sum: cuda.Function };

/// One core layer's tensors that every extra pass shares: its mixer's matrices and its LoRAs' first matrices.
const Core = struct { mix_a: u64, mix_b: u64, norm: u64, lora_a: [targets]u64 };
/// One extra pass's folded gates and its LoRAs' second matrices.
const Pass = struct { gs: u64, gm: u64, g: [core_layers]u64, dk: [core_layers]u64, lora_b: [core_layers][targets]u64 };

pub const Weights = struct {
    entry_a: u64 = 0,
    entry_b: u64 = 0,
    norm_s: u64 = 0,
    norm_a: u64 = 0,
    core: [core_layers]Core = undefined,
    passes: [max_extra]Pass = undefined,
    coda_a: [coda_layers][targets]u64 = undefined,
    coda_b: [coda_layers][targets]u64 = undefined,
};

pub const State = struct {
    adapter: looped.Adapter,
    /// The base layer widths, from the base checkpoint's config.json.
    dims: adapter_dims.Dims,
    passes: usize,
    steps: []schedule.Step,
    /// What a saved state of this run depends on: bound into the state key (cuda_disk.zig `facts`).
    identity: identity.Descriptor = undefined,
    mod: ?cuda.Module = null,
    fns: Fns = undefined,
    w: Weights = .{},
    // Scratch rows: the core's input, the last pass's output, the low-rank bottleneck and a LoRA's.
    anchor: u64 = 0,
    prev: u64 = 0,
    u: u64 = 0,
    t: u64 = 0,
    /// The host serial reference: when set it runs the adapter glue in place of the kernels.
    serial: ?*serial.Serial = null,
};

fn floats(gpa: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, shape: []const usize) ![]f32 {
    const t = try ck.expect(name, .f32, shape);
    const out = try gpa.alloc(f32, t.numel());
    @memcpy(std.mem.sliceAsBytes(out), t.bytes);
    return out;
}

fn upload(e: anytype, bits: anytype) !u64 {
    return @import("cuda_weights.zig").upload(e, std.mem.sliceAsBytes(bits));
}

/// A raw FP32 tensor straight to the device, as stored.
fn raw(e: anytype, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !u64 {
    return @import("cuda_weights.zig").upload(e, (try ck.expect(name, .f32, shape)).bytes);
}

/// A product of two widths, refused rather than wrapped.
fn area(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.LoopedSizeOverflow;
}

/// The device bytes of `rows` rows of `width` elements of `size` bytes, refused rather than wrapped.
pub fn rowBytes(rows: usize, width: usize, size: usize) !usize {
    return area(try area(rows, width), size);
}

/// The adapter's header through the refusing parser, checked tensor by tensor against the base config's shapes.
fn checkHeader(gpa: std.mem.Allocator, io: std.Io, path: []const u8, a: looped.Adapter, dims: adapter_dims.Dims) !void {
    const st = core.safetensors;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    var prefix: [8]u8 = undefined;
    if (size < prefix.len or try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.BadSafetensors;
    const header_len = try st.headerSize(std.mem.readInt(u64, &prefix, .little), size);
    const json = try arena.allocator().alloc(u8, header_len);
    if (try file.readPositionalAll(io, json, prefix.len) != header_len) return error.BadSafetensors;
    const data_len = std.math.cast(usize, size - prefix.len - header_len) orelse return error.BadSafetensors;
    const header = try st.parseHeader(arena.allocator(), json, data_len);
    try adapter_dims.check(a, dims, &header);
}

fn named(buf: *[128]u8, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buf, fmt, args) catch unreachable;
}

/// The three tables of a gated vector (`base`, `*_pass`, `*_rem`) for one pass, summed as the reference does.
fn gated(e: anytype, dims: adapter_dims.Dims, ck: *core.Checkpoint, prefix: []const u8, names: [3][]const u8, rows: schedule.Rows, tanh: bool) !u64 {
    const gpa = e.gpa;
    const h = dims.hidden;
    var buf: [128]u8 = undefined;
    const base = try floats(gpa, ck, named(&buf, "{s}{s}", .{ prefix, names[0] }), &.{h});
    defer gpa.free(base);
    const pass_t = try floats(gpa, ck, named(&buf, "{s}{s}", .{ prefix, names[1] }), &.{ dims.pass_rows, h });
    defer gpa.free(pass_t);
    const rem_t = try floats(gpa, ck, named(&buf, "{s}{s}", .{ prefix, names[2] }), &.{ dims.pass_rows, h });
    defer gpa.free(rem_t);
    const out = try gpa.alloc(f32, h);
    defer gpa.free(out);
    fold.gate(base, pass_t, rem_t, rows, out);
    if (tanh) for (out) |*v| {
        v.* = std.math.tanh(v.*);
    };
    return upload(e, out);
}

/// Upload one LoRA pair's `a_t` and, for each of `rows`, its `b_t`; `b_out[k]` gets pass k's pointer.
fn lora(e: anytype, dims: adapter_dims.Dims, ck: *core.Checkpoint, stem: []const u8, p: adapter_dims.Proj, rank: usize, scale: f32, per_pass: bool, rows: []const schedule.Rows, a_out: *u64, b_out: []u64) !void {
    const gpa = e.gpa;
    var buf: [128]u8 = undefined;
    const a = try floats(gpa, ck, named(&buf, "{s}.lora_a", .{stem}), &.{ rank, p.in });
    defer gpa.free(a);
    const a_t = try gpa.alloc(u16, try area(p.in, rank));
    defer gpa.free(a_t);
    fold.loraA(a, rank, p.in, a_t);
    a_out.* = try upload(e, a_t);
    const b = try floats(gpa, ck, named(&buf, "{s}.lora_b", .{stem}), &.{ p.out, rank });
    defer gpa.free(b);
    const b_t = try gpa.alloc(u16, try area(rank, p.out));
    defer gpa.free(b_t);
    const gates = try gpa.alloc(f32, rank);
    defer gpa.free(gates);
    for (rows, b_out) |r, *slot| {
        var pass_delta: ?[]f32 = null;
        var rem_delta: ?[]f32 = null;
        defer if (pass_delta) |d| gpa.free(d);
        defer if (rem_delta) |d| gpa.free(d);
        if (per_pass) {
            pass_delta = try floats(gpa, ck, named(&buf, "{s}.pass_delta", .{stem}), &.{ dims.pass_rows, rank });
            rem_delta = try floats(gpa, ck, named(&buf, "{s}.rem_delta", .{stem}), &.{ dims.pass_rows, rank });
        }
        fold.loraGates(pass_delta, rem_delta, r, gates);
        fold.loraB(b, gates, scale, p.out, b_t);
        slot.* = try upload(e, b_t);
    }
}

/// The adapter's tensors for `passes` loops, folded and on the device.
pub fn load(e: anytype, io: std.Io, path: []const u8) !void {
    const lp = &e.lp.?;
    const a = lp.adapter;
    const dims = lp.dims;
    const passes = lp.passes;
    const gpa = e.gpa;
    try checkHeader(gpa, io, path, a, dims);
    var ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
    defer ck.close();
    try ck.add(std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path));
    const h = dims.hidden;
    const w = &lp.w;
    lp.identity = identity.describe(a, passes, try @import("sys").file_identity.hash(io, path, 1 << 30));
    w.entry_a = try raw(e, &ck, "workspace_entry.entry_a", &.{ a.entry_rank, 2 * h });
    w.entry_b = try raw(e, &ck, "workspace_entry.entry_b", &.{ h, a.entry_rank });
    w.norm_s = try raw(e, &ck, "workspace_entry.norm_s.weight", &.{h});
    w.norm_a = try raw(e, &ck, "workspace_entry.norm_a.weight", &.{h});
    var rows: [max_extra]schedule.Rows = undefined;
    for (1..passes) |p| rows[p - 1] = .{ .pass = p - 1, .rem = passes - 1 - p };
    for (0..passes - 1) |k| {
        w.passes[k].gs = try gated(e, dims, &ck, "workspace_entry.", .{ "g_state_base", "g_state_pass", "g_state_rem" }, rows[k], true);
        w.passes[k].gm = try gated(e, dims, &ck, "workspace_entry.", .{ "g_mix_base", "g_mix_pass", "g_mix_rem" }, rows[k], false);
    }
    var pbuf: [6]adapter_dims.Proj = undefined;
    var stem: [128]u8 = undefined;
    for (0..core_layers) |i| {
        const c = &w.core[i];
        c.mix_a = try raw(e, &ck, named(&stem, "core_steps.{d}.mixer.mix_a", .{i}), &.{ a.mixer_rank, h });
        c.mix_b = try raw(e, &ck, named(&stem, "core_steps.{d}.mixer.mix_b", .{i}), &.{ h, a.mixer_rank });
        c.norm = try raw(e, &ck, named(&stem, "core_steps.{d}.mixer.norm.weight", .{i}), &.{h});
        var prefix: [128]u8 = undefined;
        const pre = named(&prefix, "core_steps.{d}.mixer.", .{i});
        for (0..passes - 1) |k| {
            w.passes[k].g[i] = try gated(e, dims, &ck, pre, .{ "gamma", "gamma_pass", "gamma_rem" }, rows[k], false);
            w.passes[k].dk[i] = try gated(e, dims, &ck, pre, .{ "delta_kappa", "dkappa_pass", "dkappa_rem" }, rows[k], false);
        }
        const projs = adapter_dims.projections(dims, (a.core_start + i) % 4 != 3, &pbuf);
        for (projs, 0..) |p, t| {
            var b_ptrs: [max_extra]u64 = undefined;
            const s = named(&stem, "core_steps.{d}.layer.{s}", .{ i, p.name });
            try lora(e, dims, &ck, s, p, a.lora_rank, a.loraScale(), true, rows[0 .. passes - 1], &c.lora_a[t], b_ptrs[0 .. passes - 1]);
            for (0..passes - 1) |k| w.passes[k].lora_b[i][t] = b_ptrs[k];
        }
    }
    for (0..a.coda_lora_layers) |j| {
        const projs = adapter_dims.projections(dims, (a.core_end + j) % 4 != 3, &pbuf);
        for (projs, 0..) |p, t| {
            const s = named(&stem, "coda.{d}.{s}", .{ j, p.name });
            const none: [1]schedule.Rows = .{.{ .pass = 0, .rem = 0 }};
            var b_ptr: [1]u64 = undefined;
            try lora(e, dims, &ck, s, p, a.coda_lora_rank, a.loraScale(), false, &none, &w.coda_a[j][t], &b_ptr);
            w.coda_b[j][t] = b_ptr[0];
        }
    }
}

/// The kernels, resolved from the loop image.
pub fn open(e: anytype) !void {
    const lp = &e.lp.?;
    lp.mod = try cuda.Module.load(e.d, cuda.kernels.qwen35_loop);
    errdefer lp.mod.?.unload();
    inline for (@typeInfo(Fns).@"struct".field_names) |name| @field(lp.fns, name) = try lp.mod.?.function("qwen35_loop_" ++ name);
}

pub fn close(e: anytype) void {
    if (e.lp) |*lp| {
        if (lp.mod) |*m| m.unload();
        e.gpa.free(lp.steps);
    }
}

fn run(e: anytype, f: cuda.Function, comptime spec: sig.Sig, grid: [3]usize, args: anytype) !void {
    sig.check(spec, @TypeOf(args));
    try e.run(f, grid, .{ 256, 1, 1 }, args);
}

fn copy(e: anytype, dst: u64, src: u64, rows: usize, hidden: usize) !void {
    const bytes = std.math.mul(usize, try std.math.mul(usize, rows, hidden), 2) catch return error.LoopedSizeOverflow;
    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.stream.handle), "cuMemcpyDtoDAsync");
}

/// h = bf16(h + r): the pending residual folded into the stream.
fn fold_pending(e: anytype, lp: *const State, rows: usize, params: u64) !void {
    const d: c_int = @intCast(lp.dims.hidden);
    try run(e, lp.fns.sum, sig.sum, .{ rows, 1, 1 }, .{ e.h, e.r, e.h, d, params });
}

/// What runs before a step's layer: the core's anchor, an extra pass's entry, a core layer's mixer. Returns `pending`.
pub fn before(e: anytype, st: schedule.Step, pending_in: bool, rows: usize, params: u64) !bool {
    const lp = &e.lp.?;
    if (lp.serial) |s| return serial.beforeDev(s, e, st, pending_in, rows);
    var pending = pending_in;
    if (st.role != .core) return pending;
    const a = lp.adapter;
    const d: c_int = @intCast(lp.dims.hidden);
    const rank: c_int = @intCast(a.mixer_rank);
    if (st.exec.layer == a.core_start and st.pass == 0) {
        if (pending) try fold_pending(e, lp, rows, params);
        try copy(e, lp.anchor, e.h, rows, lp.dims.hidden);
        return false;
    }
    const k = st.core orelse return pending;
    const pass = &lp.w.passes[st.pass - 1];
    if (st.entry) {
        try run(e, lp.fns.down, sig.down, .{ rows, a.entry_rank, 1 }, .{ lp.prev, lp.w.norm_s, lp.anchor, lp.w.norm_a, lp.w.entry_a, lp.u, d, @as(c_int, @intCast(a.entry_rank)), eps, params });
        try run(e, lp.fns.entry, sig.entry, .{ rows, 1, 1 }, .{ lp.anchor, lp.prev, lp.w.norm_s, lp.u, lp.w.entry_b, pass.gs, pass.gm, e.h, d, @as(c_int, @intCast(a.entry_rank)), eps, match_eps, params });
        pending = false;
    }
    if (pending) try fold_pending(e, lp, rows, params);
    const c = &lp.w.core[k];
    try run(e, lp.fns.down, sig.down, .{ rows, a.mixer_rank, 1 }, .{ lp.prev, c.norm, @as(u64, 0), @as(u64, 0), c.mix_a, lp.u, d, rank, eps, params });
    try run(e, lp.fns.mix, sig.mix, .{ rows, 1, 1 }, .{ e.h, lp.u, c.mix_b, pass.g[k], pass.dk[k], d, rank, params });
    return false;
}

/// What runs after a step: a pass's last core layer saves its output (the stream plus its pending residual).
pub fn after(e: anytype, st: schedule.Step, pending_in: bool, rows: usize, params: u64) !bool {
    const lp = &e.lp.?;
    if (lp.serial) |s| return serial.afterDev(s, e, st, pending_in, rows);
    if (st.role != .core or st.exec.layer + 1 != lp.adapter.core_end) return pending_in;
    if (pending_in) try fold_pending(e, lp, rows, params);
    try copy(e, lp.prev, e.h, rows, lp.dims.hidden);
    return false;
}

/// Which of a layer's LoRAs (`targets` order) the step applies: the core pass's, the coda's, or none.
pub const Target = enum(u8) { first, second, third, fourth, up, down };

/// Add a step's LoRA to the projection output `out` that read `x` (`stride` wide), if it has one.
pub fn add(e: anytype, st: schedule.Step, target: Target, x: u64, in: usize, out: u64, n: usize, stride: usize, rows: usize, params: u64) !void {
    const lp = &e.lp.?;
    if (lp.serial) |s| return serial.addDev(s, e, st, @fromBackingInt(@intCast(@backingInt(target))), x, in, out, n, rows);
    const t = @backingInt(target);
    var a_t: u64 = undefined;
    var b_t: u64 = undefined;
    var rank = lp.adapter.lora_rank;
    if (st.core) |k| {
        a_t = lp.w.core[k].lora_a[t];
        b_t = lp.w.passes[st.pass - 1].lora_b[k][t];
    } else if (st.coda) |j| {
        a_t = lp.w.coda_a[j][t];
        b_t = lp.w.coda_b[j][t];
        rank = lp.adapter.coda_lora_rank;
    } else return;
    const r: c_int = @intCast(rank);
    try run(e, lp.fns.lora_down, sig.lora_down, .{ rows, rank, 1 }, .{ x, a_t, lp.t, @as(c_int, @intCast(in)), r, params });
    try run(e, lp.fns.lora_up, sig.lora_up, .{ rows, 1, 1 }, .{ out, lp.t, b_t, @as(c_int, @intCast(n)), r, @as(c_int, @intCast(stride)), @as(c_int, 0), params });
}

/// `g` at `loops` passes, and the looped state when `adapter` is named at two loops or more (one loop is plain Qwen).
pub fn prepare(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, g: *@import("cuda_geometry.zig").Geometry, loops: ?u32, adapter: ?[]const u8) !?State {
    if (adapter == null or (loops orelse 1) < 2) {
        if (loops) |n| if (adapter == null) {
            g.* = try g.withLoops(n);
        };
        return null;
    }
    const memory = @import("looped_memory.zig");
    const a = try memory.readAdapter(gpa, io, adapter.?);
    const d = try memory.readDims(gpa, io, dir);
    g.* = try @import("looped_geometry.zig").apply(g.*, a, d, loops.?);
    const plan = try schedule.build(a, g.linear[0..g.layers], loops.?);
    if (plan.slice().len != g.schedule().len) return error.LoopedScheduleMismatch;
    return .{ .adapter = a, .dims = d, .passes = loops.?, .steps = try gpa.dupe(schedule.Step, plan.slice()) };
}

/// Looped Qwen3.8-27B's open: text only, BF16, one rank, plain decoding; true when `o` asks for the loop.
pub fn admit(o: anytype) !bool {
    if (o.loop_adapter == null or (o.loops orelse 1) < 2) return false;
    if (o.drafter != null) return error.LoopedDrafter;
    if (o.slide) return error.LoopedLearning;
    if (o.kv8 or o.prompt_int8) return error.LoopedPrecision;
    if (o.tp != 1 or o.rank != 0) return error.LoopedRanks;
    o.vision = null; // text only: the adapter was trained without the image tower
    o.drafts = false;
    o.mtp_drafts = null;
    return true;
}

/// A looped open serves no copied drafts, context copies or root copies.
pub fn plain(facts: anytype) void {
    facts.copy_drafts = false;
    facts.context_copies = false;
    facts.root_copies = false;
}
