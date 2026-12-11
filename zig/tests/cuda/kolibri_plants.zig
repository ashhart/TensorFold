//! Planted faults for the audit's negative controls: TF_KOLIBRI_PLANT names one, every Rig of the run carries it.
const std = @import("std");
const cuda = @import("cuda");
const kolibri1 = @import("kolibri1");

const fwd = kolibri1.forward;

pub const Plant = enum {
    none,
    kv_owner, // layer 49 reads layer 29's cache instead of layer 4's
    q_norm_skip, // indexed layers' q unnormed (weight one)
    k_norm_on_q, // every layer with its own k: q normed with k_norm's weight
    window_short, // sliding layers attend 512 keys, not 513
    fp4_skip, // indexed layers' K and V stay bf16 (the reference rounds them)
    fp4_sliding, // sliding layers' K and V rounded to NVFP4 as well (the reference keeps them bf16)
    local_short, // indexed lists keep 127 local keys, not 128
    sink_short, // indexed lists keep 7 sinks, not 8
    local_sink_swap, // indexed lists keep 8 local keys and 128 sinks: the same 2,184-key span
};

pub fn get() Plant {
    const v = std.c.getenv("TF_KOLIBRI_PLANT") orelse return .none;
    var buf: [32]u8 = undefined;
    const s = std.mem.span(v);
    if (s.len > buf.len) return .none;
    for (s, 0..) |ch, i| buf[i] = if (ch == '-') '_' else ch;
    return std.meta.stringToEnum(Plant, buf[0..s.len]) orelse {
        std.debug.print("TF_KOLIBRI_PLANT={s}: no such plant\n", .{s});
        std.process.exit(2);
    };
}

pub fn name() []const u8 {
    return @tagName(get());
}

/// Before the model: the config's planted parts.
pub fn before(w: *kolibri1.weights.Weights) void {
    const p = get();
    if (p != .none) std.debug.print("PLANT {s}\n", .{@tagName(p)});
    if (p == .kv_owner and w.layers.len > 49 and w.config.kv_from[49] != null) w.config.kv_from[49] = 29;
}

var tap_ctx: u8 = 0;

/// After the model: its norms, window and indexer fields; a plant needing a forward's rows installs a tap.
pub fn after(d: *const cuda.Driver, s: cuda.Stream, m: *fwd.Model) !void {
    const c = m.c;
    const dh = c.head_dim;
    switch (get()) {
        .q_norm_skip => {
            var ones: [256]f32 = @splat(1);
            for (0..c.layers) |i| if (c.full[i]) try m.upload(s, m.norms[i], std.mem.sliceAsBytes(ones[0..dh]));
        },
        .k_norm_on_q => {
            for (0..c.layers) |i| if (c.kv_from[i] == null) {
                try d.check(d.api.cuMemcpyDtoDAsync_v2(m.norms[i], m.norms[i] + dh * 4, dh * 4, s.handle), "cuMemcpyDtoDAsync");
            };
        },
        .window_short => {
            m.c.window -= 1;
        },
        .fp4_skip => m.c.v11 = false,
        .fp4_sliding => {
            m.tap = .{ .ctx = &tap_ctx, .at = roundSliding };
        },
        .local_short, .sink_short, .local_sink_swap => if (m.ix) |*x| switch (get()) {
            .local_short => x.p.local -= 1,
            .sink_short => x.p.sink -= 1,
            else => std.mem.swap(usize, &x.p.local, &x.p.sink),
        } else return error.PlantNeedsSelection,
        .none, .kv_owner => {},
    }
    try s.synchronize();
}

/// fp4_sliding: a sliding layer's rows and cache rows rounded after its attention (later rows read them rounded).
fn roundSliding(_: *anyopaque, mp: *anyopaque, layer: usize, n: usize, p: kolibri1.audit.Point) anyerror!void {
    const m: *fwd.Model = @ptrCast(@alignCast(mp));
    if (p != .attn or m.c.full[layer]) return;
    const k: *const kolibri1.kernels.Kernels = plant_kernels orelse return error.PlantNeedsKernels;
    const o: kolibri1.kernels.Ops = .{ .k = k, .s = plant_stream };
    const w = m.c.kv_heads * m.c.head_dim;
    try o.fp4(m.rows_k[layer], m.rows_v[layer], m.k[layer], m.v[layer], m.s.slot, m.s.pos, n, w, m.ring);
}

pub var plant_kernels: ?*const kolibri1.kernels.Kernels = null;
pub var plant_stream: cuda.Stream = undefined;
