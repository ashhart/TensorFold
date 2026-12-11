//! Frozen main7b2dff7aef production tiler; comments and existing unit tests omitted.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("cuda_weights.zig");
const mm_mod = @import("cuda_mm.zig");
const qpack = @import("cuda_qpack.zig");
const projection = @import("cuda_proj.zig");
const Weights = weights.Weights;
const Layer = weights.Layer;
pub const Tiler = struct {
    gpa: std.mem.Allocator,
    mk: *const mm_mod.Kernels,
    s: cuda.Stream,
    d: *const cuda.Driver,
    enabled: bool,
    dense: u8,
    head: u8,
    packs: *mm_mod.Packed,
    pub fn apply(t: Tiler, w: *Weights) !void {
        try padKdaInputs(w, t.d, t.s);
        if (t.enabled) t.packs.* = try tileLinears(t.gpa, w, t.mk, t.s, t.d, t.dense, t.head);
        if (w.mtp) |*mtp| {
            if (mtp.draft == .bf16 and w.head == .bf16) mtp.draft.bf16.w = w.head.bf16;
        }
    }
};
const Lin = struct { field: *u64, n: usize, k: usize };
fn add(l: *std.ArrayList(Lin), gpa: std.mem.Allocator, field: *u64, n: usize, k: usize) !void {
    if (field.* != 0) try l.append(gpa, .{ .field = field, .n = n, .k = k });
}
fn addProj(l: *std.ArrayList(Lin), gpa: std.mem.Allocator, p: *projection.Proj, n: usize, k: usize) !void {
    switch (p.*) {
        .bf16 => |*w| try add(l, gpa, w, n, k),
        .exl3, .exl3_pair, .fp8g, .mxfp8, .tfq3, .tfq3_pair, .tfq5, .tfq5_pair => {},
    }
}
fn layerLinears(gpa: std.mem.Allocator, l: *Layer, list: *std.ArrayList(Lin)) !void {
    const kd = cuda.kda.dk;
    switch (l.mixer) {
        .kda => |*x| {
            const n = x.heads * kd;
            if (x.tiledInput()) {
                switch (x.proj) {
                    .bf16 => |*p| try add(list, gpa, p, x.matWidth(), x.dims),
                    .exl3_split => |*sp| try add(list, gpa, &sp.rest, x.matWidth() - 3 * n, x.dims),
                    .split => |*sp| try add(list, gpa, &sp.rest, x.matWidth() - 3 * n, x.dims),
                    .tfq3_split => |*sp| try add(list, gpa, &sp.rest, x.matWidth() - 3 * n, x.dims),
                    .tfq5_split => |*sp| try add(list, gpa, &sp.rest, x.matWidth() - 3 * n, x.dims),
                }
                try add(list, gpa, &x.fb, n, kd);
                try add(list, gpa, &x.gb, n, kd);
            }
            try addProj(list, gpa, &x.o, x.dims, n);
        },
        .mla => |*x| {
            try addProj(list, gpa, &x.proj, if (x.proj_columns) |sp| sp.len() else x.q_lora + x.row(), x.dims);
            try addProj(list, gpa, &x.q_b, x.heads * x.qHead(), x.q_lora);
            try addProj(list, gpa, &x.index.kw, x.index.d + x.index.heads, x.dims);
            try addProj(list, gpa, &x.index.qb, if (x.index.qb_columns) |sp| sp.len() else x.index.heads * x.index.d, x.q_lora);
            try addProj(list, gpa, &x.o, x.dims, x.heads * x.dv);
        },
    }
    switch (l.ffn) {
        .dense => |*x| switch (x.w) {
            .bf16 => |*b| {
                try add(list, gpa, &b.gu, 2 * x.width, x.dims);
                try add(list, gpa, &b.down, x.dims, x.width);
            },
            .exl3, .nvfp4, .mxfp8, .tfq3, .tfq5 => {},
        },
        .moe => |*x| {
            try addProj(list, gpa, &x.shared_gu, 2 * x.shared, x.routed.dims);
            try addProj(list, gpa, &x.shared_down, x.routed.dims, x.shared);
        },
    }
}
pub fn padKdaInputs(w: *Weights, d: *const cuda.Driver, s: cuda.Stream) !void {
    for (w.layers) |*l| switch (l.mixer) {
        .kda => |*x| try padOneKdaInput(w, d, s, x),
        else => {},
    };
    if (w.mtp) |*m| switch (m.layer.mixer) {
        .kda => |*x| try padOneKdaInput(w, d, s, x),
        else => {},
    };
}
fn padOneKdaInput(w: *Weights, d: *const cuda.Driver, s: cuda.Stream, x: *@import("cuda_kda_block.zig").Layer) !void {
    const np = x.matWidth();
    if (np == x.width()) return;
    const fa: usize = if (x.proj == .exl3_split or x.proj == .split or x.proj == .tfq3_split or x.proj == .tfq5_split) 3 * x.heads * cuda.kda.dk else 0;
    const src = switch (x.proj) {
        .bf16 => |ptr| ptr,
        .exl3_split => |sp| sp.rest,
        .split => |sp| sp.rest,
        .tfq3_split => |sp| sp.rest,
        .tfq5_split => |sp| sp.rest,
    };
    const n = x.width() - fa;
    const m = np - fa;
    const k = x.dims;
    var buf = try cuda.DeviceBuffer.alloc(d, m * k * 2);
    errdefer buf.free();
    try d.check(d.api.cuMemcpyDtoDAsync_v2(buf.ptr, src, n * k * 2, s.handle), "cuMemcpyDtoDAsync");
    try d.check(d.api.cuMemsetD8Async(buf.ptr + n * k * 2, 0, (m - n) * k * 2, s.handle), "cuMemsetD8Async");
    try s.synchronize();
    switch (x.proj) {
        .bf16 => x.proj = .{ .bf16 = buf.ptr },
        .exl3_split => |*sp| sp.rest = buf.ptr,
        .split => |*sp| sp.rest = buf.ptr,
        .tfq3_split => |*sp| sp.rest = buf.ptr,
        .tfq5_split => |*sp| sp.rest = buf.ptr,
    }
    if (bufferAt(w, src)) |at| replace(w, at, buf) else try w.buffers.append(w.gpa, buf);
}
fn linears(w: *Weights, list: *std.ArrayList(Lin)) !void {
    for (w.layers) |*l| try layerLinears(w.gpa, l, list);
    if (w.mtp) |*m| {
        try layerLinears(w.gpa, &m.layer, list);
        try add(list, w.gpa, &m.eh, w.config.hidden, 2 * w.config.hidden);
    }
    try addProj(list, w.gpa, &w.head, w.share.vocab.len(), w.config.hidden);
}
fn bufferAt(w: *const Weights, ptr: u64) ?usize {
    for (w.buffers.items, 0..) |b, i| if (b.ptr == ptr) return i;
    return null;
}
fn replace(w: *Weights, at: usize, nb: cuda.DeviceBuffer) void {
    const old = w.buffers.items[at].ptr;
    w.buffers.items[at].free();
    w.buffers.items[at] = nb;
    for (w.named.items) |*n| if (n.ptr == old) {
        n.ptr = nb.ptr;
        n.len = nb.len;
    };
}
fn compact(w: *Weights, d: *const cuda.Driver, s: cuda.Stream, field: *u64, bytes: usize) !usize {
    const old = field.*;
    const at = bufferAt(w, old) orelse return 0;
    const was = w.buffers.items[at].len;
    var nb = try cuda.DeviceBuffer.alloc(d, bytes);
    errdefer nb.free();
    try d.check(d.api.cuMemcpyDtoDAsync_v2(nb.ptr, old, bytes, s.handle), "cuMemcpyDtoDAsync");
    try s.synchronize();
    replace(w, at, nb);
    field.* = nb.ptr;
    return was -| nb.len;
}
pub fn tileLinears(gpa: std.mem.Allocator, w: *Weights, mk: *const mm_mod.Kernels, s: cuda.Stream, d: *const cuda.Driver, dense_bits: u8, head_bits: u8) !mm_mod.Packed {
    var list: std.ArrayList(Lin) = .empty;
    defer list.deinit(w.gpa);
    try linears(w, &list);
    var most: usize = 0;
    for (list.items) |e| most = @max(most, e.n * e.k * 2);
    var tmp = try cuda.DeviceBuffer.alloc(d, most);
    defer tmp.free();
    errdefer @import("cuda_load_owner.zig").drain(s, d);
    var host: std.ArrayList(u16) = .empty;
    defer host.deinit(gpa);
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(gpa);
    var scales: std.ArrayList(u16) = .empty;
    defer scales.deinit(gpa);
    var packed_ptrs: std.ArrayList(u64) = .empty;
    errdefer packed_ptrs.deinit(gpa);
    var packed_bits: std.ArrayList(u8) = .empty;
    errdefer packed_bits.deinit(gpa);
    var freed: usize = 0;
    for (list.items, 0..) |e, i| {
        const n = e.n;
        const k = e.k;
        const ptr = e.field.*;
        const bits = if (i + 1 == list.items.len and w.head == .bf16) head_bits else dense_bits;
        if (bits == 16) {
            try mm_mod.tile(mk, s, ptr, tmp.ptr, n, k);
            try d.check(d.api.cuMemcpyDtoDAsync_v2(ptr, tmp.ptr, n * k * 2, s.handle), "cuMemcpyDtoDAsync");
            continue;
        }
        try host.resize(gpa, n * k);
        try s.synchronize();
        try cuda.memory.download(d, ptr, std.mem.sliceAsBytes(host.items)[0 .. n * k * 2]);
        try words.resize(gpa, n * k * bits / 32);
        try scales.resize(gpa, n * (k / 64));
        qpack.quantize(bits, host.items, n, k, words.items, scales.items);
        const sizes = mm_mod.packedBytes(n, k, bits);
        try tmp.upload(0, std.mem.sliceAsBytes(words.items));
        try tmp.upload(sizes[0], std.mem.sliceAsBytes(scales.items));
        try mm_mod.tilePacked(mk, s, bits, tmp.ptr, tmp.ptr + sizes[0], ptr, ptr + sizes[0], n, k);
        try s.synchronize();
        freed += try compact(w, d, s, e.field, sizes[0] + sizes[1]);
        try packed_ptrs.append(gpa, e.field.*);
        try packed_bits.append(gpa, bits);
    }
    try s.synchronize();
    if (packed_ptrs.items.len > 0) std.log.info("glm: {d} linears packed ({d}/{d} bits), {d:.2} GiB freed", .{ packed_ptrs.items.len, dense_bits, head_bits, @as(f64, @floatFromInt(freed)) / (1 << 30) });
    const ptrs = try packed_ptrs.toOwnedSlice(gpa);
    errdefer gpa.free(ptrs);
    const bits_out = try packed_bits.toOwnedSlice(gpa);
    const Ctx = struct {
        p: []u64,
        b: []u8,
        pub fn lessThan(c: @This(), a: usize, b: usize) bool {
            return c.p[a] < c.p[b];
        }
        pub fn swap(c: @This(), a: usize, b: usize) void {
            std.mem.swap(u64, &c.p[a], &c.p[b]);
            std.mem.swap(u8, &c.b[a], &c.b[b]);
        }
    };
    std.sort.pdqContext(0, ptrs.len, Ctx{ .p = ptrs, .b = bits_out });
    return .{ .ptrs = ptrs, .bits = bits_out };
}
