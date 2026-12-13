//! Allotrope's storage layer over the core pool (arXiv:2612.14202): one byte
//! slab of format-tagged K/V pages at any precision, a virtual page table from
//! (layer, keys|values, block) to spans, and a dense staged read that keeps the
//! contiguous-rows contract the attention kernels already take.
//!
//! A page is one full block of `block_tokens` rows in bf16, quantized through
//! the production affine codec at group 64 (affine4_host for 4-bit, the same
//! min/bias over levels at 8-bit) or stored as raw bf16 bytes; a sub-block tail
//! waits dense outside the slab so decode-step updates mint no pages.

const std = @import("std");
const Allocator = std.mem.Allocator;
const a4 = @import("affine4_host.zig");

pub const bf16of = a4.bf16of;
pub const f32of = a4.f32of;

/// Rows one paged block holds.
pub const block_tokens = 64;

/// Elements one affine group covers.
pub const group = a4.group;

/// A page's codec: 16 the dense passthrough, 8 or 4 the affine triple.
pub const Format = struct {
    bits: u8,

    pub const fp16: Format = .{ .bits = 16 };
    pub const q8: Format = .{ .bits = 8 };
    pub const q4: Format = .{ .bits = 4 };

    pub fn quantized(f: Format) bool {
        return f.bits != 16;
    }
};

/// The paper's two format-changing choices: which layer, and whether the block
/// is an attention sink. First and last `anchor_layers` and every layer's first
/// `sink_blocks` blocks keep `anchor_bits`; the middle blocks take `mid_bits`.
pub const Policy = struct {
    anchor_layers: u16 = 2,
    sink_blocks: u16 = 1,
    anchor_bits: u8 = 16,
    mid_bits: u8 = 8,

    pub fn formatFor(p: Policy, layer: u32, n_layers: u32, block_idx: u32) Format {
        if (layer < p.anchor_layers or layer >= n_layers - p.anchor_layers) return .{ .bits = p.anchor_bits };
        if (block_idx < p.sink_blocks) return .{ .bits = p.anchor_bits };
        return .{ .bits = p.mid_bits };
    }
};

/// Bytes one `n`-element block's packed page holds at `f` (n a multiple of group).
pub fn packedBytes(f: Format, n: usize) usize {
    if (!f.quantized()) return n * 2;
    return n * f.bits / 8 + 2 * (n / group) * 2; // codes, then bf16 scales and biases
}

/// `values` packed [codes][scales][biases] under `f`; `out` sized as packedBytes.
pub fn pack(f: Format, values: []const u16, out: []u8) error{BadShape}!void {
    if (values.len % group != 0 or out.len != packedBytes(f, values.len)) return error.BadShape;
    if (!f.quantized()) {
        @memcpy(out, std.mem.sliceAsBytes(values));
        return;
    }
    const groups = values.len / group;
    const codes = out[0 .. values.len * f.bits / 8];
    const scales = std.mem.bytesAsSlice(u16, out[codes.len..][0 .. groups * 2]);
    const biases = std.mem.bytesAsSlice(u16, out[codes.len + groups * 2 ..][0 .. groups * 2]);
    switch (f.bits) {
        4 => {
            const words = std.mem.bytesAsSlice(u32, codes);
            var buf: [group]f32 = undefined;
            for (0..groups) |g| {
                for (values[g * group ..][0..group], 0..) |b, i| buf[i] = f32of(b);
                var w8: [group / 8]u32 = undefined;
                var s1: [1]u16 = undefined;
                var b1: [1]u16 = undefined;
                a4.quantize(&buf, &w8, &s1, &b1);
                @memcpy(words[g * 8 ..][0..8], &w8);
                scales[g] = s1[0];
                biases[g] = b1[0];
            }
        },
        8 => quantize8(values, codes, scales, biases),
        else => unreachable,
    }
}

/// The 8-bit half of the affine pair: one code byte an element, same scale and bias story.
fn quantize8(values: []const u16, codes: []u8, scales: []align(1) u16, biases: []align(1) u16) void {
    for (0..values.len / group) |g| {
        const v = values[g * group ..][0..group];
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (v) |b| {
            const x = f32of(b);
            lo = @min(lo, x);
            hi = @max(hi, x);
        }
        scales[g] = bf16of((hi - lo) / 255);
        biases[g] = bf16of(lo);
        const s = f32of(scales[g]);
        const bias = f32of(biases[g]);
        for (v, g * group..) |b, i| {
            const q: u32 = if (s == 0) 0 else @intFromFloat(std.math.clamp(@round((f32of(b) - bias) / s), 0, 255));
            codes[i] = @intCast(q);
        }
    }
}

/// `n` bf16 elements back from a packed page; `out` is `n` elements.
pub fn unpack(f: Format, raw: []const u8, n: usize, out: []u16) error{BadShape}!void {
    if (n % group != 0 or raw.len != packedBytes(f, n) or out.len != n) return error.BadShape;
    if (!f.quantized()) {
        @memcpy(std.mem.sliceAsBytes(out), raw);
        return;
    }
    const groups = n / group;
    const codes = raw[0 .. n * f.bits / 8];
    const scales = std.mem.bytesAsSlice(u16, raw[codes.len..][0 .. groups * 2]);
    const biases = std.mem.bytesAsSlice(u16, raw[codes.len + groups * 2 ..][0 .. groups * 2]);
    switch (f.bits) {
        4 => {
            const words = std.mem.bytesAsSlice(u32, codes);
            var buf: [group]f32 = undefined;
            for (0..groups) |g| {
                var w8: [group / 8]u32 = undefined;
                @memcpy(&w8, words[g * 8 ..][0..8]);
                const sc: [1]u16 = .{scales[g]};
                const bi: [1]u16 = .{biases[g]};
                a4.dequantize(&w8, &sc, &bi, &buf);
                for (buf, 0..) |x, i| out[g * group + i] = bf16of(x);
            }
        },
        8 => dequantize8(codes, scales, biases, out),
        else => unreachable,
    }
}

fn dequantize8(codes: []const u8, scales: []align(1) const u16, biases: []align(1) const u16, out: []u16) void {
    for (out, 0..) |*o, i| {
        o.* = bf16of(f32of(scales[i / group]) * @as(f32, @floatFromInt(codes[i])) + f32of(biases[i / group]));
    }
}

/// A byte run inside the slab.
pub const Span = struct {
    off: usize,
    len: usize,
};

pub const SlabFull = error{SlabFull};

/// One logical byte arena: variable spans over a first-fit free list with
/// neighbour coalescing on free, so a quantized page's bytes are real savings.
pub const Slab = struct {
    buf: []u8,
    free_list: std.ArrayList(Span), // sorted by off
    used: usize = 0,

    pub fn init(a: Allocator, capacity: usize) !Slab {
        var list: std.ArrayList(Span) = .empty;
        try list.append(a, .{ .off = 0, .len = capacity });
        return .{ .buf = try a.alloc(u8, capacity), .free_list = list };
    }

    pub fn deinit(s: *Slab, a: Allocator) void {
        s.free_list.deinit(a);
        a.free(s.buf);
        s.* = undefined;
    }

    pub fn alloc(s: *Slab, len: usize) SlabFull!Span {
        for (s.free_list.items, 0..) |f, i| {
            if (f.len < len) continue;
            const span = Span{ .off = f.off, .len = len };
            if (f.len == len) {
                _ = s.free_list.orderedRemove(i);
            } else {
                s.free_list.items[i] = .{ .off = f.off + len, .len = f.len - len };
            }
            s.used += len;
            return span;
        }
        return error.SlabFull;
    }

    pub fn free(s: *Slab, a: Allocator, span: Span) !void {
        s.used -= span.len;
        var i: usize = 0;
        while (i < s.free_list.items.len and s.free_list.items[i].off < span.off) : (i += 1) {}
        try s.free_list.insert(a, i, span);
        if (i + 1 < s.free_list.items.len and span.off + span.len == s.free_list.items[i + 1].off) {
            s.free_list.items[i].len += s.free_list.items[i + 1].len;
            _ = s.free_list.orderedRemove(i + 1);
        }
        if (i > 0) {
            const prev = s.free_list.items[i - 1];
            if (prev.off + prev.len == s.free_list.items[i].off) {
                s.free_list.items[i - 1].len += s.free_list.items[i].len;
                _ = s.free_list.orderedRemove(i);
            }
        }
    }

    pub fn write(s: *Slab, span: Span, bytes: []const u8) void {
        @memcpy(s.buf[span.off..][0..span.len], bytes);
    }

    pub fn read(s: *const Slab, span: Span) []const u8 {
        return s.buf[span.off..][0..span.len];
    }
};

/// One stored block: its slab span, codec, row count and row width in elements.
pub const Page = struct {
    span: Span,
    fmt: Format,
    rows: u32,
    row: u32,
};

fn key(layer: u32, which: u8) u64 {
    return (@as(u64, layer) << 8) | which;
}

/// The logical-to-physical map: (layer, k|v) to that stream's ordered pages.
pub const PageTable = struct {
    map: std.AutoHashMap(u64, std.ArrayList(Page)),

    pub fn init(a: Allocator) PageTable {
        return .{ .map = std.AutoHashMap(u64, std.ArrayList(Page)).init(a) };
    }

    pub fn deinit(t: *PageTable, a: Allocator) void {
        var it = t.map.valueIterator();
        while (it.next()) |v| v.deinit(a);
        t.map.deinit();
    }

    /// `layer`'s `which` pages in block order, or empty.
    pub fn pages(t: *const PageTable, layer: u32, which: u8) []const Page {
        const v = t.map.get(key(layer, which)) orelse return &.{};
        return v.items;
    }

    fn append(t: *PageTable, a: Allocator, layer: u32, which: u8, p: Page) !void {
        const g = try t.map.getOrPut(key(layer, which));
        if (!g.found_existing) g.value_ptr.* = .empty;
        try g.value_ptr.append(a, p);
    }

    fn clearLayer(t: *PageTable, a: Allocator, layer: u32) void {
        for ([_]u8{ 'k', 'v' }) |w| {
            if (t.map.fetchRemove(key(layer, w))) |kv_| {
                var list = kv_.value;
                list.deinit(a);
            }
        }
    }
};

/// A dense sub-block tail: elements still short of one whole page, plus the
/// stream's row width so its row count reads back.
const Pending = struct { elems: std.ArrayList(u16), row: u32 };

/// The unified cache: one slab, mixed-precision pages, a pending dense tail a
/// (layer, k|v) stream until a whole block lands, and `denseView` readback —
/// the drop-in contract a serve adapter feeds one-token decode steps into.
pub const Cache = struct {
    n_layers: u32,
    policy: Policy,
    slab: Slab,
    vpt: PageTable,
    pending: std.AutoHashMap(u64, Pending),

    pub fn init(a: Allocator, n_layers: u32, capacity: usize, policy: Policy) !Cache {
        return .{
            .n_layers = n_layers,
            .policy = policy,
            .slab = try Slab.init(a, capacity),
            .vpt = PageTable.init(a),
            .pending = std.AutoHashMap(u64, Pending).init(a),
        };
    }

    pub fn deinit(c: *Cache, a: Allocator) void {
        var it = c.pending.valueIterator();
        while (it.next()) |v| v.elems.deinit(a);
        c.pending.deinit();
        c.vpt.deinit(a);
        c.slab.deinit(a);
        c.* = undefined;
    }

    /// Rows of `layer`'s keys on record, paged and pending.
    pub fn nTokens(c: *const Cache, layer: u32) usize {
        var n: usize = 0;
        for (c.vpt.pages(layer, 'k')) |p| n += p.rows;
        if (c.pending.get(key(layer, 'k'))) |v| n += v.elems.items.len / v.row;
        return n;
    }

    fn storeBlock(c: *Cache, a: Allocator, layer: u32, which: u8, x: []const u16) !void {
        const fmt = c.policy.formatFor(layer, c.n_layers, @intCast(c.vpt.pages(layer, which).len));
        const packed_ = try a.alloc(u8, packedBytes(fmt, x.len));
        defer a.free(packed_);
        try pack(fmt, x, packed_);
        const span = try c.slab.alloc(packed_.len);
        c.slab.write(span, packed_);
        try c.vpt.append(a, layer, which, .{ .span = span, .fmt = fmt, .rows = block_tokens, .row = @intCast(x.len / block_tokens) });
    }

    /// New rows for `layer`: whole blocks land as pages in the slab at the
    /// policy's format, the ragged tail stays dense and pending. `keys` and
    /// `values` share a row count and row width (`row` elements).
    pub fn update(c: *Cache, a: Allocator, layer: u32, keys: []const u16, values: []const u16, row: u32) !void {
        const elems: usize = @as(usize, row) * block_tokens;
        for ([_]struct { which: u8, x: []const u16 }{ .{ .which = 'k', .x = keys }, .{ .which = 'v', .x = values } }) |in| {
            const g = try c.pending.getOrPut(key(layer, in.which));
            if (!g.found_existing) g.value_ptr.* = .{ .elems = .empty, .row = row };
            try g.value_ptr.elems.appendSlice(a, in.x);
            const whole = g.value_ptr.elems.items.len / elems;
            if (whole == 0) continue;
            for (0..whole) |b| try c.storeBlock(a, layer, in.which, g.value_ptr.elems.items[b * elems ..][0..elems]);
            try g.value_ptr.elems.replaceRange(a, 0, whole * elems, &.{});
        }
    }

    /// `layer`'s `which` rows back as one contiguous bf16 run — the input the
    /// attention kernels already take, paged or pending alike.
    pub fn denseView(c: *const Cache, a: Allocator, layer: u32, which: u8, out: *std.ArrayList(u16)) !void {
        out.clearRetainingCapacity();
        for (c.vpt.pages(layer, which)) |p| {
            const start = out.items.len;
            try out.resize(a, start + p.rows * p.row);
            try unpack(p.fmt, c.slab.read(p.span), p.rows * p.row, out.items[start..]);
        }
        if (c.pending.get(key(layer, which))) |v| try out.appendSlice(a, v.elems.items);
        if (out.items.len == 0) return error.NoPages;
    }

    /// Every page of `layer` back to the slab's free list; returns freed bytes.
    pub fn evictLayer(c: *Cache, a: Allocator, layer: u32) !usize {
        var freed: usize = 0;
        for ([_]u8{ 'k', 'v' }) |w| {
            for (c.vpt.pages(layer, w)) |p| {
                freed += p.span.len;
                try c.slab.free(a, p.span);
            }
            if (c.pending.fetchRemove(key(layer, w))) |kv_| {
                var v = kv_.value;
                v.elems.deinit(a);
            }
        }
        c.vpt.clearLayer(a, layer);
        return freed;
    }
};

/// The naive reference: the same policy and codecs, one independent list a
/// (layer, kv), no shared arena — denseView bytes the parity gate compares.
pub const Layered = struct {
    n_layers: u32,
    policy: Policy,
    store: std.AutoHashMap(u64, std.ArrayList(Entry)),
    pending: std.AutoHashMap(u64, Pending),

    const Entry = struct { fmt: Format, rows: u32, row: u32, bytes: []u8 };

    pub fn init(a: Allocator, n_layers: u32, policy: Policy) Layered {
        return .{
            .n_layers = n_layers,
            .policy = policy,
            .store = std.AutoHashMap(u64, std.ArrayList(Entry)).init(a),
            .pending = std.AutoHashMap(u64, Pending).init(a),
        };
    }

    pub fn deinit(l: *Layered, a: Allocator) void {
        var it = l.store.valueIterator();
        while (it.next()) |v| {
            for (v.items) |e| a.free(e.bytes);
            v.deinit(a);
        }
        l.store.deinit();
        var pit = l.pending.valueIterator();
        while (pit.next()) |v| v.elems.deinit(a);
        l.pending.deinit();
    }

    pub fn nTokens(l: *const Layered, layer: u32) usize {
        var n: usize = 0;
        if (l.store.get(key(layer, 'k'))) |v| for (v.items) |e| {
            n += e.rows;
        };
        if (l.pending.get(key(layer, 'k'))) |v| n += v.elems.items.len / v.row;
        return n;
    }

    pub fn update(l: *Layered, a: Allocator, layer: u32, keys: []const u16, values: []const u16, row: u32) !void {
        const elems: usize = @as(usize, row) * block_tokens;
        for ([_]struct { which: u8, x: []const u16 }{ .{ .which = 'k', .x = keys }, .{ .which = 'v', .x = values } }) |in| {
            const pg = try l.pending.getOrPut(key(layer, in.which));
            if (!pg.found_existing) pg.value_ptr.* = .{ .elems = .empty, .row = row };
            try pg.value_ptr.elems.appendSlice(a, in.x);
            const whole = pg.value_ptr.elems.items.len / elems;
            if (whole == 0) continue;
            const lg = try l.store.getOrPut(key(layer, in.which));
            if (!lg.found_existing) lg.value_ptr.* = .empty;
            for (0..whole) |b| {
                const x = pg.value_ptr.elems.items[b * elems ..][0..elems];
                const fmt = l.policy.formatFor(layer, l.n_layers, @intCast(lg.value_ptr.items.len));
                const bytes = try a.alloc(u8, packedBytes(fmt, x.len));
                try pack(fmt, x, bytes);
                try lg.value_ptr.append(a, .{ .fmt = fmt, .rows = block_tokens, .row = row, .bytes = bytes });
            }
            try pg.value_ptr.elems.replaceRange(a, 0, whole * elems, &.{});
        }
    }

    pub fn denseView(l: *const Layered, a: Allocator, layer: u32, which: u8, out: *std.ArrayList(u16)) !void {
        out.clearRetainingCapacity();
        if (l.store.get(key(layer, which))) |v| {
            for (v.items) |e| {
                const start = out.items.len;
                try out.resize(a, start + e.rows * e.row);
                try unpack(e.fmt, e.bytes, e.rows * e.row, out.items[start..]);
            }
        }
        if (l.pending.get(key(layer, which))) |v| try out.appendSlice(a, v.elems.items);
        if (out.items.len == 0) return error.NoPages;
    }
};

test {
    _ = @import("allotrope_test.zig");
}
