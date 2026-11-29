//! Where an imported state lands: a descriptor per Metal engine layout (`release`, `packed`) over host buffer slices.
const std = @import("std");
const g = @import("geometry.zig");
const c = @import("codec.zig");
const fp4 = @import("fp4.zig");

pub const Error = error{ TargetTooSmall, LayoutMismatch, NoDrafterRings, NotExact, RingTooSmall };

pub const Release = struct {
    /// window + pipelines.max_rows: positions p live in slot p % window_slots and p % window_slots + window_slots
    window_slots: u32 = 144,
    /// cfg.window: the drafter's ring row of position p is p % ds_window
    ds_window: u32 = 128,
    layers: []const Layer,
    /// each drafter stage's slot ring: at least ds_window rows of head_dim bf16
    drafter: []const []u8 = &.{},
    /// bytes per index-key row (256 exact bf16 default matching Slot.initExactKeys; 68 legacy E2M1)
    keys_stride: u32 = keys_bf16_stride,

    pub const keys_fp4_stride: u32 = 68;
    pub const keys_bf16_stride: u32 = 256;

    pub const Layer = struct {
        window: []u8,
        pool: []u8 = &.{},
        keys: []u8 = &.{},
        carry: []u8 = &.{},
    };
};

pub const Packed = struct {
    pub const Format = enum { fp4, bf16 };

    live: []u8,
    storage: []u8,
    /// 40 (backbone rings) or 43 (with the drafter's)
    layers: u32,
    /// rows of the ratio-1 owner (an owner of ratio r holds capacity / r)
    capacity: u32,
    /// .bf16 (default) preserves every CUDA row bit-for-bit; .fp4 is legacy requantised E4M3/E2M1 (exact-only)
    format: Format = .bf16,

    pub const ring_stride = 528;
    pub const main_stride = 288;
    pub const index_stride = 68;
    pub const ring_bf16_stride = 512 * 2;
    pub const main_bf16_stride = 512 * 2;
    pub const index_bf16_stride = 128 * 2;
    pub const window = 128;
    pub const capture_rows = 8;
    pub const owners = [_]u32{ 2, 8, 14, 20 };
    pub const ratios = [_]u32{ 2, 2, 2, 1 };

    pub fn ringStrideFor(format: Format) usize {
        return if (format == .bf16) ring_bf16_stride else ring_stride;
    }
    pub fn mainStrideFor(format: Format) usize {
        return if (format == .bf16) main_bf16_stride else main_stride;
    }
    pub fn indexStrideFor(format: Format) usize {
        return if (format == .bf16) index_bf16_stride else index_stride;
    }
    pub fn ringStride(p: Packed) usize {
        return ringStrideFor(p.format);
    }
    pub fn mainStride(p: Packed) usize {
        return mainStrideFor(p.format);
    }
    pub fn indexStride(p: Packed) usize {
        return indexStrideFor(p.format);
    }
    pub fn ringBytes(p: Packed) usize {
        return @as(usize, p.layers) * window * p.ringStride();
    }
    pub const partial_bytes = 7 * 2 * 512 * 4;
    pub const capture_bytes = capture_rows * 2 * 512 * 4;
    pub fn liveBytes(p: Packed) usize {
        return p.ringBytes() + partial_bytes + owners.len * capture_bytes;
    }
    pub fn storageBytesFor(format: Format, capacity: u32) usize {
        var n: usize = 0;
        const row = mainStrideFor(format) + indexStrideFor(format);
        for (ratios) |r| n += @as(usize, capacity / r) * row;
        return n;
    }
    pub fn storageBytes(capacity: u32) usize {
        return storageBytesFor(.fp4, capacity);
    }
    pub fn storageBytesOf(p: Packed) usize {
        return storageBytesFor(p.format, p.capacity);
    }
    pub fn mainOff(p: Packed, id: usize) usize {
        var off: usize = 0;
        const row = p.mainStride() + p.indexStride();
        for (ratios[0..id]) |r| off += @as(usize, p.capacity / r) * row;
        return off;
    }
    pub fn partialOff(p: Packed, id: usize) usize {
        var off = p.ringBytes();
        for (ratios[0..id]) |r| off += 2 * r * 512 * 4;
        return off;
    }
    pub fn captureOff(p: Packed, id: usize) usize {
        return p.ringBytes() + partial_bytes + id * capture_bytes;
    }
};

pub const Layout = union(enum) {
    release: Release,
    @"packed": Packed,

    /// Checks buffers against `geo` and `upto`, then cleans the slot's window, carry and capture; pool/key rows stay.
    pub fn begin(l: Layout, geo: g.Geometry, upto: u64) Error!void {
        switch (l) {
            .release => |r| {
                if (r.layers.len != geo.layers or r.window_slots == 0 or r.ds_window == 0) return error.LayoutMismatch;
                if (r.keys_stride != Release.keys_fp4_stride and r.keys_stride != Release.keys_bf16_stride) return error.LayoutMismatch;
                // a logical ring shorter than the window would overwrite retained rows and still report them landed
                if (r.window_slots < geo.window or (r.drafter.len > 0 and r.ds_window < geo.window)) return error.RingTooSmall;
                for (r.layers, 0..) |layer, i| {
                    if (layer.window.len < 2 * @as(usize, r.window_slots) * 1024) return error.TargetTooSmall;
                    @memset(layer.window, 0);
                    const src = geo.sourceIndex(@intCast(i)) orelse continue;
                    const rows: usize = @intCast(geo.rowsOf(src, upto));
                    if (layer.pool.len < rows * 1024 or layer.keys.len < rows * r.keys_stride) return error.TargetTooSmall;
                    if (geo.sources[src].ratio == 2) {
                        if (layer.carry.len < 4 * 512 * 4) return error.TargetTooSmall;
                        @memset(layer.carry[0 .. 2 * 512 * 4], 0);
                        for (0..2 * 512) |k| std.mem.writeInt(u32, layer.carry[(2 * 512 + k) * 4 ..][0..4], @bitCast(-std.math.inf(f32)), .little);
                    }
                }
                for (r.drafter) |d| if (d.len < @as(usize, r.ds_window) * 1024) return error.TargetTooSmall;
            },
            .@"packed" => |p| {
                if (geo.window != Packed.window or geo.head_dim != 512 or geo.sources.len != Packed.owners.len) return error.LayoutMismatch;
                for (geo.sources, Packed.owners, Packed.ratios) |s, o, r| if (s.layer != o or s.ratio != r) return error.LayoutMismatch;
                if ((p.layers != 40 and p.layers != 43) or p.layers < geo.layers or p.capacity == 0) return error.LayoutMismatch;
                if (upto > p.capacity or p.live.len < p.liveBytes() or p.storage.len < p.storageBytesOf()) return error.TargetTooSmall;
                @memset(p.live[0..p.liveBytes()], 0);
            },
        }
    }

    pub fn hasDrafter(l: Layout, stages: u32) bool {
        return switch (l) {
            .release => |r| r.drafter.len >= stages,
            .@"packed" => |p| p.layers >= 40 + stages,
        };
    }

    /// Position `pos`'s window key of a backbone layer.
    pub fn setWindow(l: Layout, layer: u32, pos: u64, row: *const [512]u16) Error!void {
        switch (l) {
            .release => |r| {
                const n: u64 = r.window_slots;
                const w = r.layers[layer].window;
                inline for (.{ pos % n, pos % n + n }) |slot| c.storeRow(512, row, w[@as(usize, @intCast(slot)) * 1024 ..]);
            },
            .@"packed" => |p| try ring(p, layer, pos, row),
        }
    }

    /// Position `pos`'s key of DSpark stage `stage`.
    pub fn setDrafter(l: Layout, stage: u32, pos: u64, row: *const [512]u16, layers: u32) Error!void {
        switch (l) {
            .release => |r| c.storeRow(512, row, r.drafter[stage][@as(usize, @intCast(pos % r.ds_window)) * 1024 ..]),
            .@"packed" => |p| try ring(p, layers + stage, pos, row),
        }
    }

    fn ring(p: Packed, layer: u32, pos: u64, row: *const [512]u16) Error!void {
        const at = (@as(usize, layer) * Packed.window + @as(usize, @intCast(pos % Packed.window))) * p.ringStride();
        switch (p.format) {
            .bf16 => c.storeRow(512, row, p.live[at..][0..Packed.ring_bf16_stride]),
            .fp4 => try fp4.window(row, p.live[at..][0..Packed.ring_stride]),
        }
    }

    /// Compressed latent row `r` of source `src`.
    pub fn setPool(l: Layout, geo: g.Geometry, src: u32, r: u64, row: *const [512]u16) Error!void {
        switch (l) {
            .release => |rl| c.storeRow(512, row, rl.layers[geo.sources[src].layer].pool[@as(usize, @intCast(r)) * 1024 ..]),
            .@"packed" => |p| {
                const off = p.mainOff(src) + @as(usize, @intCast(r)) * p.mainStride();
                switch (p.format) {
                    .bf16 => c.storeRow(512, row, p.storage[off..][0..Packed.main_bf16_stride]),
                    .fp4 => try fp4.mainRow(row, p.storage[off..][0..Packed.main_stride]),
                }
            },
        }
    }

    /// Index key row `r` of source `src`.
    pub fn setIndex(l: Layout, geo: g.Geometry, src: u32, r: u64, row: *const [128]u16) Error!void {
        switch (l) {
            .release => |rl| {
                const dst = rl.layers[geo.sources[src].layer].keys;
                const row_i: usize = @intCast(r);
                if (rl.keys_stride == Release.keys_bf16_stride) {
                    c.storeRow(128, row, dst[row_i * Release.keys_bf16_stride ..][0..Release.keys_bf16_stride]);
                } else {
                    try fp4.releaseIndexKey(row, dst[row_i * Release.keys_fp4_stride ..][0..Release.keys_fp4_stride]);
                }
            },
            .@"packed" => |p| {
                const rows: usize = p.capacity / Packed.ratios[src];
                const off = p.mainOff(src) + rows * p.mainStride() + @as(usize, @intCast(r)) * p.indexStride();
                switch (p.format) {
                    .bf16 => c.storeRow(128, row, p.storage[off..][0..Packed.index_bf16_stride]),
                    .fp4 => try fp4.index(row, p.storage[off..][0..Packed.index_stride]),
                }
            },
        }
    }

    /// The ratio-2 compressor row of position upto-1 (f32 [512] kv and gate, little-endian) in slot (upto-1) % 2.
    pub fn setCarry(l: Layout, geo: g.Geometry, src: u32, upto: u64, kv: []const u8, gate: []const u8) void {
        const slot: usize = @intCast((upto - 1) % 2);
        switch (l) {
            .release => |rl| {
                const carry = rl.layers[geo.sources[src].layer].carry;
                @memcpy(carry[slot * 2048 ..][0..2048], kv);
                @memcpy(carry[(2 + slot) * 2048 ..][0..2048], gate);
            },
            .@"packed" => |p| {
                const at = p.partialOff(src);
                @memcpy(p.live[at + slot * 2048 ..][0..2048], kv);
                @memcpy(p.live[at + (2 + slot) * 2048 ..][0..2048], gate);
                // the raw-row capture a rollback re-cuts a straddling group from: one slot a position, mod 8
                const cap = p.captureOff(src) + @as(usize, @intCast((upto - 1) % Packed.capture_rows)) * 2 * 2048;
                @memcpy(p.live[cap..][0..2048], kv);
                @memcpy(p.live[cap + 2048 ..][0..2048], gate);
            },
        }
    }
};
