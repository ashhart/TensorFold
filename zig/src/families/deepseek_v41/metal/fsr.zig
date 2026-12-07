//! Bounded SSD routed-expert residency (FSR) for DeepSeek V4.1 Flash on Metal (#3667), bit-identical to resident.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const fsr = @import("fsr");
const experts = @import("experts.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;
const names = host.names;
const projection = host.projection;

/// Six stored MXFP4 tensors per routed expert: w1p, w1s, w3p, w3s, w2p, w2s.
pub const components: usize = 6;

pub const Budget = struct {
    routed_bytes: u64,
    resident_base_bytes: u64,
    engram_bytes: u64,
    kv_bytes: u64,
    scratch_bytes: u64,
    pool: fsr.plan.Pool,
    total_bytes: u64,
};

pub const Stats = struct {
    slots: usize,
    slabs_bytes: u64,
    demand_misses: u64,
    forecast_misses: u64,
    read_calls: u64,
    read_bytes: u64,
    logical_bytes: u64,
};

/// Exact byte sizes of one routed MXFP4 expert's six tensors (w1p, w1s, w3p, w3s, w2p, w2s).
pub fn expertStrides(c: *const Config) [components]u64 {
    const h: u64 = c.hidden;
    const w: u64 = c.expert_width;
    const w_code: u64 = w * (h / 2);
    const w_scale: u64 = w * (h / 32);
    const d_code: u64 = h * (w / 2);
    const d_scale: u64 = h * (w / 32);
    return .{ w_code, w_scale, w_code, w_scale, d_code, d_scale };
}

/// Computes exact unified-memory admission for DeepSeek V4.1 Metal under a hard memory ceiling.
pub fn planBudget(
    c: *const Config,
    ssd_experts_bytes: u64,
    context_tokens: u64,
    engram_on_ssd: bool,
    ceiling_bytes: u64,
    max_union: u32,
) !Budget {
    if (c.layers == 0 or c.experts == 0 or c.hidden == 0 or c.expert_width == 0) return error.BadConfig;
    if (c.hidden % 32 != 0 or c.expert_width % 32 != 0) return error.BadConfig;
    const strides = expertStrides(c);
    var per_expert: u64 = 0;
    for (strides) |s| per_expert = try std.math.add(u64, per_expert, s);
    const total_keys: usize = @intCast(try std.math.mul(u64, c.layers, c.experts));
    const routed_bytes = try std.math.mul(u64, total_keys, per_expert);
    const pool = try fsr.plan.poolOf(components, ssd_experts_bytes, strides, total_keys, max_union);

    // Non-routed resident weights: FP8 attention, FP8 shared expert, BF16 embed/head and norms.
    const h: u64 = c.hidden;
    const w: u64 = c.expert_width;
    const q_dim: u64 = @as(u64, c.heads) * c.head_dim;
    const o_dim: u64 = @as(u64, c.o_groups) * c.o_lora;
    const per_layer_fp8: u64 = h * c.q_lora + h * c.head_dim + @as(u64, c.q_lora) * q_dim +
        (q_dim / c.o_groups) * o_dim + o_dim * h + 3 * h * w;
    const per_layer_resident: u64 = per_layer_fp8 + per_layer_fp8 / 1024 + 8 * h * 2;
    const top_bytes: u64 = 2 * @as(u64, c.vocab) * h * 2;
    const resident_base = try std.math.add(u64, top_bytes, try std.math.mul(u64, c.layers, per_layer_resident));

    // Engram tables on SSD keep only bounded per-batch staging (~32 MiB); resident holds full FP8 tables.
    var engram_bytes: u64 = 0;
    if (engram_on_ssd) {
        engram_bytes = 32 << 20;
    } else {
        for (c.engram_rows.items()) |rows| {
            engram_bytes = try std.math.add(u64, engram_bytes, try std.math.mul(u64, rows, c.engram_head_dim));
        }
    }

    // KV cache (4 KV sources + 8 index sources + sliding window) + fixed Metal scratch (~512 MiB).
    const kv_sources: u64 = @max(@as(u64, 1), @as(u64, @intCast(c.kv_sources.len)));
    const idx_sources: u64 = @as(u64, @intCast(c.index_sources.len));
    const kv_per_tok: u64 = kv_sources * c.head_dim * 2 + idx_sources * c.index_dim * 2;
    const kv_bytes = try std.math.mul(u64, context_tokens, kv_per_tok);
    const scratch_bytes: u64 = 512 << 20;

    const pool_bytes = try pool.charged();
    const total = try std.math.add(
        u64,
        try std.math.add(u64, resident_base, pool_bytes),
        try std.math.add(u64, engram_bytes, try std.math.add(u64, kv_bytes, scratch_bytes)),
    );
    if (total > ceiling_bytes) return error.MemoryCeilingExceeded;
    return .{
        .routed_bytes = routed_bytes,
        .resident_base_bytes = resident_base,
        .engram_bytes = engram_bytes,
        .kv_bytes = kv_bytes,
        .scratch_bytes = scratch_bytes,
        .pool = pool,
        .total_bytes = total,
    };
}

/// Uncached macOS shard reader backing ArenaOf(Source, 6) with rolling coalesced AIO.
pub const Source = struct {
    pub const rolling_reads = true;
    files: []const fsr.file.File,

    pub fn fileSize(s: Source, which: usize) !u64 {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].fileSize(0);
    }

    pub fn readAt(s: Source, which: usize, out: []u8, offset: u64) !usize {
        if (which >= s.files.len) return error.NoFile;
        return s.files[which].readAt(0, out, offset);
    }

    pub fn readMany(s: Source, requests: []const fsr.reader.Request, stats: *fsr.reader.Stats) !void {
        return fsr.io_macos.readMany(s.files, requests, stats);
    }
};

pub const Arena = fsr.arena.ArenaOf(Source, components);

/// Bounded Metal GPU pool streaming DeepSeek V4.1 MXFP4 routed experts from SSD into ExpertPtrs tables.
pub const Pool = struct {
    a: std.mem.Allocator,
    layers: u32,
    experts_per_layer: u32,
    strides: [components]usize,
    files: []fsr.file.File,
    spans: [][components]fsr.reader.Span,
    slot_map: []i32,
    slabs: [components]mtl.Buffer,
    tables: []mtl.Buffer,
    keys_buf: []usize,
    arena: Arena,
    plan: fsr.plan.Pool,

    pub fn init(
        a: std.mem.Allocator,
        device: mtl.Device,
        pack: *const Pack,
        c: *const Config,
        budget_bytes: u64,
        max_union: u32,
    ) !Pool {
        if (c.format != .release_fp8) return error.UnsupportedFsrFormat;
        if (pack.dir.len == 0) return error.PackHasNoDirectory;
        const total_keys: usize = @intCast(try std.math.mul(u64, c.layers, c.experts));
        const strides_u64 = expertStrides(c);
        const plan = try fsr.plan.poolOf(components, budget_bytes, strides_u64, total_keys, max_union);
        var strides: [components]usize = undefined;
        for (strides_u64, 0..) |s, i| strides[i] = @intCast(s);

        // Open each shard referenced by routed experts once with macOS F_NOCACHE bypass.
        var files: std.ArrayList(fsr.file.File) = .empty;
        errdefer {
            for (files.items) |f| f.close();
            files.deinit(a);
        }
        var shard_to_file = try a.alloc(?usize, pack.files.items.len);
        defer a.free(shard_to_file);
        @memset(shard_to_file, null);

        const spans = try a.alloc([components]fsr.reader.Span, total_keys);
        errdefer a.free(spans);
        var block_buf: [32]u8 = undefined;
        var name_buf: [256]u8 = undefined;
        const projs = [_]names.ExpertProj{ .w1, .w3, .w2 };
        for (0..c.layers) |layer| {
            const block = try names.blockPrefix(c, @intCast(layer), &block_buf);
            for (0..c.experts) |e| {
                const key = layer * c.experts + e;
                for (projs, 0..) |proj, pi| {
                    const prefix = try std.fmt.bufPrint(&name_buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, proj });
                    const pr = try projection.read(pack, prefix);
                    if (pr != .mxfp4) return error.UnsupportedProjection;
                    const kn = proj.kn(c);
                    if (pr.mxfp4.k != kn[0] or pr.mxfp4.n != kn[1]) return error.BadProjectionShape;
                    const pair = [2]host.pack.Info{ pr.mxfp4.weight, pr.mxfp4.scale };
                    for (pair, 0..) |info, ci| {
                        const fid = shard_to_file[info.file] orelse blk: {
                            const full = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ pack.dir, pack.files.items[info.file] }, 0);
                            defer a.free(full);
                            const opened = try fsr.file.File.open(full);
                            const idx = files.items.len;
                            try files.append(a, opened);
                            shard_to_file[info.file] = idx;
                            break :blk idx;
                        };
                        const comp = pi * 2 + ci;
                        if (info.nbytes != strides[comp]) return error.BadProjectionShape;
                        spans[key][comp] = .{ .file = fid, .offset = info.start, .length = @intCast(info.nbytes) };
                    }
                }
            }
        }
        const owned_files = try files.toOwnedSlice(a);
        errdefer {
            for (owned_files) |f| f.close();
            a.free(owned_files);
        }

        // Allocate six bounded shared Metal GPU slabs and per-layer ExpertPtrs tables.
        var slabs: [components]mtl.Buffer = undefined;
        var slab_slices: [components][]u8 = undefined;
        var made_slabs: usize = 0;
        errdefer for (slabs[0..made_slabs]) |b| b.deinit();
        for (0..components) |i| {
            const nbytes = try std.math.mul(usize, plan.slots, strides[i]);
            slabs[i] = try device.buffer(@max(nbytes, 256), mtl.ResourceOptions.shared);
            slab_slices[i] = slabs[i].contents()[0..nbytes];
            made_slabs += 1;
        }

        const tables = try a.alloc(mtl.Buffer, c.layers);
        errdefer a.free(tables);
        var made_tables: usize = 0;
        errdefer for (tables[0..made_tables]) |t| t.deinit();
        const table_bytes = @as(usize, c.experts) * @sizeOf(experts.ExpertPtrs);
        for (tables) |*t| {
            t.* = try device.buffer(@max(table_bytes, 256), mtl.ResourceOptions.shared);
            @memset(t.contents()[0..table_bytes], 0);
            made_tables += 1;
        }

        const slot_map = try a.alloc(i32, total_keys);
        errdefer a.free(slot_map);
        const keys_buf = try a.alloc(usize, @max(@as(usize, max_union), @as(usize, c.experts)));
        errdefer a.free(keys_buf);

        const arena = try Arena.initMapped(a, .{ .files = owned_files }, spans, strides, slab_slices, slot_map);
        return .{
            .a = a,
            .layers = c.layers,
            .experts_per_layer = c.experts,
            .strides = strides,
            .files = owned_files,
            .spans = spans,
            .slot_map = slot_map,
            .slabs = slabs,
            .tables = tables,
            .keys_buf = keys_buf,
            .arena = arena,
            .plan = plan,
        };
    }

    pub fn deinit(p: *Pool) void {
        p.arena.deinit();
        for (p.tables) |t| t.deinit();
        p.a.free(p.tables);
        for (p.slabs) |b| b.deinit();
        p.a.free(p.keys_buf);
        p.a.free(p.slot_map);
        p.a.free(p.spans);
        for (p.files) |f| f.close();
        p.a.free(p.files);
        p.* = undefined;
    }

    /// Ensures every picked expert in `layer` is resident in the GPU slabs and patches `tables[layer]`.
    pub fn ensureLayer(p: *Pool, layer: u32, picked: []const u32) !mtl.Buffer {
        if (layer >= p.layers) return error.InvalidLayer;
        if (picked.len == 0 or picked.len > p.keys_buf.len) return error.InvalidExpert;
        const base: usize = @as(usize, layer) * p.experts_per_layer;
        for (picked, 0..) |e, i| {
            if (e >= p.experts_per_layer) return error.InvalidExpert;
            p.keys_buf[i] = base + e;
        }
        try p.arena.demand(p.keys_buf[0..picked.len]);
        const dst = p.tables[layer].slice(experts.ExpertPtrs, p.experts_per_layer);
        var bases: [components]u64 = undefined;
        for (p.slabs, 0..) |b, i| bases[i] = b.gpuAddress();
        for (picked) |e| {
            const slot_i32 = p.slot_map[base + e];
            if (slot_i32 < 0) return error.ExpertNotReady;
            const slot: u64 = @intCast(slot_i32);
            dst[e] = .{
                .w1p = bases[0] + slot * p.strides[0],
                .w1s = bases[1] + slot * p.strides[1],
                .w3p = bases[2] + slot * p.strides[2],
                .w3s = bases[3] + slot * p.strides[3],
                .w2p = bases[4] + slot * p.strides[4],
                .w2s = bases[5] + slot * p.strides[5],
            };
        }
        return p.tables[layer];
    }

    /// Overlaps background SSD reads for `next_layer` while the GPU executes the current layer.
    pub fn forecastLayer(p: *Pool, next_layer: u32, predicted: []const u32) !void {
        if (next_layer >= p.layers or predicted.len == 0) return;
        const n = @min(predicted.len, p.keys_buf.len);
        const base: usize = @as(usize, next_layer) * p.experts_per_layer;
        for (predicted[0..n], 0..) |e, i| {
            if (e >= p.experts_per_layer) return error.InvalidExpert;
            p.keys_buf[i] = base + e;
        }
        try p.arena.forecast(p.keys_buf[0..n]);
    }

    pub fn backing(p: *const Pool) []const mtl.Buffer {
        return &p.slabs;
    }

    pub fn stats(p: *const Pool) Stats {
        return .{
            .slots = p.plan.slots,
            .slabs_bytes = p.plan.slabs,
            .demand_misses = p.arena.demand_misses,
            .forecast_misses = p.arena.forecast_misses,
            .read_calls = p.arena.io.calls + p.arena.ahead_io.calls,
            .read_bytes = p.arena.io.bytes + p.arena.ahead_io.bytes,
            .logical_bytes = p.arena.io.logical_bytes + p.arena.ahead_io.logical_bytes,
        };
    }
};

test "dsv41 metal fsr: 32 GiB unified-memory budget fits SSD experts and enforces hard caps" {
    const gib: u64 = 1 << 30;
    const c: Config = .{ .format = .release_fp8 };
    const strides = expertStrides(&c);
    try std.testing.expectEqual(@as(u64, 2304 * 2560), strides[0]);
    try std.testing.expectEqual(@as(u64, 2304 * 160), strides[1]);
    try std.testing.expectEqual(@as(u64, 5120 * 1152), strides[4]);
    try std.testing.expectEqual(@as(u64, 5120 * 72), strides[5]);

    // 32 GiB Mac Metal ceiling (~22.4 GiB): 4 GiB SSD pool + Engram on SSD fits cleanly at 64K context.
    const ceiling: u64 = (224 * gib) / 10;
    const b = try planBudget(&c, 4 * gib, 65536, true, ceiling, 96);
    try std.testing.expect(b.routed_bytes > 200 * gib);
    try std.testing.expect(b.pool.slots >= 96);
    try std.testing.expect(b.total_bytes <= ceiling);

    // Enforces caps at load: undersized pool refuses, and keeping Engram resident refuses 32 GiB ceiling.
    try std.testing.expectError(error.ExpertPoolTooSmall, planBudget(&c, 64 << 20, 65536, true, ceiling, 96));
    try std.testing.expectError(error.MemoryCeilingExceeded, planBudget(&c, 4 * gib, 65536, false, ceiling, 96));
    try std.testing.expectError(error.MemoryCeilingExceeded, planBudget(&c, 16 * gib, 65536, true, ceiling, 96));
}
