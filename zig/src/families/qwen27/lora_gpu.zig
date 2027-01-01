//! Runtime PEFT LoRA overlay on Metal for dense Qwen3.5 layers (row-invariant, zero base-weight mutation).
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const peft = core.qwen_peft_lora;
const sources = @import("qwen_runtime_sources");
const cfg = @import("config.zig");
const projection = @import("projection.zig");

pub const Slot = peft.Slot;
const Ref = projection.Ref;

const DownParams = extern struct {
    rows: u32,
    in_dim: u32,
    rank: u32,
};

const UpParams = extern struct {
    rows: u32,
    out_dim: u32,
    rank: u32,
    stride: u32,
    col0: u32,
};

pub const max_group: usize = 4;

pub const Call = struct {
    slot: Slot,
    x: Ref,
    y: Ref,
    stride: u32,
    col0: u32,
    rows: u32,
};

const Entry = struct {
    a_t: mtl.Buffer,
    b_t: mtl.Buffer,
    in_dim: u32,
    out_dim: u32,
};

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    device: mtl.Device,
    down: mtl.Pipeline,
    up: mtl.Pipeline,
    rank: u32,
    digest: [32]u8,
    layers: usize,
    entries: []?Entry, // [layers * peft.max_slots]
    scratch: mtl.Buffer,
    scratch_rows: u32,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: mtl.Device, c: cfg.Config, adapter_dir: []const u8, max_rows: u32) !Runtime {
        if (c.moe() or c.looped or c.ranks != 1) return error.LoraUnsupportedModel;
        if (max_rows == 0) return error.LoraSizeOverflow;
        var linear: [cfg.max_layers]bool = @splat(false);
        for (0..c.layers) |i| linear[i] = c.kind(i) == .linear;
        const shape: peft.Shape = .{
            .layers = c.layers,
            .hidden = c.hidden,
            .intermediate = c.intermediate,
            .q_heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .k_heads = c.k_heads,
            .v_heads = c.v_heads,
            .dk = c.dk,
            .dv = c.dv,
            .linear = linear[0..c.layers],
        };
        var loaded = try peft.load(allocator, io, adapter_dir, shape);
        defer loaded.deinit();

        const lib = try mtl.Library.fromSource(device, sources.lora, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const down = try mtl.Pipeline.init(device, lib, "qwen27_lora_down", false);
        errdefer down.deinit();
        const up = try mtl.Pipeline.init(device, lib, "qwen27_lora_up", false);
        errdefer up.deinit();

        const rank: u32 = @intCast(loaded.rank);
        const scratch_elems = try std.math.mul(usize, try std.math.mul(usize, max_rows, loaded.rank), max_group);
        const scratch_bytes = try std.math.mul(usize, scratch_elems, 2);
        const scratch = try device.buffer(@max(scratch_bytes, 16), mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        errdefer scratch.deinit();

        const table_len = try std.math.mul(usize, c.layers, peft.max_slots);
        const entries = try allocator.alloc(?Entry, table_len);
        @memset(entries, null);
        errdefer {
            for (entries) |e| if (e) |item| {
                item.a_t.deinit();
                item.b_t.deinit();
            };
            allocator.free(entries);
        }
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (loaded.pairs) |pair| {
            const a_bytes = std.mem.sliceAsBytes(pair.a_t);
            const b_bytes = std.mem.sliceAsBytes(pair.b_t);
            const a_buf = try device.buffer(a_bytes.len, opts);
            errdefer a_buf.deinit();
            @memcpy(a_buf.contents()[0..a_bytes.len], a_bytes);
            const b_buf = try device.buffer(b_bytes.len, opts);
            errdefer b_buf.deinit();
            @memcpy(b_buf.contents()[0..b_bytes.len], b_bytes);
            const idx = pair.layer * peft.max_slots + @backingInt(pair.slot);
            entries[idx] = .{
                .a_t = a_buf,
                .b_t = b_buf,
                .in_dim = @intCast(pair.in),
                .out_dim = @intCast(pair.out),
            };
        }
        std.log.info("qwen27: loaded PEFT LoRA from {s} (r={d}, scale={d:.3}, {d} target projections)", .{ adapter_dir, loaded.rank, loaded.scale, loaded.pairs.len });
        return .{
            .allocator = allocator,
            .device = device,
            .down = down,
            .up = up,
            .rank = rank,
            .digest = loaded.digest,
            .layers = c.layers,
            .entries = entries,
            .scratch = scratch,
            .scratch_rows = max_rows,
        };
    }

    pub fn deinit(r: *Runtime) void {
        for (r.entries) |e| if (e) |item| {
            item.a_t.deinit();
            item.b_t.deinit();
        };
        r.allocator.free(r.entries);
        r.scratch.deinit();
        r.up.deinit();
        r.down.deinit();
        r.* = undefined;
    }

    pub fn appendBuffers(r: *const Runtime, a: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.append(a, r.scratch);
        for (r.entries) |e| if (e) |item| {
            try list.append(a, item.a_t);
            try list.append(a, item.b_t);
        };
    }

    /// Grow scratch if the frame capacity widened after initial model load.
    pub fn ensureRows(r: *Runtime, rows: u32) !void {
        if (rows <= r.scratch_rows) return;
        const elems = try std.math.mul(usize, try std.math.mul(usize, rows, r.rank), max_group);
        const bytes = try std.math.mul(usize, elems, 2);
        const next = try r.device.buffer(@max(bytes, 16), mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        r.scratch.deinit();
        r.scratch = next;
        r.scratch_rows = rows;
    }

    pub fn has(r: *const Runtime, layer: usize, slot: Slot) bool {
        if (layer >= r.layers) return false;
        return r.entries[layer * peft.max_slots + @backingInt(slot)] != null;
    }

    /// Overflow-checked host bounds validation before any GPU dispatch.
    pub fn validateDispatch(rows: u32, in_dim: u32, out_dim: u32, rank: u32, stride: u32, col0: u32, scratch_rows: u32, x_len: usize, x_off: usize, y_len: usize, y_off: usize) !void {
        if (rows == 0) return;
        if (rows > scratch_rows or rank == 0 or rank > peft.max_rank or in_dim == 0 or out_dim == 0) return error.LoraDispatchBounds;
        const end_col = std.math.add(u32, col0, out_dim) catch return error.LoraDispatchBounds;
        if (stride < end_col) return error.LoraDispatchBounds;
        const x_elems = std.math.mul(usize, rows, in_dim) catch return error.LoraDispatchBounds;
        const x_bytes = std.math.mul(usize, x_elems, 2) catch return error.LoraDispatchBounds;
        const x_end = std.math.add(usize, x_off, x_bytes) catch return error.LoraDispatchBounds;
        if (x_end > x_len) return error.LoraDispatchBounds;
        const y_row_span = std.math.mul(usize, rows - 1, stride) catch return error.LoraDispatchBounds;
        const y_elems = std.math.add(usize, y_row_span, end_col) catch return error.LoraDispatchBounds;
        const y_bytes = std.math.mul(usize, y_elems, 2) catch return error.LoraDispatchBounds;
        const y_end = std.math.add(usize, y_off, y_bytes) catch return error.LoraDispatchBounds;
        if (y_end > y_len) return error.LoraDispatchBounds;
    }

    /// Adds LoRA delta for `(layer, slot)` into `y[row][col0..col0+out_dim]` (`y` row stride `stride` elements).
    pub fn apply(r: *const Runtime, e: mtl.ComputeEncoder, layer: usize, slot: Slot, x: Ref, y: Ref, stride: u32, col0: u32, rows: u32) !void {
        try r.applyGroup(e, layer, &.{.{ .slot = slot, .x = x, .y = y, .stride = stride, .col0 = col0, .rows = rows }});
    }

    /// Runs up to `max_group` disjoint-output LoRAs in two parallel waves (downs, barrier, ups, barrier).
    pub fn applyGroup(r: *const Runtime, e: mtl.ComputeEncoder, layer: usize, calls: []const Call) !void {
        if (calls.len == 0) return;
        if (calls.len > max_group or layer >= r.layers) return error.LoraDispatchBounds;
        const lane_bytes = @as(usize, r.scratch_rows) * @as(usize, r.rank) * 2;
        var active: [max_group]struct { call: Call, entry: Entry, scratch_off: usize } = undefined;
        var n_active: usize = 0;
        for (calls) |c| {
            if (c.rows == 0) continue;
            const entry = r.entries[layer * peft.max_slots + @backingInt(c.slot)] orelse continue;
            try validateDispatch(c.rows, entry.in_dim, entry.out_dim, r.rank, c.stride, c.col0, r.scratch_rows, c.x.buffer.length(), c.x.offset, c.y.buffer.length(), c.y.offset);
            active[n_active] = .{ .call = c, .entry = entry, .scratch_off = n_active * lane_bytes };
            n_active += 1;
        }
        if (n_active == 0) return;
        e.setPipeline(r.down);
        for (active[0..n_active]) |item| {
            const dp: DownParams = .{ .rows = item.call.rows, .in_dim = item.entry.in_dim, .rank = r.rank };
            e.setBuffer(item.call.x.buffer, item.call.x.offset, 0);
            e.setBuffer(item.entry.a_t, 0, 1);
            e.setBuffer(r.scratch, item.scratch_off, 2);
            e.setValue(dp, 3);
            e.dispatchGroups(mtl.Size.of(item.call.rows, r.rank, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
        e.setPipeline(r.up);
        for (active[0..n_active]) |item| {
            const up_p: UpParams = .{ .rows = item.call.rows, .out_dim = item.entry.out_dim, .rank = r.rank, .stride = item.call.stride, .col0 = item.call.col0 };
            const col_groups = (item.entry.out_dim + 255) / 256;
            e.setBuffer(item.call.y.buffer, item.call.y.offset, 0);
            e.setBuffer(r.scratch, item.scratch_off, 1);
            e.setBuffer(item.entry.b_t, 0, 2);
            e.setValue(up_p, 3);
            e.dispatchGroups(mtl.Size.of(col_groups, item.call.rows, 1), mtl.Size.of(256, 1, 1));
        }
        e.barrier();
    }

    /// Mix adapter digest into a 64-bit tag for cost-shape and cache isolation.
    pub fn mixTag(r: *const Runtime, base: u64) u64 {
        var h = std.hash.Wyhash.init(base ^ 0x4c6f5241);
        h.update(&r.digest);
        return h.final() | 1;
    }
};

test "Metal LoRA host bounds validation refuses malformed shapes, stride, col0 and buffer overflow" {
    try Runtime.validateDispatch(4, 64, 128, 32, 256, 128, 8, 4 * 64 * 2, 0, 4 * 256 * 2, 0);
    try Runtime.validateDispatch(0, 64, 128, 32, 128, 0, 8, 0, 0, 0, 0);
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(9, 64, 128, 32, 128, 0, 8, 9 * 64 * 2, 0, 9 * 128 * 2, 0));
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(4, 64, 128, 0, 128, 0, 8, 4 * 64 * 2, 0, 4 * 128 * 2, 0));
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(4, 64, 128, 32, 0, 128, 8, 4 * 64 * 2, 0, 4 * 256 * 2, 0));
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(4, 64, 128, 32, 200, 128, 8, 4 * 64 * 2, 0, 4 * 256 * 2, 0));
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(4, 64, 128, 32, 128, 0, 8, 4 * 64 * 2 - 2, 0, 4 * 128 * 2, 0));
    try std.testing.expectError(error.LoraDispatchBounds, Runtime.validateDispatch(4, 64, 128, 32, 128, 0, 8, 4 * 64 * 2, 0, 4 * 128 * 2 - 2, 0));
}
