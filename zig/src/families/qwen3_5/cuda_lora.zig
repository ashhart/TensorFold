//! Runtime PEFT LoRA overlay on the CUDA Qwen3.5 engine using qwen35_loop_lora_{down,up} (CUDA-graph safe).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const peft = core.qwen_peft_lora;
const geometry = @import("cuda_geometry.zig");
const looped_memory = @import("looped_memory.zig");
const sig = cuda.kernels.loop_sig;

pub const Slot = peft.Slot;

pub const Entry = struct {
    a_t: u64 = 0,
    b_t: u64 = 0,
    in_dim: usize = 0,
    out_dim: usize = 0,
};

pub const State = struct {
    rank: usize,
    layers: usize,
    digest: [32]u8 = @splat(0),
    mod: ?cuda.Module = null,
    down: cuda.Function = undefined,
    up: cuda.Function = undefined,
    entries: []Entry,
    t: u64 = 0,
};

pub fn shapeOf(g: *const geometry.Geometry) peft.Shape {
    return .{
        .layers = g.layers,
        .hidden = g.hidden,
        .intermediate = g.intermediate,
        .q_heads = g.q_heads,
        .kv_heads = g.kv_heads,
        .head_dim = geometry.head_dim,
        .k_heads = g.k_heads,
        .v_heads = g.v_heads,
        .dk = geometry.dk,
        .dv = geometry.dk,
        .linear = g.linear[0..g.layers],
    };
}

/// Refuses unsupported flag combinations before device work.
pub fn admit(lora: ?[]const u8, looped: bool, slide: bool, staged: bool, clef: bool) !void {
    if (lora == null) return;
    if (looped) return error.LoraWithLoopAdapter;
    if (slide) return error.LoraWithSlide;
    if (staged) return error.LoraUnsupportedModel;
    if (clef) return error.LoraWithJointHead;
}

/// Validates adapter metadata and accounts for its arena bytes before device allocation.
pub fn prepare(gpa: std.mem.Allocator, io: std.Io, g: *geometry.Geometry, lora_dir: ?[]const u8) !?State {
    const dir = lora_dir orelse return null;
    if (g.moe() or g.loop != null or g.arith != .qwen or g.whole != 0 or g.first != 0) return error.LoraUnsupportedModel;
    const plan = try peft.deviceBytes(gpa, io, dir, shapeOf(g), 256);
    g.lora_bytes = plan.bytes;
    const total_slots = try std.math.mul(usize, g.layers, peft.max_slots);
    const entries = try gpa.alloc(Entry, total_slots);
    @memset(entries, .{});
    return .{
        .rank = plan.rank,
        .layers = g.layers,
        .entries = entries,
    };
}

/// Resolves the compiled BF16 LoRA kernels from `cuda.kernels.qwen35_loop`.
pub fn open(e: anytype) !void {
    const st = &e.lora.?;
    st.mod = try cuda.Module.load(e.d, cuda.kernels.qwen35_loop);
    errdefer st.mod.?.unload();
    st.down = try st.mod.?.function("qwen35_loop_lora_down");
    st.up = try st.mod.?.function("qwen35_loop_lora_up");
}

/// Loads, validates, packs, and uploads all LoRA factors into the engine weight arena.
pub fn load(e: anytype, io: std.Io, lora_dir: []const u8) !void {
    const st = &e.lora.?;
    var loaded = try peft.load(e.gpa, io, lora_dir, shapeOf(&e.g));
    defer loaded.deinit();
    if (loaded.rank != st.rank) return error.LoraInvalidRank;
    st.digest = loaded.digest;
    for (loaded.pairs) |pair| {
        const idx = pair.layer * peft.max_slots + @backingInt(pair.slot);
        st.entries[idx] = .{
            .a_t = try @import("cuda_weights.zig").upload(e, std.mem.sliceAsBytes(pair.a_t)),
            .b_t = try @import("cuda_weights.zig").upload(e, std.mem.sliceAsBytes(pair.b_t)),
            .in_dim = pair.in,
            .out_dim = pair.out,
        };
    }
    std.log.info("qwen3_5(cuda): loaded PEFT LoRA from {s} (r={d}, scale={d:.3}, {d} target projections)", .{ lora_dir, loaded.rank, loaded.scale, loaded.pairs.len });
}

pub fn close(e: anytype) void {
    if (e.lora) |*st| {
        if (st.mod) |*m| m.unload();
        e.gpa.free(st.entries);
        e.lora = null;
    }
}

/// Overflow-checked host bounds validation before launching CUDA LoRA kernels.
pub fn validateDispatch(rows: usize, in_dim: usize, out_dim: usize, rank: usize, x: u64, out: u64, t: u64, a_t: u64, b_t: u64) !void {
    if (rows == 0) return;
    if (rank == 0 or rank > peft.max_rank or in_dim == 0 or out_dim == 0) return error.LoraDispatchBounds;
    if (x == 0 or out == 0 or t == 0 or a_t == 0 or b_t == 0) return error.LoraDispatchBounds;
    const max_c_int: usize = @intCast(std.math.maxInt(c_int));
    if (in_dim > max_c_int or out_dim > max_c_int or rank > max_c_int) return error.LoraDispatchBounds;
    _ = std.math.mul(usize, rows, in_dim) catch return error.LoraDispatchBounds;
    _ = std.math.mul(usize, rows, out_dim) catch return error.LoraDispatchBounds;
    _ = std.math.mul(usize, rows, rank) catch return error.LoraDispatchBounds;
}

/// Adds LoRA delta for `(layer, slot)` in-place onto `out` (`[rows, out_dim]` BF16) from `x` (`[rows, in_dim]` BF16).
pub fn apply(e: anytype, layer: usize, slot: Slot, x: u64, out: u64, rows: usize, params: u64) !void {
    const st = &(e.lora orelse return);
    if (rows == 0) return;
    if (layer >= st.layers) return error.LoraDispatchBounds;
    const entry = st.entries[layer * peft.max_slots + @backingInt(slot)];
    if (entry.a_t == 0) return;
    try validateDispatch(rows, entry.in_dim, entry.out_dim, st.rank, x, out, st.t, entry.a_t, entry.b_t);
    const down_args = .{ x, entry.a_t, st.t, @as(c_int, @intCast(entry.in_dim)), @as(c_int, @intCast(st.rank)), params };
    sig.check(sig.lora_down, @TypeOf(down_args));
    try e.run(st.down, .{ rows, st.rank, 1 }, .{ 256, 1, 1 }, down_args);
    const up_args = .{ out, st.t, entry.b_t, @as(c_int, @intCast(entry.out_dim)), @as(c_int, @intCast(st.rank)), @as(c_int, @intCast(entry.out_dim)), @as(c_int, 0), params };
    sig.check(sig.lora_up, @TypeOf(up_args));
    try e.run(st.up, .{ rows, 1, 1 }, .{ 256, 1, 1 }, up_args);
}

/// Scratch bytes needed for `rows` rows of rank `rank` BF16 latent buffer.
pub fn scratchBytes(rows: usize, rank: usize) !usize {
    const elems = std.math.mul(usize, rows, rank) catch return error.LoraSizeOverflow;
    return std.math.mul(usize, elems, 2) catch return error.LoraSizeOverflow;
}

/// Combined adapter device bytes for CUDA preflight admission (`--loop-adapter` or `--lora`).
pub fn familyBytes(gpa: std.mem.Allocator, io: std.Io, o: anytype) !u64 {
    const loop_bytes = try looped_memory.familyBytes(gpa, io, o);
    const lora_dir = if (@hasField(@TypeOf(o), "lora")) o.lora else null;
    const dir = lora_dir orelse return loop_bytes;
    const g = try geometry.Geometry.read(gpa, io, o.dir);
    if (g.moe() or g.loop != null or g.arith != .qwen) return error.LoraUnsupportedModel;
    const plan = try peft.deviceBytes(gpa, io, dir, shapeOf(&g), 256);
    const scratch = try scratchBytes(@import("cuda_round.zig").max_rows, plan.rank);
    const lora_total = std.math.add(usize, plan.bytes, scratch) catch return error.LoraSizeOverflow;
    return std.math.add(u64, loop_bytes, @intCast(lora_total)) catch error.LoraSizeOverflow;
}

test "CUDA LoRA host dispatch validation refuses null pointers, zero dims, and overflow" {
    try validateDispatch(16, 4096, 8192, 32, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000);
    try validateDispatch(0, 4096, 8192, 32, 0, 0, 0, 0, 0);
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 0, 8192, 32, 1, 1, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 0, 32, 1, 1, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 0, 1, 1, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, peft.max_rank + 1, 1, 1, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 32, 0, 1, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 32, 1, 0, 1, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 32, 1, 1, 0, 1, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 32, 1, 1, 1, 0, 1));
    try std.testing.expectError(error.LoraDispatchBounds, validateDispatch(1, 4096, 8192, 32, 1, 1, 1, 1, 0));
}
