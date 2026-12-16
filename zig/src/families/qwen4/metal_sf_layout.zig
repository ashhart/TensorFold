//! Zero-copy unified-memory Metal layout for Qwen4 safetensors routed experts: NVFP4 and Block-FP8 [128,128].
const std = @import("std");
const cfg = @import("config.zig");
const sf = @import("safetensors_moe.zig");
const st = @import("core").safetensors;

/// The page size Apple Silicon maps files and no-copy buffers with.
pub const apple_page: u64 = 16384;
/// Routed pairs one grouped-prefill item covers.
pub const group: usize = 4;
/// Byte alignment a mapped tensor's offset needs so a kernel can read it as 32-bit words.
pub const word: u64 = 4;
/// Byte alignment of every staged copy and every routing plan section.
pub const section: u64 = 16;

pub const Error = error{
    Qwen4MetalExpertFormat,
    Qwen4MetalExpertGeometry,
    Qwen4MetalExpertTensor,
    Qwen4MetalExpertShard,
    Qwen4RouterShape,
    Overflow,
    OutOfMemory,
};

pub const Geometry = struct {
    layers: usize,
    experts: usize,
    top: usize,
    hidden: usize,
    intermediate: usize,

    pub fn of(c: *const cfg.Config) Geometry {
        return .{ .layers = c.layers, .experts = c.experts, .top = c.top_k, .hidden = c.hidden, .intermediate = c.intermediate };
    }

    /// Refuse every format but NVFP4 and Block-FP8, and widths their scale groups do not tile.
    pub fn check(g: Geometry, fmt: sf.Format) Error!void {
        const tile: usize = switch (fmt) {
            .nvfp4 => 32,
            .fp8_block128 => 128,
            else => return error.Qwen4MetalExpertFormat,
        };
        if (g.layers == 0 or g.experts == 0 or g.top == 0 or g.top > g.experts) return error.Qwen4MetalExpertGeometry;
        if (g.experts > std.math.maxInt(u32) or g.hidden == 0 or g.intermediate == 0) return error.Qwen4MetalExpertGeometry;
        if (g.hidden % tile != 0 or g.intermediate % tile != 0) return error.Qwen4MetalExpertGeometry;
    }

    /// Output rows and input columns of gate_proj (0), up_proj (1) and down_proj (2).
    pub fn dims(g: Geometry, proj: usize) struct { n: usize, k: usize } {
        return if (proj == 2) .{ .n = g.hidden, .k = g.intermediate } else .{ .n = g.intermediate, .k = g.hidden };
    }
};

pub const Role = enum { weight, scale, global };

pub fn roles(fmt: sf.Format) []const Role {
    return if (fmt == .nvfp4) &.{ .weight, .scale, .global } else &.{ .weight, .scale };
}

/// The tensor name tail each role reads, as safetensors_moe.admit checks it.
pub fn tail(fmt: sf.Format, role: Role) []const u8 {
    return switch (role) {
        .weight => "weight",
        .scale => if (fmt == .nvfp4) "weight_scale" else "weight_scale_inv",
        .global => "weight_scale_2",
    };
}

/// The stored dtype and shape of one role's tensor; FP8 scale tables are F32 or BF16 as `fp8_scale` says.
pub fn stored(fmt: sf.Format, g: Geometry, proj: usize, role: Role, fp8_scale: st.DType) struct { dtype: st.DType, dims: [2]usize, rank: usize } {
    const d = g.dims(proj);
    const nv = fmt == .nvfp4;
    return switch (role) {
        .weight => if (nv) .{ .dtype = .u8, .dims = .{ d.n, d.k / 2 }, .rank = 2 } else .{ .dtype = .f8_e4m3, .dims = .{ d.n, d.k }, .rank = 2 },
        .scale => if (nv) .{ .dtype = .f8_e4m3, .dims = .{ d.n, d.k / 16 }, .rank = 2 } else .{ .dtype = fp8_scale, .dims = .{ d.n / 128, d.k / 128 }, .rank = 2 },
        .global => .{ .dtype = .f32, .dims = .{ 1, 1 }, .rank = 0 },
    };
}

pub fn tensorBytes(fmt: sf.Format, g: Geometry, proj: usize, role: Role, fp8_scale: st.DType) Error!u64 {
    const s = stored(fmt, g, proj, role, fp8_scale);
    return std.math.mul(u64, try std.math.mul(u64, s.dims[0], s.dims[1]), s.dtype.size());
}

pub const Bytes = struct { codes: u64, scales: u64, globals: u64, total: u64 };

/// Exact routed-expert bytes a forward reads: every layer, expert and projection; calibration scalars excluded.
pub fn routedBytes(fmt: sf.Format, g: Geometry, fp8_scale: st.DType) Error!Bytes {
    try g.check(fmt);
    if (fmt == .fp8_block128 and fp8_scale != .f32 and fp8_scale != .bf16) return error.Qwen4MetalExpertFormat;
    var one: [3]u64 = @splat(0);
    for (0..3) |proj| for (roles(fmt)) |role| {
        one[@backingInt(role)] += try tensorBytes(fmt, g, proj, role, fp8_scale);
    };
    const mats = try std.math.mul(u64, g.layers, g.experts);
    const codes = try std.math.mul(u64, mats, one[0]);
    const scales = try std.math.mul(u64, mats, one[1]);
    const globals = try std.math.mul(u64, mats, one[2]);
    return .{ .codes = codes, .scales = scales, .globals = globals, .total = try std.math.add(u64, try std.math.add(u64, codes, scales), globals) };
}

/// One shard as mapped: its parsed header, where its data region starts (8 + header length) and its file length.
pub const Shard = struct { header: st.Header, data: u64, len: u64 };

/// The page-aligned file span one shard's no-copy buffer wraps; len 0 when the shard holds no expert tensor.
pub const Window = struct { lo: u64 = 0, len: u64 = 0 };

/// Where a kernel finds one tensor: a byte offset into its shard's window, or into the staging buffer when copied.
pub const Slot = struct { shard: u32, file: u64, offset: u64, bytes: u64, copied: bool };

pub const Map = struct {
    fmt: sf.Format,
    geometry: Geometry,
    fp8_scale: st.DType,
    page: u64,
    windows: []Window,
    slots: []Slot,
    mapped: u64,
    in_place: u64,
    copied: u64,
    staged: u64,

    pub fn deinit(m: *Map, a: std.mem.Allocator) void {
        a.free(m.windows);
        a.free(m.slots);
        m.* = undefined;
    }

    pub fn slot(m: *const Map, layer: usize, expert: usize, proj: usize, role: Role) Slot {
        return m.slots[slotIndex(m.fmt, m.geometry, layer, expert, proj, role)];
    }

    /// One slot's bytes, read through the windows' base pointers (as a kernel sees them) or the staging buffer.
    pub fn view(m: *const Map, bases: []const []const u8, staging: []const u8, s: Slot) Error![]const u8 {
        const from = if (s.copied) staging else bases[s.shard];
        if (!s.copied and from.len != m.windows[s.shard].len) return error.Qwen4MetalExpertShard;
        if (s.offset > from.len or s.bytes > from.len - s.offset) return error.Qwen4MetalExpertShard;
        return from[@intCast(s.offset)..][0..@intCast(s.bytes)];
    }

    /// Copy every misaligned tensor from the shards' whole-file bytes into `staging` (exactly `staged` bytes).
    pub fn stage(m: *const Map, files: []const []const u8, staging: []u8) Error!void {
        if (files.len != m.windows.len or staging.len != m.staged) return error.Qwen4MetalExpertShard;
        for (m.slots) |s| if (s.copied) {
            const src = files[s.shard];
            if (s.file > src.len or s.bytes > src.len - s.file) return error.Qwen4MetalExpertShard;
        };
        for (m.slots) |s| if (s.copied) {
            @memcpy(staging[@intCast(s.offset)..][0..@intCast(s.bytes)], files[s.shard][@intCast(s.file)..][0..@intCast(s.bytes)]);
        };
    }
};

pub fn slotCount(fmt: sf.Format, g: Geometry) Error!usize {
    return std.math.mul(usize, try std.math.mul(usize, try std.math.mul(usize, g.layers, g.experts), 3), roles(fmt).len);
}

pub fn slotIndex(fmt: sf.Format, g: Geometry, layer: usize, expert: usize, proj: usize, role: Role) usize {
    return ((layer * g.experts + expert) * 3 + proj) * roles(fmt).len + @backingInt(role);
}

const Hit = struct { shard: u32, entry: st.Entry };

fn entryIn(shards: []const Shard, name: []const u8) Error!Hit {
    var found: ?Hit = null;
    for (shards, 0..) |s, i| if (s.header.get(name)) |e| {
        if (found != null) return error.Qwen4MetalExpertShard;
        found = .{ .shard = @intCast(i), .entry = e };
    };
    return found orelse error.Qwen4MetalExpertTensor;
}

/// Place every routed-expert tensor: in place in its shard's page-aligned window when word-aligned, else staged.
pub fn mapPlan(a: std.mem.Allocator, fmt: sf.Format, g: Geometry, ns_prefix: []const u8, shards: []const Shard, page: u64) Error!Map {
    try g.check(fmt);
    if (page < word or !std.math.isPowerOfTwo(page) or shards.len == 0 or shards.len > std.math.maxInt(u32)) return error.Qwen4MetalExpertShard;
    for (shards) |s| if (s.data < 8 or s.data > s.len) return error.Qwen4MetalExpertShard;
    var nb: [320]u8 = undefined;
    const first = try entryIn(shards, try nameOf(fmt, ns_prefix, .{ 0, 0, 0 }, .scale, &nb));
    const fp8_scale: st.DType = if (fmt == .fp8_block128) first.entry.dtype else .f32;
    if (fp8_scale != .f32 and fp8_scale != .bf16) return error.Qwen4MetalExpertTensor;
    _ = try routedBytes(fmt, g, fp8_scale);
    const slots = try a.alloc(Slot, try slotCount(fmt, g));
    errdefer a.free(slots);
    const windows = try a.alloc(Window, shards.len);
    errdefer a.free(windows);
    const lo = try a.alloc(u64, shards.len);
    defer a.free(lo);
    const hi = try a.alloc(u64, shards.len);
    defer a.free(hi);
    @memset(lo, std.math.maxInt(u64));
    @memset(hi, 0);
    var staged: u64 = 0;
    var copied: u64 = 0;
    var in_place: u64 = 0;
    for (0..g.layers) |layer| for (0..g.experts) |expert| for (0..3) |proj| for (roles(fmt)) |role| {
        const name = try nameOf(fmt, ns_prefix, .{ layer, expert, proj }, role, &nb);
        const hit = try entryIn(shards, name);
        const want = stored(fmt, g, proj, role, fp8_scale);
        const scalar = role == .global and (sf.same(hit.entry, .f32, &.{}) or sf.same(hit.entry, .f32, &.{1}));
        if (!scalar and !sf.same(hit.entry, want.dtype, want.dims[0..want.rank])) return error.Qwen4MetalExpertTensor;
        const s = shards[hit.shard];
        const file = try std.math.add(u64, s.data, hit.entry.begin);
        const bytes: u64 = hit.entry.end - hit.entry.begin;
        if (file > s.len or bytes > s.len - file) return error.Qwen4MetalExpertShard;
        const aligned = file % word == 0;
        var at: Slot = .{ .shard = hit.shard, .file = file, .offset = 0, .bytes = bytes, .copied = !aligned };
        if (aligned) {
            lo[hit.shard] = @min(lo[hit.shard], file);
            hi[hit.shard] = @max(hi[hit.shard], file + bytes);
            in_place += bytes;
        } else {
            at.offset = try up(staged, section);
            staged = try std.math.add(u64, at.offset, bytes);
            copied += bytes;
        }
        slots[slotIndex(fmt, g, layer, expert, proj, role)] = at;
    };
    var mapped: u64 = 0;
    for (windows, lo, hi) |*w, l, h| {
        w.* = .{};
        if (h == 0) continue;
        w.lo = std.mem.alignBackward(u64, l, page);
        w.len = try up(h, page) - w.lo;
        mapped = try std.math.add(u64, mapped, w.len);
    }
    for (slots) |*s| if (!s.copied) {
        s.offset = s.file - windows[s.shard].lo;
    };
    staged = try up(staged, section);
    return .{ .fmt = fmt, .geometry = g, .fp8_scale = fp8_scale, .page = page, .windows = windows, .slots = slots, .mapped = mapped, .in_place = in_place, .copied = copied, .staged = staged };
}

fn nameOf(fmt: sf.Format, ns_prefix: []const u8, at: [3]usize, role: Role, b: *[320]u8) Error![]const u8 {
    const pattern = "{s}layers.{d}.mlp.experts.{d}.{s}.{s}";
    const args = .{ ns_prefix, at[0], at[1], sf.projections[at[2]], tail(fmt, role) };
    return std.fmt.bufPrint(b, pattern, args) catch error.Qwen4MetalExpertTensor;
}

fn up(x: u64, to: u64) Error!u64 {
    return (try std.math.add(u64, x, to - 1)) & ~(to - 1);
}

/// The routing plan buffer: per-expert counts and offsets, pair members grouped by expert, and 4-pair items.
pub const PlanLayout = struct {
    pairs: usize,
    item_cap: usize,
    counts: u64,
    offsets: u64,
    members: u64,
    items: u64,
    total: u64,
};

/// At most floor((pairs + 3 * min(pairs, experts)) / 4) items: each used expert adds at most 3 to its ceiling.
pub fn planLayout(rows: usize, experts: usize, top: usize) Error!PlanLayout {
    if (rows == 0 or experts == 0 or top == 0 or top > experts) return error.Qwen4RouterShape;
    const pairs = try std.math.mul(usize, rows, top);
    if (pairs > std.math.maxInt(u32) or experts > std.math.maxInt(u32)) return error.Qwen4RouterShape;
    const item_cap = (pairs + (group - 1) * @min(pairs, experts)) / group;
    var at: u64 = 0;
    const counts = at;
    at = try up(try std.math.add(u64, at, try std.math.mul(u64, experts, 4)), section);
    const offsets = at;
    at = try up(try std.math.add(u64, at, try std.math.mul(u64, experts + 1, 4)), section);
    const members = at;
    at = try up(try std.math.add(u64, at, try std.math.mul(u64, pairs, 4)), section);
    const items = at;
    at = try up(try std.math.add(u64, at, try std.math.mul(u64, item_cap, 12)), section);
    return .{ .pairs = pairs, .item_cap = item_cap, .counts = counts, .offsets = offsets, .members = members, .items = items, .total = at };
}

pub const Budget = struct { mapped: u64, staged: u64, plan: u64, total: u64 };

/// Unified memory the path holds: mapped windows (file-backed, zero copy), staged copies and one routing plan.
pub fn budget(m: *const Map, plan: PlanLayout) Error!Budget {
    const total = try std.math.add(u64, try std.math.add(u64, m.mapped, m.staged), plan.total);
    return .{ .mapped = m.mapped, .staged = m.staged, .plan = plan.total, .total = total };
}

pub fn fits(b: Budget, working_set: u64) bool {
    return b.total <= working_set;
}
