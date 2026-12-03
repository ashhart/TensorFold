//! Host admission and rank-local weight views for the DeepSeek 1017 R5-A sidecar.
const std = @import("std");
const core = @import("core");
const safe = core.safetensors;
const Config = @import("config.zig").Config;
const names = @import("names.zig");
const partition = @import("partition.zig");
const Sha = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha.digest_length]u8;
pub const core_start: u32 = 24;
pub const core_end: u32 = 36;
const backbone: u32 = 40;
pub const entry_rank: usize = 128;
pub const lora_rank: usize = 16;
pub const world: u32 = 2;
const targets = [_][]const u8{ "shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_a", "wo_b", "wq_a", "wq_b" };

const Region = struct {
    layers: []const u32,
    adapter_sha256: []const u8,
    targets: []const []const u8,

    fn valid(r: Region, lo: u32, hi: u32) bool {
        if (r.layers.len != hi - lo or r.targets.len != targets.len) return false;
        for (r.layers, lo..hi) |got, want| if (got != want) return false;
        for (targets) |want| {
            for (r.targets) |got| {
                if (std.mem.eql(u8, got, want)) break;
            } else return false;
        }
        return true;
    }
};

const Manifest = struct {
    format: []const u8,
    core: [2]u32,
    coda: [4]u32,
    passes: u32,
    entry_rank: u32,
    hidden: u32,
    hc_mult: u32,
    lora_rank: u32,
    lora_scale: f32,
    lora_round: []const u8,
    control: bool,
    zero_gates: struct { p1: bool, p2: bool },
    entry_sha256: []const u8,
    adapters: struct { core: Region, coda: Region },

    fn check(m: Manifest, cfg: *const Config) !void {
        if (!std.mem.eql(u8, m.format, "sushi-dsv41-loop-v1") or !std.mem.eql(u8, m.lora_round, "trainer") or
            !std.mem.eql(u32, &m.core, &.{ core_start, core_end }) or !std.mem.eql(u32, &m.coda, &.{ 36, 37, 38, 39 }) or
            m.passes != 3 or m.entry_rank != entry_rank or m.hidden != cfg.hidden or m.hc_mult != cfg.hc_mult or
            m.lora_rank != lora_rank or m.lora_scale != 2 or m.control or
            !m.adapters.core.valid(core_start, core_end) or !m.adapters.coda.valid(core_end, backbone))
            return error.UnsupportedLoopAdapter;
    }
};

pub const Depth = enum(u8) {
    one = 1,
    two = 2,

    pub fn parse(value: []const u8) !Depth {
        const number = std.fmt.parseInt(u8, value, 10) catch return error.UnsupportedLoopDepth;
        return std.enums.fromInt(Depth, number) orelse error.UnsupportedLoopDepth;
    }
};

/// A kept state can only move between instances with the same content, depth, rank and world.
pub const StateKey = struct {
    base: Digest,
    adapter: Digest,
    depth: Depth,
    rank: u32,
    ranks: u32,

    pub fn matches(expected: StateKey, saved: StateKey) bool {
        return std.meta.eql(expected, saved);
    }
};

pub const Fit = struct {
    weights: u64,
    swa_per_slot: u64,

    /// Add persistent loop allocations to the base and execution-workspace budget before opening the model.
    pub fn required(f: Fit, base_and_workspace: u64, slots: u32) !u64 {
        if (slots == 0) return error.BadLoopSlots;
        return try std.math.add(u64, try std.math.add(u64, base_and_workspace, f.weights), try std.math.mul(u64, f.swa_per_slot, slots));
    }
};

pub const Matrix = struct {
    words: []align(1) const f32,
    rows: usize,
    cols: usize,
    stride: usize,

    pub fn row(m: Matrix, i: usize) []align(1) const f32 {
        return m.words[i * m.stride ..][0..m.cols];
    }

    fn slice(m: Matrix, axis: enum { rows, cols }, range: partition.Share) Matrix {
        return switch (axis) {
            .rows => .{ .words = m.words[@as(usize, range.lo) * m.stride ..], .rows = range.len, .cols = m.cols, .stride = m.stride },
            .cols => .{ .words = m.words[range.lo..], .rows = m.rows, .cols = range.len, .stride = m.stride },
        };
    }

    fn byteSize(m: Matrix) u64 {
        return @as(u64, m.rows) * m.cols * @sizeOf(f32);
    }
};

pub const Pair = struct { a: Matrix, b: Matrix };
pub const Entry = struct { factor: Pair, gm: Matrix, gs: Matrix, zero: bool };

pub const Adapter = struct {
    entry_file: safe.File,
    core_file: safe.File,
    coda_file: safe.File,
    identity: Digest,
    zero: [2]bool,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, pin: Digest, cfg: *const Config) !Adapter {
        try cfg.validateRelease();
        if (cfg.format != .exl3 or @import("builtin").cpu.arch.endian() != .little) return error.UnsupportedLoopBase;
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const manifest_path = try std.fmt.bufPrint(&path, "{s}/loop.json", .{dir});
        const data = try std.Io.Dir.cwd().readFileAlloc(io, manifest_path, a, .limited(16 << 10));
        defer a.free(data);
        if (!std.mem.eql(u8, &digest(data), &pin)) return error.LoopDigestMismatch;
        const parsed = try std.json.parseFromSlice(Manifest, a, data, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const m = parsed.value;
        try m.check(cfg);
        var result: Adapter = undefined;
        result.identity = pin;
        result.zero = .{ m.zero_gates.p1, m.zero_gates.p2 };
        result.entry_file = try openFile(a, io, dir, "entry.safetensors", m.entry_sha256);
        errdefer result.entry_file.close(io);
        result.core_file = try openFile(a, io, dir, "core/adapter.safetensors", m.adapters.core.adapter_sha256);
        errdefer result.core_file.close(io);
        result.coda_file = try openFile(a, io, dir, "coda/adapter.safetensors", m.adapters.coda.adapter_sha256);
        errdefer result.coda_file.close(io);
        try result.checkWeights(cfg);
        return result;
    }

    pub fn close(p: *Adapter, io: std.Io) void {
        p.coda_file.close(io);
        p.core_file.close(io);
        p.entry_file.close(io);
    }

    pub fn stateKey(p: *const Adapter, depth: Depth, base: Digest, rank: u32, ranks: u32) !StateKey {
        try checkRank(rank, ranks);
        return .{ .base = base, .adapter = p.identity, .depth = depth, .rank = rank, .ranks = ranks };
    }

    pub fn entry(p: *const Adapter, cfg: *const Config, pass: u32) !Entry {
        if (pass < 1 or pass > p.zero.len) return error.UnsupportedLoopDepth;
        var buf: [32]u8 = undefined;
        const a = try matrix(&p.entry_file, try std.fmt.bufPrint(&buf, "entry.p{d}.a", .{pass}), 2 * cfg.hidden, entry_rank);
        const b = try matrix(&p.entry_file, try std.fmt.bufPrint(&buf, "entry.p{d}.b", .{pass}), entry_rank, cfg.hidden);
        const gm = try matrix(&p.entry_file, try std.fmt.bufPrint(&buf, "entry.p{d}.gm", .{pass}), cfg.hc_mult, cfg.hidden);
        const gs = try matrix(&p.entry_file, try std.fmt.bufPrint(&buf, "entry.p{d}.gs", .{pass}), cfg.hc_mult, cfg.hidden);
        return .{ .factor = .{ .a = a, .b = b }, .gm = gm, .gs = gs, .zero = p.zero[pass - 1] };
    }

    /// All mapped factors for one layer. Base-plan order also fixes each grouped projection's global group ID.
    pub fn block(p: *const Adapter, cfg: *const Config, layer: u32, rank: u32, ranks: u32) !Block {
        try checkRank(rank, ranks);
        return p.blockFor(cfg, layer, rank, ranks);
    }

    fn blockFor(p: *const Adapter, cfg: *const Config, layer: u32, rank: u32, ranks: u32) !Block {
        if (layer < core_start or layer >= backbone) return error.UnsupportedLoopLayer;
        const file = if (layer < core_end) &p.core_file else &p.coda_file;
        const specs = try names.blockGroups(cfg, layer, rank, ranks, true);
        var result: Block = .{};
        for (specs.items()) |spec| {
            const suffix = suffixOf(spec.proj) orelse continue;
            var prefix_buf: [72]u8 = undefined;
            const prefix = if (spec.proj == .wo_a)
                try std.fmt.bufPrint(&prefix_buf, "blocks.{d}.{s}.g{d}", .{ layer, suffix, spec.slice })
            else
                try std.fmt.bufPrint(&prefix_buf, "blocks.{d}.{s}", .{ layer, suffix });
            var key: [96]u8 = undefined;
            var a = try matrix(file, try std.fmt.bufPrint(&key, "{s}.lora_a", .{prefix}), spec.k, lora_rank);
            var b = try matrix(file, try std.fmt.bufPrint(&key, "{s}.lora_b", .{prefix}), lora_rank, spec.n);
            switch (spec.split) {
                .whole => {},
                .row => a = a.slice(.rows, try share(cfg, spec.proj, spec.k, rank, ranks)),
                .col => b = b.slice(.cols, try share(cfg, spec.proj, spec.n, rank, ranks)),
            }
            result.items[result.len] = .{ .proj = spec.proj, .group = spec.slice, .factor = .{ .a = a, .b = b } };
            result.len += 1;
        }
        return result;
    }

    pub fn fit(p: *const Adapter, cfg: *const Config, depth: Depth, rank: u32, ranks: u32) !Fit {
        try checkRank(rank, ranks);
        // A single backbone pass consumes no loop weights or replay SWA state.
        if (depth == .one) return .{ .weights = 0, .swa_per_slot = 0 };
        const e = try p.entry(cfg, 1);
        var bytes = e.factor.a.byteSize() + e.factor.b.byteSize() + e.gm.byteSize() + e.gs.byteSize();
        for (core_start..backbone) |l| {
            const layer = try p.block(cfg, @intCast(l), rank, ranks);
            for (layer.factors()) |site| bytes += site.factor.a.byteSize() + site.factor.b.byteSize();
        }
        const rows = 2 * @as(u64, cfg.window);
        return .{ .weights = bytes, .swa_per_slot = (core_end - core_start) * rows * @as(u64, @intCast(@import("block.zig").Pool.row_bytes)) };
    }

    fn checkWeights(p: *const Adapter, cfg: *const Config) !void {
        if (p.entry_file.names.count() != 8 or p.core_file.names.count() != (core_end - core_start) * 30 or
            p.coda_file.names.count() != (backbone - core_end) * 30) return error.BadLoopTensorCount;
        for (1..3) |pass| {
            const e = try p.entry(cfg, @intCast(pass));
            const gm_zero = try allZero(e.gm);
            const gs_zero = try allZero(e.gs);
            if (e.zero != (gm_zero and gs_zero)) return error.BadLoopZeroGate;
            try finite(e.factor.a);
            try finite(e.factor.b);
        }
        for (core_start..backbone) |l| {
            const layer = try p.blockFor(cfg, @intCast(l), 0, 1);
            for (layer.factors()) |site| {
                try finite(site.factor.a);
                try finite(site.factor.b);
            }
        }
    }
};

pub const Site = struct { proj: names.Proj, group: u32, factor: Pair };

pub const Block = struct {
    items: [15]Site = undefined,
    len: usize = 0,

    pub fn factors(b: *const Block) []const Site {
        return b.items[0..b.len];
    }
};

fn checkRank(rank: u32, ranks: u32) !void {
    if (ranks != world or rank >= ranks) return error.UnsupportedLoopWorld;
}

fn suffixOf(proj: names.Proj) ?[]const u8 {
    return switch (proj) {
        .wq_a => "attn.linears.wq_a",
        .wq_b => "attn.linears.wq_b",
        .wkv => "attn.linears.wkv",
        .wo_a => "attn.linears.wo_a",
        .wo_b => "attn.linears.wo_b",
        .shared_w1 => "ffn.shared_experts.w1",
        .shared_w2 => "ffn.shared_experts.w2",
        .shared_w3 => "ffn.shared_experts.w3",
        else => null,
    };
}

fn share(cfg: *const Config, proj: names.Proj, size: u32, rank: u32, ranks: u32) !partition.Share {
    return if (proj == .wq_b or proj == .wo_b)
        partition.outputShare(size, cfg.o_groups, rank, ranks)
    else
        partition.share(size, rank, ranks);
}

fn allZero(m: Matrix) !bool {
    try finite(m);
    for (m.words) |x| if (x != 0) return false;
    return true;
}

fn finite(m: Matrix) !void {
    for (m.words) |x| if (!std.math.isFinite(x)) return error.NonfiniteLoopWeight;
}

fn matrix(f: *const safe.File, key: []const u8, rows: usize, cols: usize) !Matrix {
    const t = f.get(key) orelse return error.MissingLoopTensor;
    if (!t.is(.f32, &.{ rows, cols })) return error.BadLoopTensorShape;
    return .{ .words = std.mem.bytesAsSlice(f32, t.bytes), .rows = rows, .cols = cols, .stride = cols };
}

pub fn digest(bytes: []const u8) Digest {
    var out: Digest = undefined;
    Sha.hash(bytes, &out, .{});
    return out;
}

pub fn parseDigest(hex: []const u8) !Digest {
    if (hex.len != Sha.digest_length * 2) return error.BadLoopDigest;
    var out: Digest = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch return error.BadLoopDigest;
    return out;
}

fn openFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, hex: []const u8) !safe.File {
    const want = try parseDigest(hex);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name });
    var file = try safe.File.open(a, io, path);
    errdefer file.close(io);
    if (!std.mem.eql(u8, &digest(file.map.memory), &want)) return error.LoopDigestMismatch;
    return file;
}

test "loop saved state refuses the wrong depth, rank, world or content" {
    const t = std.testing;
    var model: Adapter = undefined;
    model.identity = @splat(2);
    const key = try model.stateKey(.two, @splat(1), 0, 2);
    try t.expectEqual(model.identity, key.adapter);
    try t.expect(key.matches(key));
    for (0..5) |mismatch| {
        var wrong = key;
        switch (mismatch) {
            0 => wrong.depth = .one,
            1 => wrong.rank = 1,
            2 => wrong.ranks = 1,
            3 => wrong.base[7] ^= 1,
            4 => wrong.adapter[7] ^= 1,
            else => unreachable,
        }
        try t.expect(!key.matches(wrong));
    }
    try t.expectError(error.UnsupportedLoopWorld, checkRank(2, 2));
    try t.expectError(error.UnsupportedLoopWorld, checkRank(0, 1));
}

test "loop factors use the base's group and expert block splits" {
    const t = std.testing;
    const cfg: Config = .{};
    try t.expectEqualDeep(partition.Share{ .lo = 16384, .len = 16384 }, try share(&cfg, .wq_b, 32768, 1, 2));
    try t.expectEqualDeep(partition.Share{ .lo = 4096, .len = 4096 }, try share(&cfg, .wo_b, 8192, 1, 2));
    try t.expectEqualDeep(partition.Share{ .lo = 1152, .len = 1152 }, try share(&cfg, .shared_w2, 2304, 1, 2));
    const m: Matrix = .{ .words = &.{ 1, 2, 3, 4, 5, 6 }, .rows = 2, .cols = 3, .stride = 3 };
    const shard = m.slice(.cols, .{ .lo = 1, .len = 2 });
    try t.expectEqual(@as(f32, 5), shard.row(1)[0]);
    try t.expectEqual(@as(f32, 6), shard.row(1)[1]);
}

test "loop fit includes every slot and rejects overflow" {
    const t = std.testing;
    const fit: Fit = .{ .weights = 5, .swa_per_slot = 2 };
    try t.expectEqual(@as(u64, 19), try fit.required(8, 3));
    try t.expectError(error.Overflow, fit.required(std.math.maxInt(u64), 1));
    try t.expectError(error.BadLoopSlots, fit.required(0, 0));
    try t.expectError(error.UnsupportedLoopDepth, Depth.parse("3"));
    try t.expectError(error.BadLoopDigest, parseDigest("0000"));
}

test "loop admission checks layout and releases all files if the tensor count is wrong" {
    const t = std.testing;
    const cfg: Config = .{};
    var core_layers: [12]u32 = undefined;
    for (&core_layers, core_start..) |*id, layer| id.* = @intCast(layer);
    const region: Region = .{ .layers = &core_layers, .adapter_sha256 = "unused", .targets = &targets };
    var m: Manifest = .{
        .format = "sushi-dsv41-loop-v1",
        .core = .{ core_start, core_end },
        .coda = .{ 36, 37, 38, 39 },
        .passes = 3,
        .entry_rank = entry_rank,
        .hidden = cfg.hidden,
        .hc_mult = cfg.hc_mult,
        .lora_rank = lora_rank,
        .lora_scale = 2,
        .lora_round = "trainer",
        .control = false,
        .zero_gates = .{ .p1 = false, .p2 = false },
        .entry_sha256 = "unused",
        .adapters = .{ .core = region, .coda = .{ .layers = &.{ 36, 37, 38, 39 }, .adapter_sha256 = "unused", .targets = &targets } },
    };
    try m.check(&cfg);
    m.adapters.core.layers = core_layers[0..11];
    try t.expectError(error.UnsupportedLoopAdapter, m.check(&cfg));
    m.adapters.core = region;
    m.lora_round = "unrecognized";
    try t.expectError(error.UnsupportedLoopAdapter, m.check(&cfg));

    // Each file is valid safetensors with a matching digest, so the refusal happens after all three opens.
    const empty = "\x02\x00\x00\x00\x00\x00\x00\x00{}";
    const hex = std.fmt.bytesToHex(digest(empty), .lower);
    m.lora_round = "trainer";
    m.entry_sha256 = &hex;
    m.adapters.core.adapter_sha256 = &hex;
    m.adapters.coda.adapter_sha256 = &hex;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(t.io, "core", .default_dir);
    try tmp.dir.createDir(t.io, "coda", .default_dir);
    for ([_][]const u8{ "entry.safetensors", "core/adapter.safetensors", "coda/adapter.safetensors" }) |name|
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = empty });
    const json = try std.json.Stringify.valueAlloc(t.allocator, m, .{});
    defer t.allocator.free(json);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "loop.json", .data = json });
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try t.expectError(error.BadLoopTensorCount, Adapter.open(t.allocator, t.io, path, digest(json), &cfg));
}
