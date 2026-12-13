//! What a run may use, resolved once at open; nothing below the engine reads the environment, it reads this.

const std = @import("std");
const Launcher = @import("launches.zig").Launcher;
const affine = @import("launches/affine.zig");
const exl3_w4a8 = @import("launches/exl3_w4a8.zig");
const exl3_fp8 = @import("launches/exl3_fp8.zig");
const Caps = @import("caps.zig").Caps;

pub const Choice = enum { auto, on, off };
/// The prefill attention tile: `f32` keeps the one-row kernel.
pub const Attention = enum { auto, f32 };
/// One kernel family switched to its reference, apart from `kernels=reference` that switches them all.
pub const Pick = enum { auto, reference };
/// Opt-in EXL3 W4A8 INT8 prefill mode (off by default): `moe` enables MoE+shared, `on` enables MoE+shared+dense.
pub const Exl3Int8 = exl3_w4a8.Mode;
/// Opt-in EXL3 FP8 WMMA prefill mode (off by default): `dense` enables fused mixer dense, `on` adds standalone dense.
pub const Exl3Fp8 = exl3_fp8.Mode;

/// MTP drafting: `--mtp-drafts` and `--mtp-confidence`.
pub const Mtp = struct { drafts: u8 = 3, confidence: f64 = 0.3 };

/// A path a rank reads locally (it never travels with the policy).
pub const Path = struct {
    buf: [160]u8 = @splat(0),

    pub fn slice(p: *const Path) ?[]const u8 {
        const n = std.mem.indexOfScalar(u8, &p.buf, 0) orelse p.buf.len;
        return if (n == 0) null else p.buf[0..n];
    }

    fn set(p: *Path, text: []const u8) error{BadValue}!void {
        if (text.len >= p.buf.len) return error.BadValue;
        p.buf = @splat(0);
        @memcpy(p.buf[0..text.len], text);
    }
};

pub const Policy = struct {
    /// Device KV on pages of one shared pool (HIP virtual memory): `auto` when the asked streams' windows do not fit.
    pub const KvPages = enum { auto, on, off };
    /// KV cache placement: device VRAM (`device`, default) or mapped host RAM (`host`).
    pub const Kv = enum { device, host };

    matrix: Choice = .auto,
    attention: Attention = .auto,
    kernels: Pick = .auto,
    graphs: Choice = .auto,
    /// Reference kernels one at a time: decode stream tile, prefill GEMM tile, fused decode tails.
    stream: Pick = .auto,
    gemm: Pick = .auto,
    fuse: Pick = .auto,
    prefill_step: u32 = 1024,
    /// Prompt rows a chunk while other streams decode: a multiple of 64 dividing 1024 (the idle chunk).
    fill_rows: u32 = 512,
    /// gfx12's matrix prompt tiles (TF_HIP_GFX12_WMMA=1): faster, but they change a prompt's bytes, so off by default.
    gfx12_wmma: bool = false,
    /// Flash Next BF16 WMMA indexer scores (TF_HIP_IDX_WMMA=1): faster on gfx11/gfx12, not exact, off by default.
    idx_wmma: bool = false,
    /// Opt-in gfx12 WMMA Flash Next prefill fusions (GDN WY + QSA WMMA12): TF_HIP_PREFILL_WMMA=1, default off.
    prefill_wmma: bool = false,
    /// Opt-in gfx12 FP8 WMMA sparse union8 QSA prefill: TF_HIP_QSA_FP8=1 or qsa_fp8=on, default off.
    qsa_fp8: bool = false,
    /// Opt-in gfx1201 EXL3 W4A8 INT8 WMMA prefill: TF_HIP_EXL3_INT8=moe|on or exl3_int8=..., default off.
    exl3_int8: Exl3Int8 = .off,
    /// Opt-in gfx12 EXL3 FP8 WMMA prefill: TF_HIP_EXL3_FP8=dense|on or exl3_fp8=..., default off.
    exl3_fp8: Exl3Fp8 = .off,
    /// Set from the serve flags, not keys: rank 0's travel to the other ranks.
    mtp: Mtp = .{},
    /// Snapshots the radix prompt cache keeps (`--checkpoint-slots`).
    slots: u32 = 8,
    /// Rank whose graph capture fails on purpose, for the tests of the fallback (-1: none). Local to a rank.
    graph_fail: i32 = -1,
    /// The RCCL library to load first. Local to a rank.
    rccl_lib: Path = .{},
    /// KV ranges backed by a shared page pool as streams grow (`auto`: when flat KV admits too few). Local.
    kv_pages: KvPages = .auto,
    /// KV placement (`device`: VRAM default; `host`: mapped host RAM for sparse KV). Local.
    kv: Kv = .device,

    pub const Error = error{ UnknownKey, BadValue, StepNotAligned };

    /// The defaults of a GPU serving alone (`ranks` 1): the RDNA 3.5 iGPUs fill prompts in larger chunks.
    pub fn forCaps(caps: Caps, ranks: u32) Policy {
        return .{ .prefill_step = if (caps.generation == .rdna3_5 and ranks == 1) 4096 else 1024 };
    }

    /// Whether the decode stream tile is on.
    pub fn streamOn(p: *const Policy) bool {
        return p.kernels != .reference and p.stream != .reference;
    }

    /// Whether the prefill GEMM tile (not the reference block tile) takes the products.
    pub fn gemmOn(p: *const Policy) bool {
        return p.kernels != .reference and p.gemm != .reference;
    }

    /// Whether decode.hip's merged launches are on.
    pub fn fused(p: *const Policy) bool {
        return p.kernels != .reference and p.fuse != .reference;
    }

    /// What the kernel launches choose under this policy.
    pub fn choices(p: *const Policy) Launcher.Choices {
        const matrix: affine.Matrix = switch (p.matrix) {
            .auto => .auto,
            .on => .on,
            .off => .off,
        };
        const wmma_ok = p.kernels != .reference and p.matrix != .off;
        const prefill_wmma = wmma_ok and p.fused() and p.prefill_wmma;
        return .{
            .fuse = p.fused(),
            .wide = p.wideAttention(),
            .idx_wmma = p.idx_wmma,
            .prefill_wmma = prefill_wmma,
            .qsa_fp8 = prefill_wmma and p.qsa_fp8,
            .exl3_int8 = if (wmma_ok) p.exl3_int8 else .off,
            .exl3_fp8 = if (wmma_ok) p.exl3_fp8 else .off,
            .products = .{ .matrix = matrix, .stream = p.streamOn(), .gemm = p.gemmOn(), .gfx12 = p.gfx12_wmma },
        };
    }

    /// Whether the 64-row prefill attention tile is on.
    pub fn wideAttention(p: *const Policy) bool {
        return p.attention != .f32;
    }

    /// Whether rounds replay captured graphs, on one rank or a group: only `graphs=off` turns them off.
    pub fn graphsOn(p: *const Policy) bool {
        return p.graphs != .off;
    }

    /// Whether rank `rank` declines its captures on purpose (`graph_fail`), to check that every rank falls back.
    pub fn failsCapture(p: *const Policy, rank: usize) bool {
        return p.graph_fail >= 0 and @as(usize, @intCast(p.graph_fail)) == rank;
    }

    /// Applies `key=value,key=value` (`--policy`'s and TF_POLICY's syntax) over this policy, all of it or none.
    pub fn apply(p: *Policy, text: []const u8) Error!void {
        var next = p.*;
        var it = std.mem.tokenizeAny(u8, text, ", ");
        while (it.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return error.BadValue;
            try next.set(pair[0..eq], pair[eq + 1 ..]);
        }
        if (next.prefill_step == 0 or next.prefill_step % 64 != 0) return error.StepNotAligned;
        if (next.fill_rows == 0 or next.fill_rows % 64 != 0 or 1024 % next.fill_rows != 0) return error.StepNotAligned;
        p.* = next;
    }

    fn set(p: *Policy, key: []const u8, value: []const u8) Error!void {
        const eql = std.mem.eql;
        if (eql(u8, key, "matrix")) p.matrix = try parseEnum(Choice, value) else if (eql(u8, key, "attention")) p.attention = try parseEnum(Attention, value) else if (eql(u8, key, "kernels")) p.kernels = try parseEnum(Pick, value) else if (eql(u8, key, "graphs")) p.graphs = try parseEnum(Choice, value) else if (eql(u8, key, "stream")) p.stream = try parseEnum(Pick, value) else if (eql(u8, key, "gemm")) p.gemm = try parseEnum(Pick, value) else if (eql(u8, key, "fuse")) p.fuse = try parseEnum(Pick, value) else if (eql(u8, key, "prefill_step")) {
            p.prefill_step = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "fill_rows")) {
            p.fill_rows = std.fmt.parseInt(u32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "graph_fail")) {
            p.graph_fail = std.fmt.parseInt(i32, value, 10) catch return error.BadValue;
        } else if (eql(u8, key, "rccl_lib")) {
            try p.rccl_lib.set(value);
        } else if (eql(u8, key, "kv_pages")) {
            p.kv_pages = try parseEnum(KvPages, value);
        } else if (eql(u8, key, "kv")) {
            p.kv = try parseEnum(Kv, value);
        } else if (eql(u8, key, "prefill_wmma")) {
            p.prefill_wmma = try parseSwitch(value);
        } else if (eql(u8, key, "qsa_fp8")) {
            p.qsa_fp8 = try parseSwitch(value);
        } else if (eql(u8, key, "exl3_int8")) {
            p.exl3_int8 = try parseEnum(Exl3Int8, value);
        } else if (eql(u8, key, "exl3_fp8")) {
            p.exl3_fp8 = try parseEnum(Exl3Fp8, value);
        } else return error.UnknownKey;
    }

    fn parseEnum(comptime E: type, value: []const u8) Error!E {
        return std.meta.stringToEnum(E, value) orelse error.BadValue;
    }

    fn parseSwitch(value: []const u8) Error!bool {
        if (std.mem.eql(u8, value, "on") or std.mem.eql(u8, value, "1")) return true;
        if (std.mem.eql(u8, value, "off") or std.mem.eql(u8, value, "0")) return false;
        return error.BadValue;
    }

    /// One line for the start-up log and server info; default and local fields are left out of the keys.
    pub fn format(p: Policy, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("matrix={t},attention={t},kernels={t},graphs={t},prefill_step={d},fill_rows={d}", .{ p.matrix, p.attention, p.kernels, p.graphs, p.prefill_step, p.fill_rows });
        if (p.stream != .auto) try w.print(",stream={t}", .{p.stream});
        if (p.gemm != .auto) try w.print(",gemm={t}", .{p.gemm});
        if (p.fuse != .auto) try w.print(",fuse={t}", .{p.fuse});
        if (p.gfx12_wmma) try w.writeAll(",gfx12_wmma=1");
        if (p.idx_wmma) try w.writeAll(",idx_wmma=1");
        if (p.prefill_wmma) try w.writeAll(",prefill_wmma=on");
        if (p.qsa_fp8) try w.writeAll(",qsa_fp8=on");
        if (p.exl3_int8 != .off) try w.print(",exl3_int8={t}", .{p.exl3_int8});
        if (p.exl3_fp8 != .off) try w.print(",exl3_fp8={t}", .{p.exl3_fp8});
        if (p.kv_pages != .auto) try w.print(",kv_pages={t}", .{p.kv_pages});
        if (p.kv != .device) try w.print(",kv={t}", .{p.kv});
        if (p.graph_fail >= 0) try w.print(",graph_fail={d}", .{p.graph_fail});
        if (p.rccl_lib.slice()) |path| try w.print(",rccl_lib={s}", .{path});
        try w.print("; mtp drafts {d} under {d}, {d} snapshots", .{ p.mtp.drafts, p.mtp.confidence, p.slots });
    }

    pub const word_count = 7;

    /// The policy as a fixed set of words, for rank 0 to send and every rank to use the same.
    pub fn words(p: Policy) [word_count]u32 {
        const conf: u64 = @bitCast(p.mtp.confidence);
        const pack = [_]u32{
            @backingInt(p.matrix),    @backingInt(p.attention),     @backingInt(p.kernels),  @backingInt(p.graphs),
            @backingInt(p.stream),    @backingInt(p.gemm),          @backingInt(p.fuse),     @intFromBool(p.gfx12_wmma),
            @intFromBool(p.idx_wmma), @intFromBool(p.prefill_wmma), @intFromBool(p.qsa_fp8), @backingInt(p.exl3_int8),
            @backingInt(p.exl3_fp8),
        };
        var nibbles: [2]u32 = .{ 0, 0 };
        for (pack, 0..) |v, i| nibbles[i / 8] |= v << @intCast(4 * (i % 8));
        return .{ nibbles[0], nibbles[1] | @as(u32, p.mtp.drafts) << 24, p.prefill_step, @truncate(conf), @intCast(conf >> 32), p.slots, p.fill_rows };
    }

    /// `local` with every field rank 0 sent; a rank keeps its own graph fault and library path.
    pub fn fromWords(w: [word_count]u32, local: Policy) Policy {
        var p = local;
        var vals: [13]u32 = undefined;
        for (&vals, 0..) |*v, i| v.* = (w[i / 8] >> @intCast(4 * (i % 8))) & 0xf;
        p.matrix = @fromBackingInt(@intCast(vals[0]));
        p.attention = @fromBackingInt(@intCast(vals[1]));
        p.kernels = @fromBackingInt(@intCast(vals[2]));
        p.graphs = @fromBackingInt(@intCast(vals[3]));
        p.stream = @fromBackingInt(@intCast(vals[4]));
        p.gemm = @fromBackingInt(@intCast(vals[5]));
        p.fuse = @fromBackingInt(@intCast(vals[6]));
        p.gfx12_wmma = vals[7] != 0;
        p.idx_wmma = vals[8] != 0;
        p.prefill_wmma = vals[9] != 0;
        p.qsa_fp8 = vals[10] != 0;
        p.exl3_int8 = @fromBackingInt(@intCast(vals[11]));
        p.exl3_fp8 = @fromBackingInt(@intCast(vals[12]));
        p.mtp = .{ .drafts = @truncate(w[1] >> 24), .confidence = @bitCast(@as(u64, w[3]) | @as(u64, w[4]) << 32) };
        p.prefill_step = w[2];
        p.slots = w[5];
        p.fill_rows = w[6];
        return p;
    }

    /// Where TF_POLICY, TF_HIP_GFX12_WMMA, and TF_HIP_IDX_WMMA are read from, once, at resolution.
    pub const Env = struct {
        /// Read the process's variables after `vars`.
        process: bool = false,
        vars: []const [2][]const u8 = &.{},

        pub const none: Env = .{};
        pub const current: Env = .{ .process = true };

        fn get(e: Env, name: [:0]const u8) ?[]const u8 {
            for (e.vars) |v| if (std.mem.eql(u8, v[0], name)) return v[1];
            if (!e.process) return null;
            return std.mem.span(std.c.getenv(name.ptr) orelse return null);
        }
    };

    /// What resolution found besides the flags (TF_POLICY), for the start-up line.
    pub const Notes = struct {
        buf: [768]u8 = undefined,
        len: usize = 0,

        pub fn add(n: *Notes, comptime fmt: []const u8, args: anytype) void {
            const out = std.fmt.bufPrint(n.buf[n.len..], fmt, args) catch return;
            n.len += out.len;
        }

        pub fn text(n: *const Notes) []const u8 {
            return n.buf[0..n.len];
        }
    };

    /// The policy: defaults, `flags` (`--policy`), TF_POLICY, then TF_HIP_GFX12_WMMA; `notes` says when they acted.
    pub fn resolve(flags: []const u8, env: Env, notes: *Notes) Error!Policy {
        return resolveFrom(.{}, flags, env, notes);
    }

    /// `resolve` over `base` (a GPU's defaults) in place of the plain defaults.
    pub fn resolveFrom(base: Policy, flags: []const u8, env: Env, notes: *Notes) Error!Policy {
        var p = base;
        try p.apply(flags);
        if (env.get("TF_POLICY")) |text| {
            notes.add("TF_POLICY={s}; ", .{text});
            try p.apply(text);
        }
        if (env.get("TF_HIP_GFX12_WMMA")) |text| if (text.len != 0) {
            notes.add("TF_HIP_GFX12_WMMA={s}; ", .{text});
            p.gfx12_wmma = if (std.mem.eql(u8, text, "1")) true else if (std.mem.eql(u8, text, "0")) false else return error.BadValue;
        };
        if (env.get("TF_HIP_IDX_WMMA")) |text| if (text.len != 0) {
            notes.add("TF_HIP_IDX_WMMA={s}; ", .{text});
            p.idx_wmma = if (std.mem.eql(u8, text, "1")) true else if (std.mem.eql(u8, text, "0")) false else return error.BadValue;
        };
        if (env.get("TF_HIP_PREFILL_WMMA")) |text| {
            notes.add("TF_HIP_PREFILL_WMMA={s}; ", .{text});
            p.prefill_wmma = if (std.mem.eql(u8, text, "1")) true else if (std.mem.eql(u8, text, "0")) false else return error.BadValue;
        }
        if (env.get("TF_HIP_QSA_FP8")) |text| {
            notes.add("TF_HIP_QSA_FP8={s}; ", .{text});
            p.qsa_fp8 = if (std.mem.eql(u8, text, "1")) true else if (std.mem.eql(u8, text, "0")) false else return error.BadValue;
        }
        if (env.get("TF_HIP_EXL3_INT8")) |text| {
            notes.add("TF_HIP_EXL3_INT8={s}; ", .{text});
            p.exl3_int8 = if (std.mem.eql(u8, text, "0")) .off else try parseEnum(Exl3Int8, text);
        }
        if (env.get("TF_HIP_EXL3_FP8")) |text| {
            notes.add("TF_HIP_EXL3_FP8={s}; ", .{text});
            p.exl3_fp8 = if (std.mem.eql(u8, text, "0")) .off else try parseEnum(Exl3Fp8, text);
        }
        return p;
    }
};

/// Whether the smaller chunk admits more of `want` streams than the larger's in `room`, after the `slots` bytes.
pub fn narrows(room: u64, slots: u64, larger: u64, smaller: u64, per: u64, want: u64) bool {
    return @min(want, (room -| slots -| smaller) / per) > @min(want, (room -| slots -| larger) / per);
}

test "apply sets fields and refuses what it does not know" {
    var p: Policy = .{};
    try p.apply("matrix=off, kernels=reference,prefill_step=2048");
    try std.testing.expectEqual(Choice.off, p.matrix);
    try std.testing.expectEqual(Pick.reference, p.kernels);
    try std.testing.expectEqual(@as(u32, 2048), p.prefill_step);
    try std.testing.expectError(error.UnknownKey, p.apply("wmma=on"));
    try std.testing.expectError(error.UnknownKey, p.apply("mtp_drafts=2"));
    try std.testing.expectError(error.BadValue, p.apply("matrix=maybe"));
    try std.testing.expectError(error.StepNotAligned, p.apply("prefill_step=1000"));
    try p.apply("fill_rows=256");
    try std.testing.expectEqual(@as(u32, 256), p.fill_rows);
    for ([_][]const u8{ "fill_rows=0", "fill_rows=100", "fill_rows=384", "fill_rows=2048" }) |bad| try std.testing.expectError(error.StepNotAligned, p.apply(bad));
    try std.testing.expectEqual(@as(u32, 256), p.fill_rows);
}

test "the RDNA 3.5 iGPUs default to larger prompt chunks and every flag still overrides" {
    var notes: Policy.Notes = .{};
    const igpu = Policy.forCaps(Caps.of("gfx1151").?, 1);
    try std.testing.expectEqual(@as(u32, 4096), igpu.prefill_step);
    try std.testing.expectEqual(@as(u32, 1024), Policy.forCaps(Caps.of("gfx1100").?, 1).prefill_step);
    // a group keeps 1024: the larger chunk's scratch has no fallback agreed across ranks
    try std.testing.expectEqual(@as(u32, 1024), Policy.forCaps(Caps.of("gfx1151").?, 2).prefill_step);
    try std.testing.expectEqual(@as(u32, 4096), (try Policy.resolveFrom(igpu, "", .none, &notes)).prefill_step);
    try std.testing.expectEqual(@as(u32, 1024), (try Policy.resolveFrom(igpu, "prefill_step=1024", .none, &notes)).prefill_step);
    const env: Policy.Env = .{ .vars = &.{.{ "TF_POLICY", "prefill_step=2048" }} };
    try std.testing.expectEqual(@as(u32, 2048), (try Policy.resolveFrom(igpu, "", env, &notes)).prefill_step);
}

test "a policy survives its words" {
    var p: Policy = .{ .mtp = .{ .drafts = 2, .confidence = 0.25 }, .slots = 4, .graph_fail = 1, .gfx12_wmma = true, .idx_wmma = true };
    try p.apply("matrix=on,attention=f32,graphs=off,fuse=reference,fill_rows=128");
    const back = Policy.fromWords(p.words(), .{ .graph_fail = 1 });
    try std.testing.expectEqualDeep(p, back);
}

test "TF_POLICY speaks after the flags, and the reference switches" {
    var notes: Policy.Notes = .{};
    const env: Policy.Env = .{ .vars = &.{.{ "TF_POLICY", "matrix=on,stream=reference,attention=f32,graphs=off" }} };
    const p = try Policy.resolve("matrix=off", env, &notes);
    try std.testing.expectEqual(Choice.on, p.matrix);
    try std.testing.expect(!p.streamOn() and p.gemmOn() and p.fused() and !p.wideAttention());
    try std.testing.expect(!p.graphsOn());
    try std.testing.expect(std.mem.indexOf(u8, notes.text(), "TF_POLICY=") != null);
    var reference: Policy = .{};
    try reference.apply("kernels=reference");
    try std.testing.expect(!reference.streamOn() and !reference.gemmOn() and !reference.fused());
}

test "graphs are on at any world size unless the policy turns them off" {
    var p: Policy = .{};
    try std.testing.expect(p.graphsOn());
    try p.apply("graphs=on");
    try std.testing.expect(p.graphsOn());
    try p.apply("graphs=off");
    try std.testing.expect(!p.graphsOn());
}

test "TF_HIP_GFX12_WMMA turns gfx12's matrix prompt tiles on, only as 1, and they stay off by default" {
    var notes: Policy.Notes = .{};
    try std.testing.expect(!(try Policy.resolve("", .none, &notes)).gfx12_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "" }} }, &notes)).gfx12_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "0" }} }, &notes)).gfx12_wmma);
    const on = try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "1" }} }, &notes);
    try std.testing.expect(on.gfx12_wmma and on.choices().products.gfx12);
    try std.testing.expect(!(Policy{}).choices().products.gfx12);
    try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_GFX12_WMMA", "on" }} }, &notes));
}

test "TF_HIP_IDX_WMMA turns Flash Next BF16 WMMA indexer scores on, only as 1, and they stay off by default" {
    var notes: Policy.Notes = .{};
    try std.testing.expect(!(try Policy.resolve("", .none, &notes)).idx_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", "" }} }, &notes)).idx_wmma);
    try std.testing.expect(!(try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", "0" }} }, &notes)).idx_wmma);
    const on = try Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", "1" }} }, &notes);
    try std.testing.expect(on.idx_wmma and on.choices().idx_wmma);
    try std.testing.expect(!(Policy{}).choices().idx_wmma);
    try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_IDX_WMMA", "on" }} }, &notes));
}

test "kv_pages parses auto, on and off and formats non-default choices" {
    var p: Policy = .{};
    try std.testing.expectEqual(Policy.KvPages.auto, p.kv_pages);
    try p.apply("kv_pages=on");
    try std.testing.expectEqual(Policy.KvPages.on, p.kv_pages);
    var buf: [256]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{f}", .{p});
    try std.testing.expect(std.mem.indexOf(u8, text, ",kv_pages=on") != null);
    try p.apply("kv_pages=off");
    try std.testing.expectEqual(Policy.KvPages.off, p.kv_pages);
    try std.testing.expectError(error.BadValue, p.apply("kv_pages=maybe"));
}

test "kv parses device and host, keeping default device formatting unchanged" {
    var p: Policy = .{};
    try std.testing.expectEqual(Policy.Kv.device, p.kv);
    var base_buf: [256]u8 = undefined;
    const base_text = try std.fmt.bufPrint(&base_buf, "{f}", .{p});
    try std.testing.expect(std.mem.indexOf(u8, base_text, ",kv=") == null);
    try p.apply("kv=device");
    var dev_buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(base_text, try std.fmt.bufPrint(&dev_buf, "{f}", .{p}));
    try p.apply("kv=host");
    try std.testing.expectEqual(Policy.Kv.host, p.kv);
    var host_buf: [256]u8 = undefined;
    const host_text = try std.fmt.bufPrint(&host_buf, "{f}", .{p});
    try std.testing.expect(std.mem.indexOf(u8, host_text, ",kv=host") != null);
    try std.testing.expectError(error.BadValue, p.apply("kv=nvme"));
}

test "prefill opt-in knobs stay off by default, validate strictly, and round-trip through words" {
    var notes: Policy.Notes = .{};
    const def = try Policy.resolve("", .none, &notes);
    try std.testing.expect(!def.prefill_wmma and !def.qsa_fp8);
    try std.testing.expectEqual(Exl3Int8.off, def.exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.off, def.exl3_fp8);
    const on = try Policy.resolve("", .{ .vars = &.{
        .{ "TF_HIP_PREFILL_WMMA", "1" },
        .{ "TF_HIP_QSA_FP8", "1" },
        .{ "TF_HIP_EXL3_INT8", "on" },
        .{ "TF_HIP_EXL3_FP8", "dense" },
    } }, &notes);
    try std.testing.expect(on.prefill_wmma and on.qsa_fp8);
    try std.testing.expectEqual(Exl3Int8.on, on.exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.dense, on.exl3_fp8);
    const rt = Policy.fromWords(on.words(), .{});
    try std.testing.expectEqual(on.prefill_wmma, rt.prefill_wmma);
    try std.testing.expectEqual(on.qsa_fp8, rt.qsa_fp8);
    try std.testing.expectEqual(on.exl3_int8, rt.exl3_int8);
    try std.testing.expectEqual(on.exl3_fp8, rt.exl3_fp8);
    const ref = try Policy.resolve("kernels=reference,prefill_wmma=on,qsa_fp8=on,exl3_int8=on,exl3_fp8=on", .none, &notes);
    try std.testing.expect(!ref.choices().prefill_wmma and !ref.choices().qsa_fp8);
    try std.testing.expectEqual(Exl3Int8.off, ref.choices().exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.off, ref.choices().exl3_fp8);
    const no_mat = try Policy.resolve("matrix=off,prefill_wmma=on,qsa_fp8=on,exl3_int8=on,exl3_fp8=on", .none, &notes);
    try std.testing.expect(!no_mat.choices().prefill_wmma and !no_mat.choices().qsa_fp8);
    try std.testing.expectEqual(Exl3Int8.off, no_mat.choices().exl3_int8);
    try std.testing.expectEqual(Exl3Fp8.off, no_mat.choices().exl3_fp8);
    const no_fuse = try Policy.resolve("fuse=reference,prefill_wmma=on,qsa_fp8=on", .none, &notes);
    try std.testing.expect(!no_fuse.choices().prefill_wmma and !no_fuse.choices().qsa_fp8);
    const fp8_alone = try Policy.resolve("qsa_fp8=on", .none, &notes);
    try std.testing.expect(!fp8_alone.choices().qsa_fp8);
    for ([_][]const u8{ "", " ", "\t", "yes", "2", " 1" }) |bad| {
        try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_PREFILL_WMMA", bad }} }, &notes));
        try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_QSA_FP8", bad }} }, &notes));
    }
    for ([_][]const u8{ "", " ", "\t", "1", "yes", "on " }) |bad| {
        try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_EXL3_INT8", bad }} }, &notes));
        try std.testing.expectError(error.BadValue, Policy.resolve("", .{ .vars = &.{.{ "TF_HIP_EXL3_FP8", bad }} }, &notes));
    }
}
