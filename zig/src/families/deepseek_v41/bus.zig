//! TF_DSV41_BUS_*, TF_DSV41_L2PF_O_PACE_GBPS: how a decode window's L2 prefetches (l2pf.zig) share the memory bus.

const std = @import("std");
const block = @import("block.zig");

const environment = @import("sys").environment;
const Emitter = block.Emitter;
const L2Src = Emitter.L2Src;

const log = std.log.scoped(.dsv41);

pub const Settings = struct {
    /// TF_DSV41_BUS_PIECES: 32 KB pieces a prefetch may have on their way; 0: TF_DSV41_L2PF's launches as they are
    pieces: u7 = 0,
    /// TF_DSV41_BUS_LEAD_US: how long a prefetch beside a one-row exchange keeps to TF_DSV41_L2PF_PACE_GBPS
    lead_us: u6 = lead_default,
    /// TF_DSV41_L2PF_O_PACE_GBPS: a clock pace of its own for the backbone's site .o; 0: none
    o_pace_gbps: f64 = 0.0,
    /// TF_DSV41_BUS_PREFETCH=mhc: decode's .x and .f lists begin with the mixing matrix (tables of their own, .bus.)
    mhc: bool = false,

    pub const lead_default = 12;

    /// The whole settings in 14 bits; 0 when all are off. The lead counts only with BUS_PIECES.
    pub fn packedBits(s: Settings) u14 {
        const lead: u14 = if (s.pieces > 0) s.lead_us else 0;
        return @as(u14, s.pieces) | (lead << 7) | (@as(u14, @intFromBool(s.mhc)) << 13);
    }

    /// The exact bits of o_pace_gbps; 0 when off.
    pub fn oPaceBits(s: Settings) i64 {
        return if (s.o_pace_gbps > 0.0) @bitCast(s.o_pace_gbps) else 0;
    }

    pub fn any(s: Settings) bool {
        return s.packedBits() != 0 or s.o_pace_gbps > 0.0;
    }
};

/// Set once at startup (cuda_model.zig), after both ranks agreed; outside block.Options, which names sessions.
pub var set: Settings = .{};

pub fn read() !Settings {
    return .{
        .pieces = @intCast(try environment.read(u32, "TF_DSV41_BUS_PIECES", 0)),
        .lead_us = @intCast(try environment.read(u32, "TF_DSV41_BUS_LEAD_US", Settings.lead_default)),
        .o_pace_gbps = try environment.read(f64, "TF_DSV41_L2PF_O_PACE_GBPS", 0.0),
        .mhc = try environment.read(u32, "TF_DSV41_BUS_PREFETCH", 0) == 1,
    };
}

/// Before the forward's plan: without TF_DSV41_L2PF there is nothing to steer, and no table is planned.
pub fn configure(l2pf_on: bool) void {
    if (!set.any()) return;
    if (!l2pf_on) {
        log.warn("bus: prefetch switches do nothing here: they need TF_DSV41_L2PF=1", .{});
        set = .{};
        return;
    }
    if (set.pieces > 0) log.info("bus: {d} pieces on their way, lead {d} us", .{ set.pieces, set.lead_us });
    if (set.o_pace_gbps > 0.0) log.info("bus: site .o clock-paced at {d:.1} GB/s", .{set.o_pace_gbps});
    if (set.mhc) log.info("bus: the lists beside an exchange begin with a mixing matrix", .{});
}

/// After l2pf.install: its tables could not be filled, so no launch may name them.
pub fn afterL2pf(running: bool) void {
    if (running or !set.any()) return;
    log.warn("bus: prefetch switches disabled after l2pf.install fell back to off", .{});
    set = .{};
}

/// A table of spans: a layer's X, O or F list.
pub const List = enum { x, o, f };

/// Whether decode's list begins with a mixing matrix and so has a table of its own beside l2pf's.
pub fn needsOwnTable(list: List) bool {
    return set.mhc and (list == .x or list == .f);
}

/// The list's table; a list of decode's own is a .bus. table, so the .pf. tables prefill reads stay as they are.
pub fn role(e: *Emitter, L: u32, list: List) ![]const u8 {
    const kind: []const u8 = if (needsOwnTable(list)) "bus" else "pf";
    return switch (list) {
        .x => e.fmt("s.L{d}.{s}.x", .{ L, kind }),
        .o => e.fmt("s.L{d}.{s}.o", .{ L, kind }),
        .f => e.fmt("s.L{d}.{s}.f", .{ L, kind }),
    };
}

/// The mixing matrix in front of a list (its role): what the mHC launch behind that list's exchange reads.
pub fn matrix(e: *Emitter, L: u32, list: List) !?[]const u8 {
    if (!set.mhc) return null;
    return switch (list) {
        .x => try e.fmt("s.L{d}.hc_attn.fn16", .{L}),
        .f => try e.fmt("s.L{d}.hc_ffn.fn16", .{L}),
        .o => null,
    };
}

/// The matrix's bytes: 6 * hc_mult rows of 4 * hidden bf16 values (block_moe.zig's fn16).
pub fn matrixBytes(e: *const Emitter) u64 {
    return 2 * 6 * 4 * @as(u64, e.cfg.hc_mult) * @as(u64, @intCast(e.cfg.hidden));
}

/// l2pf's sources of a list, in l2pf's order.
pub fn sources(e: *Emitter, L: u32, list: List) ![]const L2Src {
    return switch (list) {
        .x => e.l2pfSources(L, .x),
        .o => e.l2pfSources(L, .o),
        .f => e.l2pfSources(L, .f),
    };
}

pub fn rowsOf(e: *Emitter, L: u32, list: List) !i64 {
    const rows = e.take(try e.srcSizes(try sources(e, L, list)));
    return rows + @intFromBool(rows > 0 and try matrix(e, L, list) != null);
}

/// What a launch starts beside: an exchange, whose few accesses would each wait behind a full queue, or other work.
const Beside = enum { exchange, work };

/// A list, by the queue or, without BUS_PIECES, by the clock.
fn launch(e: *Emitter, L: u32, list: List, beside: Beside) !void {
    const rows = try rowsOf(e, L, list);
    if (rows <= 0) return;
    const name = try role(e, L, list);
    if (set.pieces == 0) return e.paced(name, rows);
    // a further row makes the exchange's message 10,240 bytes longer: 410 ns on a 200 Gb/s cable
    const lead: i64 = if (beside == .exchange) @as(i64, set.lead_us) * 1000 + 410 * (e.n - 1) else 0;
    try e.ext("tf_dsv41_l2pf_v1.fill", &.{
        .{ .opaque_table = (try e.buf("{s}", .{name}, .i64, &.{ rows, 2 })).t },
        .{ .i = set.pieces },
        .{ .i = e.o.l2pf_chunk },
        .{ .i = lead },
        .{ .i = pieceNs(e, e.o.l2pf_pace_gbps) },
    });
}

/// The time between two pieces at `gbps`.
fn pieceNs(e: *const Emitter, gbps: f64) i64 {
    return @max(1, @as(i64, @intFromFloat(@round(@as(f64, @floatFromInt(e.o.l2pf_chunk)) / gbps))));
}

/// Behind a layer's expert launches (an Engram layer: behind its projection): what the next attention reads first.
pub fn x(e: *Emitter, nxt: u32) !void {
    try launch(e, nxt, .x, .exchange);
}

/// Behind wq_b's launch: wo_a, then wo_b; in the backbone at the clock pace of its own, if set.
pub fn o(e: *Emitter, L: u32, backbone: bool) !void {
    if (!backbone or set.o_pace_gbps <= 0.0) return launch(e, L, .o, .work);
    const rows = try rowsOf(e, L, .o);
    if (rows <= 0) return;
    try e.ext("tf_dsv41_l2pace_v1.paced", &.{
        .{ .opaque_table = (try e.buf("s.L{d}.pf.o", .{L}, .i64, &.{ rows, 2 })).t },
        .{ .i = e.o.l2pf_pace_ctas },
        .{ .i = e.o.l2pf_chunk },
        .{ .i = pieceNs(e, set.o_pace_gbps) },
        .{ .i = 0 },
    });
}

/// Behind wo_b's launch: the router's matrix, then the shared expert.
pub fn f(e: *Emitter, L: u32) !void {
    try launch(e, L, .f, .exchange);
}
