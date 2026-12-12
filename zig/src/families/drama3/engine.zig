//! Shared Drama 3 engine orchestration across CUDA and Metal bindings without touching backend ownership or buffers.
const std = @import("std");
const cfg = @import("config.zig");
const common = @import("common.zig");
const model = @import("model.zig");

const H = cfg.hidden;
const W = cfg.frame_width;

pub const Options = common.Options;
pub const Sampling = common.Sampling;
pub const Probe = common.Probe;
pub const nowNs = common.nowNs;
const ms = common.ms;

/// Teacher forcing for parity: each pick goes to `picks`, then `frame`'s value (device int32 [11]) replaces it.
pub const Force = struct { frame: u64, picks: u64 };

pub const Result = struct {
    frames: [][W]i32, // without the end-of-speech frame
    eos: bool,
    prefill_ms: f64,
    first_frame_ms: f64, // from the request's start to the first frame on the host
    decode_ms: f64,
};

pub const PrefillWidth = enum { configured_max_rows, single_row_unprobed };
pub const PrefillSync = enum { on_finish_prompt, before_generate_decode };

pub const Policy = struct {
    prefill_width: PrefillWidth,
    prefill_sync: PrefillSync,
};

pub const cuda_policy: Policy = .{ .prefill_width = .configured_max_rows, .prefill_sync = .on_finish_prompt };
pub const metal_policy: Policy = .{ .prefill_width = .single_row_unprobed, .prefill_sync = .before_generate_decode };

pub fn startPrompt(b: anytype, rows: []const [W]i32) !void {
    const o = b.options();
    try model.validate(rows, b.ids(), o.max_ctx, 1);
    const n = rows.len;
    if (n < 2) return error.PromptTooShort;
    if (n + 2 > o.max_ctx) return error.PromptTooLong;
    try b.reset();
    try b.uploadPromptFrames(rows);
}

/// The backbone over prompt rows c0..c0+t of n, keeping the last row's final norm; no codec tower work.
pub fn backboneChunk(b: anytype, n: usize, c0: usize, t: usize, probe: ?Probe) !void {
    if (t == 0 or t > b.options().max_rows or c0 >= n or t > n - c0) return error.BadPromptChunk;
    var nb: [64]u8 = undefined;
    try b.setPos(c0);
    try b.embedBackbone(c0, t);
    if (probe) |p| try p.f(p.ctx, "backbone_input_embeds", b.bufX(), t, H, false);
    for (0..cfg.layers) |li| {
        try b.backboneLayer(li, t, c0);
        if (probe) |p| {
            const name = std.fmt.bufPrint(&nb, "backbone_hidden.layer{d:0>2}", .{li}) catch unreachable;
            try p.f(p.ctx, name, b.bufX(), t, H, false);
        }
    }
    try b.finalNorm(t);
    if (probe) |p| try p.f(p.ctx, "backbone_final_norm", b.bufHfin(), t, H, false);
    if (c0 + t == n) try b.copyLastHidden(t - 1);
}

fn runTower(b: anytype, tt: usize, c0: usize, hfin: u64, probe: ?Probe) !void {
    var hin = hfin;
    var nb: [64]u8 = undefined;
    for (0..cfg.tower_layers) |ti| {
        const hout = b.bufTower(ti % 2);
        try b.towerLayer(ti, tt, c0, hin, hout);
        if (probe) |p| {
            const name = std.fmt.bufPrint(&nb, "tower_prefill.layer{d:0>2}", .{ti}) catch unreachable;
            try p.f(p.ctx, name, hout, tt, H, false);
        }
        hin = hout;
    }
}

pub fn promptChunk(b: anytype, n: usize, c0: usize, t: usize, probe: ?Probe) !void {
    try backboneChunk(b, n, c0, t, probe);
    const tt = @min(c0 + t, n - 1) - c0;
    if (tt > 0) try runTower(b, tt, c0, b.bufHfin(), probe);
}

pub fn finishPrompt(b: anytype, comptime policy: Policy, rows: []const [W]i32) !void {
    const n = rows.len;
    try b.setPos(n - 1);
    try b.uploadCurInput(&rows[n - 1]);
    var win: [16]i32 = @splat(-1);
    const m = @min(16, n);
    for (0..m) |i| win[16 - m + i] = rows[n - m + i][0];
    try b.uploadWindow(&win);
    try b.uploadStep(1);
    if (policy.prefill_sync == .on_finish_prompt) try b.sync();
    b.setPromptCounts(n);
}

/// Run the prompt rows (int32 [n][11]) through the backbone and the tower, leaving the frame step ready.
pub fn prefill(b: anytype, comptime policy: Policy, rows: []const [W]i32, probe: ?Probe) !void {
    try startPrompt(b, rows);
    const max_rows = b.options().max_rows;
    const R = switch (policy.prefill_width) {
        .configured_max_rows => max_rows,
        .single_row_unprobed => if (probe != null) max_rows else 1,
    };
    if (probe != null and rows.len > R) return error.ProbeNeedsOneChunk;
    var at: usize = 0;
    while (at < rows.len) : (at += R) try promptChunk(b, rows.len, at, @min(R, rows.len - at), probe);
    try finishPrompt(b, policy, rows);
}

/// Parity: the tower prefill alone over rows 0..n-2 from host final-norm rows hfin, on prefill()'s prompt rows.
pub fn towerOnly(b: anytype, n: usize, hfin: []const u8, probe: ?Probe) !void {
    if (n > b.options().max_rows) return error.ProbeNeedsOneChunk;
    try b.uploadHfin(hfin);
    try b.setPos(0);
    try runTower(b, n - 1, 0, b.bufHfin(), probe);
}

/// One teacher-forced greedy frame, eager, with an optional probe of its logits.
pub fn frameForced(b: anytype, force: Force, probe: ?Probe) !void {
    try b.enqueueFrame(.{ .temperature = 0, .top_k = 1 }, probe, force);
}

pub fn warmup(b: anytype, comptime policy: Policy) !void {
    var rows: [4][W]i32 = @splat(@splat(0));
    for (&rows, 0..) |*r, i| r[0] = @intCast(198 + i);
    try prefill(b, policy, &rows, null);
    for (0..2) |_| try b.frameStep(.{}, true, null);
    try b.sync();
}

/// Generate up to max_frames frames after the prompt rows, stopping at the end-of-speech frame.
pub fn generate(
    b: anytype,
    comptime policy: Policy,
    io: std.Io,
    rows: []const [W]i32,
    smp: Sampling,
    max_frames: usize,
    graphs: bool,
    sync_every: usize,
) !Result {
    const t0 = nowNs(io);
    try prefill(b, policy, rows, null);
    if (policy.prefill_sync == .before_generate_decode) try b.sync();
    const t1 = nowNs(io);
    const o = b.options();
    const gpa = b.allocator();
    const eos_id = b.ids().eos;
    const limit = @min(max_frames, o.max_frames, o.max_ctx - rows.len - 1);
    var made: usize = 0;
    var eos = false;
    var first_ms: f64 = 0;
    const every = @max(sync_every, 1);
    const host = try gpa.alloc([W]i32, limit);
    errdefer gpa.free(host);
    var checked: usize = 0;
    while (made < limit and !eos) {
        const burst = @min(if (made == 0) 1 else every, limit - made);
        for (0..burst) |_| try b.frameStep(smp, graphs, null);
        made += burst;
        try b.downloadFrames(checked, host[checked..made]);
        if (checked == 0) first_ms = ms(t0, nowNs(io));
        for (host[checked..made], checked..) |f, i| if (f[0] == eos_id) {
            eos = true;
            made = i;
            break;
        };
        checked = made;
    }
    const t2 = nowNs(io);
    return .{
        .frames = try model.finishFrames(gpa, host, made),
        .eos = eos,
        .prefill_ms = ms(t0, t1),
        .first_frame_ms = first_ms,
        .decode_ms = ms(t1, t2),
    };
}
