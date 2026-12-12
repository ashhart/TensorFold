//! TF_DSV41_PREFILL=cone (default off): CED encoder passes, then the decoder's exact suffix cone; host rules (#3367).

const std = @import("std");
const Config = @import("config.zig").Config;
const ced = @import("ced.zig");
const knobs = @import("serve_knobs.zig");

/// The fewest rows a cone call takes and its decoder's rows: the kept rows' cone on the 16-row grid.
pub fn rows(cfg: *const Config) ced.Error!u32 {
    return std.mem.alignForward(u32, try ced.suffixRows(cfg, ced.keep), @intCast(ced.grid));
}

/// The cone's stash ring ("s.ced.*" under the cone): the cone's rows, a power of two as `ced.ring`.
pub fn ring(cfg: *const Config) !u32 {
    return std.math.ceilPowerOfTwo(u32, try rows(cfg));
}

/// The stash ring's bytes: per row 5 hidden in bf16 (streams, normed input) and 24 f32 (pre, post, comb).
pub fn stashBytes(cfg: *const Config, stash_rows: i64) u64 {
    const hidden: u64 = @intCast(cfg.hidden);
    return @as(u64, @intCast(stash_rows)) * (2 * 5 * hidden + 4 * (4 + 4 + 16));
}

/// The boot check's workspace term, plus the cone's stash ring: a rank without room refuses at start.
pub fn priced(mode: knobs.PrefillMode, cfg: *const Config, stash_rows: i64, workspace: u64) u64 {
    return if (mode == .cone) workspace + stashBytes(cfg, stash_rows) else workspace;
}

/// The session tag of a prompt snapshot or entry taken in `mode`: replay's, the cone's, or the fast path's.
pub fn tagOf(mode: knobs.PrefillMode) u32 {
    return switch (mode) {
        .replay => ced.tag,
        .cone => ced.tag_cone,
        .full => ced.tag_fast,
    };
}

/// A cone pass at `at` runs to `end` or the end of its call segment (a call from `p0` of `seg`-row segments).
pub fn pass(p0: u64, seg: u64, at: u64, end: u64) u64 {
    return @min(end, p0 + ((at - p0) / seg + 1) * seg) - at;
}

test "the cone: the kept rows' cone on the grid, its passes the call's own segments, a power-of-two ring" {
    const cfg: Config = .{};
    // 127 kept rows and 20 decoder layers' 127: 2,667, then the 16-row grid
    try std.testing.expectEqual(@as(u32, 2667), try ced.suffixRows(&cfg, ced.keep));
    try std.testing.expectEqual(@as(u32, 2672), try rows(&cfg));
    try std.testing.expectEqual(@as(u32, 4096), try ring(&cfg));
    // a cold 185,405-token prompt's call [0, 185,392): its cone is 1,600 rows of segment 90, then the last 1,072 rows
    try std.testing.expectEqual(@as(u64, 1600), pass(0, 2048, 182720, 185392));
    try std.testing.expectEqual(@as(u64, 1072), pass(0, 2048, 184320, 185392));
    // a call resumed at 64: its segments from 64; a cone starting on a segment boundary takes the whole segment
    try std.testing.expectEqual(@as(u64, 2048), pass(64, 2048, 64 + 2048, 64 + 2 * 2048 + 624));
    try std.testing.expectEqual(@as(u64, 624), pass(64, 2048, 64 + 2 * 2048, 64 + 2 * 2048 + 624));
    // a 2,048-row segment wrapping the 4,096-row ring at position 3,000
    var sp: [2]ced.Span = undefined;
    try std.testing.expectEqualSlices(ced.Span, &.{ .{ .row = 3000, .n = 1096, .at = 0 }, .{ .row = 0, .n = 952, .at = 1096 } }, ced.spansOf(3000, 5048, 4096, &sp));
    try std.testing.expectEqualSlices(ced.Span, &.{.{ .row = 904, .n = 2048, .at = 0 }}, ced.spansOf(5000, 7048, 4096, &sp));
}

test "a resumed call's cone reads only its own rows: a suffix of the cone's rows or more covers [end - R, end)" {
    const t = std.testing;
    const cfg: Config = .{};
    // forward_prefill.prompt selects cone at `ids.len >= coneRows`: the call's own rows, not the conversation's
    const R: u64 = try rows(&cfg);
    const ring_rows: u64 = try ring(&cfg);
    try t.expect(R <= ring_rows); // stashCopy keeps min(segment rows, ring): the ring holds a whole cone at its rows
    for ([_]u64{ 0, 64, 2048, 100_003 }) |resumed| {
        for ([_]u64{ R, R + 1, 3 * R }) |added| {
            const end = resumed + added; // f.slot.pos after the call's segments
            const lo = end - R; // coneDecoder's first row
            const p0 = end - added; // coneDecoder's p0 = end - ids.len
            try t.expect(p0 <= lo); // the cone starts inside the call's own rows, which its encoder passes stashed
            for ([_]u64{ 2048, 4096 }) |seg| {
                var at = lo;
                var covered: u64 = 0;
                while (at < end) {
                    const n = pass(p0, seg, at, end);
                    try t.expect(n > 0 and at + n <= end);
                    try t.expect(at >= p0 and at - p0 + n <= added); // ids[at - p0 ..][0..n] stays inside the call's ids
                    at += n;
                    covered += n;
                }
                try t.expectEqual(R, covered); // the passes cover exactly the cone, no row past its end
            }
        }
    }
}

test "the cone's stash is priced for the boot check: the ring's rows of every role" {
    const cfg: Config = .{};
    const t = std.testing;
    // 4,096 rows of 10 hidden bytes and 96 f32 bytes: about 0.16 GiB a rank
    try t.expectEqual(@as(u64, 4096) * (2 * 5 * cfg.hidden + 96), stashBytes(&cfg, @intCast(try ring(&cfg))));
    try t.expect(stashBytes(&cfg, @intCast(try ring(&cfg))) > stashBytes(&cfg, ced.ring));
}

test "the cone's session tag is its own: distinct from full's and replay's" {
    const t = std.testing;
    try t.expectEqual(ced.tag_fast, tagOf(.full));
    try t.expectEqual(ced.tag, tagOf(.replay));
    try t.expectEqual(ced.tag_cone, tagOf(.cone));
    try t.expect(tagOf(.cone) != tagOf(.full) and tagOf(.cone) != tagOf(.replay) and tagOf(.replay) != tagOf(.full));
    // every mode's tag keeps the fast field, so an exact-tag (0) turn entry still never matches a prompt snapshot
    for ([_]knobs.PrefillMode{ .full, .replay, .cone }) |m| try t.expect(tagOf(m) & ced.tag_fast != 0 and tagOf(m) != 0);
}

test "the cone's stash joins the boot check's workspace term; full and replay price nothing extra" {
    const cfg: Config = .{};
    const rows_cone: i64 = @intCast(try ring(&cfg));
    const t = std.testing;
    try t.expectEqual(@as(u64, 1000) + stashBytes(&cfg, rows_cone), priced(.cone, &cfg, rows_cone, 1000));
    try t.expectEqual(@as(u64, 1000), priced(.full, &cfg, rows_cone, 1000));
    try t.expectEqual(@as(u64, 1000), priced(.replay, &cfg, ced.ring, 1000));
}
