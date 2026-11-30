//! DFlash2's opt-in knobs: a sampled pick keyed to the target's draw, and a chain cut by stream count; default off.
const std = @import("std");
const lanes = @import("lanes");
const environment = @import("sys").environment;

const Sampling = lanes.sampling.Sampling;

pub const noise_name = "TF_GLM_DRAFT_NOISE";
pub const edge_name = "TF_GLM_DRAFT_EDGE";
pub const beta_name = "TF_GLM_DRAFT_BETA";
pub const cuts_name = "TF_GLM_DRAFT_CUTS";

/// The sampler's own floor on a temperature (sample.cu's rule), so a tiny one cannot divide by zero.
pub const temperature_floor: f64 = 1e-6;

/// A pass serves at most this many streams (dflash.MAX_S), so a table of cuts needs no more entries.
pub const max_cuts = 16;

pub const Cut = struct { streams: u32, cut: f64 };

pub const Knobs = struct {
    noise: f64 = 0,
    edge: f64 = 1,
    beta: ?f64 = null,
    cuts: [max_cuts]Cut = undefined,
    n_cuts: usize = 0,

    /// The four settings from their raw text (null: unset). A bad value is refused by name.
    pub fn parse(noise: ?[]const u8, edge: ?[]const u8, beta: ?[]const u8, cuts: ?[]const u8) !Knobs {
        var k: Knobs = .{};
        k.noise = try environment.value(f64, noise_name, noise, 0);
        k.edge = try environment.value(f64, edge_name, edge, 1);
        k.beta = try environment.value(?f64, beta_name, beta, null);
        if (cuts) |text| {
            try environment.check(cuts_name, text);
            k.n_cuts = try parseCuts(text, &k.cuts);
        }
        return k;
    }

    /// Read once at the drafter's load, the same on every rank.
    pub fn read() !Knobs {
        const get = environment.rawText;
        return parse(get(noise_name), get(edge_name), get(beta_name), get(cuts_name));
    }

    /// The chain cut for a pass drafting for `streams` streams: the value of the largest configured count not above it.
    pub fn cutFor(k: *const Knobs, streams: usize, fallback: f64) f64 {
        var best: ?Cut = null;
        for (k.cuts[0..k.n_cuts]) |c| {
            if (c.streams > streams) continue;
            if (best == null or c.streams > best.?.streams) best = c;
        }
        return if (best) |c| c.cut else fallback;
    }
};

/// `streams:cut` pairs into `out`: how many. Refuses an empty list, a bad pair, a repeated count or more than 16 pairs.
pub fn parseCuts(text: []const u8, out: *[max_cuts]Cut) !usize {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, std.mem.trim(u8, text, " \t"), ',');
    while (it.next()) |entry| {
        const at = std.mem.indexOfScalar(u8, entry, ':') orelse return refuse(text);
        const count = std.mem.trim(u8, entry[0..at], " \t");
        const cut = std.mem.trim(u8, entry[at + 1 ..], " \t");
        const streams = std.fmt.parseInt(u32, count, 10) catch return refuse(text);
        const value = std.fmt.parseFloat(f64, cut) catch return refuse(text);
        if (streams < 1 or !std.math.isFinite(value) or value < 0 or value > 1) return refuse(text);
        for (out[0..n]) |c| if (c.streams == streams) return refuse(text);
        if (n == max_cuts) return refuse(text);
        out[n] = .{ .streams = streams, .cut = value };
        n += 1;
    }
    return n;
}

fn refuse(text: []const u8) error{InvalidEnvironment} {
    if (!@import("builtin").is_test) std.log.err("{s}", .{environment.describe(std.heap.page_allocator, cuts_name, text) catch cuts_name});
    return error.InvalidEnvironment;
}

/// A sampled stream's pick: its seed, the temperature it samples at and the noise weight.
pub const Keyed = struct {
    seed: u64,
    temp: f64,
    weight: f64,

    /// Null (the greedy pick, no draw) unless the stream samples at a temperature above 0 and the weight is above 0.
    pub fn of(sampling: ?Sampling, weight: f64) ?Keyed {
        const s = sampling orelse return null;
        if (!(s.temperature > 0) or !(weight > 0)) return null;
        return .{ .seed = s.seed, .temp = @max(s.temperature, temperature_floor), .weight = weight };
    }

    /// The Gumbel draw -ln(-ln(u)) of the sampler's clamped keyed uniform for token `id` at `position`.
    pub fn gumbel(k: Keyed, position: u32, id: u32) f64 {
        const u: f64 = lanes.gpu_full.raceUniform(k.seed, position, id);
        return -@log(-@log(u));
    }
};

/// The position block row `t` (1 to 7) will occupy: `pos` is the cache length, so the first draft lands at pos + 1.
pub fn draftPosition(pos: i64, t: usize) u32 {
    return @intCast(pos + @as(i64, @intCast(t)));
}

/// The chain rule: the first draft is held; a later one whose product is under `cut` is dropped, ending the chain.
pub fn holdChain(chances: []f64, cut: f64) void {
    var chain: f64 = 1;
    for (chances, 0..) |*c, j| {
        chain *= c.*;
        if (j > 0 and chain < cut) c.* = 0;
        if (c.* == 0) chain = 0;
    }
}
