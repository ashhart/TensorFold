//! Validated SenseNova loop and mHC settings, independent of device state.
const std = @import("std");
const spec = @import("sensenova_loop_spec");

pub const Mhc = spec.Mhc;

pub const Config = struct {
    start: usize,
    end: usize,
    count: usize,
    mhc: ?Mhc,

    pub fn withLoops(c: Config, loops: usize) error{BadLoops}!Config {
        if (loops < 1 or loops > 4) return error.BadLoops;
        var result = c;
        result.count = loops;
        return result;
    }
};

pub fn parse(root: std.json.ObjectMap, layers: usize) error{BadLoopConfig}!Config {
    const s = spec.parse(root, layers) catch return error.BadLoopConfig;
    return .{ .start = s.loop.start, .end = s.loop.end, .count = s.loop.count, .mhc = s.mhc };
}
