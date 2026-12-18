//! Test-only execution and typed-slot reference from the pre-sharing schedule at 672fbde791.
const schedule = @import("loop_schedule.zig");
const Config = @import("loop_config.zig").Config;

fn add(out: *schedule.Schedule, linear: []const bool, cfg: Config, layer: usize) void {
    var step: schedule.Step = .{ .layer = layer };
    if (linear[layer]) {
        step.delta = out.deltas;
        out.deltas += 1;
    } else {
        step.attention = out.attentions;
        out.attentions += 1;
    }
    if (cfg.mhc) |m| {
        step.inside = layer >= m.start and layer < m.end;
        step.enter = layer == m.start;
        step.leave = layer + 1 == m.end;
    }
    out.steps[out.len] = step;
    out.len += 1;
}

pub fn expected(linear: []const bool, cfg: Config) schedule.Schedule {
    var out: schedule.Schedule = .{};
    for (0..cfg.start) |layer| add(&out, linear, cfg, layer);
    for (0..cfg.count) |_| for (cfg.start..cfg.end) |layer| add(&out, linear, cfg, layer);
    for (cfg.end..linear.len) |layer| add(&out, linear, cfg, layer);
    return out;
}
