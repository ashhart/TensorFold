//! Looped Qwen3.8-27B execution order: layers 0-23 once, 24-39 per pass, 40-63 once, one state slot per execution.
const Order = @import("core").loop_order.Order;
const config = @import("loop_config.zig");
const loop = @import("loop_schedule.zig");
const looped = @import("looped_config.zig");

pub const Role = enum { prelude, core, coda };

/// Which `pass_delta` / `rem_delta` row feeds an extra pass's gates (`1 + pass_delta[pass] + rem_delta[rem]`).
pub const Rows = struct { pass: usize, rem: usize };

pub const Step = struct {
    /// Physical weights and the state slot (`delta` or `attention` index) this execution owns.
    exec: loop.Step,
    role: Role,
    /// The core pass (0 is plain Qwen); `0` for prelude and coda.
    pass: usize,
    /// `core_steps.N`: the cross-pass mixer and pass-gated LoRA that belong to this core layer, in extra passes only.
    core: ?usize,
    /// `coda.N`: the coda LoRA on this layer; only when more than one pass runs.
    coda: ?usize,
    /// The workspace entry runs before this step: the first core layer of an extra pass.
    entry: bool,
    /// Gate rows for this step's pass; `null` in pass 0 and outside the core.
    rows: ?Rows,
};

pub const Schedule = struct {
    steps: [loop.max_steps]Step = undefined,
    len: usize = 0,
    passes: usize,
    deltas: usize,
    attentions: usize,

    pub fn slice(s: *const Schedule) []const Step {
        return s.steps[0..s.len];
    }
};

/// The schedule for `passes` loops of the adapter's core; one pass is the plain 64-layer order.
pub fn build(a: looped.Adapter, linear: []const bool, passes: usize) !Schedule {
    if (linear.len != looped.base_layers) return error.UnsupportedAdapterLayout;
    const n = try looped.passes(a, passes);
    const cfg: config.Config = .{ .start = a.core_start, .end = a.core_end, .count = n, .mhc = null };
    const order = try loop.build(linear, cfg);
    var s: Schedule = .{ .passes = n, .deltas = order.deltas, .attentions = order.attentions };
    const visits = try Order.init(linear.len, a.core_start, a.core_end, n);
    for (order.slice(), 0..) |exec, i| {
        const visit = visits.at(i);
        const layer = exec.layer;
        var step: Step = .{ .exec = exec, .role = .prelude, .pass = 0, .core = null, .coda = null, .entry = false, .rows = null };
        if (layer >= a.core_end) {
            step.role = .coda;
            if (n > 1 and layer - a.core_end < a.coda_lora_layers) step.coda = layer - a.core_end;
        } else if (layer >= a.core_start) {
            step.role = .core;
            step.pass = visit.pass;
            if (step.pass > 0) {
                step.core = layer - a.core_start;
                step.entry = visit.repeat_start;
                step.rows = .{ .pass = step.pass - 1, .rem = n - 1 - step.pass };
            }
        }
        s.steps[s.len] = step;
        s.len += 1;
    }
    return s;
}
