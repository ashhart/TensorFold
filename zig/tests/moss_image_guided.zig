//! The guided denoise loop both MOSS-Image drivers share: two branches a step, the negative one skipping a block.
const std = @import("std");

/// One step's seconds, the two branches summed.
pub const Timing = struct { wall: f64 = 0, gpu: f64 = 0, host: f64 = 0 };

/// Optional fast-sampling controls for the guided denoise loop.
pub const Opts = struct {
    sampler: enum { euler, dpmpp_2m } = .euler,
    teacache: f32 = 0.0,
    cfg_stop: f32 = 1.0,
};

/// `x += (uncond + guidance * (cond - uncond)) * (sigmas[s + 1] - sigmas[s])` per step, both branches.
pub fn denoise(
    comptime B: type,
    a: std.mem.Allocator,
    model: *B.mi.Model,
    branches: *[2]B.mi.Prompt,
    x: []f32,
    timesteps: []const f32,
    sigmas: []const f32,
    guidance: f32,
    negative_skip: usize,
    timings: []Timing,
) !f64 {
    return denoiseOpts(B, a, model, branches, x, timesteps, sigmas, guidance, negative_skip, timings, .{});
}

pub fn denoiseOpts(
    comptime B: type,
    a: std.mem.Allocator,
    model: *B.mi.Model,
    branches: *[2]B.mi.Prompt,
    x: []f32,
    timesteps: []const f32,
    sigmas: []const f32,
    guidance: f32,
    negative_skip: usize,
    timings: []Timing,
    opts: Opts,
) !f64 {
    const n_steps = @min(timings.len, timesteps.len);
    if (comptime @hasDecl(B.mi.Model, "stepPair")) {
        const use_batch = if (@import("sys").getenv("TF_MI_BATCH")) |v| !std.mem.eql(u8, v, "0") else true;
        if (use_batch and !model.hasActiveLora()) {
            try model.loadLatents(x);
            var total: f64 = 0;
            var prev_dt: f32 = 0;
            for (0..n_steps) |s| {
                const by = sigmas[s + 1] - sigmas[s];
                const frac = @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(@max(n_steps, 1)));
                const use_cfg = guidance != 1.0 and frac < opts.cfg_stop;
                const step_opts: B.mi.model.StepOpts = .{
                    .sampler = if (opts.sampler == .dpmpp_2m) .dpmpp_2m else .euler,
                    .prev_dt = prev_dt,
                    .teacache = opts.teacache,
                    .step_index = s,
                    .total_steps = n_steps,
                    .write_preview = false,
                };
                const t = if (!use_cfg)
                    try model.stepSingle(&branches[0], timesteps[s], null, by, sigmas[s + 1], step_opts)
                else
                    try model.stepPair(&branches[0], &branches[1], timesteps[s], negative_skip, guidance, by, sigmas[s + 1], step_opts);
                prev_dt = by;
                total += t.wall;
                timings[s] = .{ .wall = t.wall, .gpu = t.gpu, .host = t.host };
            }
            model.readLatents(x);
            return total;
        }
    }
    const count = x.len;
    const cond = try a.alloc(f32, count);
    const uncond = try a.alloc(f32, count);
    var total: f64 = 0;
    for (0..n_steps) |s| {
        const c = try model.forward(&branches[0], x, timesteps[s], null, cond);
        const u = try model.forward(&branches[1], x, timesteps[s], negative_skip, uncond);
        const by = sigmas[s + 1] - sigmas[s];
        for (x, cond, uncond) |*o, pc, pu| o.* += (pu + guidance * (pc - pu)) * by;
        const wall = c.wall + u.wall;
        total += wall;
        timings[s] = .{ .wall = wall, .gpu = c.gpu + u.gpu, .host = c.host + u.host };
    }
    return total;
}
