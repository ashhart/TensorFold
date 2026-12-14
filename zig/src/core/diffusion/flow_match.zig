//! Diffusers' FlowMatchEulerDiscreteScheduler: FP32 Euler steps over a float64-built sigma grid.
const std = @import("std");
const sched = @import("schedulers.zig");

pub const Config = struct {
    num_train_timesteps: u32 = 1000,
    shift: f64 = 1.0,
    use_dynamic_shifting: bool = false,
    time_shift_type: sched.TimeShiftType = .exponential,
    /// Diffusers' `shift_terminal`: the final sigma the schedule is stretched to, or null to keep it.
    shift_terminal: ?f64 = null,
};

pub const Error = sched.ScheduleError || std.mem.Allocator.Error || error{
    LengthMismatch,
    StepOutOfRange,
    ScheduleNotSet,
    NonFiniteInput,
    NonFiniteOutput,
};

/// The scheduler is a schedule plus the FP32 step rule; it keeps no per-step history.
pub const FlowMatchEulerDiscreteScheduler = struct {
    config: Config,
    timesteps: []f32 = &.{},
    sigmas: []f32 = &.{},

    pub fn init(config: Config) FlowMatchEulerDiscreteScheduler {
        return .{ .config = config };
    }

    pub fn deinit(self: *FlowMatchEulerDiscreteScheduler, a: std.mem.Allocator) void {
        self.freeSlices(a);
        self.timesteps = &.{};
        self.sigmas = &.{};
    }

    fn freeSlices(self: *FlowMatchEulerDiscreteScheduler, a: std.mem.Allocator) void {
        if (self.timesteps.len != 0) a.free(self.timesteps);
        if (self.sigmas.len != 0) a.free(self.sigmas);
    }

    fn checkConfig(self: *const FlowMatchEulerDiscreteScheduler) Error!void {
        if (self.config.num_train_timesteps == 0) return error.InvalidStepCount;
        try sched.checkShift(self.config.shift);
        try sched.checkShiftTerminal(self.config.shift_terminal);
    }

    fn checkMu(self: *const FlowMatchEulerDiscreteScheduler, value: f64) Error!void {
        if (!std.math.isFinite(value)) return error.NonFiniteMu;
        if (self.config.time_shift_type == .linear and !(value > 0)) return error.InvalidShift;
    }

    /// set_timesteps: shifted sigmas from 1 down to 1 / num_train_timesteps, then the 0 sigma.
    pub fn setTimesteps(self: *FlowMatchEulerDiscreteScheduler, a: std.mem.Allocator, num_inference_steps: u32, mu: ?f64) Error!void {
        try self.checkConfig();
        if (num_inference_steps == 0) return error.InvalidStepCount;
        if (self.config.use_dynamic_shifting) {
            const value = mu orelse return error.MissingMu;
            try self.checkMu(value);
        } else if (mu) |value| {
            if (!std.math.isFinite(value)) return error.NonFiniteMu;
        }

        const steps: usize = num_inference_steps;
        // Diffusers builds and shifts this grid in NumPy float64, and stores FP32 only at the end.
        const train: f64 = @floatFromInt(self.config.num_train_timesteps);
        const train32: f32 = @floatFromInt(self.config.num_train_timesteps);
        const sigma_min: f64 = @floatCast(@as(f32, 1.0) / train32);

        const grid = try a.alloc(f64, steps);
        defer a.free(grid);
        // Diffusers starts from np.linspace(sigma_max, sigma_min, steps) with sigma_max 1.
        sched.linspaceF64(grid, train, sigma_min * train);
        for (grid) |*sigma| sigma.* = sigma.* / train;

        if (self.config.use_dynamic_shifting) {
            const value = mu.?;
            switch (self.config.time_shift_type) {
                .exponential => for (grid) |*sigma| {
                    sigma.* = sched.timeShiftExponential(value, sigma.*);
                },
                .linear => for (grid) |*sigma| {
                    sigma.* = sched.timeShiftLinear(value, sigma.*);
                },
            }
        } else {
            const shift = self.config.shift;
            for (grid) |*sigma| sigma.* = sched.staticShiftF64(sigma.*, shift);
        }
        if (self.config.shift_terminal) |terminal| try sched.stretchToTerminalF64(grid, terminal);

        const new_timesteps = try a.alloc(f32, steps);
        errdefer a.free(new_timesteps);
        const new_sigmas = try a.alloc(f32, steps + 1);
        errdefer a.free(new_sigmas);
        for (grid, new_timesteps, new_sigmas[0..steps]) |sigma, *t, *s| {
            s.* = @floatCast(sigma);
            t.* = s.* * train32;
        }
        new_sigmas[steps] = 0;
        if (!sched.allFinite(new_timesteps) or !sched.allFinite(new_sigmas)) return error.InvalidShift;

        self.freeSlices(a);
        self.timesteps = new_timesteps;
        self.sigmas = new_sigmas;
    }

    /// set_timesteps(sigmas): custom FP32 sigmas go through the same FP32 shift, as Diffusers casts them first.
    pub fn setTimestepsFromSigmas(self: *FlowMatchEulerDiscreteScheduler, a: std.mem.Allocator, custom: []const f32, mu: ?f64) Error!void {
        try self.checkConfig();
        if (custom.len == 0) return error.EmptySigmas;
        if (!sched.allFinite(custom)) return error.NonFiniteSigma;
        if (self.config.use_dynamic_shifting) {
            const value = mu orelse return error.MissingMu;
            try self.checkMu(value);
        }

        const steps = custom.len;
        const train32: f32 = @floatFromInt(self.config.num_train_timesteps);
        const new_timesteps = try a.alloc(f32, steps);
        errdefer a.free(new_timesteps);
        const new_sigmas = try a.alloc(f32, steps + 1);
        errdefer a.free(new_sigmas);
        @memcpy(new_sigmas[0..steps], custom);

        if (self.config.use_dynamic_shifting) {
            const value = mu.?;
            const e: f32 = @floatCast(@exp(value));
            for (new_sigmas[0..steps]) |*sigma| switch (self.config.time_shift_type) {
                .exponential => sigma.* = if (sigma.* == 0) 0 else e / (e + (1.0 / sigma.* - 1.0)),
                .linear => sigma.* = if (sigma.* == 0) 0 else @as(f32, @floatCast(value)) / (@as(f32, @floatCast(value)) + (1.0 / sigma.* - 1.0)),
            };
        } else {
            const shift: f32 = @floatCast(self.config.shift);
            for (new_sigmas[0..steps]) |*sigma| sigma.* = sched.staticShiftF32(sigma.*, shift);
        }
        if (self.config.shift_terminal) |terminal| {
            const terminal32: f32 = @floatCast(terminal);
            try sched.stretchToTerminalF32(new_sigmas[0..steps], terminal32);
        }
        for (new_sigmas[0..steps], new_timesteps) |sigma, *t| t.* = sigma * train32;
        new_sigmas[steps] = 0;
        if (!sched.allFinite(new_timesteps) or !sched.allFinite(new_sigmas)) return error.NonFiniteSigma;

        self.freeSlices(a);
        self.timesteps = new_timesteps;
        self.sigmas = new_sigmas;
    }

    /// One Euler step: out = sample + (sigmas[k + 1] - sigmas[k]) * model_output; out may be sample.
    pub fn step(self: *const FlowMatchEulerDiscreteScheduler, sample: []const f32, model_output: []const f32, step_index: usize, out: []f32) Error!void {
        if (self.timesteps.len == 0 or self.sigmas.len != self.timesteps.len + 1) return error.ScheduleNotSet;
        if (sample.len != model_output.len or sample.len != out.len) return error.LengthMismatch;
        if (step_index >= self.timesteps.len) return error.StepOutOfRange;
        if (!sched.allFinite(sample) or !sched.allFinite(model_output)) return error.NonFiniteInput;
        if (!std.math.isFinite(self.sigmas[step_index]) or !std.math.isFinite(self.sigmas[step_index + 1])) return error.NonFiniteInput;

        const dt = self.sigmas[step_index + 1] - self.sigmas[step_index];
        for (out, sample, model_output) |*o, x, m| {
            o.* = x + dt * m;
            if (!std.math.isFinite(o.*)) return error.NonFiniteOutput;
        }
    }
};
