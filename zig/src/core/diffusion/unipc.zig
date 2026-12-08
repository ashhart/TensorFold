//! Diffusers' UniPCMultistepScheduler on Wan's flow sigmas: FP32 predictor-corrector, order 1 to 3.
const std = @import("std");
const sched = @import("schedulers.zig");

pub const SolverType = enum { bh1, bh2 };
pub const PredictionType = enum { flow_prediction, epsilon, sample, v_prediction };

pub const Config = struct {
    num_train_timesteps: u32 = 1000,
    /// UniPC's solver_order: 1, 2 (Wan's) or 3; the effective accuracy is one order higher.
    solver_order: u8 = 2,
    solver_type: SolverType = .bh2,
    lower_order_final: bool = true,
    prediction_type: PredictionType = .flow_prediction,
    predict_x0: bool = true,
    flow_shift: f64 = 1.0,
    shift_terminal: ?f64 = null,
};

pub const Error = sched.ScheduleError || std.mem.Allocator.Error || error{
    InvalidSolverOrder,
    UnsupportedPrediction,
    LengthMismatch,
    StepOutOfRange,
    StepOutOfOrder,
    ScheduleNotSet,
    NonFiniteInput,
    NonFiniteOutput,
    DegenerateSchedule,
};

/// The scheduler keeps its FP32 history ring and the last sample between steps.
pub const UniPCMultistepScheduler = struct {
    config: Config,
    timesteps: []f32 = &.{},
    sigmas: []f32 = &.{},
    history_storage: []f32 = &.{},
    last_sample: []f32 = &.{},
    work: []f32 = &.{},
    x0: []f32 = &.{},
    sample_len: usize = 0,
    history_count: usize = 0,
    lower_order_nums: usize = 0,
    this_order: usize = 1,
    step_index: usize = 0,
    have_last: bool = false,

    pub fn init(config: Config) UniPCMultistepScheduler {
        return .{ .config = config };
    }

    pub fn deinit(self: *UniPCMultistepScheduler, a: std.mem.Allocator) void {
        self.freeBuffers(a);
        if (self.timesteps.len != 0) a.free(self.timesteps);
        if (self.sigmas.len != 0) a.free(self.sigmas);
        self.timesteps = &.{};
        self.sigmas = &.{};
    }

    /// Clear the step history, keeping the schedule and the allocated buffers for the next run.
    pub fn reset(self: *UniPCMultistepScheduler) void {
        self.history_count = 0;
        self.lower_order_nums = 0;
        self.this_order = 1;
        self.step_index = 0;
        self.have_last = false;
    }

    fn freeBuffers(self: *UniPCMultistepScheduler, a: std.mem.Allocator) void {
        if (self.history_storage.len != 0) a.free(self.history_storage);
        if (self.last_sample.len != 0) a.free(self.last_sample);
        if (self.work.len != 0) a.free(self.work);
        if (self.x0.len != 0) a.free(self.x0);
        self.history_storage = &.{};
        self.last_sample = &.{};
        self.work = &.{};
        self.x0 = &.{};
        self.sample_len = 0;
        self.history_count = 0;
        self.lower_order_nums = 0;
        self.this_order = 1;
        self.step_index = 0;
        self.have_last = false;
    }

    fn checkConfig(self: *const UniPCMultistepScheduler) Error!void {
        if (self.config.num_train_timesteps == 0) return error.InvalidStepCount;
        if (self.config.prediction_type != .flow_prediction or !self.config.predict_x0) return error.UnsupportedPrediction;
        if (self.config.solver_order < 1 or self.config.solver_order > 3) return error.InvalidSolverOrder;
        try sched.checkShift(self.config.flow_shift);
        try sched.checkShiftTerminal(self.config.shift_terminal);
    }

    /// `set_timesteps`: Wan's flow sigma grid, `shift_override` standing in for `flow_shift` for this schedule.
    pub fn setTimesteps(self: *UniPCMultistepScheduler, a: std.mem.Allocator, num_inference_steps: u32, shift_override: ?f64) Error!void {
        try self.checkConfig();
        if (num_inference_steps == 0) return error.InvalidStepCount;
        const shift = shift_override orelse self.config.flow_shift;
        try sched.checkShift(shift);

        const steps: usize = num_inference_steps;
        // Diffusers' flow branch: linspace(1, 1 / N, steps + 1)[:-1] in float64, shifted, first sigma minus 1e-6.
        const train: f64 = @floatFromInt(self.config.num_train_timesteps);

        const grid = try a.alloc(f64, steps + 1);
        defer a.free(grid);
        sched.linspaceF64(grid, 1.0, 1.0 / train);
        for (grid[0..steps]) |*sigma| sigma.* = sched.staticShiftF64(sigma.*, shift);
        if (self.config.shift_terminal) |terminal| try sched.stretchToTerminalF64(grid[0..steps], terminal);
        if (@abs(grid[0] - 1.0) < 1e-6) grid[0] -= 1e-6;

        const new_timesteps = try a.alloc(f32, steps);
        errdefer a.free(new_timesteps);
        const new_sigmas = try a.alloc(f32, steps + 1);
        errdefer a.free(new_sigmas);
        for (grid[0..steps], new_timesteps, new_sigmas[0..steps]) |sigma, *t, *s| {
            s.* = @floatCast(sigma);
            t.* = @floatCast(sigma * train);
        }
        new_sigmas[steps] = 0;
        if (!sched.allFinite(new_timesteps) or !sched.allFinite(new_sigmas)) return error.InvalidShift;

        if (self.timesteps.len != 0) a.free(self.timesteps);
        if (self.sigmas.len != 0) a.free(self.sigmas);
        self.timesteps = new_timesteps;
        self.sigmas = new_sigmas;
        self.reset();
    }

    /// One step at `step_index`: correct the current sample with the new model output, then predict the next.
    pub fn step(self: *UniPCMultistepScheduler, a: std.mem.Allocator, sample: []const f32, model_output: []const f32, step_index: usize, out: []f32) Error!void {
        try self.checkConfig();
        if (self.timesteps.len == 0 or self.sigmas.len != self.timesteps.len + 1) return error.ScheduleNotSet;
        if (sample.len != model_output.len or sample.len != out.len) return error.LengthMismatch;
        if (step_index >= self.timesteps.len) return error.StepOutOfRange;
        if (step_index != self.step_index) return error.StepOutOfOrder;
        if (step_index > 0 and sample.len != self.sample_len) return error.LengthMismatch;
        if (!sched.allFinite(sample) or !sched.allFinite(model_output)) return error.NonFiniteInput;
        const sigma = self.sigmas[step_index];
        if (!std.math.isFinite(sigma) or !(sigma > 0) or !(sigma < 1)) return error.NonFiniteInput;

        // convert_model_output: flow_prediction with predict_x0 is x0 = sample - sigma * model_output.
        for (sample, model_output) |s, m| {
            if (!std.math.isFinite(s - sigma * m)) return error.NonFiniteOutput;
        }
        try self.ensureBuffers(a, sample.len);

        for (self.x0, sample, model_output) |*x, s, m| {
            x.* = s - sigma * m;
            if (!std.math.isFinite(x.*)) return error.NonFiniteOutput;
        }
        if (step_index > 0 and self.have_last and self.history_count > 0) {
            try self.correct(step_index);
        } else {
            @memcpy(self.work, sample);
        }

        var up: usize = self.config.solver_order;
        if (self.config.lower_order_final) up = @min(up, self.timesteps.len - step_index);
        const order = @min(up, self.lower_order_nums + 1);

        try self.predict(step_index, order, out);

        self.pushHistory();
        self.this_order = order;
        @memcpy(self.last_sample, self.work);
        self.have_last = true;
        if (self.lower_order_nums < self.config.solver_order) self.lower_order_nums += 1;
        self.step_index += 1;
    }

    fn ensureBuffers(self: *UniPCMultistepScheduler, a: std.mem.Allocator, len: usize) !void {
        const order: usize = self.config.solver_order;
        if (self.sample_len == len and self.history_storage.len == order * len and (len == 0 or self.last_sample.len == len)) return;
        if (self.step_index != 0) return error.LengthMismatch;
        self.freeBuffers(a);
        const storage = try a.alloc(f32, order * len);
        errdefer a.free(storage);
        const last = try a.alloc(f32, len);
        errdefer a.free(last);
        const work = try a.alloc(f32, len);
        errdefer a.free(work);
        const x0 = try a.alloc(f32, len);
        errdefer a.free(x0);
        self.history_storage = storage;
        self.last_sample = last;
        self.work = work;
        self.x0 = x0;
        self.sample_len = len;
    }

    fn historySlot(self: *UniPCMultistepScheduler, index: usize) []f32 {
        return self.history_storage[index * self.sample_len ..][0..self.sample_len];
    }

    fn pushHistory(self: *UniPCMultistepScheduler) void {
        const order: usize = self.config.solver_order;
        var i: usize = 0;
        while (i + 1 < order) : (i += 1) @memcpy(self.historySlot(i), self.historySlot(i + 1));
        @memcpy(self.historySlot(order - 1), self.x0);
        if (self.history_count < order) self.history_count += 1;
    }

    /// log(1 - sigma) - log(sigma), through the musl log1p port so the result does not vary with the host libm.
    fn lambda(sigma: f32) f32 {
        return std.math.log1p(-sigma) - std.math.log1p(sigma - 1.0);
    }

    const Phi = struct { h_phi_1: f32, b_h: f32 };

    // expm1 is Zig's musl port: the reference fixtures stay put across host libms.
    fn phiCoefficients(hh: f32, solver: SolverType, order: usize, b: *[3]f32) Phi {
        const h_phi_1 = std.math.expm1(hh);
        const b_h: f32 = switch (solver) {
            .bh1 => hh,
            .bh2 => std.math.expm1(hh),
        };
        var h_phi_k = h_phi_1 / hh - 1.0;
        var factorial: f32 = 1.0;
        var i: usize = 1;
        while (i <= order) : (i += 1) {
            b[i - 1] = h_phi_k * factorial / b_h;
            factorial *= @as(f32, @floatFromInt(i + 1));
            h_phi_k = h_phi_k / hh - 1.0 / factorial;
        }
        return .{ .h_phi_1 = h_phi_1, .b_h = b_h };
    }

    /// Gaussian elimination with the same partial pivoting as the reference, in FP32.
    fn solveLinear(comptime n: usize, matrix: [n][n]f32, rhs: [n]f32) [n]f32 {
        var m = matrix;
        var b = rhs;
        var col: usize = 0;
        while (col < n) : (col += 1) {
            var pivot = col;
            var r = col + 1;
            while (r < n) : (r += 1) {
                if (@abs(m[r][col]) > @abs(m[pivot][col])) pivot = r;
            }
            if (pivot != col) {
                const row = m[col];
                m[col] = m[pivot];
                m[pivot] = row;
                const value = b[col];
                b[col] = b[pivot];
                b[pivot] = value;
            }
            const d = m[col][col];
            r = col + 1;
            while (r < n) : (r += 1) {
                const factor = m[r][col] / d;
                var c = col;
                while (c < n) : (c += 1) m[r][c] -= factor * m[col][c];
                b[r] -= factor * b[col];
            }
        }
        var x: [n]f32 = undefined;
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            var acc = b[i];
            var c = i + 1;
            while (c < n) : (c += 1) acc -= m[i][c] * x[c];
            x[i] = acc / m[i][i];
        }
        return x;
    }

    fn correct(self: *UniPCMultistepScheduler, k: usize) Error!void {
        const order = self.this_order;
        const sigma_t = self.sigmas[k];
        const sigma_s0 = self.sigmas[k - 1];
        if (!std.math.isFinite(sigma_t) or !std.math.isFinite(sigma_s0)) return error.NonFiniteInput;
        const alpha_t = 1.0 - sigma_t;
        const lambda_s0 = lambda(sigma_s0);
        const h = lambda(sigma_t) - lambda_s0;
        if (!std.math.isFinite(h) or h == 0) return error.DegenerateSchedule;
        const hh = -h;
        var b: [3]f32 = undefined;
        const phi = phiCoefficients(hh, self.config.solver_type, order, &b);

        const ring: usize = self.config.solver_order;
        const m0 = self.historySlot(ring - 1);
        var rk: [2]f32 = undefined;
        const old = order - 1;
        var i: usize = 1;
        while (i < order) : (i += 1) {
            const si = k - (i + 1);
            const lambda_si = lambda(self.sigmas[si]);
            rk[i - 1] = (lambda_si - lambda_s0) / h;
        }

        var rhos: [3]f32 = undefined;
        if (order == 1) {
            rhos[0] = 0.5;
        } else {
            var rks: [3]f32 = undefined;
            var j: usize = 0;
            while (j < old) : (j += 1) rks[j] = rk[j];
            rks[old] = 1.0;
            if (order == 2) {
                const solved = solveLinear(2, .{ .{ 1.0, 1.0 }, .{ rks[0], rks[1] } }, .{ b[0], b[1] });
                rhos[0] = solved[0];
                rhos[1] = solved[1];
            } else {
                const solved = solveLinear(3, .{
                    .{ 1.0, 1.0, 1.0 },
                    .{ rks[0], rks[1], rks[2] },
                    .{ rks[0] * rks[0], rks[1] * rks[1], rks[2] * rks[2] },
                }, .{ b[0], b[1], b[2] });
                rhos[0] = solved[0];
                rhos[1] = solved[1];
                rhos[2] = solved[2];
            }
        }

        for (self.work, self.last_sample, 0..) |*w, x, idx| {
            var value = (sigma_t / sigma_s0) * x - (alpha_t * phi.h_phi_1) * m0[idx];
            var corr: f32 = 0;
            var j: usize = 0;
            while (j < old) : (j += 1) {
                const mi = self.historySlot(ring - 1 - (j + 1));
                corr += rhos[j] * ((mi[idx] - m0[idx]) / rk[j]);
            }
            corr += rhos[old] * (self.x0[idx] - m0[idx]);
            value -= (alpha_t * phi.b_h) * corr;
            if (!std.math.isFinite(value)) return error.NonFiniteOutput;
            w.* = value;
        }
    }

    fn predict(self: *UniPCMultistepScheduler, k: usize, order: usize, out: []f32) Error!void {
        const ring: usize = self.config.solver_order;
        if (order < 1 or order > ring or order > self.history_count + 1) return error.DegenerateSchedule;
        const sigma_t = self.sigmas[k + 1];
        const sigma_s0 = self.sigmas[k];
        // The final sigma is 0: lambda_t is +inf, and the exact limit of the update is the x0 prediction.
        if (sigma_t == 0) {
            for (self.x0) |v| if (!std.math.isFinite(v)) return error.NonFiniteOutput;
            @memcpy(out, self.x0);
            return;
        }
        if (!std.math.isFinite(sigma_t) or !(sigma_t > 0) or !(sigma_s0 > 0) or !(sigma_t < sigma_s0)) return error.DegenerateSchedule;
        const alpha_t = 1.0 - sigma_t;
        const lambda_s0 = lambda(sigma_s0);
        const h = lambda(sigma_t) - lambda_s0;
        if (!std.math.isFinite(h) or h == 0) return error.DegenerateSchedule;
        const hh = -h;
        var b: [3]f32 = undefined;
        const phi = phiCoefficients(hh, self.config.solver_type, order, &b);

        var rk: [2]f32 = undefined;
        const old = order - 1;
        var i: usize = 1;
        while (i < order) : (i += 1) {
            const si = k - i;
            const lambda_si = lambda(self.sigmas[si]);
            rk[i - 1] = (lambda_si - lambda_s0) / h;
        }

        var rhos: [3]f32 = undefined;
        if (order == 2) {
            rhos[0] = 0.5;
        } else if (order > 2) {
            var rks: [3]f32 = undefined;
            var j: usize = 0;
            while (j < old) : (j += 1) rks[j] = rk[j];
            rks[old] = 1.0;
            const solved = solveLinear(2, .{ .{ 1.0, 1.0 }, .{ rks[0], rks[1] } }, .{ b[0], b[1] });
            j = 0;
            while (j < old) : (j += 1) rhos[j] = solved[j];
        }

        // The new x0 is not in the ring yet: it is the newest output, and the ring still holds the older ones.
        const m0 = self.x0;
        for (out, self.work, 0..) |*o, x, idx| {
            var value = (sigma_t / sigma_s0) * x - (alpha_t * phi.h_phi_1) * m0[idx];
            if (order > 1) {
                var pred: f32 = 0;
                var j: usize = 0;
                while (j < old) : (j += 1) {
                    const mi = self.historySlot(ring - (j + 1));
                    pred += rhos[j] * ((mi[idx] - m0[idx]) / rk[j]);
                }
                value -= (alpha_t * phi.b_h) * pred;
            }
            if (!std.math.isFinite(value)) return error.NonFiniteOutput;
            o.* = value;
        }
    }
};
