const std = @import("std");
const Allocator = std.mem.Allocator;

pub const State = enum { awake_vram, sleeping_ram, cold_nvme };

pub const ModelSpec = struct {
    model_id: u64,
    weight_revision_sha: [32]u8,
    vram_bytes: u64,
    ram_bytes: u64,
    reload_cost_ms: u32,
    pinned: bool = false,
};

pub const Model = struct {
    model_id: u64,
    weight_revision_sha: [32]u8,
    vram_bytes: u64,
    ram_bytes: u64,
    reload_cost_ms: u32,
    active_requests: u32 = 0,
    pinned: bool,
    state: State = .cold_nvme,
    last_used_tick: u64 = 0,
};

pub const Action = union(enum) {
    sleep: u64,
    // Eviction drops a RAM or VRAM copy to verified existing NVMe backing without allocating host staging.
    evict_ram: u64,
    wake: u64,
    load_cold: u64,
};

pub const Usage = struct { vram_bytes: u64 = 0, ram_bytes: u64 = 0 };

pub const Error = Allocator.Error || error{
    InvalidModel,
    DuplicateModelId,
    UnknownModelId,
    RevisionMismatch,
    InsufficientVramWithActiveRequests,
    ModelNotAwake,
    RequestUnderflow,
    RequestOverflow,
    TickRegression,
    GenerationOverflow,
    StalePlan,
};

// Plans own their slices; deinit is required even after commit or abandonment.
pub const TransitionPlan = struct {
    actions: []const Action,
    _allocator: Allocator,
    _owner: *const Pool,
    _generation: u64,
    _models: []const Model,
    _usage: Usage,
    _tick: u64,

    pub fn deinit(self: *TransitionPlan) void {
        self._allocator.free(self.actions);
        self._allocator.free(self._models);
        self.* = undefined;
    }
};

// Callers serialize planning, backend transfers, commit and request lifetimes; this module owns only metadata.
pub const Pool = struct {
    allocator: Allocator,
    vram_budget_bytes: u64,
    ram_budget_bytes: u64,
    models: std.ArrayList(Model) = .empty,
    usage: Usage = .{},
    last_tick: u64 = 0,
    generation: u64 = 0,

    pub fn init(allocator: Allocator, vram_budget_bytes: u64, ram_budget_bytes: u64) Pool {
        return .{ .allocator = allocator, .vram_budget_bytes = vram_budget_bytes, .ram_budget_bytes = ram_budget_bytes };
    }

    pub fn deinit(self: *Pool) void {
        self.models.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn registerModel(self: *Pool, spec: ModelSpec) Error!void {
        if (spec.model_id == 0 or spec.vram_bytes == 0 or spec.ram_bytes == 0 or spec.reload_cost_ms == 0)
            return error.InvalidModel;
        if (find(self.models.items, spec.model_id) != null) return error.DuplicateModelId;
        try self.canAdvance();
        try self.models.append(self.allocator, .{
            .model_id = spec.model_id,
            .weight_revision_sha = spec.weight_revision_sha,
            .vram_bytes = spec.vram_bytes,
            .ram_bytes = spec.ram_bytes,
            .reload_cost_ms = spec.reload_cost_ms,
            .pinned = spec.pinned,
        });
        self.generation += 1;
    }

    pub fn getModel(self: *const Pool, model_id: u64) Error!Model {
        return self.models.items[try self.index(model_id)];
    }

    pub fn setPinned(self: *Pool, model_id: u64, pinned: bool) Error!void {
        const i = try self.index(model_id);
        if (self.models.items[i].pinned == pinned) return;
        try self.canAdvance();
        self.models.items[i].pinned = pinned;
        self.generation += 1;
    }

    pub fn acquireRequest(self: *Pool, model_id: u64) Error!void {
        const i = try self.index(model_id);
        const model = &self.models.items[i];
        if (model.state != .awake_vram) return error.ModelNotAwake;
        if (model.active_requests == std.math.maxInt(u32)) return error.RequestOverflow;
        try self.canAdvance();
        model.active_requests += 1;
        self.generation += 1;
    }

    pub fn releaseRequest(self: *Pool, model_id: u64) Error!void {
        const i = try self.index(model_id);
        const model = &self.models.items[i];
        if (model.state != .awake_vram) return error.ModelNotAwake;
        if (model.active_requests == 0) return error.RequestUnderflow;
        try self.canAdvance();
        model.active_requests -= 1;
        self.generation += 1;
    }

    // The caller supplies SHA-256 identities of verified weights; all 256 bits must match before planning.
    pub fn ensureAwake(self: *const Pool, model_id: u64, expected_revision_sha: [32]u8, tick: u64) Error!TransitionPlan {
        const target_i = try self.index(model_id);
        const target = self.models.items[target_i];
        if (!std.crypto.timing_safe.eql([32]u8, target.weight_revision_sha, expected_revision_sha))
            return error.RevisionMismatch;
        if (tick < self.last_tick) return error.TickRegression;
        try self.canAdvance();
        if (target.state != .awake_vram and !self.canFit(target))
            return error.InsufficientVramWithActiveRequests;
        const models = try self.allocator.dupe(Model, self.models.items);
        errdefer self.allocator.free(models);
        var actions: std.ArrayList(Action) = .empty;
        defer actions.deinit(self.allocator);
        var usage = self.usage;
        if (target.state != .awake_vram) {
            while (target.vram_bytes > self.vram_budget_bytes - usage.vram_bytes) {
                const victim_i = awakeVictim(models, target_i, tick).?;
                const victim = &models[victim_i];
                if (canStage(models, target_i, victim.ram_bytes, self.ram_budget_bytes, usage.ram_bytes)) {
                    while (victim.ram_bytes > self.ram_budget_bytes - usage.ram_bytes) {
                        const old_i = sleepingVictim(models, target_i).?;
                        try actions.append(self.allocator, .{ .evict_ram = models[old_i].model_id });
                        usage.ram_bytes -= models[old_i].ram_bytes;
                        models[old_i].state = .cold_nvme;
                    }
                    try actions.append(self.allocator, .{ .sleep = victim.model_id });
                    usage.ram_bytes += victim.ram_bytes;
                    victim.state = .sleeping_ram;
                } else {
                    // Drop VRAM to existing NVMe backing directly when RAM cannot stage a retained copy.
                    try actions.append(self.allocator, .{ .evict_ram = victim.model_id });
                    victim.state = .cold_nvme;
                }
                usage.vram_bytes -= victim.vram_bytes;
            }
            if (target.state == .sleeping_ram) {
                try actions.append(self.allocator, .{ .wake = model_id });
                usage.ram_bytes -= target.ram_bytes;
            } else {
                try actions.append(self.allocator, .{ .load_cold = model_id });
            }
            usage.vram_bytes += target.vram_bytes;
            models[target_i].state = .awake_vram;
        }
        models[target_i].last_used_tick = tick;
        return .{
            .actions = try actions.toOwnedSlice(self.allocator),
            ._allocator = self.allocator,
            ._owner = self,
            ._generation = self.generation,
            ._models = models,
            ._usage = usage,
            ._tick = tick,
        };
    }

    // Commit only after successful transfers, keeping the pool at a stable address until the plan is released.
    pub fn commit(self: *Pool, plan: *const TransitionPlan) Error!void {
        if (plan._owner != self or plan._generation != self.generation) return error.StalePlan;
        try self.canAdvance();
        @memcpy(self.models.items, plan._models);
        self.usage = plan._usage;
        self.last_tick = plan._tick;
        self.generation += 1;
    }

    fn index(self: *const Pool, model_id: u64) Error!usize {
        return find(self.models.items, model_id) orelse error.UnknownModelId;
    }

    fn canAdvance(self: *const Pool) Error!void {
        if (self.generation == std.math.maxInt(u64)) return error.GenerationOverflow;
    }

    fn canFit(self: *const Pool, target: Model) bool {
        var available = self.vram_budget_bytes - self.usage.vram_bytes;
        for (self.models.items) |model| {
            if (model.state == .awake_vram and !protected(model)) available += model.vram_bytes;
        }
        return target.vram_bytes <= available;
    }
};

fn find(models: []const Model, id: u64) ?usize {
    for (models, 0..) |model, i| if (model.model_id == id) return i;
    return null;
}

fn protected(model: Model) bool {
    return model.pinned or model.active_requests != 0;
}

// Maximize age / reload cost by exact integer cross-products, then choose the lowest model id.
fn awakeVictim(models: []const Model, target_i: usize, tick: u64) ?usize {
    var best: ?usize = null;
    for (models, 0..) |model, i| {
        if (i == target_i or model.state != .awake_vram or protected(model)) continue;
        if (best) |j| {
            const old = models[j];
            const left = @as(u128, tick - model.last_used_tick) * old.reload_cost_ms;
            const right = @as(u128, tick - old.last_used_tick) * model.reload_cost_ms;
            if (left < right or (left == right and model.model_id > old.model_id)) continue;
        }
        best = i;
    }
    return best;
}

fn sleepingVictim(models: []const Model, target_i: usize) ?usize {
    var best: ?usize = null;
    for (models, 0..) |model, i| {
        if (i == target_i or model.state != .sleeping_ram or protected(model)) continue;
        if (best) |j| {
            const old = models[j];
            if (model.last_used_tick > old.last_used_tick or
                (model.last_used_tick == old.last_used_tick and model.model_id > old.model_id)) continue;
        }
        best = i;
    }
    return best;
}

fn canStage(models: []const Model, target_i: usize, bytes: u64, budget: u64, used: u64) bool {
    var available = budget - used;
    for (models, 0..) |model, i| {
        if (i != target_i and model.state == .sleeping_ram and !protected(model)) available += model.ram_bytes;
    }
    return bytes <= available;
}
