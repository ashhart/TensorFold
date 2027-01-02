//! Admission uses allocator-owned memory and the family's KV price, before creating a lane job.
const api = @import("engine_api.zig");
const mg = @import("mem_governor");
const kv = @import("kv_ledger.zig");

pub fn telemetry(memory: api.Memory, budget: u64) mg.MemoryTelemetry {
    return .{
        .total_budget_bytes = if (memory.limit) |limit| @min(budget, limit) else budget,
        .active_kv_bytes = memory.active,
        .prefix_cache_bytes = memory.cache,
        .other_reserved_bytes = memory.pinned,
    };
}

/// Submission preflight: no lease is held yet, so a standing stream's bytes paid at load are not charged again.
pub fn check(engine: api.Engine, request: *const api.Request, budget: u64) api.SubmitError!void {
    const fresh: ?kv.Ledger = if (engine.info().ledger) |p| .{ .total = p.total, .standing = p.standing } else null;
    return checkHeld(engine, request, budget, if (fresh) |*l| l else null);
}

/// A bound lease keeps its original standing credit; its existing bytes are already in `ledger.promised`.
pub fn checkGrowthHeld(engine: api.Engine, budget: u64, ledger: *const kv.Ledger, lease: kv.Lease, bytes: u64) api.SubmitError!void {
    const priced = if (lease.bound) bytes -| ledger.standing.each else bytes;
    const increase = priced -| lease.bytes;
    if (increase == 0) return;
    const memory = engine.memory(false) orelse return error.MemoryPressure;
    var governor = mg.Governor.init(.active(budget)) catch unreachable;
    const now = telemetry(memory, budget).withAdditionalBytes(ledger.promised);
    if (!governor.checkAdmissionWithTelemetry(.{ .estimated_bytes = increase }, now).isAdmitted())
        return error.MemoryPressure;
}

/// Other admitted jobs' leases count as used until they end; `ledger` is the host's, read under its lock.
pub fn checkHeld(engine: api.Engine, request: *const api.Request, budget: u64, ledger: ?*const kv.Ledger) api.SubmitError!void {
    const info = engine.info();
    if (request.max_tokens == 0 and !request.promptOnly() and !info.warm_turns) return error.MemoryPressure;
    const memory = engine.memory(false) orelse return error.MemoryPressure;
    const estimated = if (info.ledger) |price| blk: {
        const bytes = price.cost(price.ctx, @intCast(request.prompt.len), request.max_tokens);
        break :blk if (ledger) |l| l.price(bytes) else bytes;
    } else if (info.admit != null)
        // A paged pool is already allocated and counted by the allocator; its own page gate still runs.
        @as(u64, 0)
    else
        return error.MemoryPressure;
    const promised = if (ledger) |l| l.promised else 0;
    var governor = mg.Governor.init(.active(budget)) catch unreachable;
    const now = telemetry(memory, budget).withAdditionalBytes(promised);
    if (!governor.checkAdmissionWithTelemetry(.{ .estimated_bytes = estimated }, now).isAdmitted())
        return error.MemoryPressure;
}
