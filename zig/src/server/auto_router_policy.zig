//! Zero-config multi-model auto-routing and LRU hot-swap admission policy.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Capability or modality intent used to route requests when no explicit model name matches.
pub const Capability = enum { fast, coding, vision, voice, image, embeddings };

/// Bitset of capabilities advertised by a model or required by a request.
pub const CapabilitySet = std.EnumSet(Capability);

/// Slot residency lifecycle aligned with router pool semantics.
pub const SlotState = enum { unloaded, loading, ready, evicting };

/// How a request resolved to a model slot.
pub const MatchKind = enum { exact_id, alias, capability_intent, auto_default };

/// Unified memory ceiling and optional loaded-slot limit for one router pool.
pub const PoolConfig = struct { usable_mem_bytes: u64, safety_margin_bytes: u64 = 0, max_loaded: u32 = 0 };

/// Registration input describing one local model in the pool.
pub const ModelSpec = struct {
    id: []const u8,
    aliases: []const []const u8 = &.{},
    capabilities: CapabilitySet = .empty,
    priority: i32 = 0,
    resident_bytes: u64,
    pinned: bool = false,
};

/// Read-only snapshot of one configured model slot.
pub const ModelSlot = struct {
    id: []const u8,
    aliases: []const []const u8,
    capabilities: CapabilitySet,
    priority: i32,
    resident_bytes: u64,
    pinned: bool,
    state: SlotState = .unloaded,
    in_flight_streams: u32 = 0,
    last_used_ms: u64 = 0,
};

/// Incoming routing request carrying an optional model string and/or capability intent.
pub const RouteRequest = struct {
    model: []const u8 = "",
    capability: ?Capability = null,
    required_capabilities: CapabilitySet = .empty,
    now_ms: u64 = 0,
};

/// Resolution output identifying a target slot before admission planning.
pub const ResolvedTarget = struct { slot: usize, match_kind: MatchKind, resolved_capability: ?Capability = null };

/// Why a model cannot load immediately even though it could fit once work drains.
pub const BusyReason = enum { target_transitioning, active_streams_hold_memory, active_streams_hold_slots };

/// Why a model cannot fit even if every non-pinned, idle model were evicted.
pub const InsufficientReason = enum { model_exceeds_ceiling, pinned_exceeds_ceiling, pinned_fills_slots };

/// Deterministic admission and hot-swap eviction plan produced by planRoute.
pub const Decision = union(enum) {
    use_resident: struct { slot: usize, match_kind: MatchKind },
    load_cold: struct {
        slot: usize,
        match_kind: MatchKind,
        evict_slots: []usize,
        freed_bytes: u64,
        projected_resident_bytes: u64,
    },
    busy_wait: struct {
        slot: usize,
        match_kind: MatchKind,
        reason: BusyReason,
        blocked_streams: u32,
        held_bytes: u64,
        required_bytes: u64,
    },
    insufficient_memory: struct {
        slot: usize,
        match_kind: MatchKind,
        reason: InsufficientReason,
        required_bytes: u64,
        usable_mem_bytes: u64,
        pinned_bytes: u64,
    },
    no_matching_model: struct { requested: []const u8, capability: ?Capability },

    /// Releases any allocated eviction slice held by a load_cold decision.
    pub fn deinit(self: *Decision, allocator: Allocator) void {
        switch (self.*) {
            .load_cold => |*plan| {
                if (plan.evict_slots.len > 0) allocator.free(plan.evict_slots);
                plan.evict_slots = &.{};
            },
            else => {},
        }
    }
};

/// Overflow-safe byte and stream totals across the pool.
pub const MemoryAccounting = struct {
    usable_mem_bytes: u64,
    safety_margin_bytes: u64,
    resident_bytes: u64,
    pinned_bytes: u64,
    active_stream_bytes: u64,
    evictable_bytes: u64,
    free_bytes: u64,
    loaded_count: u32,
    in_flight_total: u32,
};

pub const Error = error{
    OutOfMemory,
    EmptyModelId,
    DuplicateModelName,
    InvalidSlot,
    SlotNotReady,
    SlotBusy,
    SlotPinned,
    InvalidTransition,
    StreamUnderflow,
    StreamOverflow,
    InsufficientMemory,
};

/// Checked u64 addition returning null on overflow.
pub fn checkedAdd(a: u64, b: u64) ?u64 {
    return std.math.add(u64, a, b) catch null;
}

/// Saturating u64 addition clamped at maxInt(u64).
pub fn satAdd(a: u64, b: u64) u64 {
    return a +| b;
}

/// Saturating u64 subtraction clamped at 0.
pub fn satSub(a: u64, b: u64) u64 {
    return a -| b;
}

/// Parses a capability intent token with optional "auto:" or "auto/" prefix.
pub fn parseCapability(raw: []const u8) ?Capability {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    if (s.len > 5 and std.ascii.eqlIgnoreCase(s[0..4], "auto") and (s[4] == ':' or s[4] == '/')) s = s[5..];
    if (std.ascii.eqlIgnoreCase(s, "fast")) return .fast;
    if (std.ascii.eqlIgnoreCase(s, "coding")) return .coding;
    if (std.ascii.eqlIgnoreCase(s, "vision")) return .vision;
    if (std.ascii.eqlIgnoreCase(s, "voice")) return .voice;
    if (std.ascii.eqlIgnoreCase(s, "image")) return .image;
    if (std.ascii.eqlIgnoreCase(s, "embeddings")) return .embeddings;
    return null;
}

const OwnedSlot = struct {
    id: []u8,
    aliases: [][]u8,
    capabilities: CapabilitySet,
    priority: i32,
    resident_bytes: u64,
    pinned: bool,
    state: SlotState = .unloaded,
    in_flight_streams: u32 = 0,
    last_used_ms: u64 = 0,

    fn deinit(self: *OwnedSlot, allocator: Allocator) void {
        allocator.free(self.id);
        for (self.aliases) |alias| allocator.free(alias);
        if (self.aliases.len > 0) allocator.free(self.aliases);
    }

    fn view(self: *const OwnedSlot) ModelSlot {
        return .{
            .id = self.id,
            .aliases = self.aliases,
            .capabilities = self.capabilities,
            .priority = self.priority,
            .resident_bytes = self.resident_bytes,
            .pinned = self.pinned,
            .state = self.state,
            .in_flight_streams = self.in_flight_streams,
            .last_used_ms = self.last_used_ms,
        };
    }

    fn isLoaded(self: *const OwnedSlot) bool {
        return self.state != .unloaded;
    }

    fn isEvictable(self: *const OwnedSlot) bool {
        return self.state == .ready and !self.pinned and self.in_flight_streams == 0;
    }
};

const Victim = struct { slot: usize, last_used_ms: u64, resident_bytes: u64 };

fn victimLess(_: void, a: Victim, b: Victim) bool {
    return if (a.last_used_ms != b.last_used_ms) a.last_used_ms < b.last_used_ms else a.slot < b.slot;
}

const CheckedSum = struct {
    bytes: u64 = 0,
    overflow: bool = false,

    fn add(self: *CheckedSum, value: u64) void {
        if (self.overflow) return;
        if (checkedAdd(self.bytes, value)) |sum| self.bytes = sum else self.overflow = true;
    }

    fn plus(self: CheckedSum, value: u64) ?u64 {
        if (self.overflow) return null;
        return checkedAdd(self.bytes, value);
    }
};

/// Multi-model auto-routing and LRU hot-swap planner bounded by one unified memory ceiling.
pub const AutoRouterPolicy = struct {
    allocator: Allocator,
    config: PoolConfig,
    slots: std.ArrayList(OwnedSlot) = .empty,

    /// Initializes an empty router policy with the given memory and slot ceiling.
    pub fn init(allocator: Allocator, config: PoolConfig) AutoRouterPolicy {
        return .{ .allocator = allocator, .config = config };
    }

    /// Releases all owned model metadata and slot storage.
    pub fn deinit(self: *AutoRouterPolicy) void {
        for (self.slots.items) |*s| s.deinit(self.allocator);
        self.slots.deinit(self.allocator);
    }

    /// Registers a model after verifying its id and aliases are non-empty and unique.
    pub fn registerModel(self: *AutoRouterPolicy, spec: ModelSpec) Error!usize {
        if (spec.id.len == 0) return error.EmptyModelId;
        if (self.hasName(spec.id)) return error.DuplicateModelName;
        for (spec.aliases, 0..) |alias, i| {
            if (alias.len == 0) return error.EmptyModelId;
            if (std.mem.eql(u8, alias, spec.id) or self.hasName(alias)) return error.DuplicateModelName;
            for (spec.aliases[0..i]) |prev| if (std.mem.eql(u8, prev, alias)) return error.DuplicateModelName;
        }
        const id_copy = try self.allocator.dupe(u8, spec.id);
        errdefer self.allocator.free(id_copy);
        var aliases_copy: [][]u8 = &.{};
        var copied: usize = 0;
        if (spec.aliases.len > 0) aliases_copy = try self.allocator.alloc([]u8, spec.aliases.len);
        errdefer {
            for (aliases_copy[0..copied]) |item| self.allocator.free(item);
            if (aliases_copy.len > 0) self.allocator.free(aliases_copy);
        }
        for (spec.aliases) |alias| {
            aliases_copy[copied] = try self.allocator.dupe(u8, alias);
            copied += 1;
        }
        try self.slots.append(self.allocator, .{
            .id = id_copy,
            .aliases = aliases_copy,
            .capabilities = spec.capabilities,
            .priority = spec.priority,
            .resident_bytes = spec.resident_bytes,
            .pinned = spec.pinned,
        });
        return self.slots.items.len - 1;
    }

    /// Number of registered model slots.
    pub fn slotCount(self: *const AutoRouterPolicy) usize {
        return self.slots.items.len;
    }

    /// Returns a read-only view of slot `index`, or null when out of bounds.
    pub fn slot(self: *const AutoRouterPolicy, index: usize) ?ModelSlot {
        return if (index < self.slots.items.len) self.slots.items[index].view() else null;
    }

    /// Pins or unpins a slot; refuses pinning once eviction is already in flight.
    pub fn setPinned(self: *AutoRouterPolicy, index: usize, pinned: bool) Error!void {
        const s = try self.slotMut(index);
        if (pinned and s.state == .evicting) return error.InvalidTransition;
        s.pinned = pinned;
    }

    /// Transitions an unloaded slot into loading after enforcing ceiling and slot limits.
    pub fn markLoading(self: *AutoRouterPolicy, index: usize) Error!void {
        const s = try self.slotMut(index);
        if (s.state != .unloaded) return error.InvalidTransition;
        if (!self.canLoadNow(index)) return error.InsufficientMemory;
        s.state = .loading;
    }

    /// Transitions a loading (or unloaded, if within ceiling) slot into ready.
    pub fn markReady(self: *AutoRouterPolicy, index: usize, now_ms: u64) Error!void {
        const s = try self.slotMut(index);
        switch (s.state) {
            .loading => {},
            .unloaded => if (!self.canLoadNow(index)) return error.InsufficientMemory,
            else => return error.InvalidTransition,
        }
        s.state = .ready;
        s.last_used_ms = @max(s.last_used_ms, now_ms);
    }

    /// Begins evicting a ready, unpinned, idle slot; refuses active streams or pinned models.
    pub fn markEvicting(self: *AutoRouterPolicy, index: usize) Error!void {
        const s = try self.slotMut(index);
        if (s.in_flight_streams > 0) return error.SlotBusy;
        if (s.pinned) return error.SlotPinned;
        if (s.state != .ready) return error.InvalidTransition;
        s.state = .evicting;
    }

    /// Completes unload of a non-busy slot, releasing its resident memory reservation.
    pub fn markUnloaded(self: *AutoRouterPolicy, index: usize) Error!void {
        const s = try self.slotMut(index);
        if (s.in_flight_streams > 0) return error.SlotBusy;
        if (s.pinned and s.state != .loading) return error.SlotPinned;
        if (s.state == .unloaded) return error.InvalidTransition;
        s.state = .unloaded;
    }

    /// Acquires an active stream lease on a ready slot and updates its LRU timestamp.
    pub fn acquireStream(self: *AutoRouterPolicy, index: usize, now_ms: u64) Error!void {
        const s = try self.slotMut(index);
        if (s.state != .ready) return error.SlotNotReady;
        s.in_flight_streams = std.math.add(u32, s.in_flight_streams, 1) catch return error.StreamOverflow;
        s.last_used_ms = @max(s.last_used_ms, now_ms);
    }

    /// Releases an active stream lease on a slot and updates its LRU timestamp.
    pub fn releaseStream(self: *AutoRouterPolicy, index: usize, now_ms: u64) Error!void {
        const s = try self.slotMut(index);
        if (s.in_flight_streams == 0) return error.StreamUnderflow;
        s.in_flight_streams -= 1;
        s.last_used_ms = @max(s.last_used_ms, now_ms);
    }

    /// Resolves a request by exact id, alias, capability intent, or auto-default.
    pub fn resolveTarget(self: *const AutoRouterPolicy, req: RouteRequest) ?ResolvedTarget {
        const name = std.mem.trim(u8, req.model, " \t\r\n");
        if (name.len > 0) {
            for (self.slots.items, 0..) |*s, i| if (std.mem.eql(u8, s.id, name)) return .{ .slot = i, .match_kind = .exact_id };
            for (self.slots.items, 0..) |*s, i| {
                for (s.aliases) |alias| if (std.mem.eql(u8, alias, name)) return .{ .slot = i, .match_kind = .alias };
            }
        }
        const parsed_cap = parseCapability(name);
        const is_auto = name.len == 0 or std.ascii.eqlIgnoreCase(name, "auto");
        if (!is_auto and parsed_cap == null) return null;

        var required = req.required_capabilities;
        if (parsed_cap) |c| required.insert(c);
        if (req.capability) |c| required.insert(c);
        const primary_cap = parsed_cap orelse req.capability;
        const kind: MatchKind = if (required.count() > 0) .capability_intent else .auto_default;
        const best = self.selectBestCandidate(required, primary_cap) orelse return null;
        return .{ .slot = best, .match_kind = kind, .resolved_capability = primary_cap };
    }

    /// Computes a deterministic routing and minimal LRU eviction plan without mutating state.
    pub fn planRoute(self: *const AutoRouterPolicy, allocator: Allocator, req: RouteRequest) Error!Decision {
        const res = self.resolveTarget(req) orelse return .{ .no_matching_model = .{ .requested = req.model, .capability = req.capability } };
        const target_idx = res.slot;
        const target = &self.slots.items[target_idx];
        const acc = self.accounting();

        if (target.state == .ready) return .{ .use_resident = .{ .slot = target_idx, .match_kind = res.match_kind } };
        const target_need = checkedAdd(target.resident_bytes, self.config.safety_margin_bytes);
        if (target.state == .loading or target.state == .evicting) {
            return makeBusy(res, .target_transitioning, target.in_flight_streams, acc.resident_bytes, target_need orelse std.math.maxInt(u64));
        }
        if (target_need == null or target_need.? > self.config.usable_mem_bytes) {
            return makeInsufficient(res, .model_exceeds_ceiling, target_need orelse std.math.maxInt(u64), self.config.usable_mem_bytes, acc.pinned_bytes);
        }
        const need = target_need.?;

        var pinned: CheckedSum = .{};
        var anchored: CheckedSum = .{};
        var held: CheckedSum = .{};
        var pinned_count: u32 = 0;
        var loaded_count: u32 = 0;
        var active_streams: u32 = 0;
        for (self.slots.items, 0..) |*s, i| {
            if (i == target_idx or !s.isLoaded()) continue;
            loaded_count += 1;
            active_streams = active_streams +| s.in_flight_streams;
            held.add(s.resident_bytes);
            if (s.pinned) {
                pinned_count += 1;
                pinned.add(s.resident_bytes);
            }
            if (!s.isEvictable()) anchored.add(s.resident_bytes);
        }

        if (self.config.max_loaded > 0 and pinned_count >= self.config.max_loaded) {
            return makeInsufficient(res, .pinned_fills_slots, satAdd(pinned.bytes, need), self.config.usable_mem_bytes, pinned.bytes);
        }
        const pinned_total = pinned.plus(need);
        if (pinned_total == null or pinned_total.? > self.config.usable_mem_bytes) {
            return makeInsufficient(res, .pinned_exceeds_ceiling, satAdd(pinned.bytes, need), self.config.usable_mem_bytes, pinned.bytes);
        }

        const direct_count_ok = self.config.max_loaded == 0 or loaded_count < self.config.max_loaded;
        const direct_total = held.plus(need);
        if (direct_count_ok and direct_total != null and direct_total.? <= self.config.usable_mem_bytes) {
            return .{ .load_cold = .{ .slot = target_idx, .match_kind = res.match_kind, .evict_slots = &.{}, .freed_bytes = 0, .projected_resident_bytes = satAdd(held.bytes, target.resident_bytes) } };
        }

        var victims: std.ArrayList(Victim) = .empty;
        defer victims.deinit(allocator);
        for (self.slots.items, 0..) |*s, i| {
            if (i == target_idx or !s.isEvictable()) continue;
            try victims.append(allocator, .{ .slot = i, .last_used_ms = s.last_used_ms, .resident_bytes = s.resident_bytes });
        }
        std.mem.sort(Victim, victims.items, {}, victimLess);

        // Find minimal LRU prefix whose eviction satisfies both slot count and memory ceiling.
        var freed: u64 = 0;
        for (victims.items, 1..) |v, k| {
            freed = satAdd(freed, v.resident_bytes);
            const rem_count = loaded_count - @as(u32, @intCast(k));
            if (self.config.max_loaded > 0 and rem_count >= self.config.max_loaded) continue;
            const rem_held = sumAnchoredAndTail(anchored, victims.items[k..]) orelse continue;
            const total = checkedAdd(rem_held, need) orelse continue;
            if (total <= self.config.usable_mem_bytes) {
                const chosen = try allocator.alloc(usize, k);
                for (victims.items[0..k], 0..) |item, idx| chosen[idx] = item.slot;
                return .{ .load_cold = .{ .slot = target_idx, .match_kind = res.match_kind, .evict_slots = chosen, .freed_bytes = freed, .projected_resident_bytes = satAdd(rem_held, target.resident_bytes) } };
            }
        }

        // Active streams or transitioning slots block admission; refuse without evicting idle models.
        const anchored_total = anchored.plus(need);
        const reason: BusyReason = if (anchored_total == null or anchored_total.? > self.config.usable_mem_bytes)
            .active_streams_hold_memory
        else
            .active_streams_hold_slots;
        return makeBusy(res, reason, active_streams, acc.resident_bytes, need);
    }

    /// Re-verifies and applies a plan atomically: marks victims evicting, or loads cold directly.
    pub fn applyDecision(self: *AutoRouterPolicy, decision: *const Decision, now_ms: u64) Error!void {
        switch (decision.*) {
            .use_resident => |hit| {
                const s = try self.slotMut(hit.slot);
                if (s.state != .ready) return error.SlotNotReady;
                s.last_used_ms = @max(s.last_used_ms, now_ms);
            },
            .load_cold => |plan| {
                const target = try self.slotMut(plan.slot);
                if (target.state != .unloaded) return error.InvalidTransition;
                for (plan.evict_slots, 0..) |v, idx| {
                    if (v == plan.slot) return error.InvalidTransition;
                    for (plan.evict_slots[0..idx]) |prev| if (prev == v) return error.InvalidTransition;
                    const vs = try self.slotMut(v);
                    if (vs.in_flight_streams > 0) return error.SlotBusy;
                    if (vs.pinned) return error.SlotPinned;
                    if (vs.state != .ready) return error.InvalidTransition;
                }
                if (!self.canAdmitAfterEvicting(plan.slot, plan.evict_slots)) return error.InsufficientMemory;
                for (plan.evict_slots) |v| self.slots.items[v].state = .evicting;
                if (plan.evict_slots.len == 0) try self.markLoading(plan.slot);
            },
            else => return error.InvalidTransition,
        }
    }

    /// Computes overflow-safe memory and active-stream accounting across the pool.
    pub fn accounting(self: *const AutoRouterPolicy) MemoryAccounting {
        var resident: u64 = 0;
        var pinned: u64 = 0;
        var active: u64 = 0;
        var evictable: u64 = 0;
        var loaded_count: u32 = 0;
        var in_flight_total: u32 = 0;
        for (self.slots.items) |*s| {
            if (!s.isLoaded()) continue;
            loaded_count += 1;
            resident = satAdd(resident, s.resident_bytes);
            in_flight_total = in_flight_total +| s.in_flight_streams;
            if (s.pinned) pinned = satAdd(pinned, s.resident_bytes);
            if (s.in_flight_streams > 0) active = satAdd(active, s.resident_bytes);
            if (s.isEvictable()) evictable = satAdd(evictable, s.resident_bytes);
        }
        return .{
            .usable_mem_bytes = self.config.usable_mem_bytes,
            .safety_margin_bytes = self.config.safety_margin_bytes,
            .resident_bytes = resident,
            .pinned_bytes = pinned,
            .active_stream_bytes = active,
            .evictable_bytes = evictable,
            .free_bytes = satSub(self.config.usable_mem_bytes, satAdd(resident, self.config.safety_margin_bytes)),
            .loaded_count = loaded_count,
            .in_flight_total = in_flight_total,
        };
    }

    fn slotMut(self: *AutoRouterPolicy, index: usize) Error!*OwnedSlot {
        return if (index < self.slots.items.len) &self.slots.items[index] else error.InvalidSlot;
    }

    fn hasName(self: *const AutoRouterPolicy, name: []const u8) bool {
        for (self.slots.items) |*s| {
            if (std.mem.eql(u8, s.id, name)) return true;
            for (s.aliases) |alias| if (std.mem.eql(u8, alias, name)) return true;
        }
        return false;
    }

    fn fitsCeiling(self: *const AutoRouterPolicy, resident_bytes: u64) bool {
        const need = checkedAdd(resident_bytes, self.config.safety_margin_bytes) orelse return false;
        return need <= self.config.usable_mem_bytes;
    }

    fn canLoadNow(self: *const AutoRouterPolicy, index: usize) bool {
        return self.canAdmitAfterEvicting(index, &.{});
    }

    fn canAdmitAfterEvicting(self: *const AutoRouterPolicy, index: usize, evict_slots: []const usize) bool {
        const target = &self.slots.items[index];
        const need = checkedAdd(target.resident_bytes, self.config.safety_margin_bytes) orelse return false;
        var held: u64 = 0;
        var loaded: u32 = 0;
        for (self.slots.items, 0..) |*s, i| {
            if (i == index or !s.isLoaded() or std.mem.indexOfScalar(usize, evict_slots, i) != null) continue;
            loaded += 1;
            held = checkedAdd(held, s.resident_bytes) orelse return false;
        }
        if (self.config.max_loaded > 0 and loaded >= self.config.max_loaded) return false;
        const total = checkedAdd(held, need) orelse return false;
        return total <= self.config.usable_mem_bytes;
    }

    fn selectBestCandidate(self: *const AutoRouterPolicy, required: CapabilitySet, primary: ?Capability) ?usize {
        var best: ?usize = null;
        for (self.slots.items, 0..) |*s, i| {
            if (!required.subsetOf(s.capabilities)) continue;
            if (best == null or self.betterCandidate(i, best.?, primary)) best = i;
        }
        return best;
    }

    fn betterCandidate(self: *const AutoRouterPolicy, a_idx: usize, b_idx: usize, primary: ?Capability) bool {
        const a = &self.slots.items[a_idx];
        const b = &self.slots.items[b_idx];
        const a_fits = self.fitsCeiling(a.resident_bytes);
        const b_fits = self.fitsCeiling(b.resident_bytes);
        if (a_fits != b_fits) return a_fits;
        if (!a_fits and !b_fits) {
            return if (a.resident_bytes != b.resident_bytes) a.resident_bytes < b.resident_bytes else a_idx < b_idx;
        }
        if (a.priority != b.priority) return a.priority > b.priority;
        const a_rank = stateRank(a.state);
        const b_rank = stateRank(b.state);
        if (a_rank != b_rank) return a_rank > b_rank;
        if (primary == .fast and a.resident_bytes != b.resident_bytes) return a.resident_bytes < b.resident_bytes;
        if (a.resident_bytes != b.resident_bytes) return a.resident_bytes < b.resident_bytes;
        if (a.in_flight_streams != b.in_flight_streams) return a.in_flight_streams < b.in_flight_streams;
        return a_idx < b_idx;
    }
};

fn makeBusy(res: ResolvedTarget, reason: BusyReason, streams: u32, held: u64, required: u64) Decision {
    return .{ .busy_wait = .{ .slot = res.slot, .match_kind = res.match_kind, .reason = reason, .blocked_streams = streams, .held_bytes = held, .required_bytes = required } };
}

fn makeInsufficient(res: ResolvedTarget, reason: InsufficientReason, required: u64, usable: u64, pinned: u64) Decision {
    return .{ .insufficient_memory = .{ .slot = res.slot, .match_kind = res.match_kind, .reason = reason, .required_bytes = required, .usable_mem_bytes = usable, .pinned_bytes = pinned } };
}

fn stateRank(state: SlotState) u8 {
    return switch (state) {
        .ready => 3,
        .loading => 2,
        .unloaded => 1,
        .evicting => 0,
    };
}

fn sumAnchoredAndTail(anchored: CheckedSum, tail: []const Victim) ?u64 {
    if (anchored.overflow) return null;
    var sum = anchored.bytes;
    for (tail) |v| sum = checkedAdd(sum, v.resident_bytes) orelse return null;
    return sum;
}

test {
    _ = @import("auto_router_policy_test.zig");
}
