//! A drafter outside the target family reading its tapped states; each call takes a round's streams together.
const Stream = @import("stream.zig").Stream;
const Features = @import("backend.zig").Features;
const Cost = @import("config.zig").Cost;
const Shape = @import("shape.zig").Shape;
const Held = @import("stream.zig").Held;
const Allocator = @import("std").mem.Allocator;

/// What the round loop's depth rule needs from the drafter itself (not from the target, whose own head may not exist).
pub const Facts = struct {
    draft_kv: ?@import("config.zig").DraftKv = null,
    fixed_block: bool = false, // every positive depth runs the same block pass
    limit_shared_drafts: bool = false, // retain the depth rule's head-step price before reserving shared rows
    depth: u32, // drafts a round at most
    step_ms: f64, // one more draft's cost (timed at load); the rule prices a round as forward(rows) + step_ms x drafts
    prior: []const f64 = &.{}, // acceptance by depth until a stream has its own
    plain_guard: bool = true, // plain rounds compete with drafted depths (the rule may choose no drafts)
    batched: bool = false, // hold() runs a shared round's streams as one batch
    stream_bytes: usize = 0, // device bytes each opened stream holds (its caches), for memory admission
    trees: bool = false, // hold() takes a tree of lanes (Hold.lanes), each lane its parent's rank-r token
    window_costs: []const Cost = &.{}, // the target's window ms by rows (timed at load), for the depth rule
    lane_costs: []const Cost = &.{}, // the same for the lane planner (Model.lane_costs)
    copy_match: i64 = 0, // matching tokens a copy needs beside this drafter's proposals (0: the target's copy_match)
    tree_nodes: u32 = 0, // hold() without lanes grows its own tree of up to `depth` nodes, at most this many (tree, chances)
    shared_cap: u32 = 0, // optional shared-round depth cap when tree_nodes exceeds a chain's depth (0: off)
    chances: bool = false, // chances() gives each held chain draft's chance: verify rows go by them (Model.granted_depth)
    confidence_floor: ?f64 = null, // with chances: every round drafts the deepest chain and verifies drafts this likely
    slack: u32 = 0, // with chances: drafts a hold offers past the stream's last grant (0: the depth rule's own)
    copy_first: bool = false, // a hold costs a pass of its own: none is asked for a stream with a copy ahead
    hold_costs: []const @import("hold_price.zig").HoldCost = &.{}, // that pass's ms by blocks and depth (timed at load)
    hold_context_costs: []const @import("hold_price.zig").ContextCost = &.{},
    // rows one hold pass holds at most, blocks at deepest pass depth; larger holds run in order (0: unbounded)
    hold_rows: u32 = 0,
    hold_block_rows: u32 = 0, // minimum query rows per block, independent of the returned proposal depth
    paid_holds_only: bool = false, // recovery holds must beat plain at their actual quoted gain and shape
    prefill_warm_last_row: bool = false, // true: prefill take() absorbs prompt_len - 1 directly (no follow needed)
};

/// Target rows [start, start + features.rows) and the token after each; `rows`, when given, picks which to absorb.
pub const Absorb = struct {
    stream: *Stream,
    features: Features,
    start: u64,
    follow: []const u32,
    rows: ?[]const u32 = null,
    prompt: bool = true, // prompt ingestion keeps its historical arithmetic; accepted live rows set false
    propose: bool = true, // false: retain committed context without computing unused proposal outputs
    offered: u32 = 0, // the drafter's grown tree's first nodes the verified window carried (0: none of its own)
};

/// `depth` drafts after `pending` at `position`; `lanes`: a tree's ranks; `tokens`, `sampling`: the stream's, if given.
pub const Hold = struct { stream: *Stream, pending: u32, position: u64, depth: u32, plan: ?*const @import("proposal_head.zig").Plan = null, lanes: ?*const Shape = null, tokens: []const u32 = &.{}, sampling: ?@import("sampling.zig").Sampling = null };

/// All live wrapper requests, and tracked peers including the candidate, before its target prompt pass.
pub const Enrollment = struct { streams: usize, heads: usize };

pub const Drafter = struct {
    kind: []const u8 = "draft model", // descriptive only; the loader identifies the implementation it attached
    proposal_head: ?*const @import("proposal_head.zig").Service = null,
    // nonoverlapping encode CPU + settled GPU ms, consumed once without waiting (null: modeled)
    hold_timing: ?@import("backend.zig").DraftTiming = null,
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// The target's layers the drafter reads, in the order its features concatenate them.
        taps: *const fn (ptr: *anyopaque) []const u32,
        facts: *const fn (ptr: *anyopaque) Facts,
        /// A request-stable choice made before the target captures any prompt features.
        enroll: ?*const fn (*anyopaque, *Stream, Enrollment) bool = null,
        /// Only a verified head prefix, excluding copies, grafts and grammar continuations.
        observe_head: ?*const fn (*anyopaque, *Stream, u32, u32) void = null,
        /// A new stream: its own caches, empty.
        open: *const fn (ptr: *anyopaque, s: *Stream) anyerror!void,
        absorb: *const fn (ptr: *anyopaque, items: []const Absorb) anyerror!void,
        hold: *const fn (ptr: *anyopaque, items: []const Hold) anyerror!void,
        draft_round: ?*const fn (ptr: *anyopaque, absorbs: []const Absorb, holds: []const Hold) anyerror!void = null,
        hold_planned: ?*const fn (*anyopaque, []const Hold) anyerror!void = null,
        clear_proposals: ?*const fn (*anyopaque, *Stream) void = null,
        /// out[i] gets streams[i]'s first out[i].len held drafts (error if fewer); a hold holds exactly its depth.
        held: *const fn (ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void,
        /// The stream left the rounds (only called for an opened stream).
        release: *const fn (ptr: *anyopaque, s: *Stream) void,
        /// A grown tree's drafts and parents (gpa-owned; -1: under the pending token); null: no tree held.
        tree: ?*const fn (ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?Held = null,
        /// Each held node's chance of landing, its parents' included; false: none to give.
        chances: ?*const fn (ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool = null,
    };

    pub fn taps(d: Drafter) []const u32 {
        return d.vtable.taps(d.ptr);
    }
    pub fn facts(d: Drafter) Facts {
        return d.vtable.facts(d.ptr);
    }
    pub fn enroll(d: Drafter, s: *Stream, context: Enrollment) bool {
        const f = d.vtable.enroll orelse return true;
        return f(d.ptr, s, context);
    }
    pub fn open(d: Drafter, s: *Stream) !void {
        return d.vtable.open(d.ptr, s);
    }
    pub fn absorb(d: Drafter, items: []const Absorb) !void {
        return d.vtable.absorb(d.ptr, items);
    }
    pub fn hold(d: Drafter, items: []const Hold) !void {
        if (d.proposal_head) |service| if (service.mode != .legacy) {
            const f = d.vtable.hold_planned orelse return error.ProposalServiceUnsupported;
            return f(d.ptr, items);
        };
        return d.vtable.hold(d.ptr, items);
    }
    pub fn held(d: Drafter, streams: []const *Stream, out: []const []u32) !void {
        return d.vtable.held(d.ptr, streams, out);
    }
    pub fn release(d: Drafter, s: *Stream) void {
        d.vtable.release(d.ptr, s);
    }
    pub fn tree(d: Drafter, s: *Stream, gpa: Allocator) !?Held {
        const f = d.vtable.tree orelse return null;
        return f(d.ptr, s, gpa);
    }
    pub fn chances(d: Drafter, s: *Stream, out: []f64) !bool {
        const f = d.vtable.chances orelse return false;
        return f(d.ptr, s, out);
    }
};
