//! Stateless O(1)-stack divergence analysis and reasoning-lineage resolution for BranchLedger.
const std = @import("std");
const lineage = @import("lineage.zig");
const ledger_mod = @import("ledger.zig");
const seal_mod = @import("seal.zig");

pub const NO_PARENT = lineage.NO_PARENT;
pub const BranchLedger = ledger_mod.BranchLedger;
pub const ReasoningBranchMode = seal_mod.ReasoningBranchMode;

pub const DivergenceError = error{
    BranchNotFound,
    CycleDetected,
    PageCountOverflow,
};

pub const DivergenceKind = enum(u8) {
    identical,
    a_ancestor_of_b,
    b_ancestor_of_a,
    siblings,
    diverged_descendants,
    disjoint_roots,
};

/// Exact lowest-common-ancestor divergence metrics between two active ledger branches.
pub const DivergenceReport = struct {
    branch_a: u64,
    branch_b: u64,
    relationship: DivergenceKind,
    lca_branch_id: ?u64,
    shared_prefix_tokens: u32,
    shared_prefix_pages: u32,
    a_depth_from_lca: u32,
    b_depth_from_lca: u32,
    a_private_delta_pages: u32,
    b_private_delta_pages: u32,
    same_weight_revision: bool,
    crosses_reasoning_boundary: bool,
    a_reasoning_mode: ?ReasoningBranchMode,
    b_reasoning_mode: ?ReasoningBranchMode,
};

/// Walks leaf-to-root to resolve the nearest explicit keep_reasoning or stripped_reasoning mode.
pub fn resolveReasoningMode(
    ledger: *const BranchLedger,
    branch_id: u64,
) DivergenceError!?ReasoningBranchMode {
    var cur_id = branch_id;
    var steps: u32 = 0;
    const limit = ledger.config.max_branches;
    while (cur_id != NO_PARENT) {
        if (steps >= limit) return error.CycleDetected;
        const node = ledger.getBranch(cur_id) orelse return error.BranchNotFound;
        if (seal_mod.reasoningModeForBranchKind(node.kind)) |mode| return mode;
        cur_id = node.parent_branch_id;
        steps += 1;
    }
    if (steps == 0) return error.BranchNotFound;
    return null;
}

/// Computes exact LCA, shared prefix bounds, private delta pages, and reasoning isolation in O(1) stack.
pub fn analyzeDivergence(
    ledger: *const BranchLedger,
    branch_a: u64,
    branch_b: u64,
) DivergenceError!DivergenceReport {
    const info_a = ledger.getBranchInfo(branch_a) orelse return error.BranchNotFound;
    const info_b = ledger.getBranchInfo(branch_b) orelse return error.BranchNotFound;
    const a_mode = try resolveReasoningMode(ledger, branch_a);
    const b_mode = try resolveReasoningMode(ledger, branch_b);
    const same_rev = std.mem.eql(u8, &info_a.node.weight_revision_sha, &info_b.node.weight_revision_sha);
    const crosses = a_mode != null and b_mode != null and a_mode.? != b_mode.?;

    if (branch_a == branch_b) {
        const total_pages = lineage.checkedTotalPages(
            info_a.node.anchor.shared_pages,
            info_a.node.delta_pages,
        ) catch return error.PageCountOverflow;
        return .{
            .branch_a = branch_a,
            .branch_b = branch_b,
            .relationship = .identical,
            .lca_branch_id = branch_a,
            .shared_prefix_tokens = info_a.total_tokens,
            .shared_prefix_pages = total_pages,
            .a_depth_from_lca = 0,
            .b_depth_from_lca = 0,
            .a_private_delta_pages = 0,
            .b_private_delta_pages = 0,
            .same_weight_revision = same_rev,
            .crosses_reasoning_boundary = crosses,
            .a_reasoning_mode = a_mode,
            .b_reasoning_mode = b_mode,
        };
    }

    var depth_a = try measureDepth(ledger, branch_a);
    var depth_b = try measureDepth(ledger, branch_b);
    var cur_a = branch_a;
    var cur_b = branch_b;
    var a_steps: u32 = 0;
    var b_steps: u32 = 0;
    var a_pages: u32 = 0;
    var b_pages: u32 = 0;
    var a_min_tok: u32 = std.math.maxInt(u32);
    var b_min_tok: u32 = std.math.maxInt(u32);
    var a_min_shared: u32 = std.math.maxInt(u32);
    var b_min_shared: u32 = std.math.maxInt(u32);

    while (depth_a > depth_b) {
        try stepArm(ledger, &cur_a, &a_steps, &a_pages, &a_min_tok, &a_min_shared);
        depth_a -= 1;
    }
    while (depth_b > depth_a) {
        try stepArm(ledger, &cur_b, &b_steps, &b_pages, &b_min_tok, &b_min_shared);
        depth_b -= 1;
    }
    while (cur_a != cur_b) {
        try stepArm(ledger, &cur_a, &a_steps, &a_pages, &a_min_tok, &a_min_shared);
        try stepArm(ledger, &cur_b, &b_steps, &b_pages, &b_min_tok, &b_min_shared);
    }

    if (cur_a == NO_PARENT) {
        return .{
            .branch_a = branch_a,
            .branch_b = branch_b,
            .relationship = .disjoint_roots,
            .lca_branch_id = null,
            .shared_prefix_tokens = 0,
            .shared_prefix_pages = 0,
            .a_depth_from_lca = a_steps,
            .b_depth_from_lca = b_steps,
            .a_private_delta_pages = a_pages,
            .b_private_delta_pages = b_pages,
            .same_weight_revision = same_rev,
            .crosses_reasoning_boundary = crosses,
            .a_reasoning_mode = a_mode,
            .b_reasoning_mode = b_mode,
        };
    }

    const lca_info = ledger.getBranchInfo(cur_a) orelse return error.BranchNotFound;
    const lca_total_pages = lineage.checkedTotalPages(
        lca_info.node.anchor.shared_pages,
        lca_info.node.delta_pages,
    ) catch return error.PageCountOverflow;

    const rel: DivergenceKind = if (a_steps == 0)
        .a_ancestor_of_b
    else if (b_steps == 0)
        .b_ancestor_of_a
    else if (a_steps == 1 and b_steps == 1)
        .siblings
    else
        .diverged_descendants;

    const shared_tok = switch (rel) {
        .a_ancestor_of_b => @min(b_min_tok, lca_info.total_tokens),
        .b_ancestor_of_a => @min(a_min_tok, lca_info.total_tokens),
        .siblings, .diverged_descendants => @min(@min(a_min_tok, b_min_tok), lca_info.total_tokens),
        else => unreachable,
    };
    const shared_pg = switch (rel) {
        .a_ancestor_of_b => @min(b_min_shared, lca_total_pages),
        .b_ancestor_of_a => @min(a_min_shared, lca_total_pages),
        .siblings, .diverged_descendants => @min(@min(a_min_shared, b_min_shared), lca_total_pages),
        else => unreachable,
    };

    return .{
        .branch_a = branch_a,
        .branch_b = branch_b,
        .relationship = rel,
        .lca_branch_id = cur_a,
        .shared_prefix_tokens = shared_tok,
        .shared_prefix_pages = shared_pg,
        .a_depth_from_lca = a_steps,
        .b_depth_from_lca = b_steps,
        .a_private_delta_pages = a_pages,
        .b_private_delta_pages = b_pages,
        .same_weight_revision = same_rev,
        .crosses_reasoning_boundary = crosses,
        .a_reasoning_mode = a_mode,
        .b_reasoning_mode = b_mode,
    };
}

fn measureDepth(ledger: *const BranchLedger, branch_id: u64) DivergenceError!u32 {
    var cur_id = branch_id;
    var depth: u32 = 0;
    const limit = ledger.config.max_branches;
    while (true) {
        if (depth >= limit) return error.CycleDetected;
        const node = ledger.getBranch(cur_id) orelse return error.BranchNotFound;
        if (node.parent_branch_id == NO_PARENT) return depth;
        cur_id = node.parent_branch_id;
        depth += 1;
    }
}

fn stepArm(
    ledger: *const BranchLedger,
    cur_id: *u64,
    steps: *u32,
    pages: *u32,
    min_tok: *u32,
    min_shared: *u32,
) DivergenceError!void {
    const node = ledger.getBranch(cur_id.*) orelse return error.BranchNotFound;
    pages.* = std.math.add(u32, pages.*, node.delta_pages) catch return error.PageCountOverflow;
    min_tok.* = @min(min_tok.*, node.anchor.token_offset);
    min_shared.* = @min(min_shared.*, node.anchor.shared_pages);
    cur_id.* = node.parent_branch_id;
    steps.* += 1;
}
