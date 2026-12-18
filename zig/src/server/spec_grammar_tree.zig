//! Server contract for shared lane tree/ranked-chain grammar masks and exact target-path commits.
const lanes = @import("lanes");
const tree = lanes.grammar.spec_tree;

pub const Scratch = tree.Scratch;
pub const View = tree.View;
pub const Result = tree.Result;

/// Opt into borrowed per-stream windows; keep scratch alive until unbound and all mask readers have finished.
pub fn bind(scratch: *Scratch, constraint: *lanes.grammar.Constraint) !void {
    if (scratch.words != constraint.words or scratch.poisoned) return error.GrammarTreeCapacity;
    constraint.tree_scratch = scratch;
}

/// Allocate scratch before serving; null grammars bypass all validation, walking and scratch access.
pub fn prepare(scratch: *Scratch, constraint: ?*lanes.grammar.Constraint, tokens: []const u32, parents: []const i32) !?View {
    const c = constraint orelse return null;
    return try scratch.walk(c, tokens, parents, false, true);
}

/// Target picks must use prepare's masks and compact row order; no draft rank changes the target's draw.
pub fn verify(scratch: *Scratch, constraint: *lanes.grammar.Constraint, view: View, tokens: []const u32, picks: []const u32, out: []u32) !Result {
    return scratch.commit(constraint, view, tokens, picks, out);
}
