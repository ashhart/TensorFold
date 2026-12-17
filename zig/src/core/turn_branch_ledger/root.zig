//! Public surface for the zero-copy multi-turn KV branch ledger.
pub const lineage = @import("lineage.zig");
pub const ledger = @import("ledger.zig");

pub const NO_PARENT = lineage.NO_PARENT;
pub const BranchKind = lineage.BranchKind;
pub const CheckpointAnchor = lineage.CheckpointAnchor;
pub const BranchNode = lineage.BranchNode;
pub const Config = lineage.Config;
pub const ConfigError = lineage.ConfigError;
pub const LedgerError = lineage.LedgerError;
pub const RootReq = lineage.RootReq;
pub const ForkReq = lineage.ForkReq;
pub const BranchMatch = lineage.BranchMatch;
pub const BranchInfo = lineage.BranchInfo;
pub const RollbackReceipt = lineage.RollbackReceipt;
pub const ReclaimResult = lineage.ReclaimResult;
pub const Counters = lineage.Counters;
pub const LedgerStats = lineage.LedgerStats;
pub const BranchLedger = ledger.BranchLedger;

comptime {
    _ = @import("turn_branch_ledger_test.zig");
    _ = @import("regression_test.zig");
    _ = @import("match_order_test.zig");
    _ = @import("root_pages_test.zig");
}
