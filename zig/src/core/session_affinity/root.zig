//! Zero-copy prefix-cache hot-tier pinning and locality-aware multi-agent session affinity.
pub const pin_table = @import("pin_table.zig");
pub const router = @import("router.zig");

pub const Tier = pin_table.Tier;
pub const BlockFingerprint = pin_table.BlockFingerprint;
pub const PinConfig = pin_table.Config;
pub const AdmitRequest = pin_table.AdmitRequest;
pub const AdmitStatus = pin_table.AdmitStatus;
pub const AdmitResult = pin_table.AdmitResult;
pub const ReclaimedPage = pin_table.ReclaimedPage;
pub const RotateResult = pin_table.RotateResult;
pub const BlockView = pin_table.BlockView;
pub const LeaseToken = pin_table.LeaseToken;
pub const PinStats = pin_table.Stats;
pub const PinTable = pin_table.PinTable;

pub const PrefixBlock = router.PrefixBlock;
pub const ScoreWeights = router.ScoreWeights;
pub const WorkerCandidate = router.WorkerCandidate;
pub const RouteRequest = router.RouteRequest;
pub const RouteDecision = router.RouteDecision;
pub const RouterConfig = router.RouterConfig;
pub const WorkerRegistration = router.WorkerRegistration;
pub const SessionRouter = router.SessionRouter;
pub const selectWorker = router.selectWorker;

test {
    _ = @import("session_affinity_test.zig");
    _ = @import("regression_test.zig");
}
