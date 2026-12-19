//! macOS latency-critical activity contract and page-aligned tail munlock/madvise residency eviction.
pub const activity_guard = @import("activity_guard.zig");
pub const tail_evict = @import("tail_evict.zig");

pub const ActivityConfig = activity_guard.Config;
pub const ActivityError = activity_guard.Error;
pub const ActivityState = activity_guard.State;
pub const LatencyGuardFor = activity_guard.LatencyGuardFor;
pub const NoopActivityOps = activity_guard.NoopOps;
pub const HostActivityGuard = activity_guard.HostGuard;

pub const OsKind = tail_evict.OsKind;
pub const ContentPolicy = tail_evict.ContentPolicy;
pub const TailRequest = tail_evict.TailRequest;
pub const PageRange = tail_evict.PageRange;
pub const ReleaseStatus = tail_evict.ReleaseStatus;
pub const ReleaseReceipt = tail_evict.ReleaseReceipt;
pub const TailEvictError = tail_evict.Error;
pub const planTailRange = tail_evict.planTailRange;
pub const adviceFor = tail_evict.adviceFor;
pub const EvictorFor = tail_evict.EvictorFor;
pub const TailResidencyFor = tail_evict.TailResidencyFor;
pub const PosixOps = tail_evict.PosixOps;
pub const HostEvictor = tail_evict.HostEvictor;
pub const HostTailResidency = tail_evict.HostTailResidency;

test {
    _ = activity_guard;
    _ = tail_evict;
    _ = @import("metal_vm_test.zig");
}
