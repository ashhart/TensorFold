//! Preemption-triggered lossless KV spill planner, active-lease eviction registry, and torn-file-proof store.

pub const key = @import("key.zig");
pub const envelope = @import("envelope.zig");
pub const registry = @import("registry.zig");
pub const planner = @import("planner.zig");
pub const store = @import("store.zig");

pub const Digest = key.Digest;
pub const SpillKey = key.SpillKey;
pub const KvDtype = key.KvDtype;
pub const RopeConfig = key.RopeConfig;
pub const PageSaltSpec = key.PageSaltSpec;
pub const KeySpec = key.KeySpec;
pub const root_prefix_hash = key.root_prefix_hash;
pub const hashRopeConfig = key.hashRopeConfig;
pub const derivePageSalt = key.derivePageSalt;
pub const hashTokenPrefix = key.hashTokenPrefix;
pub const deriveSpillKey = key.deriveSpillKey;
pub const formatHex = key.formatHex;
pub const parseHex = key.parseHex;

pub const file_magic = envelope.file_magic;
pub const format_version = envelope.format_version;
pub const header_size = envelope.header_size;
pub const file_extension = envelope.file_extension;
pub const file_name_len = envelope.file_name_len;
pub const MissReason = envelope.MissReason;
pub const VerifiedPayload = envelope.VerifiedPayload;
pub const VerifyResult = envelope.VerifyResult;
pub const fileNameForKey = envelope.fileNameForKey;
pub const encodedSize = envelope.encodedSize;
pub const encodeHeader = envelope.encodeHeader;
pub const verifyEnvelope = envelope.verifyEnvelope;

pub const Priority = registry.Priority;
pub const LeaseDirection = registry.LeaseDirection;
pub const EntryState = registry.EntryState;
pub const TransferLease = registry.TransferLease;
pub const EvictionDecision = registry.EvictionDecision;
pub const BeginSpillOutcome = registry.BeginSpillOutcome;
pub const BeginRestoreOutcome = registry.BeginRestoreOutcome;
pub const EvictKeyResult = registry.EvictKeyResult;
pub const RegistryConfig = registry.RegistryConfig;
pub const RegistryTelemetry = registry.RegistryTelemetry;
pub const EntryView = registry.EntryView;
pub const EvictionRegistry = registry.EvictionRegistry;

pub const Trigger = planner.Trigger;
pub const InitialState = planner.InitialState;
pub const PageEligibility = planner.PageEligibility;
pub const AdmissionRefusal = planner.AdmissionRefusal;
pub const AdmissionResult = planner.AdmissionResult;
pub const SpillAction = planner.SpillAction;
pub const SpillPlan = planner.SpillPlan;
pub const PlannerConfig = planner.PlannerConfig;
pub const PlannerStats = planner.PlannerStats;
pub const SpillPlanner = planner.SpillPlanner;

pub const StoreConfig = store.StoreConfig;
pub const StoreTelemetry = store.StoreTelemetry;
pub const SpillOutcome = store.SpillOutcome;
pub const RestoredPage = store.RestoredPage;
pub const RestoreOutcome = store.RestoreOutcome;
pub const ReaderError = store.ReaderError;
pub const CustomReadFn = store.CustomReadFn;
pub const SpillStore = store.SpillStore;

test {
    _ = @import("kv_offload_tier_test.zig");
    _ = @import("fault_injection_test.zig");
}
