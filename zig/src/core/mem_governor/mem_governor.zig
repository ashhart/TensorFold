//! Self-healing memory pressure governor with committed-prefill progress preservation (opt-in, std only).
const std = @import("std");

pub const pressure = @import("pressure.zig");
pub const prefill = @import("prefill.zig");
pub const policy = @import("policy.zig");
pub const rapid_drop = @import("rapid_drop.zig");
pub const slot_retire = @import("slot_retire.zig");
pub const governor = @import("governor.zig");

pub const bps_scale = pressure.bps_scale;
pub const PressureStage = pressure.PressureStage;
pub const MemoryTelemetry = pressure.MemoryTelemetry;
pub const HysteresisConfig = pressure.HysteresisConfig;
pub const SampleOutcome = pressure.SampleOutcome;
pub const StateStats = pressure.StateStats;
pub const PressureMachine = pressure.PressureMachine;
pub const ConfigError = pressure.ConfigError;
pub const ratioBps = pressure.ratioBps;

pub const Digest = prefill.Digest;
pub const lineage_domain = prefill.lineage_domain;
pub const PrefillError = prefill.PrefillError;
pub const SessionState = prefill.SessionState;
pub const CommittedChunk = prefill.CommittedChunk;
pub const StagedChunk = prefill.StagedChunk;
pub const CommitReceipt = prefill.CommitReceipt;
pub const RollbackReceipt = prefill.RollbackReceipt;
pub const ResumePoint = prefill.ResumePoint;
pub const PrefillSession = prefill.PrefillSession;
pub const PrefillLedger = prefill.PrefillLedger;
pub const initialLineageHash = prefill.initialLineageHash;
pub const hashKvPayload = prefill.hashKvPayload;
pub const stepLineageHash = prefill.stepLineageHash;

pub const PolicyError = policy.PolicyError;
pub const BackpressureReason = policy.BackpressureReason;
pub const BackpressureResponse = policy.BackpressureResponse;
pub const RequestKind = policy.RequestKind;
pub const AdmissionRequest = policy.AdmissionRequest;
pub const AdmissionDecision = policy.AdmissionDecision;
pub const SnapshotEntry = policy.SnapshotEntry;
pub const EvictedSnapshot = policy.EvictedSnapshot;
pub const SnapshotPool = policy.SnapshotPool;
pub const DecodeStream = policy.DecodeStream;
pub const DecodeRegistry = policy.DecodeRegistry;
pub const computeRetryAfter = policy.computeRetryAfter;

pub const GovernorError = governor.GovernorError;
pub const GovernorConfig = governor.GovernorConfig;
pub const ReconcileReport = governor.ReconcileReport;
pub const GovernorStats = governor.GovernorStats;
pub const Governor = governor.Governor;
pub const RapidDropError = rapid_drop.RapidDropError;
pub const RapidDropConfig = rapid_drop.RapidDropConfig;
pub const RapidDropOutcome = rapid_drop.RapidDropOutcome;
pub const RapidDropGuard = rapid_drop.RapidDropGuard;
pub const SlotRetireError = slot_retire.SlotRetireError;
pub const SlotRetireConfig = slot_retire.SlotRetireConfig;
pub const SlotCandidate = slot_retire.SlotCandidate;
pub const RetireDecision = slot_retire.RetireDecision;
pub const SlotRetireController = slot_retire.SlotRetireController;

test {
    _ = @import("boundary_test.zig");
    _ = @import("reclamation_test.zig");
    _ = @import("mem_governor_test.zig");
    _ = @import("mem_governor_stress_test.zig");
    _ = @import("rapid_drop_test.zig");
    std.testing.refAllDecls(@This());
}
