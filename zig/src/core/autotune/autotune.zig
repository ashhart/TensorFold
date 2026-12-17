//! Autopilot slice 1: fingerprints, knobs, the exactness seal, tuned profiles and the idle governor.

pub const fingerprint = @import("fingerprint.zig");
pub const knobs = @import("knobs.zig");
pub const verify_gate = @import("verify_gate.zig");
pub const profile = @import("profile.zig");
pub const governor = @import("governor.zig");
pub const dispatch = @import("dispatch.zig");
pub const banner = @import("banner.zig");
pub const resolveKnobs = dispatch.resolveKnobs;
pub const BlacklistEntry = dispatch.BlacklistEntry;
pub const tune_plan = @import("tune_plan.zig");

pub const HardwareFingerprint = fingerprint.HardwareFingerprint;
pub const ProfileKey = fingerprint.ProfileKey;
pub const CandidateConfig = knobs.CandidateConfig;
pub const CandidateId = knobs.CandidateId;
pub const ExactnessReceipt = verify_gate.ExactnessReceipt;
pub const ExactnessVerdict = verify_gate.ExactnessVerdict;
pub const verifyCandidate = verify_gate.verifyCandidate;
pub const ProfileStore = profile.ProfileStore;
pub const TrialRunner = governor.TrialRunner;

test {
    _ = @import("autotune_test.zig");
    _ = @import("knobs_test.zig");
    _ = @import("banner_test.zig");
    _ = @import("governor_test.zig");
    _ = @import("regression_test.zig");
    _ = @import("preemption_test.zig");
}
