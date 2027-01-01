//! Lossless Exact Agent Hibernation (`.tfsnap`), O(1) COW fork, Ed25519 receipts, and CPU GGUF runner.
pub const format = @import("format.zig");
pub const cow_fork = @import("cow_fork.zig");
pub const receipt = @import("receipt.zig");
pub const session_chain = @import("session_chain.zig");
pub const session_chain_canon = @import("session_chain_canon.zig");
pub const session_chain_builder = @import("session_chain_builder.zig");
pub const sampler = @import("sampler.zig");
pub const gguf_runner = @import("gguf_runner.zig");
pub const lane_snapshot = @import("lane_snapshot.zig");
pub const gate = @import("gate.zig");
pub const admission = @import("admission.zig");
pub const bench = @import("bench.zig");

pub const KvLayout = format.KvLayout;
pub const BackendKind = format.BackendKind;
pub const SamplingState = format.SamplingState;
pub const SessionState = format.SessionState;
pub const Header = format.Header;
pub const FreezeResult = format.FreezeResult;
pub const ThawedSession = format.ThawedSession;
pub const freeze = format.freeze;
pub const thaw = format.thaw;
pub const inspect = format.inspect;
pub const readPrefix = format.readPrefix;
pub const computeStateSha256 = format.computeStateSha256;

pub const CowPagePool = cow_fork.CowPagePool;
pub const CowSession = cow_fork.CowSession;
pub const LaneHibernateVTable = cow_fork.LaneHibernateVTable;
pub const exportLaneSnapshot = lane_snapshot.exportLaneSnapshot;
pub const importLaneSnapshot = lane_snapshot.importLaneSnapshot;

pub const ReceiptFields = receipt.ReceiptFields;
pub const VerifiedReceipt = receipt.VerifiedReceipt;
pub const signReceipt = receipt.signToJson;
pub const verifyReceipt = receipt.verifyJson;
pub const loadOrCreateKeyPair = receipt.loadOrCreateKeyPair;

pub const LoadedRuntime = gguf_runner.LoadedRuntime;
pub const hashTokenIds = gguf_runner.hashTokenIds;
pub const runFreeze = gguf_runner.runFreeze;
pub const runThaw = gguf_runner.runThaw;
pub const runForkBatch = gguf_runner.runForkBatch;
pub const runControl = gguf_runner.runControl;
pub const resolveServedModelPath = gguf_runner.resolveServedModelPath;

test {
    _ = @import("agent_hibernate_test.zig");
    _ = @import("receipt_safety_test.zig");
    _ = @import("lane_snapshot_test.zig");
    _ = @import("gate.zig");
    _ = @import("gate_test.zig");
    _ = @import("bench_test.zig");
    _ = @import("session_chain_test.zig");
    _ = @import("session_chain_builder_test.zig");
}
