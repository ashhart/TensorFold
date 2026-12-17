//! Cross-restart content-addressed NVMe KV brain: prefix-chain keys, atomic spill store, and torn-file recovery.

pub const key = @import("key.zig");
pub const store = @import("store.zig");

pub const Digest = key.Digest;
pub const BlockKey = key.BlockKey;
pub const BlockSeal = key.BlockSeal;
pub const WeightFormat = key.WeightFormat;
pub const KvDtype = key.KvDtype;
pub const ModelArchSpec = key.ModelArchSpec;
pub const KvLayoutSpec = key.KvLayoutSpec;
pub const LoopRopeSpec = key.LoopRopeSpec;
pub const PrefixMatch = key.PrefixMatch;

pub const deriveBlockKey = key.deriveBlockKey;
pub const deriveBlockChain = key.deriveBlockChain;
pub const longestExactPrefixBlocks = key.longestExactPrefixBlocks;
pub const longestExactPrefixBlocksWithByteBoundary = key.longestExactPrefixBlocksWithByteBoundary;
pub const hashModelArch = key.hashModelArch;
pub const hashKvLayout = key.hashKvLayout;
pub const hashLoopGearAndRope = key.hashLoopGearAndRope;

pub const Config = store.Config;
pub const Telemetry = store.Telemetry;
pub const MissReason = store.MissReason;
pub const Hit = store.Hit;
pub const GetResult = store.GetResult;
pub const PutStatus = store.PutStatus;
pub const PinGuard = store.PinGuard;
pub const PrefixRestore = store.PrefixRestore;
pub const Store = store.Store;
