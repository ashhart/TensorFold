//! Single-pass cached-weight integrity manifest ("TFBM"), two-tier verifier, and coalesced shard read planner.
pub const manifest = @import("manifest.zig");
pub const verify = @import("verify.zig");
pub const read_plan = @import("read_plan.zig");

pub const magic = manifest.magic;
pub const format_version = manifest.format_version;
pub const header_bytes = manifest.header_bytes;
pub const trailer_bytes = manifest.trailer_bytes;
pub const max_shards = manifest.max_shards;
pub const max_tensors = manifest.max_tensors;
pub const max_path_bytes = manifest.max_path_bytes;
pub const max_dims = manifest.max_dims;
pub const max_header_bytes = manifest.max_header_bytes;

pub const Dtype = manifest.Dtype;
pub const ShardRecord = manifest.ShardRecord;
pub const TensorRecord = manifest.TensorRecord;
pub const Manifest = manifest.Manifest;
pub const OwnedManifest = manifest.OwnedManifest;
pub const Error = manifest.Error;

pub const hashTensorName = manifest.hashTensorName;
pub const validateRelPath = manifest.validateRelPath;
pub const validateManifest = manifest.validateManifest;
pub const encodedSize = manifest.encodedSize;
pub const encode = manifest.encode;
pub const encodeAlloc = manifest.encodeAlloc;
pub const decodeAlloc = manifest.decodeAlloc;

pub const Reason = verify.Reason;
pub const Detail = verify.Detail;
pub const Verdict = verify.Verdict;
pub const PinnedParent = verify.PinnedParent;
pub const openPinnedParent = verify.openPinnedParent;
pub const verifyLayout = verify.verifyLayout;
pub const verifyFast = verify.verifyFast;
pub const verifyFull = verify.verifyFull;
pub const measureShard = verify.measureShard;
pub const writeAtomic = verify.writeAtomic;

pub const PlanConfig = read_plan.Config;
pub const ReadChunk = read_plan.ReadChunk;
pub const TensorSlice = read_plan.TensorSlice;
pub const ReadPlan = read_plan.ReadPlan;
pub const PlanError = read_plan.PlanError;
pub const planShardReads = read_plan.planShardReads;
pub const readChunk = read_plan.readChunk;

test {
    _ = @import("boot_manifest_test.zig");
    _ = @import("security_regression_test.zig");
}
