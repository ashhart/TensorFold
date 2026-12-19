//! 4 KiB-aligned inclusive GPU/Host/SSD MoE expert cache, 1-anchor/layer LRU eviction, and A/B wave prefill.
pub const aligned_row = @import("aligned_row.zig");
pub const inclusive_cache = @import("inclusive_cache.zig");
pub const wave_prefill = @import("wave_prefill.zig");

pub const page_align = aligned_row.page_align;
pub const max_tensors_per_expert = aligned_row.max_tensors_per_expert;
pub const WeightFormat = aligned_row.WeightFormat;
pub const ExpertId = aligned_row.ExpertId;
pub const TensorSpec = aligned_row.TensorSpec;
pub const TensorSpan = aligned_row.TensorSpan;
pub const LayoutSpec = aligned_row.LayoutSpec;
pub const LayoutError = aligned_row.LayoutError;
pub const RowLayout = aligned_row.RowLayout;
pub const RowPackManifest = aligned_row.RowPackManifest;
pub const alignForwardChecked = aligned_row.alignForwardChecked;
pub const isPageAligned = aligned_row.isPageAligned;
pub const rowDigest = aligned_row.rowDigest;

pub const none = inclusive_cache.none;
pub const Tier = inclusive_cache.Tier;
pub const TransferKind = inclusive_cache.TransferKind;
pub const CacheConfig = inclusive_cache.Config;
pub const CacheError = inclusive_cache.CacheError;
pub const TransferTicket = inclusive_cache.TransferTicket;
pub const DecodePlan = inclusive_cache.DecodePlan;
pub const CacheStats = inclusive_cache.Stats;
pub const InclusiveCache = inclusive_cache.InclusiveCache;

pub const Bank = wave_prefill.Bank;
pub const BankState = wave_prefill.BankState;
pub const FenceToken = wave_prefill.FenceToken;
pub const WaveGroup = wave_prefill.WaveGroup;
pub const WavePlan = wave_prefill.WavePlan;
pub const WaveConfig = wave_prefill.WaveConfig;
pub const WaveError = wave_prefill.WaveError;
pub const WaveStats = wave_prefill.WaveStats;
pub const WavePrefillScheduler = wave_prefill.WavePrefillScheduler;

test {
    _ = @import("espa_expert_stream_test.zig");
    _ = @import("espa_expert_stream_sim_test.zig");
}
