//! Selection launch geometry shared by the fresh and MTP reuse paths.
pub const cluster: u32 = 8;
pub const cluster_rows: usize = 3;
pub const cluster_blocks: usize = 32768;

pub fn clustered(m: usize, ends: usize, index_ratio: usize) bool {
    return m <= cluster_rows and ends / index_ratio >= cluster_blocks;
}

pub fn useCluster(m: usize, ends: usize, index_ratio: usize, capturing: bool) bool {
    return !capturing and clustered(m, ends, index_ratio);
}
