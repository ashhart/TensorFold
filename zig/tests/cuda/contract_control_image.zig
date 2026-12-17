//! The planted CUDA contract control image, kept beside the runner for the 600-line cap.
pub const controls align(16) = @embedFile("fatbin_contract_controls").*;
