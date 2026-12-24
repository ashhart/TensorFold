//! Deterministic TP reduce: chunk-pipelined, summed in ascending rank order, the same bits for any arrival order.
pub const schedule = @import("schedule.zig");
pub const accumulator = @import("accumulator.zig");
pub const reducer = @import("reducer.zig");
pub const Schedule = schedule.Schedule;
pub const Accumulator = accumulator.Accumulator;
pub const Reducer = reducer.Reducer;

test {
    _ = @import("schedule_test.zig");
    _ = @import("accumulator_test.zig");
    _ = @import("reducer_test.zig");
}
