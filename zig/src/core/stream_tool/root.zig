//! Byte-split-proof incremental parser for streamed thinking, prose and tool calls (OpenAI and Anthropic SSE).

pub const events = @import("events.zig");
pub const parser = @import("parser.zig");
pub const dialects = @import("dialects.zig");

pub const StreamEvent = events.StreamEvent;
pub const Sink = events.Sink;
pub const Collector = events.Collector;
pub const StreamParser = parser.StreamParser;
pub const Config = parser.Config;
pub const Typer = @import("types.zig").Typer;

test {
    _ = events;
    _ = parser;
    _ = dialects;
    _ = @import("boundary.zig");
    _ = @import("json_value.zig");
    _ = @import("stream_tool_test.zig");
    _ = @import("stream_tool_bounds_test.zig");
    _ = @import("closure_test.zig");
    _ = @import("typed_value_test.zig");
}
