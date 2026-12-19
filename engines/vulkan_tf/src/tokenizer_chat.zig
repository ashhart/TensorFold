//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const Tokenizer = owner.Tokenizer;
const ChatMessage = Tokenizer.ChatMessage;

pub const Methods = struct {
    pub fn turnEndToken(self: *const Tokenizer) []const u8 {
        return switch (self.chat_style) {
            .llama3 => "<|eot_id|>",
            .gemma => "<end_of_turn>",
            .gemma4 => "<turn|>",
            .mistral, .mistral5 => "[/INST]",
            .deepseek => "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            .glm => "<|user|>",
            .qwen, .lfm2 => "<|im_end|>",
            .inkling2 => "<|content_model_end_sampling|>",
        };
    }

    pub fn formatChat(self: *const Tokenizer, a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        const one = [1]ChatMessage{.{ .role = "user", .content = user_prompt }};
        return self.formatChatStyleMessages(a, &one, true, enable_thinking);
    }

    pub fn formatChatPrompt(a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        if (enable_thinking) {
            return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n", .{user_prompt});
        }
        return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{user_prompt});
    }

    pub fn formatChatStyleMessages(
        self: *const Tokenizer,
        a: std.mem.Allocator,
        msgs: []const ChatMessage,
        add_gen_prompt: bool,
        enable_thinking: bool,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);

        switch (self.chat_style) {
            .llama3 => {
                try out.appendSlice(a, "<|begin_of_text|>");
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|start_header_id|>");
                    try out.appendSlice(a, msg.role);
                    try out.appendSlice(a, "<|end_header_id|>\n\n");
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|eot_id|>");
                }
                if (add_gen_prompt) {
                    try out.appendSlice(a, "<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            },
            .mistral5 => {
                try out.appendSlice(a, "<s>");
                var idx: usize = 0;
                var sys_buf: std.ArrayList(u8) = .empty;
                defer sys_buf.deinit(a);
                while (idx < msgs.len) : (idx += 1) {
                    if (!std.mem.eql(u8, msgs[idx].role, "system") and !std.mem.eql(u8, msgs[idx].role, "developer")) break;
                    if (msgs[idx].content.len > 0) {
                        if (sys_buf.items.len > 0) try sys_buf.appendSlice(a, "\n\n");
                        try sys_buf.appendSlice(a, msgs[idx].content);
                    }
                }
                if (sys_buf.items.len > 0) {
                    try out.appendSlice(a, "[SYSTEM_PROMPT]");
                    try out.appendSlice(a, sys_buf.items);
                    try out.appendSlice(a, "[/SYSTEM_PROMPT]");
                }
                if (enable_thinking) {
                    try out.appendSlice(a, "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]");
                }
                while (idx < msgs.len) : (idx += 1) {
                    const msg = msgs[idx];
                    if (std.mem.eql(u8, msg.role, "user")) {
                        try out.appendSlice(a, "[INST]");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "[/INST]");
                    } else if (std.mem.eql(u8, msg.role, "assistant")) {
                        try out.appendSlice(a, msg.content);
                        if (add_gen_prompt or idx + 1 < msgs.len) try out.appendSlice(a, "</s>");
                    } else if (std.mem.eql(u8, msg.role, "tool")) {
                        try out.appendSlice(a, "[TOOL_RESULTS][TOOL_CONTENT]");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "[/TOOL_RESULTS]");
                    } else if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                        try out.appendSlice(a, "[SYSTEM_PROMPT]");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "[/SYSTEM_PROMPT]");
                    }
                }
                if (add_gen_prompt and !enable_thinking) {
                    try out.appendSlice(a, "[THINK][/THINK]");
                }
            },
            .mistral => {
                try out.appendSlice(a, "<s>");
                var sys_prefix: []const u8 = "";
                var sys_used = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        sys_prefix = msg.content;
                    } else if (std.mem.eql(u8, msg.role, "user")) {
                        try out.appendSlice(a, "[INST] ");
                        if (sys_prefix.len > 0 and !sys_used) {
                            try out.appendSlice(a, sys_prefix);
                            try out.appendSlice(a, "\n\n");
                            sys_used = true;
                        }
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, " [/INST]");
                    } else {
                        try out.appendSlice(a, " ");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "</s>");
                    }
                }
            },
            .gemma => {
                try out.appendSlice(a, "<bos>");
                var sys_prefix: []const u8 = "";
                var sys_used = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        sys_prefix = msg.content;
                        continue;
                    }
                    const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                    try out.appendSlice(a, "<start_of_turn>");
                    try out.appendSlice(a, role_s);
                    try out.append(a, '\n');
                    if (sys_prefix.len > 0 and !sys_used and std.mem.eql(u8, role_s, "user")) {
                        try out.appendSlice(a, sys_prefix);
                        try out.appendSlice(a, "\n\n");
                        sys_used = true;
                    }
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<end_of_turn>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<start_of_turn>model\n");
            },
            .gemma4 => {
                try out.appendSlice(a, "<bos>");
                for (msgs) |msg| {
                    const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                    try out.appendSlice(a, "<|turn>");
                    try out.appendSlice(a, role_s);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<turn|>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|turn>model\n");
            },
            .deepseek => {
                try out.appendSlice(a, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
                // The template puts every system message right after BOS, "\n\n" between them and nothing after
                var systems: usize = 0;
                for (msgs) |msg| {
                    if (!std.mem.eql(u8, msg.role, "system")) continue;
                    if (systems > 0) try out.appendSlice(a, "\n\n");
                    systems += 1;
                    try out.appendSlice(a, msg.content);
                }
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        continue;
                    } else if (std.mem.eql(u8, msg.role, "user")) {
                        try out.appendSlice(a, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>");
                        try out.appendSlice(a, msg.content);
                    } else {
                        try out.appendSlice(a, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
                    }
                }
                if (add_gen_prompt) {
                    try out.appendSlice(a, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
                    if (self.has_think_token) {
                        if (enable_thinking) {
                            try out.appendSlice(a, "<think>\n");
                        } else {
                            try out.appendSlice(a, "<think>\n\n</think>\n\n");
                        }
                    }
                }
            },
            .glm => {
                try out.appendSlice(a, "[gMASK]<sop>");
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, "<|system|>\n");
                    } else if (std.mem.eql(u8, msg.role, "assistant")) {
                        try out.appendSlice(a, "<|assistant|>\n");
                    } else {
                        try out.appendSlice(a, "<|user|>\n");
                    }
                    try out.appendSlice(a, msg.content);
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|assistant|>\n");
            },
            .lfm2 => {
                try out.appendSlice(a, "<|startoftext|>");
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|im_start|>");
                    try out.appendSlice(a, msg.role);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|im_end|>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|im_start|>assistant\n");
            },
            .inkling2 => {
                const effort = if (enable_thinking) "0.9" else "none";
                var has_sys = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        has_sys = true;
                        break;
                    }
                }
                if (!has_sys) {
                    try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
                    try out.appendSlice(a, effort);
                    try out.appendSlice(a, "<|end_message|>");
                }
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, "<|message_system|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        if (std.mem.indexOf(u8, msg.content, "Thinking effort level:") == null) {
                            if (msg.content.len > 0) try out.append(a, '\n');
                            try out.appendSlice(a, "Thinking effort level: ");
                            try out.appendSlice(a, effort);
                        }
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (std.mem.eql(u8, msg.role, "assistant") or std.mem.eql(u8, msg.role, "model")) {
                        try out.appendSlice(a, "<|message_model|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (std.mem.eql(u8, msg.role, "tool")) {
                        try out.appendSlice(a, "<|message_tool|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    } else {
                        try out.appendSlice(a, "<|message_user|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    }
                }
            },
            .qwen => {
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|im_start|>");
                    try out.appendSlice(a, msg.role);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|im_end|>\n");
                }
                if (add_gen_prompt) {
                    if (self.has_think_token) {
                        if (enable_thinking) {
                            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n");
                        } else {
                            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
                        }
                    } else {
                        try out.appendSlice(a, "<|im_start|>assistant\n");
                    }
                }
            },
        }
        return out.toOwnedSlice(a);
    }

    pub fn formatChatMessages(a: std.mem.Allocator, msgs: []const ChatMessage, add_gen_prompt: bool, enable_thinking: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (msgs) |msg| {
            try out.appendSlice(a, "<|im_start|>");
            try out.appendSlice(a, msg.role);
            try out.append(a, '\n');
            try out.appendSlice(a, msg.content);
            try out.appendSlice(a, "<|im_end|>\n");
        }
        if (add_gen_prompt) {
            if (enable_thinking) {
                try out.appendSlice(a, "<|im_start|>assistant\n<think>\n");
            } else {
                try out.appendSlice(a, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
            }
        }
        return out.toOwnedSlice(a);
    }
};
