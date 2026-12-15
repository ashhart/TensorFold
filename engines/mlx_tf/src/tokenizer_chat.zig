//! tokenizer: formatChatStyleMessages, formatChatMessages in their own module.
const owner_mod = @import("tokenizer.zig");
const Tokenizer = owner_mod.Tokenizer;
const std = owner_mod.std;
const ChatMessage = owner_mod.Tokenizer.ChatMessage;
const deinit = owner_mod.Tokenizer.deinit;

fn addLen(total: *usize, n: usize) error{OutOfMemory}!void {
    total.* = std.math.add(usize, total.*, n) catch return error.OutOfMemory;
}

fn chatStyleCapacity(
    self: *const Tokenizer,
    msgs: []const ChatMessage,
    add_gen_prompt: bool,
    enable_thinking: bool,
) error{OutOfMemory}!usize {
    var total: usize = 0;
    switch (self.chat_style) {
        .llama3 => {
            try addLen(&total, "<|begin_of_text|>".len);
            for (msgs) |msg| {
                try addLen(&total, "<|start_header_id|>".len + "<|end_header_id|>\n\n".len + "<|eot_id|>".len);
                try addLen(&total, msg.role.len);
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) try addLen(&total, "<|start_header_id|>assistant<|end_header_id|>\n\n".len);
        },
        .mistral => {
            try addLen(&total, "<s>".len);
            var sys_prefix: []const u8 = "";
            var sys_used = false;
            for (msgs) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    sys_prefix = msg.content;
                } else if (std.mem.eql(u8, msg.role, "user")) {
                    try addLen(&total, "[INST] ".len + " [/INST]".len);
                    if (sys_prefix.len > 0 and !sys_used) {
                        try addLen(&total, sys_prefix.len);
                        try addLen(&total, "\n\n".len);
                        sys_used = true;
                    }
                    try addLen(&total, msg.content.len);
                } else {
                    try addLen(&total, " ".len + "</s>".len);
                    try addLen(&total, msg.content.len);
                }
            }
        },
        .gemma => {
            try addLen(&total, "<bos>".len);
            var sys_prefix: []const u8 = "";
            var sys_used = false;
            for (msgs) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    sys_prefix = msg.content;
                    continue;
                }
                const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                try addLen(&total, "<start_of_turn>".len + 1 + "<end_of_turn>\n".len);
                try addLen(&total, role_s.len);
                if (sys_prefix.len > 0 and !sys_used and std.mem.eql(u8, role_s, "user")) {
                    try addLen(&total, sys_prefix.len);
                    try addLen(&total, "\n\n".len);
                    sys_used = true;
                }
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) try addLen(&total, "<start_of_turn>model\n".len);
        },
        .gemma4 => {
            try addLen(&total, "<bos>".len);
            for (msgs) |msg| {
                const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                try addLen(&total, "<|turn>".len + 1 + "<turn|>\n".len);
                try addLen(&total, role_s.len);
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) try addLen(&total, "<|turn>model\n".len);
        },
        .deepseek => {
            try addLen(&total, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>".len);
            for (msgs) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    try addLen(&total, msg.content.len);
                    try addLen(&total, "\n\n".len);
                } else if (std.mem.eql(u8, msg.role, "user")) {
                    try addLen(&total, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>".len);
                    try addLen(&total, msg.content.len);
                } else {
                    try addLen(&total, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>".len + "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>".len);
                    try addLen(&total, msg.content.len);
                }
            }
            if (add_gen_prompt) {
                try addLen(&total, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>".len);
                if (self.has_think_token) {
                    try addLen(&total, if (enable_thinking) "<think>\n".len else "<think>\n\n</think>\n\n".len);
                }
            }
        },
        .glm => {
            try addLen(&total, "[gMASK]<sop>".len);
            for (msgs) |msg| {
                if (std.mem.eql(u8, msg.role, "system")) {
                    try addLen(&total, "<|system|>\n".len);
                } else if (std.mem.eql(u8, msg.role, "assistant")) {
                    try addLen(&total, "<|assistant|>\n".len);
                } else {
                    try addLen(&total, "<|user|>\n".len);
                }
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) try addLen(&total, "<|assistant|>\n".len);
        },
        .lfm2 => {
            try addLen(&total, "<|startoftext|>".len);
            for (msgs) |msg| {
                try addLen(&total, "<|im_start|>".len + 1 + "<|im_end|>\n".len);
                try addLen(&total, msg.role.len);
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) try addLen(&total, "<|im_start|>assistant\n".len);
        },
        .qwen => {
            for (msgs) |msg| {
                try addLen(&total, "<|im_start|>".len + 1 + "<|im_end|>\n".len);
                try addLen(&total, msg.role.len);
                try addLen(&total, msg.content.len);
            }
            if (add_gen_prompt) {
                if (self.has_think_token) {
                    try addLen(&total, if (enable_thinking) "<|im_start|>assistant\n<think>\n".len else "<|im_start|>assistant\n<think>\n\n</think>\n\n".len);
                } else {
                    try addLen(&total, "<|im_start|>assistant\n".len);
                }
            }
        },
    }
    return total;
}

pub const Methods = struct {
    pub fn formatChatStyleMessages(
        self: *const Tokenizer,
        a: std.mem.Allocator,
        msgs: []const ChatMessage,
        add_gen_prompt: bool,
        enable_thinking: bool,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacityPrecise(a, try chatStyleCapacity(self, msgs, add_gen_prompt, enable_thinking));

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
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "\n\n");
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
        var total: usize = 0;
        for (msgs) |msg| {
            try addLen(&total, "<|im_start|>".len + 1 + "<|im_end|>\n".len);
            try addLen(&total, msg.role.len);
            try addLen(&total, msg.content.len);
        }
        if (add_gen_prompt) {
            try addLen(&total, if (enable_thinking) "<|im_start|>assistant\n<think>\n".len else "<|im_start|>assistant\n<think>\n\n</think>\n\n".len);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.ensureTotalCapacityPrecise(a, total);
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
