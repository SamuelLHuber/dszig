//! The generated program receives only bounded input and capability RPC.
//! This module is not a sandbox: the worker MUST install the kernel policy
//! before calling generated code. Even forged frames are checked by the host.
const standard = @import("std");
const linux = standard.os.linux;
const protocol = @import("generated_zig_protocol.zig");

/// Pure algorithms, formatting and JSON may use caller-provisioned fixed storage.
/// OS calls reachable through std remain subject to the worker's syscall policy.
pub const std = standard;
pub const bytes_max = protocol.payload_bytes_max;
pub const Error = protocol.Error || error{
    GuestReadFailed,
    GuestWriteFailed,
    GuestEndOfStream,
    GuestInterrupted,
    UnexpectedFrame,
    HostRejected,
    AlreadyStarted,
    NotStarted,
    AlreadyFinished,
};

/// Construct in place before applying the worker's execution policy. No guest
/// method allocates, maps memory, starts threads or opens a file or socket.
pub const Context = struct {
    input_buffer: [bytes_max]u8 = undefined,
    reply_buffer: [bytes_max]u8 = undefined,
    reply_arena: [4 * bytes_max]u8 = undefined,
    rpc_buffer: [bytes_max]u8 = undefined,
    stdout_buffer: [bytes_max]u8 = undefined,
    state_buffer: [bytes_max]u8 = undefined,
    submit_buffer: [bytes_max]u8 = undefined,
    input_bytes: u32 = 0,
    reply_bytes: u32 = 0,
    reply_arena_used: u32 = 0,
    stdout_bytes: u32 = 0,
    state_bytes: u32 = 0,
    submit_bytes: u32 = 0,
    state_updated: bool = false,
    submitted: bool = false,
    started: bool = false,
    finished: bool = false,

    pub fn start(context: *Context) Error!void {
        if (context.started) return error.AlreadyStarted;
        const header = try receiveHeader();
        if (header.kind != .input) return error.UnexpectedFrame;
        try readAll(context.input_buffer[0..header.payload_bytes]);
        context.input_bytes = header.payload_bytes;
        context.started = true;
    }

    pub fn input(context: *const Context) Error![]const u8 {
        if (!context.started) return error.NotStarted;
        return context.input_buffer[0..context.input_bytes];
    }

    /// Append text to the turn's captured observation output (like Python `print()`).
    pub fn print(context: *Context, text: []const u8) Error!void {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        const remaining = bytes_max - context.stdout_bytes;
        if (text.len > remaining) return error.FrameCapacityExceeded;
        @memcpy(context.stdout_buffer[context.stdout_bytes..][0..text.len], text);
        context.stdout_bytes += @intCast(text.len);
    }

    /// Format and append text to the turn's captured observation output.
    pub fn printFmt(context: *Context, comptime fmt: []const u8, args: anytype) Error!void {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        const written = standard.fmt.bufPrint(
            context.stdout_buffer[context.stdout_bytes..],
            fmt,
            args,
        ) catch return error.FrameCapacityExceeded;
        context.stdout_bytes += @intCast(written.len);
    }

    /// Persist a JSON value as the REPL state for subsequent turns.
    pub fn setState(context: *Context, state_json: []const u8) Error!void {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        if (state_json.len == 0 or state_json.len > bytes_max) return error.FrameCapacityExceeded;
        @memcpy(context.state_buffer[0..state_json.len], state_json);
        context.state_bytes = @intCast(state_json.len);
        context.state_updated = true;
    }

    /// Query the host for the full REPL conversation/trajectory `History` JSON.
    pub fn history(context: *Context) Error![]const u8 {
        return context.tool("__dszig_history", "{}");
    }

    /// Call the host sub-LLM with a plain text prompt (`llm_query(prompt)`).
    pub fn llmQuery(context: *Context, prompt: []const u8) Error![]const u8 {
        var writer = standard.Io.Writer.fixed(&context.rpc_buffer);
        writer.writeAll("{\"prompt\":") catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, prompt) catch return error.FrameCapacityExceeded;
        writer.writeByte('}') catch return error.FrameCapacityExceeded;
        return context.tool("__dszig_llm_query", writer.buffered());
    }

    /// Call the host sub-LLM concurrently over a JSON array of prompt strings
    /// (`llm_query_batched(prompts)`).
    pub fn llmQueryBatched(context: *Context, prompts_json_array: []const u8) Error![]const u8 {
        return context.tool("__dszig_llm_query_batched", prompts_json_array);
    }

    /// Run a host-bridged `dspy.Predict` over a dynamic signature string.
    pub fn predict(
        context: *Context,
        signature_str: []const u8,
        instructions: []const u8,
        inputs_json: []const u8,
    ) Error![]const u8 {
        return context.callSubModule("__dszig_predict", signature_str, instructions, inputs_json, null);
    }

    /// Run a host-bridged `dspy.ChainOfThought` over a dynamic signature string.
    pub fn chainOfThought(
        context: *Context,
        signature_str: []const u8,
        instructions: []const u8,
        inputs_json: []const u8,
    ) Error![]const u8 {
        return context.callSubModule("__dszig_cot", signature_str, instructions, inputs_json, null);
    }

    /// Run a host-bridged `dspy.ReAct` over a dynamic signature string and optional
    /// JSON array of host tool names (e.g. `["search","calc"]`).
    pub fn reAct(
        context: *Context,
        signature_str: []const u8,
        instructions: []const u8,
        inputs_json: []const u8,
        tools_json_array: ?[]const u8,
    ) Error![]const u8 {
        return context.callSubModule("__dszig_react", signature_str, instructions, inputs_json, tools_json_array);
    }

    /// Run a recursive host-bridged `dspy.RLM` sub-agent on the same interpreter backend.
    pub fn rlm(
        context: *Context,
        signature_str: []const u8,
        instructions: []const u8,
        inputs_json: []const u8,
    ) Error![]const u8 {
        return context.callSubModule("__dszig_rlm", signature_str, instructions, inputs_json, null);
    }

    fn callSubModule(
        context: *Context,
        cap_name: []const u8,
        signature_str: []const u8,
        instructions: []const u8,
        inputs_json: []const u8,
        tools_json_array: ?[]const u8,
    ) Error![]const u8 {
        var writer = standard.Io.Writer.fixed(&context.rpc_buffer);
        writer.writeAll("{\"signature\":") catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, signature_str) catch return error.FrameCapacityExceeded;
        writer.writeAll(",\"instructions\":") catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, instructions) catch return error.FrameCapacityExceeded;
        writer.writeAll(",\"inputs\":") catch return error.FrameCapacityExceeded;
        writer.writeAll(if (inputs_json.len > 0) inputs_json else "{}") catch return error.FrameCapacityExceeded;
        if (tools_json_array) |tools_arr| {
            writer.writeAll(",\"tools\":") catch return error.FrameCapacityExceeded;
            writer.writeAll(tools_arr) catch return error.FrameCapacityExceeded;
        }
        writer.writeByte('}') catch return error.FrameCapacityExceeded;
        return context.tool(cap_name, writer.buffered());
    }

    /// Submit final output JSON and end the RLM/Flex run (`SUBMIT(...)`).
    pub fn submit(context: *Context, output_json: []const u8) Error!void {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        if (output_json.len == 0 or output_json.len > bytes_max) return error.FrameCapacityExceeded;
        @memcpy(context.submit_buffer[0..output_json.len], output_json);
        context.submit_bytes = @intCast(output_json.len);
        context.submitted = true;
        try context.finishTurn();
    }

    /// Lazily submit a persisted REPL state variable by key for a single output
    /// field (`FINAL_VAR` equivalent): the host resolves `state_key` from the
    /// persisted state object without copying large values through the guest.
    pub fn submitVar(context: *Context, output_field: []const u8, state_key: []const u8) Error!void {
        var writer = standard.Io.Writer.fixed(&context.submit_buffer);
        writer.writeAll("{\"__dszig_submit_var__\":{") catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, output_field) catch return error.FrameCapacityExceeded;
        writer.writeByte(':') catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, state_key) catch return error.FrameCapacityExceeded;
        writer.writeAll("}}") catch return error.FrameCapacityExceeded;
        context.submit_bytes = @intCast(writer.buffered().len);
        context.submitted = true;
        try context.finishTurn();
    }

    /// Lazily submit multiple output fields mapped to persisted state keys:
    /// `mapping_json` is a JSON object `{"<output_field>":"<state_key>", ...}`.
    pub fn submitVars(context: *Context, mapping_json: []const u8) Error!void {
        var writer = standard.Io.Writer.fixed(&context.submit_buffer);
        writer.writeAll("{\"__dszig_submit_var__\":") catch return error.FrameCapacityExceeded;
        writer.writeAll(mapping_json) catch return error.FrameCapacityExceeded;
        writer.writeByte('}') catch return error.FrameCapacityExceeded;
        context.submit_bytes = @intCast(writer.buffered().len);
        context.submitted = true;
        try context.finishTurn();
    }

    /// Finalize an RLM turn by sending the structured envelope containing
    /// captured `stdout`, optional updated `state`, and optional `output`.
    pub fn finishTurn(context: *Context) Error!void {
        if (context.finished) return;
        var writer = standard.Io.Writer.fixed(&context.rpc_buffer);
        writer.writeAll("{\"__dszig_turn__\":true,\"stdout\":") catch return error.FrameCapacityExceeded;
        writeJsonString(&writer, context.stdout_buffer[0..context.stdout_bytes]) catch return error.FrameCapacityExceeded;
        if (context.state_updated) {
            writer.writeAll(",\"state\":") catch return error.FrameCapacityExceeded;
            writer.writeAll(context.state_buffer[0..context.state_bytes]) catch return error.FrameCapacityExceeded;
        }
        if (context.submitted) {
            writer.writeAll(",\"submitted\":true,\"output\":") catch return error.FrameCapacityExceeded;
            writer.writeAll(context.submit_buffer[0..context.submit_bytes]) catch return error.FrameCapacityExceeded;
        } else {
            writer.writeAll(",\"submitted\":false") catch return error.FrameCapacityExceeded;
        }
        writer.writeByte('}') catch return error.FrameCapacityExceeded;
        try context.finish(writer.buffered());
    }

    /// Reply bytes borrow fixed Context storage until the next tool call.
    /// The argument is sent completely before that storage is overwritten.
    pub fn tool(context: *Context, name: []const u8, argument: []const u8) Error![]const u8 {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        if (name.len == 0) return error.InvalidToolName;
        if (name.len > protocol.tool_name_bytes_max) return error.InvalidToolName;
        if (argument.len == 0) return error.InvalidToolCall;
        const payload_bytes = standard.math.add(usize, 2 + name.len, argument.len) catch
            return error.FrameCapacityExceeded;
        if (payload_bytes > bytes_max) return error.FrameCapacityExceeded;
        try sendHeader(.tool_call, @intCast(payload_bytes));
        var name_length: [2]u8 = undefined;
        standard.mem.writeInt(u16, &name_length, @intCast(name.len), .big);
        try writeAll(&name_length);
        try writeAll(name);
        try writeAll(argument);
        const response = try receiveHeader();
        context.reply_bytes = 0;
        if (response.kind != .tool_reply and response.kind != .failure) return error.UnexpectedFrame;
        try readAll(context.reply_buffer[0..response.payload_bytes]);
        context.reply_bytes = response.payload_bytes;
        if (response.kind == .failure) return error.HostRejected;
        const reply = context.reply_buffer[0..context.reply_bytes];
        const remaining = context.reply_arena.len - context.reply_arena_used;
        if (reply.len <= remaining) {
            const start_idx = context.reply_arena_used;
            @memcpy(context.reply_arena[start_idx..][0..reply.len], reply);
            context.reply_arena_used += @intCast(reply.len);
            return context.reply_arena[start_idx..][0..reply.len];
        }
        return reply;
    }

    /// Sending Finish does not publish a result: the host waits for successful
    /// process exit and complete process-tree cleanup before retaining output.
    pub fn finish(context: *Context, result: []const u8) Error!void {
        if (!context.started) return error.NotStarted;
        if (context.finished) return error.AlreadyFinished;
        if (result.len > bytes_max) return error.FrameCapacityExceeded;
        try sendHeader(.finish, @intCast(result.len));
        try writeAll(result);
        context.finished = true;
    }

    pub fn lastReply(context: *const Context) []const u8 {
        return context.reply_buffer[0..context.reply_bytes];
    }
};

fn receiveHeader() Error!protocol.Header {
    var bytes: [protocol.header_bytes]u8 = undefined;
    try readAll(&bytes);
    return protocol.Header.decode(&bytes);
}

fn sendHeader(kind: protocol.Kind, payload_bytes: u32) Error!void {
    const header = try (protocol.Header{ .kind = kind, .payload_bytes = payload_bytes }).encode();
    try writeAll(&header);
}

fn readAll(destination: []u8) Error!void {
    var offset: usize = 0;
    var interruptions: u8 = 0;
    while (offset < destination.len) {
        const result = linux.syscall3(.read, 0, @intFromPtr(destination[offset..].ptr), destination.len - offset);
        if (interrupted(result)) {
            if (interruptions == 64) return error.GuestInterrupted;
            interruptions += 1;
            continue;
        }
        if (result > destination.len - offset) return error.GuestReadFailed;
        if (result == 0) return error.GuestEndOfStream;
        offset += result;
    }
    standard.debug.assert(offset == destination.len);
}

fn writeAll(source: []const u8) Error!void {
    var offset: usize = 0;
    var interruptions: u8 = 0;
    while (offset < source.len) {
        const result = linux.syscall3(.write, 1, @intFromPtr(source[offset..].ptr), source.len - offset);
        if (interrupted(result)) {
            if (interruptions == 64) return error.GuestInterrupted;
            interruptions += 1;
            continue;
        }
        if (result > source.len - offset) return error.GuestWriteFailed;
        if (result == 0) return error.GuestWriteFailed;
        offset += result;
    }
    standard.debug.assert(offset == source.len);
}

fn interrupted(result: usize) bool {
    return result == 0 -% @as(usize, @backingInt(linux.E.INTR));
}

fn writeJsonString(writer: *standard.Io.Writer, text: []const u8) !void {
    try writer.writeByte('"');
    for (text) |byte| {
        switch (byte) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x08 => try writer.writeAll("\\b"),
            0x0c => try writer.writeAll("\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try writer.print("\\u{x:0>4}", .{byte}),
            else => try writer.writeByte(byte),
        }
    }
    try writer.writeByte('"');
}
