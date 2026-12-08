//! Prompt adapters: DSPy 3.5.0 XMLAdapter and explicit ChatAdapter,
//! JSONAdapter and TwoStepAdapter. They turn (signature view, demos, inputs) into chat
//! messages and parse an LM completion back into an output record.
//!
//! Upstream (DSPy 3.5.0): dspy/adapters/base.py, dspy/adapters/chat_adapter.py, dspy/adapters/json_adapter.py, dspy/adapters/two_step_adapter.py, dspy/utils/exceptions.py

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Value = @import("runtime_value.zig").Value;
const Writer = std.Io.Writer;
const inference = @import("inference.zig");
const tool = @import("tool.zig");

const pyjson = @import("pyjson.zig");
const unicode = @import("unicode.zig");
pub const XmlAdapter = @import("xml.zig").XmlAdapter;
const History = @import("history.zig").History;
const signature = @import("signature.zig");
const value = @import("value.zig");
const Field = signature.Field;
const Record = value.Record;

pub const Role = enum {
    system,
    user,
    assistant,
    tool,

    pub fn name(role: Role) []const u8 {
        return @tagName(role);
    }
};

pub const Content = @import("message_content.zig").Content;

pub const Message = struct {
    role: Role,
    content: Content,
    reasoning: ?[]const u8 = null,
    tool_calls: []const inference.ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
    continuation: []const inference.Continuation = &.{},
    /// Recorded tool-result name, when supplied by the adapter or caller.
    tool_result_name: ?[]const u8 = null,

    // A missing name must not change the JSON used for existing cache keys.
    pub fn jsonStringify(self: Message, writer: *std.json.Stringify) std.Io.Writer.Error!void {
        try writer.beginObject();
        const fields = @typeInfo(Message).@"struct";
        inline for (fields.field_names, fields.field_types) |field, T| {
            const omit_null = std.mem.eql(u8, field, "tool_result_name") or !writer.options.emit_null_optional_fields;
            const field_value = @field(self, field);
            const emit = if (@typeInfo(T) == .optional) !omit_null or field_value != null else true;
            if (emit) {
                try writer.objectField(field);
                try writer.write(field_value);
            }
        }
        try writer.endObject();
    }
};

/// Runtime view of a signature, after instruction/description overrides
/// loaded from state or set by an optimizer.
pub const View = struct {
    instructions: []const u8,
    inputs: []const Field,
    outputs: []const Field,
    use_native_function_calling: bool = false,

    pub fn hasField(view: View, field_name: []const u8) bool {
        return view.findOutput(field_name) != null or view.findInput(field_name) != null;
    }

    pub fn findOutput(view: View, field_name: []const u8) ?Field {
        for (view.outputs) |f| if (std.mem.eql(u8, f.name, field_name)) return f;
        return null;
    }

    pub fn findInput(view: View, field_name: []const u8) ?Field {
        for (view.inputs) |f| if (std.mem.eql(u8, f.name, field_name)) return f;
        return null;
    }
};

pub const Error = error{ AdapterParse, JsonTooDeep } || value.ParseError;

/// DSPy AdapterParseError payload for one failed parse. Both members borrow:
/// the text from the parsed completion, the record from the parse arena.
pub const ParseFailure = struct {
    /// JSONAdapter reports its extracted object span instead of the completion.
    completion_text: []const u8 = "",
    /// Null for unusable structure and Chat/XML invalid values. JSON type
    /// failures retain converted predecessors and raw remaining values.
    parsed_result: ?Record = null,
};

fn fail(failure: ?*ParseFailure, completion_text: []const u8, parsed_result: ?Record) error{AdapterParse} {
    if (failure) |f| f.* = .{ .completion_text = completion_text, .parsed_result = parsed_result };
    return error.AdapterParse;
}

/// Expand media where DSPy constructs user/tool parts; assistant/system stay text.
pub fn renderedContent(arena: Allocator, rendered: []const u8) Error!Content {
    return Content.fromRendered(arena, rendered) catch |err| return switch (err) {
        error.InvalidContent => error.AdapterParse,
        error.JsonTooDeep => error.JsonTooDeep,
        error.OutOfMemory => error.OutOfMemory,
    };
}

pub const Adapter = enum {
    chat,
    json,
    xml,
    two_step,

    pub const HistoryRename = struct { from: []const u8, to: []const u8 };

    pub fn format(adapter: Adapter, arena: Allocator, view: View, demos: []const Record, inputs: *const Record) Error![]Message {
        return adapter.formatWithHistoryRenames(arena, view, demos, inputs, &.{});
    }

    pub fn formatWithHistoryRenames(adapter: Adapter, arena: Allocator, view: View, demos: []const Record, inputs: *const Record, renames: []const HistoryRename) Error![]Message {
        var messages: std.ArrayList(Message) = .empty;
        const xml_structure = if (adapter == .xml) try @import("xml.zig").XmlAdapter.fieldStructure(arena, view.outputs) else null;
        try messages.append(arena, .{ .role = .system, .content = .{ .text = try systemMessage(adapter, arena, view, xml_structure) } });
        try formatDemos(adapter, arena, view, demos, &messages);
        if (adapter == .two_step) {
            try messages.append(arena, .{ .role = .user, .content = try renderedContent(arena, try twoStepFields(arena, view.inputs, inputs, "")) });
            return messages.items;
        }
        var current_view = view;
        for (view.inputs) |field| {
            if (!std.mem.eql(u8, field.type_name, "History")) continue;
            var ordinary: std.ArrayList(Field) = .empty;
            for (view.inputs) |input_field| {
                if (!std.mem.eql(u8, input_field.type_name, "History")) try ordinary.append(arena, input_field);
            }
            current_view.inputs = ordinary.items;
            break;
        }
        for (view.inputs) |field| {
            if (!std.mem.eql(u8, field.type_name, "History")) continue;
            const history_value = inputs.get(field.name) orelse continue;
            const history = try History.fromValue(arena, history_value);
            try messages.appendSlice(arena, try history.formatWithRenames(adapter, arena, current_view, renames));
        }
        const content = try userMessageContent(adapter, arena, current_view, inputs, "", true, xml_structure);
        if (!content.isEmpty()) try messages.append(arena, .{ .role = .user, .content = content });
        return messages.items;
    }

    /// DSPy training-data projection, not an LM request or a training job.
    /// Containers and encoded media use the caller's arena; text leaves borrow.
    pub fn formatFinetuneData(
        adapter: Adapter,
        arena: Allocator,
        io: std.Io,
        view: View,
        demos: []const Record,
        inputs: *const Record,
        outputs: *const Record,
    ) !Value {
        switch (adapter) {
            .json => return error.FinetuneNotImplemented,
            .two_step => return error.MissingFinetuneFormatter,
            .chat, .xml => {},
        }
        const prompt = try adapter.format(arena, view, demos, inputs);
        const assistant = try formatAssistant(adapter, arena, view, outputs);
        var messages: @import("runtime_value.zig").Array = .init(arena);
        try messages.ensureTotalCapacity(prompt.len + 1);
        for (prompt) |message| {
            var projected: Record = .empty;
            try projected.ensureTotalCapacity(arena, @as(usize, 2) +
                @intFromBool(message.tool_call_id != null) +
                @intFromBool(message.tool_calls.len != 0));
            projected.putAssumeCapacity("role", .{ .string = message.role.name() });
            projected.putAssumeCapacity(
                "content",
                if (message.role == .assistant and message.tool_calls.len != 0 and message.content.isEmpty())
                    .null
                else
                    try message.content.toOpenAIChatValue(arena, io),
            );
            if (message.tool_call_id) |id| {
                assert(message.role == .tool);
                projected.putAssumeCapacity("tool_call_id", .{ .string = id });
            }
            if (message.tool_calls.len != 0) {
                assert(message.role == .assistant);
                var calls: @import("runtime_value.zig").Array = .init(arena);
                try calls.ensureTotalCapacity(message.tool_calls.len);
                for (message.tool_calls) |call| {
                    calls.appendAssumeCapacity(@import("lm.zig").OpenAI.toolCallValue(
                        arena,
                        .chat_completions,
                        call,
                    ) catch |err| return if (err == error.LMFailure) error.UnsupportedFeature else err);
                }
                projected.putAssumeCapacity("tool_calls", .{ .array = calls });
            }
            messages.appendAssumeCapacity(.{ .object = projected });
        }
        var answer: Record = .empty;
        try answer.ensureTotalCapacity(arena, 2);
        answer.putAssumeCapacity("role", .{ .string = "assistant" });
        answer.putAssumeCapacity("content", .{ .string = assistant });
        messages.appendAssumeCapacity(.{ .object = answer });
        var record: Record = .empty;
        try record.put(arena, "messages", .{ .array = messages });
        assert(messages.items.len == prompt.len + 1);
        assert(record.count() == 1);
        return .{ .object = record };
    }

    pub fn parse(adapter: Adapter, arena: Allocator, view: View, completion: []const u8) Error!Record {
        return adapter.parseWithFailure(arena, view, completion, null);
    }

    /// `parse` that also describes an `error.AdapterParse` in `failure`.
    /// Every other outcome leaves a supplied `failure` empty.
    pub fn parseWithFailure(adapter: Adapter, arena: Allocator, view: View, completion: []const u8, failure: ?*ParseFailure) Error!Record {
        if (failure) |f| f.* = .{};
        const result: Error!Record = switch (adapter) {
            .chat => parseChat(arena, view, completion, failure),
            .json => parseJson(arena, view, completion, failure),
            .xml => XmlAdapter.parseWithFailure(arena, view, completion, failure),
            // Extraction needs its separate LM; use TwoStepAdapter.parse.
            .two_step => error.AdapterParse,
        };
        return result catch |err| {
            if (failure) |f| {
                if (err != error.AdapterParse) {
                    f.* = .{};
                } else if (f.completion_text.len == 0) {
                    f.completion_text = completion;
                }
            }
            return err;
        };
    }

    /// Name used by DSPy for the adapter class.
    pub fn className(adapter: Adapter) []const u8 {
        return switch (adapter) {
            .chat => "ChatAdapter",
            .json => "JSONAdapter",
            .xml => "XMLAdapter",
            .two_step => "TwoStepAdapter",
        };
    }
};

fn twoStepSystem(arena: Allocator, view: View) Error![]const u8 {
    var aw: Writer.Allocating = .init(arena);
    const w = &aw.writer;
    w.writeAll("You are a helpful assistant that can solve tasks based on user input.\nAs input, you will be provided with:\n") catch return error.OutOfMemory;
    try writeStripped(&aw, fieldDescriptions, view.inputs);
    w.writeAll("\nYour outputs must contain:\n") catch return error.OutOfMemory;
    try writeStripped(&aw, fieldDescriptions, view.outputs);
    w.writeAll("\nYou should lay out your outputs in detail so that your answer can be understood by another agent") catch return error.OutOfMemory;
    if (view.instructions.len > 0) {
        w.writeAll("\nSpecific instructions: ") catch return error.OutOfMemory;
        w.writeAll(view.instructions) catch return error.OutOfMemory;
    }
    return aw.written();
}

/// Unlike the structured adapters, this is Python str(value), including
/// typed model representations rather than their JSON wire serialization.
fn twoStepFields(arena: Allocator, fields: []const Field, record: *const Record, prefix: []const u8) Error![]const u8 {
    var aw: Writer.Allocating = .init(arena);
    const w = &aw.writer;
    w.writeAll(prefix) catch return error.OutOfMemory;
    for (fields) |field| {
        const input = record.get(field.name) orelse continue;
        w.print("\n\n{s}: ", .{field.name}) catch return error.OutOfMemory;
        if (field.python_str) |render| {
            w.writeAll(try render(arena, input)) catch return error.OutOfMemory;
        } else {
            pyjson.writeStr(w, input) catch |err| return mapWriteError(err);
        }
    }
    return value.pyStrip(aw.written());
}

const incomplete_demo_prefix = "This is an example of the task, though some input or output fields are not supplied.";
const missing_incomplete = "Not supplied for this particular example. ";
const missing_complete = "Not supplied for this conversation history message. ";

fn systemMessage(adapter: Adapter, arena: Allocator, view: View, xml_structure: ?[]const u8) Error![]const u8 {
    if (adapter == .two_step) return twoStepSystem(arena, view);
    var aw: Writer.Allocating = .init(arena);
    const w = &aw.writer;
    writeAll(w, "Your input fields are:\n") catch return error.OutOfMemory;
    try writeStripped(&aw, fieldDescriptions, view.inputs);
    writeAll(w, "\nYour output fields are:\n") catch return error.OutOfMemory;
    try writeStripped(&aw, fieldDescriptions, view.outputs);
    writeAll(w, "\n") catch return error.OutOfMemory;
    try writeStrippedStructure(adapter, arena, &aw, view, xml_structure);
    writeAll(w, "\n") catch return error.OutOfMemory;
    try taskDescription(arena, w, view.instructions);
    return aw.written();
}

fn writeAll(w: *Writer, s: []const u8) Writer.Error!void {
    try w.writeAll(s);
}

fn writeStripped(
    aw: *Writer.Allocating,
    comptime render: fn (*Writer, []const Field) pyjson.Error!void,
    fields: []const Field,
) Error!void {
    const start = aw.writer.end;
    render(&aw.writer, fields) catch |err| return mapWriteError(err);
    stripWrittenSince(aw, start);
}

/// Apply Python strip to the bytes written after `start`, moving the leading
/// boundary inside the allocation instead of rendering through a second copy.
fn stripWrittenSince(aw: *Writer.Allocating, start: usize) void {
    const written = aw.writer.buffer[start..aw.writer.end];
    const stripped = value.pyStrip(written);
    if (stripped.ptr != written.ptr) std.mem.copyForwards(u8, written[0..stripped.len], stripped);
    aw.writer.end = start + stripped.len;
}

pub fn mapWriteError(err: pyjson.Error) Error {
    return switch (err) {
        error.WriteFailed => error.OutOfMemory,
        error.JsonTooDeep => error.JsonTooDeep,
        error.ParseValue => error.AdapterParse,
    };
}

/// `get_field_description_string(fields)`.
pub fn fieldDescriptionString(arena: Allocator, fields: []const Field) Error![]const u8 {
    var aw: Writer.Allocating = .init(arena);
    try writeStripped(&aw, fieldDescriptions, fields);
    return aw.written();
}

/// `get_field_description_string`.
fn fieldDescriptions(w: *Writer, fields: []const Field) pyjson.Error!void {
    for (fields, 0..) |f, i| {
        if (i > 0) try w.writeByte('\n');
        try w.print("{d}. `{s}` ({s}): ", .{ i + 1, f.name, f.type_name });
        if (!isDefaultDesc(f)) try w.writeAll(f.desc);
        if (f.type_description.len > 0) try w.print("\n    Type description of {s}: {s}", .{ if (f.type_description_name.len > 0) f.type_description_name else f.type_name, f.type_description });
    }
}

fn isDefaultDesc(f: Field) bool {
    return f.desc.len == f.name.len + 3 and std.mem.startsWith(u8, f.desc, "${") and
        std.mem.eql(u8, f.desc[2 .. 2 + f.name.len], f.name) and f.desc[f.desc.len - 1] == '}';
}

/// TypeAdapter(field.annotation).json_schema(), shared by typed XML and
/// provider response schemas. The XML schema variant retains model field order.
pub fn fieldSchema(arena: Allocator, field: Field) Error!Value {
    if (field.kind == .json or field.code_type or (field.kind == .literal and field.schema.len > 0)) {
        const source = if (field.xml_schema.len > 0) field.xml_schema else field.schema;
        return @import("json_repair.zig").parseJson(arena, source) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.AdapterParse,
        };
    }
    switch (field.kind) {
        .str, .boolean, .int, .float => return typeSchema(arena, switch (field.kind) {
            .str => "string",
            .boolean => "boolean",
            .int => "integer",
            .float => "number",
            else => unreachable,
        }),
        .str_list => {
            const items = try typeSchema(arena, "string");
            var out: Record = .empty;
            try out.ensureTotalCapacity(arena, 2);
            out.putAssumeCapacity("type", .{ .string = "array" });
            out.putAssumeCapacity("items", items);
            return .{ .object = out };
        },
        .json_object, .str_dict => {
            const additional: Value = if (field.kind == .json_object)
                .{ .bool = true }
            else
                try typeSchema(arena, "string");
            var out: Record = .empty;
            try out.ensureTotalCapacity(arena, 2);
            out.putAssumeCapacity("type", .{ .string = "object" });
            out.putAssumeCapacity("additionalProperties", additional);
            return .{ .object = out };
        },
        .literal => {
            var out: Record = .empty;
            if (field.literals.len == 1) {
                try out.put(arena, "const", .{ .string = field.literals[0] });
            } else {
                var members: @import("runtime_value.zig").Array = .init(arena);
                for (field.literals) |member| try members.append(.{ .string = member });
                try out.put(arena, "enum", .{ .array = members });
            }
            try out.put(arena, "type", .{ .string = "string" });
            return .{ .object = out };
        },
        .json => unreachable,
    }
}

fn typeSchema(arena: Allocator, type_name: []const u8) Error!Value {
    var out: Record = .empty;
    try out.ensureTotalCapacity(arena, 1);
    out.putAssumeCapacity("type", .{ .string = type_name });
    return .{ .object = out };
}

/// JSONAdapter chooses a provider format before execution, never by retrying an
/// LM call. Match DSPy 3.5's root-only dictionary guard, including its upstream
/// limitation: nested dictionaries reach enforceRequired and lose their keys.
/// Optional dictionary anyOf branches are not traversed and remain open.
pub fn responseFormat(arena: Allocator, view: View, supports_schema: bool) Error!inference.ResponseFormat {
    if (!supports_schema) return .json_object;
    for (view.outputs) |field| {
        if (field.kind == .json_object or field.kind == .str_dict) return .json_object;
        if (field.native_tool_calls and !view.use_native_function_calling) return .json_object;
    }
    var properties: Record = .empty;
    var definitions: Record = .empty;
    for (view.outputs) |field| {
        if (field.native_tool_calls and view.use_native_function_calling) continue;
        var schema = fieldSchema(arena, field) catch |err| switch (err) {
            error.AdapterParse => return .json_object,
            else => return err,
        };
        const additional = schema.object.get("additionalProperties");
        if (additional) |mapping| {
            if (mapping == .object or (mapping == .bool and mapping.bool)) return .json_object;
        }
        if (schema.object.get("$defs")) |defs| {
            if (defs == .object) {
                var it = defs.object.iterator();
                while (it.next()) |entry| try putDefinition(arena, &definitions, entry.key_ptr.*, entry.value_ptr.*);
            }
            _ = schema.object.orderedRemove("$defs");
        }
        const schema_type = schema.object.get("type");
        const model_title = schema.object.get("title");
        if (schema_type != null and schema_type.? == .string and std.mem.eql(u8, schema_type.?.string, "object") and
            model_title != null and model_title.? == .string)
        {
            const name = if (field.schema_definition_name.len > 0) field.schema_definition_name else model_title.?.string;
            try putDefinition(arena, &definitions, name, schema);
            var reference: Record = .empty;
            try reference.put(arena, "$ref", .{ .string = try std.fmt.allocPrint(arena, "#/$defs/{s}", .{name}) });
            schema = .{ .object = reference };
        } else if (!schema.object.contains("title") and needsFieldTitle(schema)) {
            try schema.object.put(arena, "title", .{ .string = try schemaTitle(arena, field.name) });
        }
        if (field.default_value) |default_value| try schema.object.put(arena, "default", try default_value(arena));
        try properties.put(arena, field.name, schema);
    }
    var root: Record = .empty;
    if (definitions.count() > 0) try root.put(arena, "$defs", .{ .object = definitions });
    try root.put(arena, "additionalProperties", .{ .bool = false });
    try root.put(arena, "properties", .{ .object = properties });
    try root.put(arena, "title", .{ .string = "DSPyProgramOutputs" });
    try root.put(arena, "type", .{ .string = "object" });
    var schema: Value = .{ .object = root };
    try enforceRequired(arena, &schema, 0);
    return .{ .json_schema = .{ .name = "DSPyProgramOutputs", .schema = schema } };
}

/// Python class/module identities are not available for Pydantic's collision
/// renaming. Never make distinct models alias the same provider definition.
fn putDefinition(arena: Allocator, definitions: *Record, name: []const u8, schema: Value) Error!void {
    const entry = try definitions.getOrPut(arena, name);
    if (entry.found_existing) {
        if (!(try value.pyEqual(entry.value_ptr.*, schema))) return error.AdapterParse;
    } else {
        entry.value_ptr.* = schema;
    }
}

fn needsFieldTitle(schema: Value) bool {
    if (schema.object.contains("$ref")) return false;
    if (schema.object.get("anyOf")) |branches| {
        if (branches == .array) for (branches.array.items) |branch| {
            if (branch == .object and branch.object.contains("$ref")) return false;
        };
    }
    return true;
}

fn schemaTitle(arena: Allocator, name: []const u8) Error![]const u8 {
    const utf8 = std.unicode.Utf8View.init(name) catch return error.AdapterParse;
    var scratch: [64]u21 = undefined;
    // Each UTF-8 code point takes at least one byte.
    const points = if (name.len <= scratch.len) scratch[0..name.len] else try arena.alloc(u21, name.len);
    defer if (name.len > scratch.len) arena.free(points);
    var iter = utf8.iterator();
    var count: usize = 0;
    while (iter.nextCodepoint()) |cp| : (count += 1) points[count] = cp;

    var title: Writer.Allocating = .init(arena);
    defer title.deinit();
    unicode.writeSchemaTitle(&title.writer, points[0..count]) catch return error.OutOfMemory;
    return title.toOwnedSlice();
}

/// Match DSPy's strict-schema traversal: direct object properties, array items,
/// and definitions. Union schemas retain their upstream representation.
fn enforceRequired(arena: Allocator, schema: *Value, depth: usize) Error!void {
    if (depth >= pyjson.max_depth) return error.JsonTooDeep;
    if (schema.* != .object) return;
    const schema_type = schema.object.get("type") orelse .null;
    if (schema_type == .string and std.mem.eql(u8, schema_type.string, "object")) {
        if (!schema.object.contains("properties")) try schema.object.put(arena, "properties", .{ .object = .empty });
        const props = schema.object.get("properties").?;
        if (props == .object) {
            var required: @import("runtime_value.zig").Array = .init(arena);
            for (props.object.keys()) |name| try required.append(.{ .string = name });
            try schema.object.put(arena, "required", .{ .array = required });
            try schema.object.put(arena, "additionalProperties", .{ .bool = false });
            const children = schema.object.getPtr("properties").?;
            for (children.object.values()) |*child| try enforceRequired(arena, child, depth + 1);
        }
    }
    if (schema_type == .string and std.mem.eql(u8, schema_type.string, "array")) {
        if (schema.object.getPtr("items")) |item| try enforceRequired(arena, item, depth + 1);
    }
    for ([_][]const u8{ "$defs", "definitions" }) |key| {
        if (schema.object.getPtr(key)) |defs| {
            if (defs.* == .object) for (defs.object.values()) |*child| try enforceRequired(arena, child, depth + 1);
        }
    }
}

/// Serialize custom values without discarding their round-trip model fields.
pub fn formattedValue(arena: Allocator, field: Field, input: Value) Error!Value {
    if (field.native_tools and input == .array) return tool.formatCatalogValue(arena, input);
    if (field.native_tool_calls and input == .object) {
        const calls = tool.ToolCalls.fromValue(arena, input) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ParseValue => error.AdapterParse,
        };
        return value.serializedValue(arena, try calls.formatValue(arena)) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ParseValue => error.AdapterParse,
        };
    }
    return value.serializedValue(arena, input) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.ParseValue => error.AdapterParse,
    };
}

pub fn writeFieldValue(arena: Allocator, w: *Writer, field: Field, input: Value) Error!void {
    const formatted = if (canStreamScalarDecision(input)) input else try formattedValue(arena, field, input);
    value.formatFieldValue(w, field, formatted) catch |err| return mapWriteError(err);
}

/// Scalar-only decision fields cannot trigger Python's whole-object serializer
/// fallback. Nested/custom fields still use materialization before any output.
fn canStreamScalarDecision(input: Value) bool {
    if (input != .custom) return false;
    const metadata = input.custom.vtable.decision orelse return false;
    inline for (.{ "confidence", "value", "probability", "probabilities", "level" }) |name| {
        if (metadata.field(input.custom.ptr, name)) |item| switch (item) {
            .custom, .array, .object => return false,
            else => {},
        };
    }
    return true;
}

/// `format_field_value(..., assume_text=False)`. The canonical text part and its
/// rendered bytes belong to arena; pass it directly to Content.parts.
pub fn formatFieldContent(arena: Allocator, field: Field, input: Value) Error!Value {
    var rendered: Writer.Allocating = .init(arena);
    try writeFieldValue(arena, &rendered.writer, field, input);
    var part: @import("runtime_value.zig").ObjectMap = .empty;
    try part.ensureTotalCapacity(arena, 2);
    part.putAssumeCapacity("type", .{ .string = "text" });
    part.putAssumeCapacity("text", .{ .string = rendered.written() });
    return .{ .object = part };
}

/// `translate_field_type`.
pub fn translateFieldType(w: *Writer, f: Field, is_input: bool) Writer.Error!void {
    try w.print("{{{s}}}", .{f.name});
    if (is_input or f.kind == .str) return;
    try w.writeAll("        # note: the value you produce ");
    switch (f.kind) {
        .str => unreachable,
        .boolean => try w.writeAll("must be True or False"),
        .int => try w.writeAll("must be a single int value"),
        .float => try w.writeAll("must be a single float value"),
        .literal => {
            try w.writeAll("must exactly match (no extra characters) one of: ");
            for (f.literals, 0..) |lit, i| {
                if (i > 0) try w.writeAll("; ");
                try w.writeAll(lit);
            }
        },
        .str_list => try w.writeAll(
            \\must adhere to the JSON schema: {"type": "array", "items": {"type": "string"}}
        ),
        .json_object => try w.writeAll(
            \\must adhere to the JSON schema: {"type": "object", "additionalProperties": true}
        ),
        .str_dict => try w.writeAll(
            \\must adhere to the JSON schema: {"type": "object", "additionalProperties": {"type": "string"}}
        ),
        .json => try w.print("must adhere to the JSON schema: {s}", .{f.schema}),
    }
}

/// `format_field_with_value` (user role) over the translated field types.
fn structureFields(aw: *Writer.Allocating, fields: []const Field, is_input: bool) Error!void {
    const start = aw.writer.end;
    const w = &aw.writer;
    for (fields, 0..) |f, i| {
        if (i > 0) w.writeAll("\n\n") catch return error.OutOfMemory;
        w.print("[[ ## {s} ## ]]\n", .{f.name}) catch return error.OutOfMemory;
        translateFieldType(w, f, is_input) catch return error.OutOfMemory;
    }
    stripWrittenSince(aw, start);
}

fn writeStrippedStructure(adapter: Adapter, arena: Allocator, aw: *Writer.Allocating, view: View, xml_structure: ?[]const u8) Error!void {
    if (adapter == .xml) {
        aw.writer.writeAll(xml_structure orelse try XmlAdapter.fieldStructure(arena, view.outputs)) catch return error.OutOfMemory;
        return;
    }
    const strip_start = aw.writer.end;
    const w = &aw.writer;
    w.writeAll("All interactions will be structured in the following way, with the appropriate values filled in.\n\n") catch
        return error.OutOfMemory;
    switch (adapter) {
        .xml, .two_step => unreachable,
        .chat => {
            try structureFields(aw, view.inputs, true);
            w.writeAll("\n\n") catch return error.OutOfMemory;
            try structureFields(aw, view.outputs, false);
            w.writeAll("\n\n[[ ## completed ## ]]\n") catch return error.OutOfMemory;
        },
        .json => {
            w.writeAll("Inputs will have the following structure:\n\n") catch return error.OutOfMemory;
            try structureFields(aw, view.inputs, true);
            w.writeAll("\n\nOutputs will be a JSON object with the following fields.\n\n") catch return error.OutOfMemory;
            var record: Record = .empty;
            for (view.outputs) |f| {
                var fw: Writer.Allocating = .init(arena);
                translateFieldType(&fw.writer, f, false) catch return error.OutOfMemory;
                try record.put(arena, f.name, .{ .string = fw.written() });
            }
            pyjson.writeJson(w, .{ .object = record }, .indent2) catch |err| return mapWriteError(err);
        },
    }
    stripWrittenSince(aw, strip_start);
}

/// `format_task_description`: dedent, then indent every line by 8 spaces.
fn taskDescription(arena: Allocator, w: *Writer, instructions: []const u8) Error!void {
    w.writeAll("In adhering to this structure, your objective is: ") catch return error.OutOfMemory;
    const dedented = try dedent(arena, instructions);
    var lines = LineIterator{ .text = dedented };
    while (lines.next()) |line| {
        w.writeAll("\n        ") catch return error.OutOfMemory;
        w.writeAll(line) catch return error.OutOfMemory;
    }
}

/// Python `inspect.cleandoc`: expand tabs to eight-column stops, remove
/// uniform indentation after the first line, and drop leading/trailing blank lines.
pub fn cleanDoc(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
    const decoded = try unicode.decode(arena, text);
    var expanded_len: usize = 0;
    var column: usize = 0;
    for (decoded) |cp| {
        const count: usize = if (cp == '\t') 8 - column % 8 else 1;
        expanded_len = std.math.add(usize, expanded_len, count) catch return error.OutOfMemory;
        column = if (cp == '\n' or cp == '\r') 0 else column + count;
    }
    var expanded_list: std.ArrayList(u21) = .empty;
    try expanded_list.ensureTotalCapacity(arena, expanded_len);
    column = 0;
    for (decoded) |cp| {
        if (cp == '\t') {
            const count = 8 - column % 8;
            for (0..count) |_| expanded_list.appendAssumeCapacity(' ');
            column += count;
        } else {
            expanded_list.appendAssumeCapacity(cp);
            column = if (cp == '\n' or cp == '\r') 0 else column + 1;
        }
    }
    const expanded = expanded_list.items;

    var lines: std.ArrayList([]const u21) = .empty;
    var start: usize = 0;
    for (expanded, 0..) |cp, i| {
        if (cp != '\n') continue;
        try lines.append(arena, expanded[start..i]);
        start = i + 1;
    }
    try lines.append(arena, expanded[start..]);
    if (lines.items.len == 0) return "";

    var margin: usize = std.math.maxInt(usize);
    for (lines.items[1..]) |line| {
        var indent: usize = 0;
        while (indent < line.len and unicode.isSpace(line[indent])) indent += 1;
        if (indent < line.len) margin = @min(margin, indent);
    }

    var first_indent: usize = 0;
    while (first_indent < lines.items[0].len and unicode.isSpace(lines.items[0][first_indent])) first_indent += 1;
    lines.items[0] = lines.items[0][first_indent..];
    if (margin != std.math.maxInt(usize)) {
        for (lines.items[1..], 1..) |line, i| lines.items[i] = line[@min(margin, line.len)..];
    }
    while (lines.items.len > 0 and lines.items[lines.items.len - 1].len == 0) _ = lines.pop();
    var first: usize = 0;
    while (first < lines.items.len and lines.items[first].len == 0) first += 1;

    var output_len: usize = 0;
    for (lines.items[first..], 0..) |line, i| {
        output_len = std.math.add(usize, output_len, line.len + @intFromBool(i != 0)) catch return error.OutOfMemory;
    }
    var out: std.ArrayList(u21) = .empty;
    try out.ensureTotalCapacity(arena, output_len);
    for (lines.items[first..], 0..) |line, i| {
        if (i != 0) out.appendAssumeCapacity('\n');
        out.appendSliceAssumeCapacity(line);
    }
    return unicode.encode(arena, out.items);
}

/// Python `textwrap.dedent`.
pub fn dedent(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
    var margin: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const indent_len = std.mem.indexOfNone(u8, line, " \t") orelse continue;
        const indent = line[0..indent_len];
        if (margin) |m| {
            var common: usize = 0;
            while (common < m.len and common < indent.len and m[common] == indent[common]) common += 1;
            margin = m[0..common];
        } else margin = indent;
    }
    var out: std.ArrayList(u8) = .empty;
    it = std.mem.splitScalar(u8, text, '\n');
    var first = true;
    while (it.next()) |line| {
        if (!first) try out.append(arena, '\n');
        first = false;
        if (std.mem.indexOfNone(u8, line, " \t") == null) continue;
        try out.appendSlice(arena, line[if (margin) |m| m.len else 0..]);
    }
    return out.items;
}

/// Python `str.splitlines()` (no keepends).
pub const LineIterator = struct {
    text: []const u8,
    index: usize = 0,

    pub fn next(it: *LineIterator) ?[]const u8 {
        if (it.index >= it.text.len) return null;
        const start = it.index;
        var i = start;
        while (i < it.text.len) {
            const len = terminatorLen(it.text[i..]);
            if (len > 0) {
                it.index = i + len;
                return it.text[start..i];
            }
            i += 1;
        }
        it.index = it.text.len;
        return it.text[start..];
    }

    fn terminatorLen(s: []const u8) usize {
        switch (s[0]) {
            '\r' => return if (s.len > 1 and s[1] == '\n') 2 else 1,
            '\n', 0x0b, 0x0c, 0x1c, 0x1d, 0x1e => return 1,
            0xc2 => return if (s.len > 1 and s[1] == 0x85) 2 else 0,
            0xe2 => return if (s.len > 2 and s[1] == 0x80 and (s[2] == 0xa8 or s[2] == 0xa9)) 3 else 0,
            else => return 0,
        }
    }
};

fn formatDemos(adapter: Adapter, arena: Allocator, view: View, demos: []const Record, messages: *std.ArrayList(Message)) Error!void {
    for ([_]bool{ false, true }) |want_complete| {
        for (demos) |*demo| {
            const complete = isComplete(view, demo);
            if (complete != want_complete) continue;
            if (!complete and !(hasAny(view.inputs, demo) and hasAny(view.outputs, demo))) continue;
            const prefix = if (complete) "" else incomplete_demo_prefix;
            const missing = if (complete) missing_complete else missing_incomplete;
            try messages.append(arena, .{ .role = .user, .content = try renderedContent(arena, try userMessage(adapter, arena, view, demo, prefix, false, null)) });
            try messages.append(arena, .{ .role = .assistant, .content = .{ .text = try assistantMessage(adapter, arena, view, demo, missing) } });
        }
    }
}

fn isComplete(view: View, demo: *const Record) bool {
    for ([_][]const Field{ view.inputs, view.outputs }) |fields| {
        for (fields) |f| {
            const v = demo.get(f.name) orelse return false;
            if (v == .null) return false;
        }
    }
    return true;
}

fn hasAny(fields: []const Field, demo: *const Record) bool {
    for (fields) |f| if (demo.contains(f.name)) return true;
    return false;
}

/// `format_user_message_content` (shared by both adapters).
/// `ChatAdapter.format_user_message_content(signature, inputs)` over input
/// fields only (how `ReAct` renders its trajectory).
pub fn formatInputs(arena: Allocator, fields: []const Field, inputs: *const Record) Error![]const u8 {
    return userMessage(.chat, arena, .{ .instructions = "", .inputs = fields, .outputs = &.{} }, inputs, "", false, null);
}

/// Render a history user turn using the same formatter as the current request.
pub fn formatUser(adapter: Adapter, arena: Allocator, view: View, inputs: *const Record, main_request: bool) Error![]const u8 {
    return userMessage(adapter, arena, view, inputs, "", main_request, null);
}

/// Render the current user turn directly into canonical content when a field
/// is a media model. DSPy's marker string is only a transport between the
/// formatter and content parser; carrying the canonical part avoids several
/// media-sized copies while producing the same part sequence and text.
fn userMessageContent(adapter: Adapter, arena: Allocator, view: View, inputs: *const Record, prefix: []const u8, main_request: bool, xml_structure: ?[]const u8) Error!Content {
    if (adapter == .two_step or adapter == .xml)
        return renderedContent(arena, try userMessage(adapter, arena, view, inputs, prefix, main_request, xml_structure));
    var has_media = false;
    for (view.inputs) |field| {
        const input = inputs.get(field.name) orelse continue;
        if (directMedia(input)) |_| {
            has_media = true;
            break;
        }
    }
    if (!has_media)
        return renderedContent(arena, try userMessage(adapter, arena, view, inputs, prefix, main_request, xml_structure));

    var text: Writer.Allocating = .init(arena);
    var parts: std.ArrayList(Value) = .empty;
    text.writer.writeAll(prefix) catch return error.OutOfMemory;
    for (view.inputs) |field| {
        const input = inputs.get(field.name) orelse continue;
        text.writer.print("\n\n[[ ## {s} ## ]]\n", .{field.name}) catch return error.OutOfMemory;
        if (directMedia(input)) |media| {
            try flushMediaText(arena, &parts, &text);
            const formatted = media.format(arena) catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.AdapterParse,
            };
            std.debug.assert(formatted == .array);
            for (formatted.array.items) |part| try parts.append(arena, part);
        } else {
            try writeFieldValue(arena, &text.writer, field, input);
        }
    }
    if (main_request) {
        text.writer.writeAll("\n\n") catch return error.OutOfMemory;
        outputRequirements(adapter, &text.writer, view) catch return error.OutOfMemory;
    }
    text.writer.writeAll("\n\n") catch return error.OutOfMemory;
    try flushMediaText(arena, &parts, &text);
    std.debug.assert(parts.items.len != 0);
    trimRenderedBoundaryText(parts.items);
    return .{ .parts = try parts.toOwnedSlice(arena) };
}

const DirectMedia = union(enum) {
    file: @import("file.zig").File,
    image: @import("image.zig").Image,
    audio: @import("audio.zig").Audio,

    fn format(self: DirectMedia, arena: Allocator) !Value {
        return switch (self) {
            .file => |file| file.format(arena),
            .image => |image| image.format(arena),
            .audio => |audio| audio.format(arena),
        };
    }
};

fn directMedia(input: Value) ?DirectMedia {
    if (input != .custom) return null;
    if (input.custom.get(@import("file.zig").File)) |file| return .{ .file = file.* };
    if (input.custom.get(@import("image.zig").Image)) |image| return .{ .image = image.* };
    if (input.custom.get(@import("audio.zig").Audio)) |audio| return .{ .audio = audio.* };
    return null;
}

fn flushMediaText(arena: Allocator, parts: *std.ArrayList(Value), text: *Writer.Allocating) Error!void {
    if (text.written().len == 0) return;
    var object: @import("runtime_value.zig").ObjectMap = .empty;
    try object.ensureTotalCapacity(arena, 2);
    object.putAssumeCapacity("type", .{ .string = "text" });
    object.putAssumeCapacity("text", .{ .string = text.written() });
    try parts.append(arena, .{ .object = object });
    text.* = .init(arena);
}

fn trimRenderedBoundaryText(parts: []Value) void {
    if (parts.len == 0) return;
    if (textValue(&parts[0])) |text| text.string = stripLeading(text.string);
    if (textValue(&parts[parts.len - 1])) |text| text.string = stripTrailing(text.string);
}

fn textValue(part: *Value) ?*Value {
    if (part.* != .object) return null;
    const kind = part.object.get("type") orelse return null;
    if (kind != .string or !std.mem.eql(u8, kind.string, "text")) return null;
    return part.object.getPtr("text");
}

fn stripLeading(text: []const u8) []const u8 {
    var start: usize = 0;
    while (start < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[start]) catch break;
        if (len > text.len - start) break;
        const cp = std.unicode.utf8Decode(text[start..][0..len]) catch break;
        if (!unicode.isSpace(cp)) break;
        start += len;
    }
    return text[start..];
}

fn stripTrailing(text: []const u8) []const u8 {
    var end = text.len;
    while (end > 0) {
        var first = end - 1;
        while (first > 0 and text[first] & 0xc0 == 0x80) first -= 1;
        const cp = std.unicode.utf8Decode(text[first..end]) catch break;
        if (!unicode.isSpace(cp)) break;
        end = first;
    }
    return text[0..end];
}

/// Render the declared answer fields, defaulting absent values to Python None.
/// Native-tool history passes an explicitly filtered view; TwoStep alone omits
/// absent fields, matching its separate upstream assistant formatter.
pub fn formatAssistant(adapter: Adapter, arena: Allocator, view: View, outputs: *const Record) Error![]const u8 {
    if (adapter == .two_step) return assistantMessage(adapter, arena, view, outputs, "");
    var missing_outputs: Record = .empty;
    for (view.outputs) |field| {
        if (outputs.contains(field.name)) continue;
        try missing_outputs.ensureTotalCapacity(arena, view.outputs.len);
        for (view.outputs) |output| {
            missing_outputs.putAssumeCapacity(output.name, outputs.get(output.name) orelse .null);
        }
        return assistantMessage(adapter, arena, view, &missing_outputs, "");
    }
    return assistantMessage(adapter, arena, view, outputs, "");
}

fn userMessage(adapter: Adapter, arena: Allocator, view: View, inputs: *const Record, prefix: []const u8, main_request: bool, xml_structure: ?[]const u8) Error![]const u8 {
    if (adapter == .two_step) return twoStepFields(arena, view.inputs, inputs, prefix);
    if (adapter == .xml) return XmlAdapter.user(arena, view, inputs, prefix, main_request, xml_structure);
    var aw: Writer.Allocating = .init(arena);
    const w = &aw.writer;
    w.writeAll(prefix) catch return error.OutOfMemory;
    for (view.inputs) |f| {
        const v = inputs.get(f.name) orelse continue;
        w.print("\n\n[[ ## {s} ## ]]\n", .{f.name}) catch return error.OutOfMemory;
        try writeFieldValue(arena, w, f, v);
    }
    if (main_request) {
        w.writeAll("\n\n") catch return error.OutOfMemory;
        outputRequirements(adapter, w, view) catch return error.OutOfMemory;
    }
    w.writeAll("\n\n") catch return error.OutOfMemory;
    return value.pyStrip(aw.written());
}

fn outputRequirements(adapter: Adapter, w: *Writer, view: View) Writer.Error!void {
    switch (adapter) {
        .xml, .two_step => unreachable,
        .chat => try w.writeAll("Respond with the corresponding output fields, starting with the field "),
        .json => try w.writeAll("Respond with a JSON object in the following order of fields: "),
    }
    for (view.outputs, 0..) |f, i| {
        if (i > 0) try w.writeAll(", then ");
        switch (adapter) {
            .xml, .two_step => unreachable,
            .chat => try w.print("`[[ ## {s} ## ]]`", .{f.name}),
            .json => try w.print("`{s}`", .{f.name}),
        }
        if (f.native_tool_calls) {
            try w.writeAll(" (must be a JSON object like {\"tool_calls\": [{\"name\": \"...\", \"args\": {...}}]})");
        } else if (f.kind != .str or f.native_reasoning or f.code_type) {
            try w.print(" (must be formatted as a valid Python {s})", .{f.type_name});
        }
    }
    switch (adapter) {
        .xml, .two_step => unreachable,
        .chat => try w.writeAll(", and then ending with the marker for `[[ ## completed ## ]]`."),
        .json => try w.writeAll("."),
    }
}

/// `format_assistant_message_content`.
fn assistantMessage(adapter: Adapter, arena: Allocator, view: View, outputs: *const Record, missing: []const u8) Error![]const u8 {
    if (adapter == .two_step) return twoStepFields(arena, view.outputs, outputs, "");
    if (adapter == .xml) return XmlAdapter.fields(arena, view.outputs, outputs, true, missing);
    var aw: Writer.Allocating = .init(arena);
    const w = &aw.writer;
    switch (adapter) {
        .xml, .two_step => unreachable,
        .chat => {
            var fw: Writer.Allocating = .init(arena);
            for (view.outputs, 0..) |f, i| {
                if (i > 0) fw.writer.writeAll("\n\n") catch return error.OutOfMemory;
                fw.writer.print("[[ ## {s} ## ]]\n", .{f.name}) catch return error.OutOfMemory;
                const v = outputs.get(f.name) orelse Value{ .string = missing };
                try writeFieldValue(arena, &fw.writer, f, v);
            }
            w.writeAll(value.pyStrip(fw.written())) catch return error.OutOfMemory;
            w.writeAll("\n\n[[ ## completed ## ]]\n") catch return error.OutOfMemory;
        },
        .json => {
            var record: Record = .empty;
            for (view.outputs) |f| {
                try record.put(arena, f.name, try formattedValue(arena, f, outputs.get(f.name) orelse Value{ .string = missing }));
            }
            pyjson.writeJson(w, .{ .object = record }, .indent2) catch |err| return mapWriteError(err);
        },
    }
    return aw.written();
}

/// Match `\[\[ ## (\w+) ## \]\]` at the start of `s`; returns name and end.
fn matchHeader(s: []const u8) ?struct { name: []const u8, end: usize } {
    const open = "[[ ## ";
    const close = " ## ]]";
    if (!std.mem.startsWith(u8, s, open)) return null;
    var i: usize = open.len;
    while (i < s.len) {
        const byte = s[i];
        if (byte < 0x80) {
            if (!std.ascii.isAlphanumeric(byte) and byte != '_') break;
            i += 1;
        } else {
            const len = std.unicode.utf8ByteSequenceLength(byte) catch return null;
            if (len > s.len - i) return null;
            const cp = std.unicode.utf8Decode(s[i..][0..len]) catch return null;
            if (!unicode.isWord(cp)) break;
            i += len;
        }
    }
    if (i == open.len) return null;
    if (!std.mem.startsWith(u8, s[i..], close)) return null;
    return .{ .name = s[open.len..i], .end = i + close.len };
}

const Section = struct { header: ?[]const u8, lines: std.ArrayList([]const u8) };

/// Native signatures retain their generated validator. Runtime schema-backed
/// Fields use the same supported type vocabulary instead of dereferencing null.
pub fn parseFieldValue(arena: Allocator, field: Field, input: Value) Error!Value {
    const parsed = if (field.kind == .json and field.validate == null)
        @import("xml_schema.zig").parse(arena, try fieldSchema(arena, field), input)
    else
        value.parseJsonValue(arena, field, input);
    return parsed catch |err| switch (err) {
        error.ParseValue => error.AdapterParse,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn parseChat(arena: Allocator, view: View, completion: []const u8, failure: ?*ParseFailure) Error!Record {
    var sections: std.ArrayList(Section) = .empty;
    try sections.append(arena, .{ .header = null, .lines = .empty });
    var lines = LineIterator{ .text = completion };
    while (lines.next()) |line| {
        const stripped = value.pyStrip(line);
        if (matchHeader(stripped)) |m| {
            // Python slices the original line using the stripped match's
            // character count. Both the leading whitespace and match are UTF-8.
            var end = m.end;
            if (stripped.ptr != line.ptr) {
                const characters = std.unicode.utf8CountCodepoints(stripped[0..m.end]) catch unreachable;
                end = 0;
                for (0..characters) |_| end += std.unicode.utf8ByteSequenceLength(line[end]) catch unreachable;
            }
            const remaining = value.pyStrip(line[end..]);
            var section: Section = .{ .header = m.name, .lines = .empty };
            if (remaining.len > 0) try section.lines.append(arena, remaining);
            try sections.append(arena, section);
        } else {
            try sections.items[sections.items.len - 1].lines.append(arena, line);
        }
    }
    var fields: Record = .empty;
    for (sections.items) |section| {
        const header = section.header orelse continue;
        if (fields.contains(header)) continue;
        const field = view.findOutput(header) orelse continue;
        const joined = try std.mem.join(arena, "\n", section.lines.items);
        // An invalid value fails without a partial result, as in DSPy.
        const parsed = try parseFieldValue(arena, field, .{ .string = value.pyStrip(joined) });
        try fields.put(arena, field.name, parsed);
    }
    try requireAllOutputs(arena, view, &fields, completion, failure);
    return fields;
}

/// `apply_output_field_defaults` plus the missing-output check. A requested
/// failure receives every present or defaulted field in signature order.
fn requireAllOutputs(arena: Allocator, view: View, fields: *Record, completion_text: []const u8, failure: ?*ParseFailure) Error!void {
    var completed: Record = .empty;
    var missing = false;
    for (view.outputs) |field| {
        const parsed = fields.get(field.name) orelse (try signature.outputDefault(arena, field)) orelse {
            if (failure == null) return error.AdapterParse;
            missing = true;
            continue;
        };
        try completed.put(arena, field.name, parsed);
    }
    if (missing) return fail(failure, completion_text, completed);
    fields.* = completed;
}

fn parseJson(arena: Allocator, view: View, completion: []const u8, failure: ?*ParseFailure) Error!Record {
    // DSPy rebinds the completion to the extracted object before later errors.
    var response = completion;
    const object = (try parseObject(arena, completion)) orelse blk: {
        response = firstBalancedBraces(completion) orelse return error.AdapterParse;
        const extracted = parseObject(arena, response) catch |err| switch (err) {
            error.AdapterParse => return fail(failure, response, null),
            else => |other| return other,
        };
        break :blk extracted orelse return fail(failure, response, null);
    };
    var fields: Record = .empty;
    var it = object.iterator();
    while (it.next()) |entry| {
        const field = view.findOutput(entry.key_ptr.*) orelse continue;
        const parsed = parseFieldValue(arena, field, entry.value_ptr.*) catch |err| switch (err) {
            error.AdapterParse => {
                if (failure == null) return error.AdapterParse;
                // DSPy converts its filtered dictionary in place: predecessors
                // are converted, the failing and following values stay raw.
                try fields.put(arena, field.name, entry.value_ptr.*);
                while (it.next()) |rest| {
                    const known = view.findOutput(rest.key_ptr.*) orelse continue;
                    try fields.put(arena, known.name, rest.value_ptr.*);
                }
                return fail(failure, response, fields);
            },
            else => |other| return other,
        };
        try fields.put(arena, field.name, parsed);
    }
    try requireAllOutputs(arena, view, &fields, response, failure);
    return fields;
}

fn parseObject(arena: Allocator, text: []const u8) Error!?Record {
    const v = @import("json_repair.zig").loads(arena, text) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.JsonTooDeep => error.JsonTooDeep,
        error.ParseValue, error.IntegerTooLong => error.AdapterParse,
    };
    return if (v == .object) v.object else null;
}

/// Leftmost match of the recursive regex `\{(?:[^{}]|(?R))*\}`.
/// Braces inside quoted strings count too, just as they do in the regex.
fn firstBalancedBraces(s: []const u8) ?[]const u8 {
    // Match from the right to skip unclosed openings without rescanning
    // their suffixes. The leftmost opening that finds a close starts the match.
    var start: ?usize = null;
    var depth: usize = 0;
    var i = s.len;
    while (i > 0) {
        i -= 1;
        switch (s[i]) {
            '}' => depth += 1,
            '{' => if (depth > 0) {
                depth -= 1;
                start = i;
            },
            else => {},
        }
    }
    const open = start orelse return null;

    // Find that opening's corresponding close in one forward scan.
    depth = 0;
    for (s[open..], open..) |byte, index| switch (byte) {
        '{' => depth += 1,
        '}' => {
            depth -= 1;
            if (depth == 0) return s[open .. index + 1];
        },
        else => {},
    };
    unreachable;
}

const testing = std.testing;

test "splitlines and dedent match Python" {
    var it = LineIterator{ .text = "a\r\nb\n\nc\n" };
    try testing.expectEqualStrings("a", it.next().?);
    try testing.expectEqualStrings("b", it.next().?);
    try testing.expectEqualStrings("", it.next().?);
    try testing.expectEqualStrings("c", it.next().?);
    try testing.expect(it.next() == null);
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    try testing.expectEqualStrings("a\n  b\n\nc", try dedent(arena.allocator(), "    a\n      b\n  \n    c"));
    try testing.expectEqualStrings("An      swer with the exact fact.", try cleanDoc(arena.allocator(), "An\tswer with the exact fact."));
    try testing.expectEqualStrings("first\nsecond\n  third", try cleanDoc(arena.allocator(), "  first\n    second\n      third\n"));
    try testing.expectEqualStrings("first\n  second", try cleanDoc(arena.allocator(), "\n\tfirst\n\t  second\n\n"));
    try testing.expectEqualStrings("雪       X\nY", try cleanDoc(arena.allocator(), "雪\tX\n\tY"));
}

test "chat parse takes first section and requires all outputs" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Sig = signature.Signature(struct {
        pub const Input = struct { question: []const u8 };
        pub const Output = struct { reasoning: []const u8, answer: []const u8 };
    });
    const view: View = .{ .instructions = Sig.instructions, .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const r = try Adapter.chat.parse(arena, view,
        \\[[ ## reasoning ## ]] think
        \\more
        \\[[ ## answer ## ]]
        \\Paris
        \\[[ ## answer ## ]]
        \\Lyon
        \\[[ ## completed ## ]]
    );
    try testing.expectEqualStrings("think\nmore", r.get("reasoning").?.string);
    try testing.expectEqualStrings("Paris", r.get("answer").?.string);
    try testing.expectError(error.AdapterParse, Adapter.chat.parse(arena, view, "[[ ## answer ## ]]\nx"));
    const j = try Adapter.json.parse(arena, view, "Sure:\n```json\n{\"answer\": \"Paris\", \"reasoning\": \"r\", \"x\": 1}\n```");
    // DSPy 3.5 apply_output_field_defaults emits signature order.
    try testing.expectEqualStrings("reasoning", j.keys()[0]);
}

test "JSON response format closes model objects and falls back for direct mappings" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const Item = struct {
        pub const model_name = "Item";
        count: i64,
        note: ?[]const u8 = null,
    };
    const Sig = signature.Signature(struct {
        pub const Input = struct {};
        pub const Output = struct { item: Item, label: []const u8 };
    });
    const view: View = .{ .instructions = "", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const chosen = try responseFormat(arena, view, true);
    try testing.expect(chosen == .json_schema);
    try testing.expectEqualStrings("DSPyProgramOutputs", chosen.json_schema.name);
    const root = chosen.json_schema.schema.object;
    try testing.expect(!root.get("additionalProperties").?.bool);
    try testing.expectEqual(@as(usize, 2), root.get("required").?.array.items.len);
    const item = root.get("$defs").?.object.get("Item").?.object;
    try testing.expect(!item.get("additionalProperties").?.bool);
    try testing.expectEqual(@as(usize, 2), item.get("required").?.array.items.len);
    try testing.expectEqualStrings("#/$defs/Item", root.get("properties").?.object.get("item").?.object.get("$ref").?.string);
    try testing.expect((try responseFormat(arena, view, false)) == .json_object);
    const Mapping = signature.Signature(struct {
        pub const Input = struct {};
        pub const Output = struct { names: signature.StrDict };
    });
    try testing.expect((try responseFormat(arena, .{ .instructions = "", .inputs = Mapping.input_fields_list, .outputs = Mapping.output_fields_list }, true)) == .json_object);
}

test "JSON response schemas retain upstream nested dictionary limitations without rejecting parsed keys" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const ModelWithMapping = struct {
        pub const model_name = "ModelWithMapping";
        labels: signature.Dict(i64),
    };
    const ReferencedMapping = struct {
        pub const model_name = "ReferencedMapping";
        item: ModelWithMapping,
    };
    const Sig = signature.Signature(struct {
        pub const Input = struct {};
        pub const Output = struct {
            model: ModelWithMapping,
            list: []const signature.Dict(i64),
            definitions: ReferencedMapping,
            optional: ?signature.Dict(i64),
            optional_model: ?ModelWithMapping,
        };
    });
    const view: View = .{ .instructions = "", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const chosen = try responseFormat(arena, view, true);
    try testing.expect(chosen == .json_schema);
    const root = chosen.json_schema.schema.object;
    const properties = root.get("properties").?.object;
    const definitions = root.get("$defs").?.object;
    const model = definitions.get("ModelWithMapping").?.object;
    const mapping = model.get("properties").?.object.get("labels").?.object;
    try testing.expect(!mapping.get("additionalProperties").?.bool);
    try testing.expectEqual(@as(usize, 0), mapping.get("properties").?.object.count());
    try testing.expectEqual(@as(usize, 0), mapping.get("required").?.array.items.len);
    const list_mapping = properties.get("list").?.object.get("items").?.object;
    try testing.expect(!list_mapping.get("additionalProperties").?.bool);
    try testing.expectEqual(@as(usize, 0), list_mapping.get("properties").?.object.count());
    try testing.expectEqual(@as(usize, 0), list_mapping.get("required").?.array.items.len);
    const referenced = definitions.get("ReferencedMapping").?.object;
    try testing.expect(!referenced.get("additionalProperties").?.bool);
    try testing.expectEqualStrings(
        "#/$defs/ModelWithMapping",
        referenced.get("properties").?.object.get("item").?.object.get("$ref").?.string,
    );
    const optional = properties.get("optional").?.object.get("anyOf").?.array.items;
    try testing.expectEqualStrings("integer", optional[0].object.get("additionalProperties").?.object.get("type").?.string);
    try testing.expect(!optional[0].object.contains("properties"));
    try testing.expect(!optional[0].object.contains("required"));
    try testing.expectEqualStrings("null", optional[1].object.get("type").?.string);
    const optional_model = properties.get("optional_model").?.object.get("anyOf").?.array.items;
    try testing.expectEqualStrings("#/$defs/ModelWithMapping", optional_model[0].object.get("$ref").?.string);
    try testing.expectEqualStrings("null", optional_model[1].object.get("type").?.string);
    try testing.expect(!root.get("additionalProperties").?.bool);
    try testing.expectEqual(@as(usize, 5), root.get("required").?.array.items.len);

    // Upstream's generated provider schema is over-restrictive, but parsing
    // still validates against the annotation and accepts nonempty dictionaries.
    const parsed = try Adapter.json.parse(arena, view,
        \\{"model":{"labels":{"allowed":7}},"list":[{"allowed":8}],"definitions":{"item":{"labels":{"allowed":9}}},"optional":{"allowed":10},"optional_model":{"labels":{"allowed":11}}}
    );
    try testing.expectEqual(@as(i64, 7), parsed.get("model").?.object.get("labels").?.object.get("allowed").?.integer);
    try testing.expectEqual(@as(i64, 8), parsed.get("list").?.array.items[0].object.get("allowed").?.integer);
    try testing.expectEqual(@as(i64, 9), parsed.get("definitions").?.object.get("item").?.object.get("labels").?.object.get("allowed").?.integer);
    try testing.expectEqual(@as(i64, 10), parsed.get("optional").?.object.get("allowed").?.integer);
    try testing.expectEqual(@as(i64, 11), parsed.get("optional_model").?.object.get("labels").?.object.get("allowed").?.integer);
}

test "JSON nullable custom Reasoning retains its model schema and accepts explicit null" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const Sig = signature.Signature(struct {
        pub const Input = struct {};
        pub const Output = struct { analysis: ?signature.Reasoning, answer: []const u8 };
    });
    const view: View = .{ .instructions = "", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const chosen = try responseFormat(arena, view, true);
    try testing.expect(chosen == .json_schema);
    const root = chosen.json_schema.schema.object;
    const analysis = root.get("properties").?.object.get("analysis").?.object;
    const alternatives = analysis.get("anyOf").?.array.items;
    try testing.expectEqualStrings("#/$defs/Reasoning", alternatives[0].object.get("$ref").?.string);
    try testing.expectEqualStrings("null", alternatives[1].object.get("type").?.string);
    const reasoning = root.get("$defs").?.object.get("Reasoning").?.object;
    try testing.expect(!reasoning.get("additionalProperties").?.bool);
    try testing.expectEqualStrings("string", reasoning.get("properties").?.object.get("content").?.object.get("type").?.string);
    try testing.expectEqualStrings("content", reasoning.get("required").?.array.items[0].string);
    const nulls = try Adapter.json.parse(arena, view, "{\"analysis\":null,\"answer\":\"yes\"}");
    try testing.expect(nulls.get("analysis").? == .null);
    const omitted = try Adapter.json.parse(arena, view, "{\"answer\":\"yes\"}");
    try testing.expect(omitted.get("analysis").? == .null);
    for ([_][]const u8{
        "{\"analysis\":\"\",\"answer\":\"yes\"}",
        "{\"analysis\":{\"content\":\"\"},\"answer\":\"yes\"}",
    }) |completion| {
        const empty = try Adapter.json.parse(arena, view, completion);
        try testing.expectEqualStrings("", (try signature.Reasoning.fromValue(empty.get("analysis").?)).content);
    }
    try testing.expectError(error.AdapterParse, Adapter.json.parse(arena, view, "{\"analysis\":{\"content\":7},\"answer\":\"yes\"}"));
}

test "scalar decision rendering needs no scratch but custom fallback stays whole" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const decision = @import("decision.zig");
    const field: Field = .{ .name = "answer", .kind = .json, .type_name = "Choice", .desc = "", .prefix = "" };
    const scalar = try (decision.Score{ .value = 0.5, .confidence = 0.75 }).toRuntime(arena);
    var empty_storage: [0]u8 = .{};
    var empty: std.heap.FixedBufferAllocator = .init(&empty_storage);
    var buffer: [256]u8 = undefined;
    var output: Writer = .fixed(&buffer);
    try writeFieldValue(empty.allocator(), &output, field, scalar);
    try testing.expectEqualStrings("{\"confidence\": 0.75, \"value\": 0.5}", output.buffered());

    const binary = try @import("python_value.zig").bytearray(arena, &.{0xff});
    const elements = try arena.dupe(Value, &.{binary});
    const cases = [_]Value{ binary, .{ .array = .fromOwnedSlice(arena, elements) } };
    const expected = [_][]const u8{
        "confidence=0.75 value=bytearray(b'\\xff') probabilities=None",
        "confidence=0.75 value=[bytearray(b'\\xff')] probabilities=None",
    };
    for (cases, expected) |input, wanted| {
        var fields: @import("runtime_value.zig").ObjectMap = .empty;
        try fields.put(arena, "confidence", .{ .float = 0.75 });
        try fields.put(arena, "value", input);
        const model = try decision.Choice.modelConstruct(arena, .{ .object = fields });
        var rendered: Writer.Allocating = .init(arena);
        try writeFieldValue(arena, &rendered.writer, field, model);
        try testing.expectEqualStrings(wanted, rendered.written());
    }
}

test "adapter defaults follow signature order and preserve explicit null" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const Sig = signature.Signature(struct {
        pub const Input = struct {};
        pub const Output = struct {
            first: ?[]const u8 = "fallback",
            second: ?i64,
            required: []const u8,
        };
    });
    const view: View = .{ .instructions = "", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const adapters = [_]Adapter{ .chat, .json, .xml };
    const absent = [_][]const u8{
        "[[ ## required ## ]]\nprovided",
        "{\"required\":\"provided\"}",
        "<required>provided</required>",
    };
    const explicit = [_][]const u8{
        "[[ ## first ## ]]\nnull\n[[ ## required ## ]]\nprovided",
        "{\"first\":null,\"required\":\"provided\"}",
        "<first/><required>provided</required>",
    };
    for (adapters, absent, explicit) |which, absent_text, explicit_text| {
        const completed = try which.parse(arena, view, absent_text);
        try testing.expectEqualStrings("first", completed.keys()[0]);
        try testing.expectEqualStrings("fallback", completed.get("first").?.string);
        try testing.expect(completed.get("second").? == .null);
        try testing.expectEqualStrings("provided", completed.get("required").?.string);
        const supplied = try which.parse(arena, view, explicit_text);
        // Optional[str] intentionally retains literal \"null\" in a text leaf.
        if (which == .chat) {
            try testing.expectEqualStrings("null", supplied.get("first").?.string);
        } else try testing.expect(supplied.get("first").? == .null);
        try testing.expectEqualStrings("provided", supplied.get("required").?.string);
    }
}

test "media inputs keep canonical payloads borrowed through prompt formatting" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const Image = @import("image.zig").Image;
    const Sig = signature.Signature(struct {
        pub const Input = struct {
            question: []const u8,
            photo: Image,
        };
        pub const Output = struct { answer: []const u8 };
    });
    const view: View = .{ .instructions = "Answer.", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const image = try Image.fromEncodedBytes(arena, "abc", "image/png", 3);
    const boxed = try image.toRuntime(arena);
    var inputs: Record = .empty;
    try inputs.put(arena, "question", .{ .string = "what is this?" });
    try inputs.put(arena, "photo", boxed);

    const messages = try Adapter.chat.format(arena, view, &.{}, &inputs);
    try testing.expectEqual(@as(usize, 2), messages.len);
    const expected = try renderedContent(arena, try userMessage(.chat, arena, view, &inputs, "", true, null));
    try testing.expect(try Content.eql(expected, messages[1].content));

    try testing.expect(messages[1].content == .parts);
    const payload_start = std.mem.indexOfScalar(u8, image.url, ',').? + 1;
    const payload = image.url[payload_start..];
    var found = false;
    for (messages[1].content.parts) |part| {
        if (part != .object) continue;
        const data = part.object.get("data") orelse continue;
        try testing.expectEqualStrings(payload, data.string);
        try testing.expectEqual(payload.ptr, data.string.ptr);
        found = true;
    }
    try testing.expect(found);
}

test "borrowed media inputs render the same canonical prompt parts" {
    var memory: std.heap.ArenaAllocator = .init(testing.allocator);
    defer memory.deinit();
    const arena = memory.allocator();
    const Image = @import("image.zig").Image;
    const Sig = signature.Signature(struct {
        pub const Input = struct {
            question: []const u8,
            photo: Image,
        };
        pub const Output = struct { answer: []const u8 };
    });
    const view: View = .{ .instructions = "Answer.", .inputs = Sig.input_fields_list, .outputs = Sig.output_fields_list };
    const bytes = "abcde";
    const borrowed_image = try Image.fromBorrowedEncodedBytes(bytes, "image/png", bytes.len);
    const owning_image = try Image.fromEncodedBytes(arena, bytes, "image/png", bytes.len);
    const boxed = try borrowed_image.toRuntime(arena);
    var inputs: Record = .empty;
    try inputs.put(arena, "question", .{ .string = "what is this?" });
    try inputs.put(arena, "photo", boxed);

    const messages = try Adapter.chat.format(arena, view, &.{}, &inputs);
    const expected = try renderedContent(arena, try userMessage(.chat, arena, view, &inputs, "", true, null));
    try testing.expect(try Content.eql(expected, messages[1].content));
    const owning_parts = try owning_image.format(arena);
    var found = false;
    for (messages[1].content.parts) |part| {
        if (part != .object) continue;
        const data = part.object.get("data") orelse continue;
        try testing.expect(data == .custom);
        const materialized = try @import("data_uri.zig").EncodedBytes.materialize(arena, data.custom);
        try testing.expectEqualStrings(owning_parts.array.items[0].object.get("data").?.string, materialized);
        found = true;
    }
    try testing.expect(found);
}
