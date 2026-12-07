//! Native consumer for tools/dspy_reference/adapter_fuzz.py. It executes the
//! same trace-derived completions through DSZig's public adapter parsing API and
//! writes a JSON receipt for the Python comparator. Expectations are never
//! hard-coded here; the generated receipt carries the actual DSPy outcome.
const std = @import("std");
const dszig = @import("dszig");

const Allocator = std.mem.Allocator;
const Value = dszig.Value;
const Record = dszig.value.Record;

const Typed = dszig.Signature(struct {
    pub const Input = struct { text: []const u8, tags: []const []const u8 };
    pub const Output = struct {
        flag: bool,
        count: i64,
        ratio: f64,
        label: enum { pos, neg },
        items: []const []const u8,
    };
    pub const descriptions = .{ .tags = "free-form labels", .ratio = "between 0 and 1" };
});

const Indented = dszig.Signature(struct {
    pub const instructions = "Classify the text.\n    Keep nested indentation.\n\nBe brief.";
    pub const Input = struct { text: []const u8 };
    pub const Output = struct { label: enum { pos, neg } };
});

fn field(row: Value, name: []const u8) !Value {
    if (row != .object) return error.InvalidReceipt;
    return row.object.get(name) orelse error.InvalidReceipt;
}

fn text(row: Value, name: []const u8) ![]const u8 {
    const item = try field(row, name);
    if (item != .string) return error.InvalidReceipt;
    return item.string;
}

fn viewFor(signature_name: []const u8) !dszig.adapter.View {
    if (std.mem.eql(u8, signature_name, "typed")) return .{
        .instructions = Typed.instructions,
        .inputs = Typed.input_fields_list,
        .outputs = Typed.output_fields_list,
    };
    if (std.mem.eql(u8, signature_name, "indented")) return .{
        .instructions = Indented.instructions,
        .inputs = Indented.input_fields_list,
        .outputs = Indented.output_fields_list,
    };
    return error.InvalidReceipt;
}

fn adapterFor(name: []const u8) !dszig.Adapter {
    if (std.mem.eql(u8, name, "chat")) return .chat;
    if (std.mem.eql(u8, name, "json")) return .json;
    if (std.mem.eql(u8, name, "xml")) return .xml;
    return error.InvalidReceipt;
}

fn errorName(err: anyerror) []const u8 {
    return switch (err) {
        error.AdapterParse => "adapter_parse",
        error.JsonTooDeep => "json_too_deep",
        error.ParseValue => "parse_value",
        else => "other_native_error",
    };
}

fn outcomeRow(arena: Allocator, id: []const u8, outcome: union(enum) { value: Record, failure: []const u8 }) !Value {
    var row: Record = .empty;
    try row.ensureTotalCapacity(arena, 3);
    row.putAssumeCapacity("id", .{ .string = id });
    var outcome_record: Record = .empty;
    try outcome_record.ensureTotalCapacity(arena, 2);
    switch (outcome) {
        .value => |parsed| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = true });
            outcome_record.putAssumeCapacity("value", .{ .object = parsed });
        },
        .failure => |name| {
            outcome_record.putAssumeCapacity("ok", .{ .bool = false });
            outcome_record.putAssumeCapacity("error", .{ .string = name });
        },
    }
    row.putAssumeCapacity("outcome", .{ .object = outcome_record });
    return .{ .object = row };
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 3) {
        std.log.err("usage: adapter_fuzz_consumer <adapter-fuzz.json> <native-out.json>", .{});
        return error.InvalidArguments;
    }
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], arena, .limited(128 * 1024 * 1024));
    const receipt = try std.json.parseFromSliceLeaky(Value, arena, bytes, .{});
    if (!std.mem.eql(u8, try text(receipt, "format"), "dszig-adapter-fuzz-v1")) return error.InvalidReceipt;
    const cases = try field(receipt, "cases");
    if (cases != .array) return error.InvalidReceipt;

    var rows: dszig.Array = .init(arena);
    try rows.ensureTotalCapacity(cases.array.items.len);
    for (cases.array.items) |case| {
        const id = try text(case, "id");
        const view = try viewFor(try text(case, "signature"));
        const adapter = try adapterFor(try text(case, "adapter"));
        const completion = try text(case, "completion");
        const outcome = if (adapter.parse(arena, view, completion)) |parsed|
            try outcomeRow(arena, id, .{ .value = parsed })
        else |err|
            try outcomeRow(arena, id, .{ .failure = errorName(err) });
        rows.appendAssumeCapacity(outcome);
    }

    var root: Record = .empty;
    try root.ensureTotalCapacity(arena, 3);
    root.putAssumeCapacity("format", .{ .string = "dszig-adapter-fuzz-native-v1" });
    root.putAssumeCapacity("rows", .{ .array = rows });
    root.putAssumeCapacity("count", .{ .integer = @intCast(rows.items.len) });

    var rendered: std.Io.Writer.Allocating = .init(arena);
    try dszig.pyjson.writeJson(&rendered.writer, .{ .object = root }, .compact);
    try rendered.writer.writeByte('\n');
    try std.Io.Dir.cwd().writeFile(init.io, .{ .sub_path = args[2], .data = rendered.written() });
}
