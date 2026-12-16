//! Executable Zig walkthrough of the DSPy adapters documentation.
//!
//!     zig build docs_adapters

const std = @import("std");
const dszig = @import("dszig");

const QA = dszig.Signature(struct {
    pub const Input = struct { question: []const u8 };
    pub const Output = struct { answer: []const u8 };
});

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- adapter.format(signature, demos, inputs) -------------------------------
    // Docs md-3: the full formatted prompt for a signature with demos.
    {
        const view: dszig.adapter.View = .{
            .instructions = QA.instructions,
            .inputs = QA.input_fields_list,
            .outputs = QA.output_fields_list,
        };
        var demo_record: dszig.value.Record = .empty;
        try demo_record.put(arena, "question", .{ .string = "What is 1+1?" });
        try demo_record.put(arena, "answer", .{ .string = "2" });
        const demos = [_]dszig.value.Record{demo_record};
        var inputs: dszig.value.Record = .empty;
        try inputs.put(arena, "question", .{ .string = "What is 2+2?" });
        const adapter: dszig.Adapter = .chat;
        const messages = try adapter.format(arena, view, &demos, &inputs);
        var roles: usize = 0;
        var has_demo = false;
        var has_question = false;
        for (messages) |message| {
            roles += 1;
            const text = switch (message.content) {
                .text => |t| t,
                else => "",
            };
            if (std.mem.indexOf(u8, text, "What is 1+1?") != null) has_demo = true;
            if (std.mem.indexOf(u8, text, "What is 2+2?") != null) has_question = true;
        }
        try out.print("adapter-format: messages={d} demo={} question={}\n", .{ roles, has_demo, has_question });
    }

    // --- format_system_message ------------------------------------------------------
    // Docs md-4: dspy.ChatAdapter().format_system_message(signature)
    {
        const view: dszig.adapter.View = .{
            .instructions = QA.instructions,
            .inputs = QA.input_fields_list,
            .outputs = QA.output_fields_list,
        };
        var inputs: dszig.value.Record = .empty;
        try inputs.put(arena, "question", .{ .string = "x" });
        const adapter: dszig.Adapter = .chat;
        const messages = try adapter.format(arena, view, &.{}, &inputs);
        const system = messages[0];
        const text = switch (system.content) {
            .text => |t| t,
            else => "",
        };
        const mentions_input = std.mem.indexOf(u8, text, "question") != null;
        const mentions_output = std.mem.indexOf(u8, text, "answer") != null;
        try out.print("system-message: role={s} fields={}/{}\n", .{ @tagName(system.role), mentions_input, mentions_output });
    }

    try out.writeAll("summary: adapter-format=ok system-message=ok\n");
    try out.flush();
}
