//! Executable Zig walkthrough of the DSPy evaluation data documentation.
//!
//!     zig build docs_evaluation_data

const std = @import("std");
const dszig = @import("dszig");
const Allocator = std.mem.Allocator;

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    const out = &stdout.interface;

    // --- dspy.Example construction and field access ---------------------------
    // Docs: qa_pair = dspy.Example(question="This is a question?", answer="This is an answer.")
    {
        var record: dszig.value.Record = .empty;
        try record.put(arena, "question", .{ .string = "This is a question?" });
        try record.put(arena, "answer", .{ .string = "This is an answer." });
        const qa_pair: dszig.Example = .{ .record = record, .input_keys = &.{} };
        try out.print("example: question='{s}' answer='{s}'\n", .{ qa_pair.record.get("question").?.string, qa_pair.record.get("answer").?.string });
    }

    // --- trainset lists ----------------------------------------------------------
    // Docs: trainset = [dspy.Example(report="LONG REPORT 1", summary="short summary 1"), ...]
    {
        const trainset = try arena.alloc(dszig.Example, 2);
        for ([_][2][]const u8{
            .{ "LONG REPORT 1", "short summary 1" },
            .{ "LONG REPORT 2", "short summary 2" },
        }, 0..) |pair, i| {
            var record: dszig.value.Record = .empty;
            try record.put(arena, "report", .{ .string = pair[0] });
            try record.put(arena, "summary", .{ .string = pair[1] });
            trainset[i] = .{ .record = record, .input_keys = &.{"report"} };
        }
        try out.print("trainset: examples={d} first_report='{s}'\n", .{ trainset.len, trainset[0].record.get("report").?.string });
    }

    // --- with_inputs marking ---------------------------------------------------------
    // Docs: qa_pair.with_inputs("question") / inputs() / labels()
    {
        var record: dszig.value.Record = .empty;
        try record.put(arena, "article", .{ .string = "This is an article." });
        try record.put(arena, "summary", .{ .string = "This is a summary." });
        const article_summary: dszig.Example = .{ .record = record, .input_keys = &.{"article"} };
        const inputs = try article_summary.inputs(arena);
        const input_keys = inputs.keys();
        var label_count: usize = 0;
        var it = article_summary.record.iterator();
        while (it.next()) |entry| {
            if (!article_summary.isInput(entry.key_ptr.*)) label_count += 1;
        }
        try out.print("with-inputs: inputs={d} first_input='{s}' labels={d}\n", .{ input_keys.len, input_keys[0], label_count });
    }

    try out.writeAll("summary: example=ok trainset=ok with-inputs=ok\n");
    try out.flush();
}
