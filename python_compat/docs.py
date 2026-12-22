"""Run the DSPy 3.5.0 API examples with deterministic inputs and model replies."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import dspy
from PIL import Image

from check import Interpreter, Oracle, action, chat, compare, digest, drive


def snippets(name, sha):
    doc = Path(sys.argv[1]) / f"docs/docs/api/modules/{name}.md"
    assert hashlib.sha256(doc.read_bytes()).hexdigest() == sha
    return re.findall(r"```python\n(.*?)```", doc.read_text(), flags=re.S)


def revenue(blocks):
    steps = [action(block.strip()) for block in blocks if block.startswith("# Step ")]
    assert len(steps) == 4
    context = "Revenue in Q4: $5,000,000\nTotal revenue: $20,000,000"
    spec = dict(kind="rlm", signature="context, query -> answer", sub_lm={},
                inputs=[dict(context=context, query="What is the total revenue mentioned?")])
    compare("docs/revenue", spec, [*steps[:3], "$20,000,000", steps[3]], dict(answer="$20,000,000"))
    spec.update(acall=True, inputs=[dict(context=context, query="Summarize this")])
    compare("docs/acall", spec, [action("SUBMIT(answer=context.splitlines()[-1])")],
            dict(answer="Total revenue: $20,000,000"))
    spec.update(acall=False, inputs=[dict(context="magic number 42", query="Find the magic number")])
    result = compare("docs/trajectory", spec, [action("print(context)"), action("SUBMIT(answer='42')")],
                     dict(answer="42"))
    assert result["predictions"][0]["trajectory"][0]["code"] == "print(context)"


def routing(blocks):
    block = next(block for block in blocks if "cheap_lm =" in block)
    main, sub = re.findall(r'dspy.LM\("([^"]+)"\)', block)
    signature = "data, query -> summary"
    spec = dict(kind="rlm", signature=signature, lm=dict(model=main), sub_lm=dict(model=sub),
                inputs=[dict(data="Revenue rose 10%", query="Summarize")])

    def reference(answer):
        return dspy.RLM(signature, sub_lm=Oracle(answer, "sub").lm(model=sub))

    compare("docs/sub-lm", spec, [action("SUBMIT(summary=llm_query(query + ': ' + data))"), "Up 10%"],
            dict(summary="Up 10%"), reference=reference)

    scope = {}
    block = next(block for block in blocks if "def add(" in block)
    exec(block[block.index("def add("):].split("\n\n")[0], scope)
    add = scope["add"]
    tool = dict(name="add", args=dict(a=dict(type="integer"), b=dict(type="integer")),
                returns="integer", desc=add.__doc__, wrapped=True)

    def reply(event, payload):
        assert event == "tool" and payload["name"] == "add"
        return dict(value=add(**payload["arguments"]))

    spec = dict(kind="rlm", signature="question -> answer", tools=[tool], inputs=[dict(question="20 + 22?")])
    compare("docs/add", spec, [action("SUBMIT(answer=str(add(20, 22)))")], dict(answer="42"),
            direct_tools=[add], callback=reply)


def persistence(blocks):
    block = next(block for block in blocks if "optimized.save(" in block)
    spec = dict(kind="flex", signature="invoice: str -> total_cents: int",
                inputs=[dict(invoice="2 widgets @ $3.50, shipping $1.00")])
    src = """class Invoice(dspy.Module):
    def forward(self, invoice):
        import re
        qty, price, shipping = re.findall(r'[0-9.]+', invoice)
        return dspy.Prediction(total_cents=round(100*(int(qty)*float(price)+float(shipping))))"""
    initial = drive(dict(spec, module_src=src))
    with tempfile.TemporaryDirectory() as tmp, dspy.context(interpreter_factory=Interpreter):
        program = dspy.Flex(spec["signature"])
        program.load_state(initial["state"])
        path = Path(tmp) / "solver.json"
        scope = dict(optimized=program, dspy=dspy)
        exec(block.replace('"solver.json"', repr(str(path))), scope)
        restored = scope["restored"]
        assert restored(**spec["inputs"][0]).total_cents == 800
        assert drive(dict(spec, state=json.loads(path.read_text()))) == initial
        print("docs/solver", digest(initial))


def image(blocks):
    photo = dspy.Image(Image.new("RGB", (900, 600), "blue"))
    screen = dspy.Image(Image.new("RGB", (16, 16), "red"))
    crop = dspy.Image(photo.to_pil().crop((600, 400, 900, 600)))

    def take_screenshot() -> dspy.Image:
        return screen

    def reply(event, payload):
        assert event == "tool" and payload == dict(name="take_screenshot", arguments={})
        return screen.url

    code = next(block for block in blocks if block.startswith("crop ="))
    inputs = dict(photo=photo.url, question="What color is the screenshot?")
    spec = dict(kind="rlm", signature="photo: dspy.Image, question -> answer, crop: dspy.Image",
                inputs=[inputs], tools=[dict(name="take_screenshot", returns="image")])
    result = compare("docs/image", spec, [action("import dspy\n" + code), "blue", chat(answer="red")],
                     dict(answer="red"), direct_tools=[take_screenshot], callback=reply,
                     direct_inputs=[dict(inputs, photo=photo)])
    marker = result["predictions"][0]["crop"]
    parts, _ = json.JSONDecoder().raw_decode(marker.removeprefix("<<CUSTOM-TYPE-START-IDENTIFIER>>"))
    actual = dspy.Image("data:image/png;base64," + parts[0]["data"]).to_pil()
    assert actual.size == (300, 200) and actual.tobytes() == crop.to_pil().tobytes()

    stage = dict(kind="rlm", signature="photo: dspy.Image -> width: int", max_iters=1)
    for signature in ("photo -> width: int", stage["signature"]):
        pipeline = dict(kind="pipeline", signature=signature, stages=[stage], inputs=[dict(photo=photo.url)])
        result = drive(pipeline, lambda *_: action("SUBMIT(width=photo.to_pil().width)"))
        assert result["predictions"] == [dict(width=900)]
        print("docs/pipeline-image", signature, digest(result))


def tools(rlm, flex):
    for name, kind, signature, row, code, expected, resource in [
        ("fetch_metadata", "rlm", "documents, query -> answer", dict(documents="ID1", query="title"),
         "SUBMIT(answer=fetch_metadata(documents))", dict(answer="Manual"), dict(database=Database())),
        ("lookup_sku", "flex", "order: str -> total_cents: int", dict(order="ID1"),
         "SUBMIT(total_cents=lookup_sku(order)['cents'])", dict(total_cents=800),
         dict(catalog={"ID1": dict(cents=800)})),
    ]:
        block = next(block for block in rlm + flex if block.startswith(f"def {name}("))
        exec(block.split("\n\n")[0], resource)
        fn = resource[name]
        args = {"doc_id" if kind == "rlm" else "code": dict(type="string")}
        tool = dict(name=name, args=args, desc=fn.__doc__, returns="string" if kind == "rlm" else "object")
        spec = dict(kind=kind, signature=signature, inputs=[row], tools=[tool])
        compare("docs/" + name, spec, [action(code)], expected, direct_tools=[fn],
                callback=lambda event, payload: fn(**payload["arguments"]))


class Database:
    def get_metadata(self, doc_id):
        assert doc_id == "ID1"
        return "Manual"


def feedback(blocks):
    # Exercise the exact metrics against the same correct and incorrect totals.
    example = dict(invoice="2 widgets @ $3.50, shipping $1.00", total_cents=800)
    signature = "invoice: str -> total_cents: int"
    src = dspy.Flex(signature).module_src
    for index, block in enumerate(b for b in blocks if "def metric(" in b):
        scope = dict(dspy=dspy)
        exec(block[block.index("LLM_CALL_PENALTY =" if index else "def metric("):].split("\n\nsolve =")[0], scope)

        def reply(event, payload):
            if event == "lm":
                return chat(total_cents=800)
            assert event == "metric"
            kwargs = dict(program_trace=payload["program_trace"]) if index else {}
            return scope["metric"](dspy.Example(**payload["gold"]), dspy.Prediction(**payload["prediction"]),
                                   **kwargs).toDict()

        config = dict(trainset=[example, dict(example, total_cents=801)], candidate=dict(self=src))
        result = drive(dict(kind="flex", signature=signature, compile=config), reply)
        scores = result["stats"]["scores"]
        assert scores == [0.85 if index else 1.0, 0.0], scores
        print("docs/metric", scores)


if __name__ == "__main__":
    rlm = snippets("RLM", "5e7f4a6c129409c86ceb203579390e669d3c56dd0c75326eacd600ac6b87b289")
    flex = snippets("Flex", "53bab3441295270aa043ab384f78e314bff139f2763c36f6151f8ac0d74847b4")
    for case, args in [(revenue, [rlm]), (routing, [rlm]), (image, [rlm]), (tools, [rlm, flex]),
                       (feedback, [flex]), (persistence, [flex])]:
        if len(sys.argv) == 2 or case.__name__ in sys.argv[2:]:
            case(*args)
