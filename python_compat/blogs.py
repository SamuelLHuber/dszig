"""Pinned article fragments. Run in the guest with explicit fixtures for elided code."""
import hashlib
import dspy
import requests
from bs4 import BeautifulSoup
from check import action, chat, compare


def article(url):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    blocks = BeautifulSoup(response.content, "html.parser").select("pre")
    print(url, flush=True)

    def get(index, sha):
        block = blocks[index].get_text()
        if hashlib.sha256(block.encode()).hexdigest() != sha:
            raise ValueError(f"Changed article block {index} at {url}")
        return block
    return get


def rlm():
    post = article("https://blog.isaacmiller.dev/posts/rlm")
    logs = post(2, "d4e23fc43c18f59662ff66b0c6896561bb75b66e3444e93502f02f2bce2fdbfb")
    # Supply the missing comma after all_my_logs. The other example names
    # CodebaseUnderstanding instead of CodebaseSubset and omits OutputField().
    call = logs.replace("logs = all_my_logs", "logs = all_my_logs,")
    tree = post(3, "d51a06b0c123d3140d87584dfda88ad3b1de5807e39ecccbfff3b06d495b4289")
    tree = tree.replace("CodebaseUnderstanding", "CodebaseSubset").replace("dspy.OutputField\n", "dspy.OutputField()\n")
    use = post(4, "e54f354f83ae871ea5a1e9414e3d1152ef368ff1882cb06f71b56883b368969a")
    for name, src, reply, value in [
        ("logs", "all_my_logs=['Where can I buy ice cream?']\n" + call + "\nanswer=result.answer",
         "SUBMIT(answer=str(any('ice cream' in x for x in logs)))", "True"),
        ("tree", "from typing import List\ndspy_repo={'rlm.py':'RLM', 'lm.py':'LM'}\n" + tree + use +
         "\nanswer=','.join(rlm_relevant_files)",
         "SUBMIT(relevant_filepaths=[p for p,t in code_tree.items() if feature in t])", "rlm.py"),
    ]:
        body = "\n".join("        " + line for line in src.splitlines())
        code = ("class Blog(dspy.Module):\n    def forward(self, q):\n" + body +
                "\n        return dspy.Prediction(answer=answer)")
        spec = dict(kind="flex", signature="q -> answer", inputs=[dict(q=name)], module_src=code)
        compare("miller/" + name, spec, [action(reply)], dict(answer=value))


def flex():
    original = article("https://www.cmpnd.ai/blog/let-the-model-write-the-code.html")
    second = article("https://pierrekasparian.com/en/blog/article/dspy-flex-llm-program-optimization")
    for name, post, sha in [
        ("cmpnd", original, "bc276b873dec6f6baff65f4c03be3f5db5718473b4c06a79b2c802482bd2f009"),
        ("kasparian", second, "1c597b7c4bc3e719eeffaaca5a9d5f26c2c7e2d7b256d318a8bb88530457e1ac"),
    ]:
        scope = dict(dspy=dspy)
        exec(post(0, sha), scope)
        spec = dict(kind="flex", signature=scope["my_signature"], inputs=[dict(question="2 + 2?")])
        compare(name + "/baseline", spec, [chat(answer="4")], dict(answer="4"),
                reference=lambda _: scope["my_program"])
        exec(post(2, "3c14907b1f159d2dcce2b717ebf30d1eadd007c8b7300d00da9fdd2576bde66c"),
             dict(correct=1, PENALTY=0.2, n_llm_calls=1), scope)
        assert scope["score"] == 0.8

    source = original(3, "b8d6dad64fce49078b89b1483e9a09dde9daf8618c489f1f882e6d8405d36ddc")
    fixtures = """        nsim = inputs.pop('similarity')
        d = inputs['distance']
        addr_same = inputs['input_address'] == inputs['match_address']
        hn_diff = inputs['input_address'].split()[0] != inputs['match_address'].split()[0]
        containment = False
        analysis = 'Same house number' if not hn_diff else 'Different numbers'
        to_bool = bool
"""
    source = source.replace("        name_same =", fixtures + "        name_same =")
    row = dict(input_name="Cafe", match_name="Cafe", input_address="12 Main", match_address="12 Main",
               distance=10.0, similarity=1.0)
    spec = dict(kind="flex", module_src=source,
                signature="input_name, match_name, input_address, match_address, distance: float, similarity: float -> is_same: bool",
                inputs=[row, dict(row, distance=800.0), dict(row, similarity=0.3),
                        dict(row, similarity=0.7, match_address="12 Main Street")])
    result = compare("cmpnd/decision", spec, [chat(is_same=True)], dict(is_same=True))
    assert [p["is_same"] for p in result["predictions"]] == [True, False, False, True]


if __name__ == "__main__":
    flex()
    rlm()
