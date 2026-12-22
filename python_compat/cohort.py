"""Replay the upstream cohort notebook with its full seeded data and Parquet loader."""
import difflib
import json
from pathlib import Path
import sys
import dspy
from check import Oracle, Interpreter, action, canonical, compare, digest, drive


def run(path):
    sys.path.insert(0, str(path))
    from dataframe import DataFrame
    from generate_cohort_data import generate_events, generate_subscriptions, generate_users

    cells = json.loads((path / "cohort_analysis_demo.ipynb").read_text())["cells"]
    source = next("".join(c["source"]) for c in cells if "".join(c["source"]).startswith("class CohortRetentionAnalysis"))
    namespace = {"dspy": dspy, "DataFrame": DataFrame}
    exec(source, namespace)
    signature = namespace["CohortRetentionAnalysis"]
    users = generate_users()
    subscriptions = generate_subscriptions(users)
    events = generate_events(users, subscriptions)
    inputs = dict(users=DataFrame(users), events=DataFrame(events), subscriptions=DataFrame(subscriptions))
    wire = {}
    for name, value in inputs.items():
        wire[name] = dict(data=value.to_sandbox().decode(), setup=value.sandbox_setup(), display=str(value),
                          assignment=value.sandbox_assignment("{name}", "{data}"), preview=value.rlm_preview())

    code = """data = users.merge(subscriptions, on='user_id')
data['lost'] = data.status == 'cancelled'
worst = data.groupby('acquisition_channel').lost.mean().idxmax()
advanced = events[events.event_type == 'advanced_reports'].user_id.unique()
subset = data[data.acquisition_channel == worst]
n = subset[subset.lost].user_id.isin(advanced).sum()
SUBMIT(overall_churn_rate=float(data.lost.mean()), worst_channel=worst,
       key_finding=f'{n} churned users used advanced reports', recommendations='Teach reporting during onboarding.')"""
    requests = []

    def answer(event, data):
        assert event == "lm" and not requests
        requests.append(data["request"])
        return action(code)

    with dspy.context(lm=Oracle(answer).lm(), interpreter_factory=Interpreter, adapter=dspy.ChatAdapter()):
        direct = dspy.RLM(signature, max_iters=15)(**inputs)
        assert direct.worst_channel == "paid_campaign_x"
        assert direct.overall_churn_rate == (subscriptions.status == "cancelled").mean()
    original = requests.pop()
    spec = dict(kind="rlm", signature_name=signature.__name__, instructions=signature.instructions,
                descriptions={k: f.json_schema_extra["desc"] for k, f in signature.fields.items()},
                sandbox_types=["DataFrame"], max_iters=15, inputs=[wire],
                signature="users: DataFrame, events: DataFrame, subscriptions: DataFrame -> "
                          "overall_churn_rate: float, worst_channel: str, key_finding: str, recommendations: str")
    print("rows", len(users), len(events), len(subscriptions), "wire", len(canonical(spec)), flush=True)
    result = drive(spec, answer, memory=4096)["predictions"][0]
    if requests != [original]:
        diff = difflib.unified_diff(canonical(original).split("\\n"), canonical(requests[0]).split("\\n"))
        raise AssertionError("\n".join(diff)[:1300])
    expected = json.loads(json.dumps(direct.toDict(), default=str))
    assert result == expected, (result.keys(), expected.keys())
    print("cohort", result["overall_churn_rate"], result["worst_channel"], result["key_finding"], digest(result))

    def get_users() -> DataFrame:
        return inputs["users"]

    def tool(event, data):
        assert event == "tool" and data == dict(name="get_users", arguments={})
        return wire["users"]

    spec = dict(kind="rlm", signature="question -> count: int", sandbox_types=["DataFrame"],
                tools=[dict(name="get_users", returns="DataFrame")], inputs=[dict(question="How many users?")])
    compare("cohort/tool", spec, [action("SUBMIT(count=len(get_users()))")],
            dict(count=len(users)), direct_tools=[get_users], callback=tool)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve() / "docs/docs/tutorials/dataframe_rlm/cohort_analysis")
