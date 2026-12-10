import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "desc": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract",
             json.dumps(CONTRACT, sort_keys=False)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        v = result[key]
        if v is None:
            if not rule.get("nullable", False):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(v, rule["type"]):
            problems.append("%s must be %s" % (key, rule["type"]))
        elif "allowed" in rule and v not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, rule["allowed"]))
    return problems