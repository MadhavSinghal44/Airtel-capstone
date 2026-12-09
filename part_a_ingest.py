import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, use_auth=True):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token} if use_auth else None
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}
    page, failures = 1, 0

    def wait(seconds):
        sleep(seconds)
        stats["simulated_wait_seconds"] += seconds

    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            wait(2 ** (failures - 1))
            continue

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            retry_after = resp.headers.get("Retry-After")  # exact key, as the brief says
            wait(int(retry_after) if retry_after is not None else 2 ** (failures - 1))
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP error %d" % resp.status_code)
        if not resp.ok:
            raise RuntimeError("Unexpected HTTP status %d" % resp.status_code)

        failures = 0
        data = resp.json()
        if not data:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
    return rows, stats


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def run_ingest():
    """Fetch, dedupe, write outputs/ingest_report.json. Returns the unique rows."""
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe(rows)

    # auth failure test: fresh API, no header, our own error handling
    auth_api = MockTicketAPI()
    auth_status = None
    try:
        fetch_all(auth_api, sleep=lambda s: None, use_auth=False)
    except RuntimeError as e:
        auth_status = int(str(e).split()[-1])
    auth_retried = auth_api.calls > 1

    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return unique


if __name__ == "__main__":
    run_ingest()
    print(open("outputs/ingest_report.json").read())