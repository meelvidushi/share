#!/usr/bin/env python3
"""Token and cost table for Distillery eval runs (Eagle / Home Health).

Usage (on highside):
    export LOCAL_TOKEN='Bearer eyJ...'      # from a logged-in session; "Bearer " prefix optional
    python eval_cost.py a9aa3003-f217-488f-b7ad-fcc2cdb6b7f3 [more run ids...] \
        [--host https://crln-distyl.elevancehealth.com] [--tenant 7076] [--baseline RUN_ID] [--debug]

Chain: run id -> system (CH7-*-Reauth first) -> eval results -> feedback link / request id
-> prior-auth result request_details.trace_id (or run_id match) -> execution steps llmMetadata -> cost.
Writes outputs/<run>_cases.csv and outputs/cost_table.md.
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import requests

UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)

# USD per 1M tokens: input, cached input, output. Order matters for substring matching.
PRICES = [
    ("gpt-6-luna", 0.10, 0.01, 0.50),
    ("gpt-6-sol", 2.00, 0.10, 10.00),
    ("gpt-5.4", 2.50, 0.25, 15.00),
    ("o3", 2.00, 0.50, 8.00),
]
LONG_CONTEXT = 272_000


class Api:
    def __init__(self, host, token, tenant, debug):
        self.host = host.rstrip("/")
        tok = token.strip()
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": tok if tok.lower().startswith("bearer ") else f"Bearer {tok}",
            "X-Active-Tenant": str(tenant),
            "Content-Type": "application/json",
        })
        self.debug = debug
        self.prefix = None  # discovered prefix for Eagle app routes

    def _req(self, method, path, **kw):
        url = f"{self.host}{path}"
        r = self.s.request(method, url, timeout=60, **kw)
        if self.debug:
            print(f"  [{r.status_code}] {method} {path}", file=sys.stderr)
        if r.status_code == 401:
            sys.exit("401 Unauthorized: LOCAL_TOKEN expired. Refresh it from a logged-in session.")
        return r

    @staticmethod
    def _json(r):
        """Parsed JSON body, or None if the response isn't JSON (e.g. the web UI's HTML page)."""
        if "json" not in (r.headers.get("Content-Type") or "").lower():
            return None
        try:
            return r.json()
        except ValueError:
            return None

    def get(self, path, **params):
        r = self._req("GET", path, params=params)
        return self._json(r) if r.ok else None

    def post(self, path, body):
        r = self._req("POST", path, data=json.dumps(body))
        return self._json(r) if r.ok else None

    def app(self, method, path, body=None, **params):
        """Eagle app routes; try the usual prefixes once, then remember the one that works."""
        # Never try the bare host: it serves the web UI, which answers 200 with HTML for any path.
        prefixes = [self.prefix] if self.prefix else ["/api", "/api/eagle", "/api/eaglehomehealth"]
        for p in prefixes:
            r = self._req(method, f"{p}{path}", params=params or None, data=json.dumps(body) if body else None)
            data = self._json(r)
            if r.ok and data is not None:
                self.prefix = p
                return data
            if r.status_code not in (404, 405):
                # The route exists under this prefix (e.g. 400 for an id that isn't a result); remember it.
                if data is not None or r.status_code < 500:
                    self.prefix = p
                return None
        return None


def paged(fetch):
    token = None
    while True:
        page = fetch(token) or {}
        for item in page.get("items") or page.get("results") or []:
            yield item
        token = page.get("next_page_token") or page.get("nextPageToken")
        if not token:
            return


def find_system_and_run(api, run_id):
    systems = list(paged(lambda t: api.get("/api/distillery/systems", max_page_size=100,
                                           **({"next_page_token": t} if t else {}))))
    if not systems:
        sys.exit("Could not list systems. Check host/tenant/token.")
    name = lambda s: s.get("name") or s.get("title") or ""
    systems.sort(key=lambda s: (not re.search(r"CH7.*Reauth", name(s), re.I), "reauth" not in name(s).lower()))
    for s in systems:
        run = api.get(f"/api/distillery/evals/{s['id']}/runs/{run_id}")
        if run:
            return s, run
    sys.exit(f"Run {run_id} not found in any of {len(systems)} systems.")


def walk(obj, key=""):
    """Yield (key, string value) for every string in a nested JSON value; parse JSON-in-strings."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v, key)
    elif isinstance(obj, str):
        s = obj.strip()
        if s[:1] in "{[":
            try:
                yield from walk(json.loads(s), key)
                return
            except ValueError:
                pass
        yield key, obj


def candidate_ids(result):
    """UUIDs from link/id-looking fields, most likely first."""
    ranked = []
    for k, v in walk([result.get("actual_output"), result.get("example_input"), result.get("check_results")]):
        kl = k.lower()
        score = (0 if "feedback" in kl or "link" in kl or "url" in kl
                 else 1 if "trace" in kl or "execution" in kl
                 else 2 if "request" in kl or "result" in kl or "run" in kl
                 else 3)
        for u in UUID_RE.findall(v):
            ranked.append((score, u.lower()))
    seen, out = set(), []
    for _, u in sorted(ranked):
        if u not in seen and u != str(result.get("run_id", "")).lower():
            seen.add(u)
            out.append(u)
    return out


def resolve_execution(api, result, run_id):
    """Return (execution_id, how) for one eval result."""
    for u in candidate_ids(result):
        for path in (f"/results/{u}", f"/results/result-id/{u}"):
            pa = api.app("GET", path)
            if pa:
                rd = pa.get("request_details") or pa.get("requestDetails") or {}
                if isinstance(rd, str):
                    try:
                        rd = json.loads(rd)
                    except ValueError:
                        rd = {}
                trace = rd.get("trace_id") or rd.get("traceId")
                if trace and steps_for(api, trace):
                    return trace, "feedback link -> request_details.trace_id"
        if steps_for(api, u):
            return u, "id in result is an execution id"
    return None, "no execution found"


_steps_cache = {}


def steps_for(api, execution_id):
    if execution_id not in _steps_cache:
        page = api.app("POST", "/execution-query/search",
                       body={"filter": {"executionIds": [execution_id]}, "maxPageSize": 100}) or {}
        steps = [st for ex in page.get("items", []) for st in ex.get("steps", [])]
        _steps_cache[execution_id] = steps
    return _steps_cache[execution_id]


def price_for(model):
    m = (model or "").lower()
    for key, i, c, o in PRICES:
        if key in m:
            return key, i, c, o
    return None, 0, 0, 0


def usage_of(meta):
    u = meta.get("usage") or {}
    det = u.get("prompt_tokens_details") or {}
    inp = u.get("prompt_tokens") or u.get("input_tokens") or 0
    out = u.get("completion_tokens") or u.get("output_tokens") or 0
    read = det.get("cached_tokens") or u.get("cache_read_input_tokens") or 0
    write = 0
    for src in (det, u):
        for k, v in src.items():
            if "cache" in k.lower() and ("write" in k.lower() or "creation" in k.lower()) and isinstance(v, (int, float)):
                write = max(write, v)
    return inp, out, read, write


def call_cost(model, inp, out, read, write):
    key, pi, pc, po = price_for(model)
    long_ctx = inp > LONG_CONTEXT and key and key != "o3"
    mi, mo = (2.0, 1.5) if long_ctx else (1.0, 1.0)
    write_rate = pi * (1.25 if key and key.startswith("gpt-6") else 1.0)
    uncached = max(inp - read - write, 0)
    cost = (uncached * pi * mi + read * pc * mi + write * write_rate * mi + out * po * mo) / 1e6
    return cost, bool(long_ctx), key


def analyze(api, run_id, debug):
    system, run = find_system_and_run(api, run_id)
    sid = system["id"]
    print(f"\n=== Run {run_id}\nsystem: {system.get('name')} ({sid})  version/save: {run.get('system_version')}")
    print("eval_configuration:", json.dumps(run.get("eval_configuration"), default=str)[:1500])
    print("run_level_metrics:", json.dumps(run.get("run_level_metrics"), default=str)[:1500])

    results = list(paged(lambda t: api.get(f"/api/distillery/evals/{sid}/results", run_ids=run_id,
                                           max_page_size=100, **({"next_page_token": t} if t else {}))))
    print(f"cases: {len(results)}")
    if debug and results:
        Path("outputs").mkdir(exist_ok=True)
        Path(f"outputs/{run_id}_first_result.json").write_text(json.dumps(results[0], indent=2, default=str))

    cases, errored, models = [], [], defaultdict(int)
    for res in results:
        name = res.get("example_name") or res.get("example_id")
        try:
            exe, how = resolve_execution(api, res, run_id)
            calls = [m for st in (steps_for(api, exe) if exe else []) for m in (st.get("llmMetadata") or [])
                     if isinstance(m, dict) and m.get("usage")]
        except Exception as e:  # one bad case shouldn't stop the whole run
            errored.append((name, None, f"error: {type(e).__name__}: {e}"))
            continue
        if not calls:
            errored.append((name, exe, how if exe else "no execution found"))
            continue
        row = dict(case=name, execution_id=exe, calls=len(calls), input=0, output=0, cache_read=0,
                   cache_write=0, cost=0.0, main_cost=0.0, main_input=0, main_read=0, long_context=False)
        costs = []
        for m in calls:
            inp, out, read, write = usage_of(m)
            c, lc, key = call_cost(m.get("model_name"), inp, out, read, write)
            models[m.get("model_name")] += 1
            row["input"] += inp; row["output"] += out; row["cache_read"] += read; row["cache_write"] += write
            row["cost"] += c; row["long_context"] |= lc
            costs.append((c, inp, read))
        main = max(costs)  # main reasoning call = most expensive call in the execution
        row["main_cost"], row["main_input"], row["main_read"] = main
        cases.append(row)
    return system, run, cases, errored, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--host", default="https://crln-distyl.elevancehealth.com")
    ap.add_argument("--tenant", default="7076")
    ap.add_argument("--baseline", help="GPT-5.4 baseline run id (compared on shared cases)")
    ap.add_argument("--debug", action="store_true", help="print every request; dump first result JSON")
    a = ap.parse_args()
    token = os.environ.get("LOCAL_TOKEN") or sys.exit("Set LOCAL_TOKEN first.")
    api = Api(a.host, token, a.tenant, a.debug)
    Path("outputs").mkdir(exist_ok=True)

    ids = a.run_ids + ([a.baseline] if a.baseline and a.baseline not in a.run_ids else [])
    data = {r: analyze(api, r, a.debug) for r in ids}

    lines = ["| Version | Run ID | Cases | Input Tokens | Output Tokens | Cache Read | Cache Write | Total Tokens | Cost | Cost / Case |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for rid, (system, run, cases, errored, models) in data.items():
        with open(f"outputs/{rid}_cases.csv", "w", newline="") as f:
            if cases:
                w = csv.DictWriter(f, fieldnames=list(cases[0]))
                w.writeheader(); w.writerows(cases)
        tot = {k: sum(c[k] for c in cases) for k in ("input", "output", "cache_read", "cache_write", "cost",
                                                     "main_cost", "main_input", "main_read")}
        n = len(cases) or 1
        lines.append(f"| {run.get('system_version')} | {rid} | {len(cases)} | {tot['input']:,} | {tot['output']:,} | "
                     f"{tot['cache_read']:,} | {tot['cache_write']:,} | {tot['input'] + tot['output']:,} | "
                     f"${tot['cost']:,.2f} | ${tot['cost'] / n:,.2f} |")
        print(f"\n--- {rid}")
        print(f"cases with usage: {len(cases)}; LLM calls/case: {sum(c['calls'] for c in cases) / n:.1f}")
        print("models recorded:", dict(models))
        print(f"main call cache-read share: {tot['main_read'] / (tot['main_input'] or 1):.1%}  "
              f"(near 0% = production-like)")
        print(f"cost share main vs follow-up: {tot['main_cost'] / (tot['cost'] or 1):.1%} / "
              f"{1 - tot['main_cost'] / (tot['cost'] or 1):.1%}")
        lc = [c["case"] for c in cases if c["long_context"]]
        if lc:
            print("long-context (>272k) pricing applied on:", lc)
        if errored:
            print("left out (no LLM usage):")
            for e in errored:
                print("   ", e)

    if a.baseline:
        base = {c["case"]: c["cost"] for c in data[a.baseline][2]}
        for rid in a.run_ids:
            shared = [c for c in data[rid][2] if c["case"] in base]
            if shared:
                b, x = sum(base[c["case"]] for c in shared), sum(c["cost"] for c in shared)
                print(f"\n{rid} vs baseline on {len(shared)} shared cases: {1 - x / b:.1%} saving")

    table = "\n".join(lines)
    Path("outputs/cost_table.md").write_text(table + "\n")
    print("\n" + table + "\n\nSaved: outputs/cost_table.md and outputs/<run>_cases.csv")


if __name__ == "__main__":
    main()
