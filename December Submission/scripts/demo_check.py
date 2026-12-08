"""Demo smoke test: calls every endpoint used in the demonstration with real inputs and measures latency.
Writes facts/demo_check.json (consumed by build_facts.py).  Exit code 0 = all checks passed.
    python scripts/demo_check.py [--base http://127.0.0.1:8000] [--n 50]
"""
import argparse, json, os, statistics, sys, time, urllib.request

SUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(SUB)


def call(base, method, path, body=None, raw=None, ctype=None):
    data, headers = None, {}
    if body is not None:
        data, headers = json.dumps(body).encode(), {"Content-Type": "application/json"}
    if raw is not None:
        data, headers = raw, {"Content-Type": ctype}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        out = r.read()
        return r.status, out, (time.perf_counter() - t0) * 1000


def multipart(field, filename, content):
    b = "----demoCheckBoundary7MA4YWxk"
    pre = f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\nContent-Type: text/csv\r\n\r\n'.encode()
    return pre + content + f"\r\n--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8000"); ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args(); B = a.base
    checks, ok_all = [], True

    def check(name, fn):
        nonlocal ok_all
        try:
            detail = fn(); checks.append(dict(name=name, ok=True, detail=detail)); print(f"PASS  {name}  {detail}")
        except Exception as e:
            ok_all = False; checks.append(dict(name=name, ok=False, detail=repr(e))); print(f"FAIL  {name}  {e!r}")

    def health():
        s, b, _ = call(B, "GET", "/api/health"); assert s == 200 and json.loads(b)["status"] == "ok"; return "ok"
    check("health", health)

    def config():
        s, b, _ = call(B, "GET", "/api/model/config"); assert s == 200; return f"{len(json.loads(b))} keys"
    check("model config", config)

    def metrics():
        s, b, _ = call(B, "GET", "/api/model/metrics"); assert s == 200; return f"{len(b)} bytes"
    check("model metrics", metrics)

    def cm():
        s, b, _ = call(B, "GET", "/api/model/confusion-matrix"); assert s == 200; return "ok"
    check("confusion matrix", cm)

    for ep in ["/api/explainability/shap", "/api/explainability/attention"]:
        check(ep, lambda ep=ep: (lambda r: f"{len(r[1])} bytes" if r[0] == 200 else 1 / 0)(call(B, "GET", ep)))

    state = {}
    def subjects():
        s, b, _ = call(B, "GET", "/api/demo/subjects"); assert s == 200; d = json.loads(b)
        state["subjects"] = d; return f"{len(d)} demo subjects"
    check("demo subjects", subjects)

    def first_subject():
        d = state["subjects"]; x = d[0]
        return x.get("subject_id", x) if isinstance(x, dict) else x

    lat = []
    def predict():
        sid = first_subject()
        for i in range(a.n):
            s, b, ms = call(B, "POST", "/api/predict", {"subject_id": sid, "window_index": i % 5})
            assert s == 200; lat.append(ms)
        r = json.loads(b); p = r["probabilities"]
        assert abs(sum(p.values() if isinstance(p, dict) else p) - 1) < 1e-3
        return f"label={r['predicted_label']} median={statistics.median(lat):.1f} ms over {len(lat)}"
    check("single prediction (x n)", predict)

    def session():
        sid = first_subject()
        s, b, ms = call(B, "POST", "/api/predict/session", {"subject_id": sid, "trial_id": 0}); assert s == 200
        return f"{len(json.loads(b))} windows in {ms:.0f} ms"
    check("session trend", session)

    def upload():
        s, tpl, _ = call(B, "GET", "/api/predict/upload/template"); assert s == 200
        raw, ct = multipart("file", "upload_template.csv", tpl)
        s, b, ms = call(B, "POST", "/api/predict/upload", raw=raw, ctype=ct); assert s == 200
        d = json.loads(b); n = d["summary"]["rows_processed"]; assert n > 0 and d["summary"]["rows_rejected"] == 0
        return f"{n} template rows predicted in {ms:.0f} ms"
    check("CSV upload (served template round-trip)", upload)

    def upload_bad():
        path = os.path.join(REPO, "test_data", "synthetic", "synthetic_09_missing_columns.csv")
        raw, ct = multipart("file", os.path.basename(path), open(path, "rb").read())
        try:
            call(B, "POST", "/api/predict/upload", raw=raw, ctype=ct)
        except urllib.error.HTTPError as e:
            assert e.code in (400, 422); return f"rejected with HTTP {e.code} as expected"
        raise AssertionError("missing-column file was accepted")
    check("CSV upload rejects missing columns", upload_bad)

    out = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), base=B, all_passed=ok_all, checks=checks,
               predict_ms_median=statistics.median(lat) if lat else None,
               predict_ms_p95=sorted(lat)[int(0.95 * len(lat)) - 1] if lat else None, n_requests=len(lat))
    os.makedirs(os.path.join(SUB, "facts"), exist_ok=True)
    json.dump(out, open(os.path.join(SUB, "facts", "demo_check.json"), "w"), indent=2)
    print("ALL PASSED" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
