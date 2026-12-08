"""D5 - Record the 2-3 minute demo video by driving the running app with Playwright (recordVideo),
with on-screen captions, then transcode to H.264 1080p MP4 with ffmpeg (imageio-ffmpeg binary).
Requires the demo to be running (scripts/demo_up.ps1). Shot list: deliverables/D5_Demo/DEMO_VIDEO_SCRIPT.md
    python scripts/record_demo.py
Output: deliverables/D5_Demo/demo.mp4
"""
import glob, html, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_report as BR
from capture_app import chromium_path
from playwright.sync_api import sync_playwright

SUB = BR.SUB; T = BR.fill_tokens
OUT = os.path.join(SUB, "deliverables", "D5_Demo"); RAW = os.path.join(SUB, "work", "video_raw")
APP = "http://127.0.0.1:5173"
REPO = os.path.dirname(SUB)
W, H = 1920, 1080

CAPTION_JS = """(t) => {
  let c = document.getElementById('__cap');
  if (!c) { c = document.createElement('div'); c.id='__cap';
    c.style.cssText='position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:1500px;z-index:2147483647;'+
      'background:rgba(20,24,60,.88);color:#fff;font:600 30px/1.3 Arial,sans-serif;padding:14px 26px;border-radius:12px;text-align:center;box-shadow:0 4px 18px rgba(0,0,0,.3)';
    document.body.appendChild(c); }
  c.textContent = t; }"""


def card(title, lines):
    li = "".join(f"<li>{html.escape(T(x))}</li>" for x in lines)
    return ("data:text/html;charset=utf-8," + f"""<html><body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;
      background:#1d2863;color:#fff;font-family:Arial"><div style="max-width:1500px"><h1 style="font-size:58px;margin:0 0 30px">{html.escape(title)}</h1>
      <ul style="font-size:36px;line-height:1.5">{li}</ul></div></body></html>""").replace("#", "%23")


def main():
    os.makedirs(OUT, exist_ok=True); shutil.rmtree(RAW, ignore_errors=True); os.makedirs(RAW)
    tpl = os.path.join(SUB, "work", "upload_template.csv")
    bad = os.path.join(REPO, "test_data", "synthetic", "synthetic_09_missing_columns.csv")
    t0 = time.time(); marks = []
    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=chromium_path())
        ctx = br.new_context(viewport={"width": W, "height": H}, record_video_dir=RAW, record_video_size={"width": W, "height": H})
        pg = ctx.new_page()
        cap = lambda t: pg.evaluate(CAPTION_JS, t)
        def mark(name): marks.append((round(time.time() - t0, 1), name))

        # 1 title card (hook)
        mark("title"); pg.goto(card(BR.INFO["project_title"], [
            "Can a model read mental workload from EEG + fNIRS on a person it has never seen?",
            "Team: " + ", ".join(m["name"] for m in BR.INFO.get("team", [])),
            "Mentor: " + BR.INFO["guide"]["name"] + "  |  PES University, Dept. of CSE"])); pg.wait_for_timeout(9000)
        # 2 overview
        mark("overview"); pg.goto(APP + "/overview", wait_until="networkidle")
        cap("Problem: classify Low vs High workload from simultaneous EEG + fNIRS, evaluated on unseen people"); pg.wait_for_timeout(8000)
        pg.mouse.wheel(0, 500); cap("Headline: honest leave-one-subject-out results, every number traceable"); pg.wait_for_timeout(6000)
        # 3 methodology
        mark("methodology"); pg.goto(APP + "/methodology", wait_until="networkidle")
        cap("Methodology: subject-held-out evaluation with an automated leakage audit"); pg.wait_for_timeout(5000)
        pg.mouse.wheel(0, 700); pg.wait_for_timeout(5000)
        # 4 live prediction
        mark("live"); pg.goto(APP + "/live", wait_until="networkidle")
        cap("Module: live prediction on a real held-out 10 s window"); pg.wait_for_timeout(4000)
        pg.locator("button.btn-solid").first.click(); pg.wait_for_timeout(2500)
        cap("Class probabilities, ground truth, confidence and modality attention"); pg.wait_for_timeout(5000)
        for _ in range(3): pg.mouse.wheel(0, 380); pg.wait_for_timeout(1600)
        cap("An exportable assessment report for every prediction"); pg.wait_for_timeout(4000)
        # 5 session trend
        mark("session"); pg.goto(APP + "/session", wait_until="networkidle")
        cap("Module: session trend - the model's load estimate across a whole recording"); pg.wait_for_timeout(2500)
        pg.locator("main button.btn").first.click(); pg.wait_for_timeout(9000)
        cap("Error lane marks every misclassified window; confidence below"); pg.wait_for_timeout(6000)
        # 6 upload
        mark("upload"); pg.goto(APP + "/upload", wait_until="networkidle")
        cap("Module: upload - extracted-feature CSV or raw MATLAB recordings"); pg.wait_for_timeout(4000)
        pg.locator('input[type="file"]').first.set_input_files(tpl)
        pg.locator("button.btn-solid").last.click(); pg.wait_for_timeout(3500)
        pg.mouse.wheel(0, 500); cap("Per-row predictions with a summary"); pg.wait_for_timeout(5500)
        pg.mouse.wheel(0, -2000); pg.wait_for_timeout(800)
        pg.locator('input[type="file"]').first.set_input_files(bad)
        pg.locator("button.btn-solid").last.click(); pg.wait_for_timeout(3000)
        cap("A file with missing columns is rejected with the exact list of what is missing"); pg.wait_for_timeout(6000)
        # 7 evidence
        mark("evaluation"); pg.goto(APP + "/evaluation", wait_until="networkidle")
        cap("Evidence: every metric is recomputed from the run's saved predictions"); pg.wait_for_timeout(5000)
        pg.mouse.wheel(0, 600); pg.wait_for_timeout(5000)
        mark("insights"); pg.goto(APP + "/insights", wait_until="networkidle")
        cap("Model insights: per-class recall and modality analysis"); pg.wait_for_timeout(6000)
        # 8 key result card
        mark("result"); pg.goto(card("Key result", [
            "Unseen people (26-fold LOSO): {{served.loso_acc|pct1}} accuracy; lockbox {{served.lockbox_acc|pct1}}",
            "Same data, only the split changed: shuffled windows {{protocol.P3_within_window_shuffled.hybrid_mean|pct1}} vs whole trials held out {{protocol.P4_within_trial_grouped.hybrid_mean|pct1}}",
            "High within-subject scores come from the protocol, not the model",
            "fNIRS (HbO + HbR) carries most of the cross-subject signal"])); pg.wait_for_timeout(14000)
        mark("end")
        vid = pg.video.path(); ctx.close(); br.close()
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    mp4 = os.path.join(OUT, "demo.mp4")
    subprocess.run([ff, "-y", "-i", vid, "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-vf", f"scale={W}:{H}", "-r", "30", "-movflags", "+faststart", "-an", mp4], check=True, capture_output=True)
    frames, secs = imageio_ffmpeg.count_frames_and_secs(mp4)
    size = os.path.getsize(mp4) / 1e6
    print(f"demo.mp4: {secs:.1f} s, {frames} frames, {size:.1f} MB; scene marks: {marks}")
    print("OK (120-180 s)" if 120 <= secs <= 180 else "DURATION OUT OF RANGE")
    import json
    json.dump(dict(seconds=round(secs, 1), frames=frames, mb=round(size, 1), marks=marks), open(os.path.join(SUB, "facts", "demo_video.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
