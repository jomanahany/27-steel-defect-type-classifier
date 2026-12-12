"""Record the narrated demo video of the RUNNING Streamlit app (Project 27).

What it does (nothing is simulated):
  1. Synthesises the narration (reports/demo/assets/narration.json) with the Windows speech engine (System.Speech).
  2. Drives Microsoft Edge with Playwright through the live app at APP_URL, capturing the screen through the
     Chrome DevTools screencast (lossless-quality JPEG frames with timestamps). Four title/summary slides
     (reports/demo/assets/slides.html) frame the app walkthrough.
  3. Aligns each narration clip with the moment its scene started, writes subtitles (.srt), and encodes an
     H.264/AAC MP4 with burned-in captions using the ffmpeg binary bundled in imageio-ffmpeg.

Usage (app must already be running):
  .venv\\Scripts\\streamlit run app\\streamlit_app.py --server.port 8502 --server.headless true
  .venv\\Scripts\\python scripts\\make_demo_video.py [--url http://localhost:8502] [--work <temp dir>]
Requirements: requirements-dev.txt (playwright, imageio-ffmpeg) and Microsoft Edge; Windows for the voices.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "reports" / "demo"
ASSETS = DEMO / "assets"
SHOTS = DEMO / "screenshots"
W, H = 1600, 900
VOICE = "Microsoft Zira Desktop"
SR = 22050
PAD = 0.7  # seconds of silence kept after each narration clip

CURSOR_JS = """
(() => {
  if (window.__demoCursor) return; window.__demoCursor = true;
  const add = () => {
    const c = document.createElement('div'); c.id = '__cursor';
    c.style.cssText = 'position:fixed;left:-50px;top:-50px;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;' +
      'background:rgba(255,255,255,.28);border:2px solid #ffffff;z-index:2147483647;pointer-events:none;transition:transform .12s';
    document.documentElement.appendChild(c);
    addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    addEventListener('mousedown', () => { c.style.transform = 'scale(.6)'; }, true);
    addEventListener('mouseup', () => { c.style.transform = 'scale(1)'; }, true);
  };
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', add); else add();
})();
"""


# ----------------------------------------------------------------------------- narration
def synthesise(segments, work: Path) -> dict[str, float]:
    """One WAV per segment via System.Speech; returns durations in seconds."""
    lines = ["Add-Type -AssemblyName System.Speech",
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
             f"$s.SelectVoice('{VOICE}')", "$s.Rate = -1",
             f"$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo({SR}, "
             "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)"]
    for seg in segments:
        txt = seg["text"].replace("'", "''")
        lines += [f"$s.SetOutputToWaveFile('{work / (seg['id'] + '.wav')}', $fmt)", f"$s.Speak('{txt}')"]
    lines.append("$s.Dispose()")
    ps1 = work / "tts.ps1"
    ps1.write_text("\n".join(lines), encoding="utf-8-sig")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)], check=True)
    out = {}
    for seg in segments:
        with wave.open(str(work / (seg["id"] + ".wav"))) as w:
            out[seg["id"]] = w.getnframes() / w.getframerate()
    return out


# ----------------------------------------------------------------------------- recorder
class Recorder:
    def __init__(self, page, work: Path):
        self.page, self.dir = page, work / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames: list[tuple[float, Path]] = []
        self.cdp = None
        self.marks: dict[str, float] = {}
        self.t0 = None

    async def start(self):
        self.cdp = await self.page.context.new_cdp_session(self.page)
        self.cdp.on("Page.screencastFrame", self._on_frame)
        await self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95, "maxWidth": W, "maxHeight": H,
                                                     "everyNthFrame": 1})

    async def restart(self):
        try:
            await self.cdp.send("Page.stopScreencast")
        except Exception:  # noqa: BLE001
            pass
        await self.start()

    def _on_frame(self, ev):
        ts = ev["metadata"].get("timestamp", time.time())
        p = self.dir / f"f{len(self.frames):06d}.jpg"
        p.write_bytes(base64.b64decode(ev["data"]))
        self.frames.append((ts, p))
        asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]}))

    def mark(self, sid: str):
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        self.marks[sid] = now - self.t0


async def move_click(page, loc, pause=0.35):
    await loc.scroll_into_view_if_needed()
    box = await loc.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    await page.mouse.move(x, y, steps=28)
    await asyncio.sleep(pause)
    await page.mouse.click(x, y)


async def settle(page, extra=0.8):
    """Wait until Streamlit has finished re-running the script."""
    await asyncio.sleep(0.5)
    for _ in range(160):
        running = (await page.locator('[data-testid="stStatusWidget"]').count()
                   + await page.locator('[data-testid="stSpinner"]').count()
                   + await page.get_by_text("Computing the explanation").count())
        if not running:
            break
        await asyncio.sleep(0.25)
    await asyncio.sleep(extra)


async def smooth_scroll_to(page, locator, block="start"):
    await locator.evaluate(f"el => el.scrollIntoView({{behavior: 'smooth', block: '{block}'}})")
    await asyncio.sleep(1.4)


async def scroll_main(page, dy, steps=12):
    await page.mouse.move(W * 0.6, H * 0.55, steps=8)
    for _ in range(steps):
        await page.mouse.wheel(0, dy / steps)
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.8)


async def choose(page, label: str, typed: str):
    """Open a Streamlit selectbox by its label, type to filter, press Enter."""
    box = page.get_by_role("combobox", name=label, exact=True).first
    await move_click(page, box)
    await asyncio.sleep(0.3)
    await page.keyboard.press("Control+A")
    await page.keyboard.type(typed, delay=110)
    await asyncio.sleep(0.6)
    option = page.get_by_role("option").filter(has_text=typed).first
    await option.wait_for(timeout=10000)
    await move_click(page, option, pause=0.25)
    await settle(page)


async def nav(page, name: str):
    """Open a page from the sidebar."""
    await move_click(page, page.locator('[data-testid="stSidebar"] [data-testid="stRadioOption"]').filter(has_text=name))
    await settle(page, 1.4)
    await to_top(page)


async def to_top(page):
    await page.locator('[data-testid="stMain"]').evaluate("el => el.scrollTo({top: 0, behavior: 'smooth'})")
    await asyncio.sleep(0.9)


async def classify(page):
    await move_click(page, page.get_by_role("button", name="Classify defect"))
    await settle(page)


async def shot(page, name: str):
    SHOTS.mkdir(parents=True, exist_ok=True)
    await page.evaluate("document.getElementById('__cursor') && (document.getElementById('__cursor').style.display='none')")
    await page.screenshot(path=str(SHOTS / f"{name}.png"))
    await page.evaluate("document.getElementById('__cursor') && (document.getElementById('__cursor').style.display='')")


async def run(url: str, work: Path, dur: dict[str, float]):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="msedge", headless=True)
        ctx = await browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=1, color_scheme="dark")
        await ctx.add_init_script(CURSOR_JS)
        page = await ctx.new_page()
        # warm the app (model loading) before recording starts
        await page.goto(url, wait_until="networkidle")
        await page.get_by_role("heading", name="SteelVision").first.wait_for(timeout=90000)
        rec = Recorder(page, work)
        slides = (ASSETS / "slides.html").resolve().as_uri()

        async def scene(sid, body):
            rec.mark(sid)
            t = time.time()
            await body()
            left = dur[sid] + PAD - (time.time() - t)
            if left > 0:
                await asyncio.sleep(left)

        async def slide(n):
            await page.goto(f"{slides}?s={n}")
            await rec.restart()
            await asyncio.sleep(0.3)

        await slide(1)
        await asyncio.sleep(0.5)

        async def s01():
            await shot(page, "00_title_slide")
        await scene("s01_title", s01)

        async def s02():
            await slide(2)
        await scene("s02_problem", s02)

        async def s03():
            await slide(3)
        await scene("s03_model", s03)

        async def s04():
            await page.goto(url, wait_until="networkidle")
            await rec.restart()
            await page.get_by_role("heading", name="SteelVision").first.wait_for()
            await settle(page, 3.5)
            await shot(page, "01_overview")
            await asyncio.sleep(dur["s04_app"] * 0.35)
            await scroll_main(page, 620, 40)
        await scene("s04_app", s04)

        async def s04b():
            await nav(page, "Prediction studio")
            await choose(page, "Start from example plate", "P003")
            await classify(page)
        await scene("s04b_studio", s04b)

        async def s05():
            await smooth_scroll_to(page, page.get_by_text("Inspection report").first, "start")
            await asyncio.sleep(1.0)
            await to_top(page)
            await shot(page, "02_prediction_report")
        await scene("s05_result", s05)

        async def s06():
            await smooth_scroll_to(page, page.get_by_text("Why this prediction").first, "start")
            await asyncio.sleep(1.2)
            await shot(page, "02b_shap_stains")
            await asyncio.sleep(dur["s06_shap"] * 0.5)
            await choose(page, "Explain the score of", "Bumps")
            await asyncio.sleep(2.0)
            await shot(page, "03_shap_runner_up_bumps")
        await scene("s06_shap", s06)

        async def s07():
            await to_top(page)
            await choose(page, "Start from example plate", "P014")
            await classify(page)
            await asyncio.sleep(2.5)
            await smooth_scroll_to(page, page.get_by_text("Why this prediction").first, "start")
            await asyncio.sleep(1.0)
            await shot(page, "04_zscratch_setting_note")
        await scene("s07_zscratch", s07)

        async def s08():
            await to_top(page)
            await choose(page, "Start from example plate", "P011")
            await classify(page)
            await shot(page, "05_send_to_inspector")
        await scene("s08_ambiguous", s08)

        async def s09():
            await nav(page, "Batch queue")
            await shot(page, "06_batch_queue")
            await asyncio.sleep(dur["s09_batch"] * 0.5)
            await smooth_scroll_to(page, page.get_by_text("Review queue (least confident first)").first, "start")
        await scene("s09_batch", s09)

        async def s10():
            await smooth_scroll_to(page, page.get_by_text("Plates predicted").first, "center")
            rng = page.locator('[data-testid="stSidebar"] input[type="range"]').first
            await rng.focus()
            for _ in range(4):
                await page.keyboard.press("ArrowRight")
                await asyncio.sleep(0.35)
            await settle(page, 1.0)
            await shot(page, "07_batch_threshold_0_80")
            await asyncio.sleep(2.5)
            for _ in range(4):
                await page.keyboard.press("ArrowLeft")
                await asyncio.sleep(0.3)
            await settle(page)
        await scene("s10_threshold", s10)

        async def s11():
            await smooth_scroll_to(page, page.get_by_text("Explain one plate").first, "start")
            await choose(page, "Plate", "P028")
            await smooth_scroll_to(page, page.get_by_text("Explain one plate").first, "start")
            await shot(page, "08_batch_explain_p028")
        await scene("s11_explain", s11)

        async def s11b():
            await nav(page, "AI insights")
            await shot(page, "09_ai_insights")
            await asyncio.sleep(dur["s11b_insights"] * 0.4)
            await smooth_scroll_to(page, page.get_by_text("How the faults differ").first, "start")
            await asyncio.sleep(1.0)
            await shot(page, "10_shap_by_fault")
        await scene("s11b_insights", s11b)

        async def s12():
            await nav(page, "Model performance")
            await shot(page, "11_model_performance")
            await asyncio.sleep(dur["s12_model"] * 0.3)
            await smooth_scroll_to(page, page.get_by_text("Results for each fault type").first, "start")
            await asyncio.sleep(dur["s12_model"] * 0.15)
            await smooth_scroll_to(page, page.get_by_text("Can the confidence be trusted?").first, "start")
            await asyncio.sleep(dur["s12_model"] * 0.12)
            await smooth_scroll_to(page, page.get_by_text("Limitations: read before relying").first, "start")
            await shot(page, "12_limitations")
        await scene("s12_model", s12)

        async def s12b():
            await nav(page, "Quality insights")
            await shot(page, "13_quality_insights")
        await scene("s12b_quality", s12b)

        async def s13():
            await slide(4)
        await scene("s13_close", s13)
        rec.mark("__end")
        await asyncio.sleep(0.5)
        await browser.close()
    return rec


# ----------------------------------------------------------------------------- assembly
def srt_time(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def chunks(text, limit=84):
    words, out, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > limit and cur:
            out.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
        if cur.endswith((".", "?", "!")) and len(cur) > limit * 0.55:
            out.append(cur); cur = ""
    if cur:
        out.append(cur)
    return out


def assemble(rec: Recorder, segments, dur, work: Path, out_mp4: Path, out_srt: Path):
    t0, end = rec.t0, rec.t0 + rec.marks["__end"]
    frames = [(ts, p) for ts, p in rec.frames if ts <= end + 1]
    # keep the last frame captured before t0 as the opening frame
    first = max([f for f in frames if f[0] <= t0] or [frames[0]], key=lambda f: f[0])
    seq = [(t0, first[1])] + [f for f in frames if f[0] > t0]
    lines = []
    for (ts, p), nxt in zip(seq, seq[1:] + [(end, None)]):
        d = max(nxt[0] - ts, 0.001)
        lines += [f"file '{p.as_posix()}'", f"duration {d:.4f}"]
    lines.append(f"file '{seq[-1][1].as_posix()}'")
    (work / "frames.txt").write_text("\n".join(lines), encoding="utf-8")
    total = end - t0
    audio = np.zeros(int((total + 1) * SR), dtype=np.int16)
    subs, k = [], 1
    for seg in segments:
        start = rec.marks[seg["id"]]
        with wave.open(str(work / (seg["id"] + ".wav"))) as w:
            clip = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        i = int((start + 0.25) * SR)
        audio[i:i + len(clip)] = clip[: max(0, len(audio) - i)]
        parts = chunks(seg["text"]); total_chars = sum(len(c) for c in parts); t = start + 0.25
        for c in parts:
            d = dur[seg["id"]] * len(c) / total_chars
            subs.append(f"{k}\n{srt_time(t)} --> {srt_time(t + d - 0.05)}\n{c}\n"); k += 1; t += d
    with wave.open(str(work / "narration.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(audio.tobytes())
    out_srt.write_text("\n".join(subs), encoding="utf-8")
    (work / "subs.srt").write_text("\n".join(subs), encoding="utf-8")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    style = "FontName=Segoe UI,FontSize=12,PrimaryColour=&H00FFFFFF,BackColour=&H18000000,BorderStyle=4,Outline=0,Shadow=0,MarginV=10"
    # fps first: a still slide is one long frame, and captions must change while it is shown
    vf = f"fps=30,scale=1920:1080:flags=lanczos:out_range=tv,subtitles=subs.srt:force_style='{style}',format=yuv420p"
    cmd = [ff, "-y", "-f", "concat", "-safe", "0", "-i", "frames.txt", "-i", "narration.wav",
           "-vf", vf, "-r", "30", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
           "-color_range", "tv", "-c:a", "aac", "-ar", "44100", "-b:a", "160k",
           "-movflags", "+faststart", "-shortest", str(out_mp4)]
    subprocess.run(cmd, check=True, cwd=work)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8502")
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    work = Path(a.work or tempfile.mkdtemp(prefix="p27_demo_"))
    work.mkdir(parents=True, exist_ok=True)
    segments = json.loads((ASSETS / "narration.json").read_text(encoding="utf-8"))
    dur = synthesise(segments, work)
    print("narration seconds:", round(sum(dur.values()), 1), flush=True)
    rec = asyncio.run(run(a.url, work, dur))
    print("frames captured:", len(rec.frames), flush=True)
    out = DEMO / "Project27_Demo.mp4"
    total = assemble(rec, segments, dur, work, out, DEMO / "Project27_Demo.srt")
    meta = {"video": out.name, "seconds": round(total, 1), "frames_captured": len(rec.frames),
            "scene_start_seconds": {k: round(v, 1) for k, v in rec.marks.items()}, "voice": VOICE,
            "app_url": a.url, "recorded": time.strftime("%Y-%m-%d %H:%M")}
    (DEMO / "recording_log.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
