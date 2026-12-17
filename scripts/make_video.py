"""Offline: python scripts/make_video.py /path/to/runs. Refresh summary with --summary-only."""
import argparse
import math
import re
import textwrap
import wave
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1]
docs = root / "docs"
out = root / "out"
data = json.loads((docs / "results.json").read_text())
mint = "#6ef0cb"
grey = "#b7cbd7"
white = "#f6fafc"


def rows():
    for task, practice, score in data["rows"]:
        yield task, practice, "[pending]" if score is None else f"{score:.2f}"


def summary():
    path = docs / "SUMMARY_DRAFT.md"
    start, rest = path.read_text().split("<!-- results -->")
    _, end = rest.split("<!-- end -->")
    table = ["Task | Practice evidence | Points", "---|---|---:"]
    table.extend(" | ".join(row) for row in rows())
    table.extend(["", "Code: " + data["code"]])
    path.write_text(start + "<!-- results -->\n" + "\n".join(table) + "\n<!-- end -->" + end)


def read_run(folder):
    events = list(map(json.loads, (folder / "events.jsonl").read_text().splitlines()))
    frames = [e for e in events if e["kind"] == "frame"]

    def scan(n):
        src = Image.open(folder / frames[n]["file"])
        return src.convert("F").point(lambda v: v / 256).convert("L")

    return events, frames, scan


def label(im, x, y, value, size, width, color=white, bold=False):
    draw = ImageDraw.Draw(im)
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    font = str(path) if path.exists() else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    while size >= 32:
        face = ImageFont.truetype(font, size)
        if face.getlength(value) <= width:
            draw.text((x, y), value, color, font=face, anchor="lt")
            return
        size -= 1
    raise ValueError(value)


def page(section, right):
    im = Image.new("RGB", (1920, 1080), "#091925")
    label(im, 80, 61, section, 36, 1080, mint, True)
    label(im, 1220, 61, right, 36, 630, grey)
    ImageDraw.Draw(im).line((80, 137, 1840, 137), "#365363", 3)
    return im


def story(runs):
    scored = runs / "scored-hunt-patch-unetched/20261216-225920-agent-hunt-patch-unetched"
    events, frames, scan = read_run(scored)
    tools = {e["name"]: e["result"] for e in events if e["kind"] == "agent_tool"}
    score = square_score()
    value = tools["measure"]["value_um"]
    # Only tool boundaries have a counted budget. Never substitute wall or readouts.t.
    def shot(step, title, lines, n, detail):
        if step in tools:
            used = tools["read_task"]["budget"]["time"] - tools[step]["left"]["seconds"]
            im = page("SCORED REPLAY    /    METALENS", f"Server at {step}   ~ {used:.0f} s")
        else:
            im = page("MICROSCOPY HACKATHON 3    /    3.2", step)
        label(im, 80, 271, title, 76, 670, white, True)
        for j, line in enumerate(lines.split("|")):
            label(im, 80, 420 + 69*j, line, 48, 670, grey)
        label(im, 80, 770, detail, 45, 670, mint, True)
        if n is None:
            for j in range(20):
                im.paste(scan(j+18).resize((200, 150)), (816+j%5*206, 244+j//5*156))
            foot = "20 survey tiles   /   acquisition order"
        else:
            im.paste(scan(n), (816, 155))
            foot = f"Frame {n:04}    /    {frames[n]['readouts']['mag']:.0f}×    /    backscattered electrons"
        label(im, 816, 931, foot, 34, 1030, grey)
        return im

    yield 8, shot("Universal SEM Defect Hunt", "One answer", "Unetched square|on a metalens", 38, "Simulated SEM")
    yield 10, shot("Agent design", "Who decides?", "Model: tool selection|Python: instrument control", 59, "Gemma 4   /   E4B")
    yield 8, shot("prepare", "Get an overview", "Level stage|Reset beam shift", 17, "01    Prepare")
    yield 9, shot("survey", "Search the lens", "20 overlapping fields", None, "02    Survey")
    for n in (38, 39):
        yield 4, shot("survey", "Candidate 1", "Zoom in", n, "03    Inspect")
    for n in (40, 42, 43, 45, 47, 50, 53, 56):
        yield 1, shot("inspect", "Find focus", "Noise-aware focus sweep", n, "03    Inspect")
    for n in (57, 58, 59):
        yield 3, shot("measure", f"{value:.2f} µm", "Three repeat scans", n, f"04    Spread: {tools['measure']['spread_pct']}%")
    yield 8, shot("measure", "Correct", "Submission accepted", 59, f"05    {score:.2f} points")

    gap, _, crop = read_run(runs / "20261217-094350-agent-try-hunt-gap-particle")
    residual = next(e["residual"] for e in gap if e["kind"] == "agent_gap_stig")
    for title, ids, caption, note in [
        ("Astigmatism", (57, 59, 61),
         "Through focus", "Before correction"),
        ("Adjust both stigmator axes", (81, 83, 85),
         f"Residual estimate: {residual:.1%}   /   practice answer accepted", "After correction"),
    ]:
        im = page("PRACTICE    /    PARTICLE IN A SENSOR GAP", note)
        label(im, 80, 187, title, 68, 1760, white, True)
        for j, n in enumerate(ids):
            x = 80 + 594*j
            im.paste(crop(n).crop((392, 296, 632, 476)).resize((568, 426)), (x, 320))
            label(im, x, 780, f"Focus {j+1}   /   frame {n:04}", 37, 568, grey)
        label(im, 80, 858, caption, 48, 1760, mint)
        yield 10, im

    yield 12, shot("Instrument safety", "Stage limits", "Guarded approach only", 17, "Touch alarm: stop")
    im = page("RESULTS    /    VIRTUAL SEM", "Practice earns no points")
    for i, row in enumerate([("Task", "Practice", "Scored points"), *rows()]):
        y = 164 + i*76
        for x, w, field in zip((80, 740, 1480), (630, 710, 355), row):
            label(im, x, y, field, 46, w, mint if not i or x == 1480 and field != "[pending]" else white, not i)
        ImageDraw.Draw(im).line((80, y+62, 1840, y+62), "#304554", 2)
    yield 20, im


def render(runs):
    out.mkdir(exist_ok=True)
    encoder = shutil.which("ffmpeg")
    if not encoder:
        try:
            import imageio_ffmpeg
            encoder = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            print("No encoder: numbered PNGs in out/ at 1 fps")
    index = 0
    for duration, im in story(runs):
        path = out / f"{index:04}.png"
        im.save(path)
        for j in range(1, duration):
            shutil.copyfile(path, out / f"{index+j:04}.png")
        index += duration
    if encoder:
        subprocess.run([encoder, "-loglevel", "error", "-y", "-framerate", "1", "-i",
                        str(out / "%04d.png"), "-t", str(index), "-an", "-r", "24",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "17", "-movflags", "+faststart", str(out / "hunt.mp4")], check=True)


def square_score():
    return next(score for task, _, score in data["rows"] if task == "Unetched square")


def stamp(frame):
    seconds, remainder = divmod(frame, 25)
    return f"00:{seconds//60:02}:{seconds%60:02},{40*remainder:03}"


def narrated(runs, recordings):
    folder = out / "speech"
    folder.mkdir(parents=True, exist_ok=True)
    script = (docs / "VIDEO_NARRATION.md").read_text().strip().replace("{score}", f"{square_score():.2f}").replace("{total}", f"{sum(r[2] or 0 for r in data['rows']):.0f}")
    scenes = script.split("\n\n")
    shots = iter(story(runs))
    voice = None
    cues, playlist = [], []
    start = 0
    ff = ["ffmpeg", "-loglevel", "error", "-y"]
    with wave.open(str(folder / "mix.wav"), "wb") as mix:
        mix.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        for i, (line, count) in enumerate(zip(scenes, [1,1,1,1,2,8,3,1,1,1,1,1], strict=True), 1):
            src = next((p for ext in ("wav", "m4a")
                        if recordings and (p := recordings / f"{i:02}.{ext}").exists()), None)
            if not src:
                if not voice:
                    voices = subprocess.check_output(["say", "-v", "?"], text=True)
                    voice = next((v.split("en_")[0].strip() for v in voices.splitlines()
                                  if "en_" in v and re.search("Premium|Enhanced", v)), "Samantha")
                    print(voice)
                src = folder / f"{i:02}.aiff"
                subprocess.run(["say", "-v", voice, "-r", "165", "-o", str(src), line], check=True)
            pcm = subprocess.check_output(ff + ["-i", str(src), "-af", "loudnorm=I=-16:TP=-2:LRA=7",
                                               "-ar", "48000", "-ac", "1", "-f", "s16le", "-"])
            if not any(pcm):
                raise ValueError(f"Silent scene {i}")
            length = math.ceil(len(pcm)/3840) + 15
            mix.writeframes(pcm.ljust(length*3840, b"\0"))
            print(i, start/25, length/25)
            # Balance two-line cues so a trailing word never flashes alone.
            lines = textwrap.wrap(line, 36)
            chunks = []
            while lines:
                take = 1 if len(lines) == 3 else 2
                chunks.append(" ".join(lines[:take]))
                lines = lines[take:]
            words = len(line.split())
            boundaries = {0: 0}
            used = 0
            for j, chunk in enumerate(chunks):
                a = round((length-15)*used/words)
                used += len(chunk.split())
                b = round((length-15)*used/words)
                boundaries[a] = j
                if used == words:
                    b = length
                cues.append(f"{len(cues)+1}\n{stamp(start+a)} --> {stamp(start+b)}\n{textwrap.fill(chunk, 36)}\n")
            images = [next(shots)[1] for _ in range(count)]
            cuts = sorted(set(boundaries) | {round(k*length/count) for k in range(count+1)})
            for a, b in zip(cuts, cuts[1:]):
                im = images[(a+b)*count//(2*length)].copy()
                # Reserve a dedicated caption band below the original card.
                card = Image.new("RGB", im.size, "#091925")
                card.paste(im.resize((1648, 927)), (136, 0))
                chunk = chunks[boundaries[max(k for k in boundaries if k <= a)]]
                for j, part in enumerate(textwrap.wrap(chunk, 36)):
                    face = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 51)
                    ImageDraw.Draw(card).text((960, 930+j*62), part, white, font=face, anchor="mt")
                name = f"{start+a}.png"
                card.save(folder / name)
                playlist.extend([f"file '{name}'", f"duration {(b-a)/25:.2f}"])
            start += length
    if start > 3125:
        raise ValueError("Over 125 seconds; shorten speech")
    playlist.append(f"file '{name}'")
    (folder / "list.txt").write_text("\n".join(playlist))
    (out / "hunt_narrated.srt").write_text("\n".join(cues))
    subprocess.run(ff + ["-f", "concat", "-i", str(folder / "list.txt"), "-i", str(folder / "mix.wav"),
                         "-t", str(start/25), "-vf", "fps=25,tpad=stop_mode=clone:stop_duration=1", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                         "-preset", "veryfast", "-crf", "17", "-c:a", "aac", "-b:a", "160k",
                         "-movflags", "+faststart", str(out / "hunt_narrated.mp4")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="?", type=Path, default=root / "runs")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--silent", action="store_true", help="Original silent timing")
    parser.add_argument("--narration-dir", type=Path, help="Optional 01.wav or 01.m4a etc.; missing scenes use say")
    args = parser.parse_args()
    if args.summary_only:
        summary()
    elif args.silent:
        render(args.runs)
    else:
        narrated(args.runs, args.narration_dir)
