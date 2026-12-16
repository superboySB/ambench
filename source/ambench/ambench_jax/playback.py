# Copyright (c) 2026, The AM-Bench Contributors.
# SPDX-License-Identifier: Apache-2.0

"""Build an offline viewer from a native evaluation's results.json and 30 Hz MP4 files."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import av
from PIL import Image

_CAMERAS = ("scene", "base", "ee")

_PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AM-Bench · 多视角回放</title>
<style>
:root {color-scheme:dark; font:16px/1.6 system-ui,sans-serif; background:#11171e; color:#e8eef6}
body {margin:4vh auto; width:min(94vw,1320px)}
header,.controls,#stats {display:flex; flex-wrap:wrap; align-items:center; gap:1rem}
header {justify-content:space-between}
h1 {font-size:1.35rem; margin:0}
button,select {font:inherit; background:#222e3b; border:1px solid #506170; padding:.4rem .8rem;
               color:inherit; border-radius:.5rem; max-width:100%}
button,input,select {cursor:pointer; accent-color:#4bd0b4}
#views {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,285px),1fr)); gap:1rem}
figure {margin:0; background:#202a35; border-radius:.75rem; overflow:hidden}
figcaption {padding:.45rem 1rem}
video {display:block; aspect-ratio:1; width:100%; max-height:62vh; background:#090e14; object-fit:contain}
.controls {margin-top:1rem; font-variant-numeric:tabular-nums}
input {flex:1; min-width:10rem}
#play {color:#101e24; background:#58dabe; font-weight:600; border:0}
.good {color:#65e2bb}
.bad,#error {color:#ffad84}
#stats,footer {color:#adc0d1; font-size:.92rem; margin:1rem 0}
#tasks {display:flex; flex-wrap:wrap; gap:1rem; margin-top:1rem}
</style>
<header><h1>AM-Bench · 多视角回放</h1><select id="episode" aria-label="选择试验"></select></header>
<div id="stats"></div>
<main id="views"></main>
<div class="controls">
  <button id="play" disabled>播放</button>
  <input id="seek" aria-label="同步进度" type="range" min="0" max="0" step="any" value="0" disabled>
  <output id="time"></output>
  <select id="rate" aria-label="速度">
    <option value=".25">0.25×</option><option value=".5">0.5×</option>
    <option value="1" selected>1×</option><option value="2">2×</option>
  </select>
</div>
<div id="tasks"></div>
<div id="error" role="alert"></div>
<footer>空格 播放或暂停　·　← / → 逐帧　·　拖动进度条同步跳转</footer>
<script>
const runs = __EPISODES__;
const get = id => document.getElementById(id);
const play = get('play'), seek = get('seek'), picker = get('episode'), rate = get('rate');
const labels = {scene:'全景',base:'机身',ee:'末端'};
let videos = [], lengthSec = 0, playing = false, request = 0;
function note(id, text, style='') {
  const span = document.createElement('span');
  span.textContent = text;
  span.className = style;
  get(id).append(span);
}
function clock(t) {
  seek.value = t;
  get('time').textContent = t.toFixed(2) + ' / ' + lengthSec.toFixed(2) + ' s';
}
function jump(t) {
  t = Math.max(0, Math.min(t, lengthSec));
  for (const v of videos) v.currentTime = t;
  clock(t);
}
function pause() {
  playing = false;
  cancelAnimationFrame(request);
  for (const v of videos) v.pause();
  play.textContent = '播放';
}
function sync() {
  if (!playing) return;
  const lead = videos[0];
  const t = lead.currentTime;
  if (t >= lengthSec || videos.some(v => v.ended)) {
    pause();
    jump(lengthSec);
    return;
  }
  for (const v of videos.slice(1)) {
    if (!v.seeking && Math.abs(v.currentTime - t) > 1/30) v.currentTime = t;
  }
  clock(t);
  request = requestAnimationFrame(sync);
}
function toggle() {
  if (play.disabled) return;
  if (playing) {
    pause();
    jump(videos[0].currentTime);
    return;
  }
  if (videos[0].currentTime >= lengthSec - .001) jump(0);
  playing = true;
  play.textContent = '暂停';
  const group = videos;
  Promise.all(group.map(v => v.play())).catch(err => {
    if (group === videos && playing && err.name !== 'AbortError') {
      pause();
      get('error').textContent = err.message;
    }
  });
  sync();
}
function load() {
  pause();
  const row = runs[picker.selectedIndex];
  for (const id of ['views','stats','tasks','error']) get(id).replaceChildren();
  note('stats', row.success ? '成功' : row.timeout ? '超时' : '未完成', row.success ? 'good' : 'bad');
  note('stats', row.steps + ' 步');
  if (row.tracking_rmse_m != null) note('stats', '跟踪 RMSE ' + (row.tracking_rmse_m*1000).toFixed(2) + ' mm');
  if (row.plunger_m != null) note('stats', '柱塞位移 ' + (row.plunger_m*1000).toFixed(2) + ' mm');
  for (const [name,ok] of Object.entries(row.subtasks))
    note('tasks', (ok ? '✓ ' : '✗ ') + name, ok ? 'good' : 'bad');
  lengthSec = seek.max = 0;
  play.disabled = seek.disabled = true;
  clock(0);
  videos = Object.entries(row.files).map(([camera,path]) => {
    const fig = document.createElement('figure'), cap = document.createElement('figcaption');
    cap.textContent = labels[camera];
    const v = document.createElement('video');
    v.muted = v.playsInline = true;
    v.preload = 'auto';
    v.onloadedmetadata = () => {
      if (videos.includes(v) && videos.every(item => Number.isFinite(item.duration))) {
        lengthSec = Math.min(...videos.map(item => item.duration));
        seek.max = lengthSec;
        play.disabled = seek.disabled = false;
        clock(0);
      }
    };
    v.onerror = () => {
      if (!videos.includes(v)) return;
      pause();
      get('error').textContent = '无法播放 ' + path + '，请检查文件和浏览器的 H.264 支持。';
    };
    v.src = path;
    v.playbackRate = Number(rate.value);
    v.onclick = toggle;
    fig.append(cap, v);
    get('views').append(fig);
    return v;
  });
}
runs.forEach(r => picker.add(new Option(r.task_id + ' · Seed ' + r.seed)));
picker.onchange = load;
play.onclick = toggle;
seek.oninput = () => { pause(); jump(Number(seek.value)); };
rate.onchange = () => videos.forEach(v => v.playbackRate = Number(rate.value));
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || play.disabled) return;
  if (!['Space','ArrowLeft','ArrowRight'].includes(e.code)) return;
  e.preventDefault();
  if (e.code === 'Space') { if (!e.repeat) toggle(); }
  else { pause(); jump(Number(seek.value) + (e.code === 'ArrowLeft' ? -1 : 1)/30); }
});
load();
</script>
</html>
"""


def generate(folder: Path, gif: bool = False) -> Path:
    """Index recorded episodes and optionally preview the first episode's cameras side by side."""
    report = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    episodes = []
    for row in report["results"]:
        task = row["task_id"]
        if not task or not all(c.isalnum() or c in "-_" for c in task):
            raise ValueError("Invalid task identifier in results.json")
        label = f"{task}-{int(row['seed']):08d}"
        files = {name: f"{label}-{name}.mp4" for name in _CAMERAS}
        files = {name: path for name, path in files.items() if (folder / path).is_file()}
        if files:
            episodes.append({**row, "subtasks": row.get("subtasks", {}), "files": files})
    if not episodes:
        raise ValueError("No matching MP4 files. Record with --video scene base ee --out <folder>.")
    # Embed data in the HTML so file:// playback requires no fetch or local server.
    data = json.dumps(episodes, allow_nan=False).replace("<", "\\u003c")
    output = folder / "index.html"
    output.write_text(_PAGE.replace("__EPISODES__", data), encoding="utf-8")
    if gif:
        paths = [folder / name for name in episodes[0]["files"].values()]
        _preview(paths, folder / "preview.gif")
    return output


def _preview(paths: list[Path], output: Path) -> None:
    """Sample native 30 Hz recordings, limiting memory to 120 reduced frames."""
    with ExitStack() as stack:
        sources = [stack.enter_context(av.open(str(path))) for path in paths]
        count = min(source.streams.video[0].frames for source in sources)
        stride = max(3, math.ceil(count / 120))
        tiles = []
        for i, frames in enumerate(zip(*(source.decode(video=0) for source in sources), strict=False)):
            if i % stride:
                continue
            images = [frame.to_image() for frame in frames]
            for image in images:
                image.thumbnail((240, 240))
            tile = Image.new("RGB", (sum(im.width for im in images), max(im.height for im in images)))
            offset = 0
            for image in images:
                tile.paste(image, (offset, 0))
                offset += image.width
            tiles.append(tile.convert("P", palette=Image.Palette.ADAPTIVE))
            if len(tiles) == 120:
                break
    if not tiles:
        raise ValueError("Cannot create a preview from empty video")
    tiles[0].save(output, save_all=True, append_images=tiles[1:], duration=round(stride * 1000 / 30), loop=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory containing results.json and MP4s")
    parser.add_argument("--gif", action="store_true", help="Also create preview.gif from the first episode")
    args = parser.parse_args()
    try:
        print(generate(args.input, args.gif))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
