"""Self-contained broadcast-style schematic for a simulated opening drive."""

import json


def simulator_html(plays: list[dict]) -> str:
    """Render offensive personnel and illustrative motion without external assets."""
    payload = json.dumps(plays, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return _HEAD + payload + _BODY


_HEAD = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Opening-drive field simulator</title>
<style>
:root {
  color-scheme: dark;
  font-family: system-ui, sans-serif;
  color: #f4f7f6;
  background: transparent;
  font-variant-numeric: tabular-nums;
}
* { box-sizing: border-box }
body { margin: 0 }
button { font: inherit; cursor: pointer }
button:focus-visible { outline: 3px solid #fff09b; outline-offset: 3px }
button:disabled { opacity: .45; cursor: default }
.shell { background: #111d1b; border: 1px solid #40504a; border-radius: 16px; overflow: hidden }
.scoreboard {
  display: flex; align-items: center; flex-wrap: wrap; gap: 5px 16px;
  padding: 12px 16px; border-bottom: 1px solid #40504a;
}
#down { font-size: 1.13rem; font-weight: 800 }
#spot { font-size: .86rem; color: #c7d5cf }
#snap { margin-left: auto; color: #e6eee9; font-weight: 700; font-size: .82rem }
.field {
  position: relative; height: clamp(310px, 48vw, 390px);
  isolation: isolate; overflow: hidden; background: #1a6243;
  border-block: 2px solid #ecf5e9;
}
.field canvas, .markers, .ball-layer { position: absolute; inset: 0; width: 100%; height: 100% }
.ball-layer { pointer-events: none }
.player, .ball { position: absolute; transform: translate(-50%, -50%) }
.player {
  display: grid; place-items: center; align-content: center; padding: 0;
  width: 38px; height: 38px; border: 2px solid #ffe3e6; border-radius: 50%;
  background: #aa1737; color: #fff; font-size: .89rem; font-weight: 800; line-height: 1;
  box-shadow: 0 3px 5px #0008;
}
.player.line { background: #1c2930; border-color: #e4eef2 }
.player small { font-size: .55rem; margin-top: 2px; font-weight: 700; opacity: .97 }
.player:hover, .player[aria-pressed="true"] { border-color: #fff09b; box-shadow: 0 0 0 2px #24270d }
.ball {
  border-radius: 75% 25% 75% 25%; width: 15px; height: 9px; background: #743624;
  border: 1px solid #fff5dc; box-shadow: 0 1px 4px #000b; z-index: 1;
}
.controls { display: flex; flex-wrap: wrap; gap: 7px; padding: 12px 14px 8px }
.controls button {
  border: 1px solid #667e72; border-radius: 7px; padding: 6px 10px; min-height: 38px;
  color: #f4f7f6; background: #21342d; font-size: .86rem; font-weight: 700;
}
.controls button.primary { background: #ecf6e9; color: #13291d; border-color: #ecf6e9 }
.controls button:not(:disabled):hover { filter: brightness(1.19) }
.legend, .play-info, .player-info { padding: 0 15px }
.legend {
  display: flex; flex-wrap: wrap; gap: 4px 14px; margin: 1px 0 9px;
  font-size: .74rem; color: #cbd8d1;
}
.legend i { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 5px }
.scrimmage { background: #8ad1ff }
.first-down { background: #ffe76f }
.play-info { margin: 0 0 7px; font-size: .86rem; min-height: 1.3em }
.player-info {
  margin: 0; padding-top: 8px; padding-bottom: 11px; min-height: 39px; line-height: 1.35;
  border-top: 1px solid #40504a; color: #ecf4ef; font-size: .85rem;
}
.empty { padding: 18px }
@media (max-width: 500px) {
  .player { width: 29px; height: 29px; font-size: .72rem }
  .player small { font-size: .48rem; margin-top: 1px }
  .scoreboard { padding-inline: 12px; column-gap: 8px }
  .controls { padding-inline: 10px }
  .controls button { padding-inline: 8px; font-size: .81rem }
  .play-info, .legend, .player-info { padding-inline: 11px }
}
@media (max-width: 360px) {
  .player { width: 25px; height: 25px; font-size: .66rem }
  .controls { display: grid; grid-template-columns: repeat(2, 1fr) }
}
</style>
<main class="shell" aria-label="Opening-drive field simulator">
  <div id="simulator" hidden>
    <header class="scoreboard" aria-live="polite">
      <span id="down"></span><span id="spot"></span><span id="snap"></span>
    </header>
    <div class="field" id="field" role="group" aria-label="Atlanta offensive alignment">
      <canvas id="surface" aria-hidden="true"></canvas>
      <div class="markers" id="markers"></div>
      <div class="ball-layer" aria-hidden="true"><span class="ball" id="ball" hidden></span></div>
    </div>
    <nav class="controls" aria-label="Drive playback">
      <button id="prev" type="button">‹ Previous</button>
      <button id="next" type="button">Next ›</button>
      <button id="play" class="primary" type="button">Animate snap</button>
      <button id="drive" type="button">Play drive</button>
    </nav>
    <p class="legend">
      <span><i class="scrimmage"></i>Line of scrimmage</span>
      <span><i class="first-down"></i>Line to gain</span>
      <span>Offense moves up</span>
    </p>
    <p class="play-info" id="play-info"></p>
    <p class="player-info" id="player-info" aria-live="polite"></p>
  </div>
  <p id="empty" class="empty" hidden>No projected snaps are available.</p>
</main>
<script id="plays" type="application/json">"""

_BODY = r"""</script>
<script>
"use strict";

const ui = Object.fromEntries(
  [...document.querySelectorAll("[id]")].map(element => [element.id, element])
);
const plays = JSON.parse(ui.plays.textContent);
const ctx = ui.surface.getContext("2d");
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");
const lineSlots = ["LT", "LG", "C", "RG", "RT"];
const ordinal = ["", "1st", "2nd", "3rd", "4th"];
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const lerp = (a, b, fraction) => a + (b - a) * fraction;
let index = 0;
let snap = null;
let motion = null;
let frame = 0;
let timer = 0;
let playingDrive = false;

function place(element, x, progress) {
  element.style.left = x * 100 + "%";
  element.style.top = (snap.bottom + snap.span - progress) / snap.span * 100 + "%";
}

function pitch() {
  if (!snap) return;
  const { width, height } = ui.field.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (ui.surface.width !== pixelWidth) ui.surface.width = pixelWidth;
  if (ui.surface.height !== pixelHeight) ui.surface.height = pixelHeight;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const top = snap.bottom + snap.span;
  const y = yard => (top - yard) / snap.span * height;

  ctx.fillStyle = "#123b36";
  ctx.fillRect(0, 0, width, height);
  for (let yard = 0; yard < 100; yard += 5) {
    ctx.fillStyle = yard % 10 === 0 ? "#245840" : "#28654a";
    ctx.fillRect(0, y(yard + 5), width, y(yard) - y(yard + 5));
  }

  for (let yard = 0; yard <= 100; yard++) {
    if (yard < snap.bottom || yard > top) continue;
    const isGoal = yard === 0 || yard === 100;
    ctx.beginPath();
    ctx.strokeStyle = isGoal ? "#f4fff6" : "#ecfff0a3";
    ctx.lineWidth = isGoal ? 2 : 1;
    const marks = yard % 5 === 0 ? [[0, 1]] : [
      [0, .018], [.438, .452], [.548, .562], [.982, 1],
    ];
    for (const [from, to] of marks) {
      ctx.moveTo(from * width, y(yard));
      ctx.lineTo(to * width, y(yard));
    }
    ctx.stroke();
    if (!isGoal && yard % 10 === 0) {
      ctx.fillStyle = "#eff9f0";
      ctx.font = "700 13px system-ui";
      ctx.textAlign = "center";
      const label = String(Math.min(yard, 100 - yard));
      ctx.fillText(label, width * .09, y(yard) - 5);
      ctx.fillText(label, width * .91, y(yard) - 5);
    }
  }
  for (const [yard, color] of [[snap.start, "#8ad1ff"], [snap.lineToGain, "#ffe76f"]]) {
    ctx.fillStyle = color;
    ctx.fillRect(0, y(yard) - 1, width, 2);
  }

  ctx.font = "800 15px system-ui";
  ctx.textAlign = "center";
  ctx.fillStyle = "#e0f0e4";
  if (top >= 104) ctx.fillText("MINNESOTA", width / 2, y(105) + 5);
  if (snap.bottom <= -4) ctx.fillText("ATLANTA", width / 2, y(-5) + 5);
}

function alignPlayers(players, formation) {
  const compact = /bunch|tight|jumbo|goal.line/i.test(formation);
  const empty = /empty/i.test(formation);
  const trips = /trips/i.test(formation);
  const underCenter = /under.center|singleback|i.formation/i.test(formation);
  const qbDepth = underCenter ? 4.55 : /pistol/i.test(formation) ? 5.6 : 6.75;
  const slots = players.map(player => String(player.slot || "").toUpperCase());
  const backSlots = slots.filter(slot => /^(RB|FB)/.test(slot));
  const wideSlots = slots
    .filter(slot => /^(WR|SK)/.test(slot) || (empty && /^(RB|FB)/.test(slot)))
    .sort((a, b) => Number(b.startsWith("WR")) - Number(a.startsWith("WR")));
  const spread = compact ? [.13, .89, .83, .18, .71] : [.07, .93, .80, .18, .73];
  const tripSpread = [.07, .93, .83, .76, .19];
  const depths = trips ? [0, 0, 3.6, 7.4, 8] : [0, 0, 4.25, 8, 8];
  return players.map((player, i) => {
    const slot = slots[i];
    const lineIndex = lineSlots.indexOf(slot);
    const sequence = Number(slot.match(/\d+$/)?.[0] || 1);
    if (lineIndex >= 0) return { player, slot, x: .5 + .086 * (lineIndex - 2), depth: 0 };
    if (slot === "QB") return { player, slot, x: .5, depth: qbDepth };
    const backIndex = backSlots.indexOf(slot);
    if (backIndex >= 0 && !empty) {
      const backfield = underCenter ? [.5, .64, .36, .75, .25] : [.62, .38, .74, .26, .85];
      return { player, slot, x: backfield[backIndex % backfield.length], depth: 10 };
    }
    if (slot.startsWith("TE")) {
      const edges = [.76, .24, .85, .15, .67];
      return { player, slot, x: edges[(sequence - 1) % edges.length], depth: sequence < 3 ? 0 : 4 };
    }
    const position = wideSlots.indexOf(slot);
    if (position >= 0 && position < spread.length) {
      return { player, slot, x: (trips ? tripSpread : spread)[position], depth: depths[position] };
    }
    return { player, slot, x: .5, depth: 11 };
  });
}

function showPlayer(item) {
  const { player, slot } = item;
  const identity = [player.name || "Player unassigned", player.number == null
    || player.number === "" ? "" : "#" + player.number,
    player.position || slot, player.status || ""].filter(Boolean).join(" · ");
  for (const marker of snap.alignment) {
    marker.button.setAttribute("aria-pressed", String(marker === item));
  }
  ui["player-info"].textContent = identity;
}

function resetMarkers() {
  snap.bottom = snap.initialBottom;
  pitch();
  for (const item of snap.alignment) place(item.button, item.x, snap.start - item.depth);
  ui.ball.hidden = false;
  place(ui.ball, .5, snap.start + 2.5);
}

function loadPlay(newIndex) {
  index = newIndex;
  const play = plays[index];
  const hasGain = Number.isFinite(play.gain);
  const start = clamp(100 - (Number(play.yards_to_goal) || 0), 0, 100);
  const lineToGain = clamp(start + (Number(play.distance) || 0), start, 100);
  const finish = clamp(start + (hasGain ? play.gain : 0), 0, 100);
  const span = 36;
  const initialBottom = clamp(start - 14, -14, 110 - span);
  const alignment = alignPlayers(play.players || [], play.formation || "");
  snap = { play, start, lineToGain, finish, initialBottom,
    bottom: initialBottom, span, hasGain, alignment };
  ui.down.textContent = (ordinal[play.down] || "Down") + " & " +
    ((Number(play.distance) || 0) >= 100 - start ? "Goal" : play.distance);
  ui.spot.textContent = start === 50 ? "Midfield" :
    (start < 50 ? "ATL " + start : "MIN " + (100 - start));
  ui.snap.textContent = "Snap " + (index + 1) + " of " + plays.length;
  const gain = hasGain ? (play.gain > 0 ? "+" : "") + play.gain + " yd simulated" : "Gain unavailable";
  const call = play.call ? String(play.call).replace(/^./, letter => letter.toUpperCase()) : "";
  const callLabel = Number.isFinite(play.call_probability)
    ? call + " (" + Math.round(play.call_probability * 100) + "%)" : call;
  const result = call === "Pass" && play.gain === 0 ? "Completion unknown" : "";
  const nextSpot = 100 - play.next_yards_to_goal;
  const nextField = nextSpot === 50 ? "midfield" :
    (nextSpot < 50 ? "ATL " + nextSpot : "MIN " + (100 - nextSpot));
  const nextState = play.end_reason || (play.next_down
    ? "Next: " + ordinal[play.next_down] + " & " +
      (play.next_distance >= play.next_yards_to_goal ? "Goal" : play.next_distance) +
      " at " + nextField : "");
  ui["play-info"].textContent = [
    callLabel, play.personnel, play.formation, play.concept,
    play.overridden ? gain.replace("simulated", "entered") : gain, result, nextState,
  ].filter(Boolean).join(" · ");
  ui["player-info"].textContent = "Select a player for details. Alignment and motion are illustrative.";
  ui.prev.disabled = index === 0;
  ui.next.disabled = index === plays.length - 1;
  ui.play.disabled = !hasGain;
  ui.markers.replaceChildren();

  for (const item of alignment) {
    const { player, slot } = item;
    const button = document.createElement("button");
    const caption = document.createElement("small");
    caption.textContent = slot;
    button.type = "button";
    button.className = lineSlots.includes(slot) ? "player line" : "player";
    button.append(player.number == null || player.number === "" ? "—" : String(player.number), caption);
    button.setAttribute("aria-label", [player.name || "Unassigned", player.number == null
      || player.number === "" ? "" : "number " + player.number, slot].filter(Boolean).join(", "));
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => showPlayer(item));
    ui.markers.append(button);
    item.button = button;
  }
  resetMarkers();
}

function prepareMotion() {
  const concept = String(snap.play.concept || "").toLowerCase();
  const pass = /^pass$/i.test(snap.play.call);
  const direction = /\bleft\b/.test(concept) ? -1 : /\bright\b/.test(concept) ? 1 : 0;
  const qb = snap.alignment.find(item => item.slot === "QB");
  const back = snap.alignment.find(item => /^(RB|FB)/.test(item.slot)) || qb;
  const targets = snap.alignment.filter(item => /^(WR|TE|RB|FB|SK)/.test(item.slot));
  let receiver = targets.find(item => item.slot === "WR1") || targets[0];
  if (direction && targets.length) {
    receiver = targets.reduce((chosen, item) => direction * (item.x - chosen.x) > 0 ? item : chosen);
  }
  if (/screen/.test(concept) && back && back !== qb) receiver = back;
  const throwBall = pass && snap.play.gain >= 0;
  const zeroGainPass = throwBall && snap.play.gain === 0;
  const throwYards = /deep|go target|post target/.test(concept) ? 14 : /screen/.test(concept) ? -2 : 6;
  const destination = zeroGainPass ? clamp(snap.start + throwYards, 0, 100) : snap.finish;
  const actor = throwBall ? receiver : pass ? qb : back;
  const x = pass
    ? lerp(actor?.x ?? .5, .5, /cross|slant|in target|middle/.test(concept) ? .65 : .15)
    : .5 + direction * (/end|stretch|outside|toss|sweep/.test(concept) ? .23 : .125);
  return { pass, throwBall, actor, qb, x, destination, zeroGainPass };
}

function drawMotion(t) {
  const { actor, qb, pass, throwBall, x, destination, zeroGainPass } = motion;
  const progress = clamp((t - .26) / .74, 0, 1);
  const development = clamp((t - .08) / .92, 0, 1);
  const ballProgress = throwBall ? clamp((t - .31) / .69, 0, 1) : progress;
  const qbStart = snap.start - (qb?.depth ?? 5);
  const cameraPosition = lerp(qbStart, snap.finish, ballProgress);
  const newBottom = clamp(cameraPosition - 16,
    Math.max(-14, Math.min(snap.initialBottom, snap.finish - 8)),
    Math.min(110 - snap.span, Math.max(snap.initialBottom, snap.finish - 21)));
  if (newBottom !== snap.bottom && progress > 0) {
    snap.bottom = newBottom;
    pitch();
  }
  for (const item of snap.alignment) {
    let targetX = item.x;
    let targetY = snap.start - item.depth;
    if (item === actor) {
      const actorProgress = throwBall ? development : progress;
      targetX = lerp(item.x, x, actorProgress);
      targetY = lerp(targetY, destination, actorProgress);
    } else if (lineSlots.includes(item.slot)) {
      targetY += development * (pass ? -.9 : 1.7);
    } else if (/^(WR|TE)/.test(item.slot)) {
      targetY += development * (pass ? 6 : 2);
    }
    place(item.button, targetX, targetY);
  }

  if (t < .18) {
    place(ui.ball, .5, lerp(snap.start + 2.5, qbStart, t / .18));
    return;
  }
  if (throwBall) {
    place(ui.ball, lerp(.5, x, ballProgress), lerp(qbStart, destination, ballProgress));
    ui.ball.hidden = zeroGainPass && t === 1;
    return;
  }
  const handoff = clamp((t - .18) / .08, 0, 1);
  const carrierStart = lerp(qbStart, snap.start - (actor?.depth ?? 5), handoff);
  place(ui.ball, lerp(lerp(.5, actor?.x ?? .5, handoff), x, progress),
    lerp(carrierStart, snap.finish, progress));
}

function stopPlayback() {
  cancelAnimationFrame(frame);
  clearTimeout(timer);
  playingDrive = false;
  ui.drive.textContent = "Play drive";
}

function advanceDrive() {
  if (!playingDrive) return;
  if (index === plays.length - 1) {
    stopPlayback();
    return;
  }
  timer = setTimeout(() => {
    loadPlay(index + 1);
    animate();
  }, reduceMotion.matches ? 700 : 850);
}

function animate() {
  if (!snap.hasGain) {
    advanceDrive();
    return;
  }
  cancelAnimationFrame(frame);
  resetMarkers();
  motion = prepareMotion();
  if (reduceMotion.matches) {
    drawMotion(1);
    advanceDrive();
    return;
  }
  const startTime = performance.now();
  const duration = motion.pass ? 1450 : 1100;
  const tick = now => {
    const t = clamp((now - startTime) / duration, 0, 1);
    drawMotion(t);
    if (t < 1) frame = requestAnimationFrame(tick);
    else advanceDrive();
  };
  frame = requestAnimationFrame(tick);
}

if (plays.length) {
  ui.simulator.hidden = false;
  loadPlay(0);
  new ResizeObserver(pitch).observe(ui.field);
  ui.prev.addEventListener("click", () => { stopPlayback(); loadPlay(index - 1); });
  ui.next.addEventListener("click", () => { stopPlayback(); loadPlay(index + 1); });
  ui.play.addEventListener("click", () => { stopPlayback(); animate(); });
  ui.drive.addEventListener("click", () => {
    if (playingDrive) {
      stopPlayback();
      return;
    }
    if (index === plays.length - 1) loadPlay(0);
    playingDrive = true;
    ui.drive.textContent = "Stop drive";
    animate();
  });
} else {
  ui.empty.hidden = false;
}
</script>
</html>"""
