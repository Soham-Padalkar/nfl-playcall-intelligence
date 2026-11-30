"""Interactive field schematic for a simulated opening drive."""

import json


def simulator_html(plays: list[dict]) -> str:
    """Render offensive personnel and illustrative motion for the projected calls."""
    payload = json.dumps(plays, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return _HEAD + payload + _BODY


_HEAD = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Opening-drive field simulator</title>
<style>
/* Vantage · animated scrimmage */
:root {
  color-scheme: dark;
  --font-body: "Geologica", system-ui, sans-serif;
  --font-measure: Consolas, monospace;
  --color-ink: #eef3f6;
  --color-muted: #a7b6c6;
  --color-panel: #17212d;
  --color-inset: #101721;
  --color-rule: #38495c;
  --color-accent: #c8f573;
  --color-accent-ink: #18250b;
  --color-focus: #c8f573;
  --color-turf: #101925;
  --color-turf-alt: #172434;
  --color-endzone: #0b121d;
  --color-hash: #829aaf66;
  --color-scrimmage: #75bdf1;
  --color-to-gain: #e6b774;
  --color-route: #c8f573;
  --color-player: #304963;
  --color-ball: #c88d60;
  font-family: var(--font-body);
  color: var(--color-ink);
  background: transparent;
  font-variant-numeric: tabular-nums;
}
@font-face {
  font-family: "Geologica"; font-weight: 100 900; font-display: swap;
  src: url("./app/static/fonts/geologica.woff2") format("woff2");
}
* { box-sizing: border-box }
html, body { overflow-x: clip }
body { margin: 0 }
button { font: inherit; cursor: pointer }
button:focus-visible { outline: 2px solid var(--color-focus); outline-offset: 2px }
button:disabled { opacity: .55; cursor: not-allowed }
.shell { background: var(--color-panel); border: 1px solid var(--color-rule) }
.scoreboard {
  display: flex; align-items: center; flex-wrap: wrap; gap: 5px 16px;
  padding: 14px 15px 6px;
}
#down { font-size: 1.45rem; color: var(--color-accent); font-weight: 650 }
#spot, #snap { font-size: .875rem; color: var(--color-muted) }
#snap { margin-left: auto }
.field {
  position: relative; height: clamp(310px, 60vw, 420px);
  isolation: isolate; overflow: clip; background: var(--color-turf);
  border-block: 1px solid var(--color-rule);
}
.field canvas, .markers, .ball-layer { position: absolute; inset: 0; width: 100%; height: 100% }
.ball-layer { pointer-events: none }
#phase {
  position: absolute; top: 9px; left: 9px; pointer-events: none;
  padding: 5px 8px; border: 1px solid var(--color-rule); border-radius: 5px;
  background: var(--color-inset); color: var(--color-ink); font-size: .72rem;
}
.player, .ball { position: absolute; transform: translate(-50%, -50%) }
.player {
  display: grid; place-items: center; align-content: center; padding: 0;
  width: 38px; height: 38px; border: 1px solid var(--color-muted); border-radius: 50%;
  background: var(--color-player); color: var(--color-ink);
  font-family: var(--font-measure); font-size: .89rem; font-weight: 700; line-height: 1;
}
.player.line { background: var(--color-inset) }
.player small { font-family: var(--font-body); font-size: .57rem; margin-top: 2px }
.player:hover, .player[aria-pressed="true"] {
  background: var(--color-accent); color: var(--color-accent-ink); border-color: var(--color-focus);
}
.ball {
  border-radius: 75% 25% 75% 25%; width: 15px; height: 9px; background: var(--color-ball);
  border: 1px solid var(--color-ink); z-index: 1;
}
.controls { display: flex; flex-wrap: wrap; gap: 8px; padding: 12px 15px }
.controls button {
  border: 1px solid var(--color-rule); padding: 6px 10px; min-height: 44px;
  border-radius: 6px;
  color: var(--color-ink); background: var(--color-inset); font-size: .875rem; font-weight: 500;
}
.controls button.primary {
  background: var(--color-accent); color: var(--color-accent-ink); border-color: var(--color-accent);
}
.controls button:not(:disabled):hover { border-color: var(--color-focus) }
.controls button:not(:disabled):active { transform: translateY(1px) }
.legend, .play-info, .player-info { padding: 0 15px }
.legend {
  display: flex; flex-wrap: wrap; gap: 4px 14px; margin: 1px 0 9px;
  font-size: .75rem; color: var(--color-muted);
}
.legend i { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 5px }
.scrimmage { background: var(--color-scrimmage) }
.first-down { background: var(--color-to-gain) }
.route { border-top: 2px dashed var(--color-route) }
.play-info { margin: 0 0 12px; font-size: .875rem; min-height: 1.3em; color: var(--color-ink) }
.snap-result {
  margin: 0; padding: 7px 15px; font-size: .875rem;
  border-inline-start: 3px solid var(--color-to-gain); background: var(--color-inset);
}
.snap-result:empty { display: none }
.player-info {
  display: flex; align-items: center; gap: 12px;
  margin: 0; padding-top: 8px; padding-bottom: 8px; min-height: 74px; line-height: 1.35;
  border-top: 1px solid var(--color-rule); color: var(--color-ink); font-size: .875rem;
}
.player-info img {
  width: 64px; height: 56px; flex: none; object-fit: contain;
  background: var(--color-inset); border: 1px solid var(--color-rule);
}
.player-info span { display: block; color: var(--color-muted) }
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
    <p class="play-info" id="play-info"></p>
    <p class="snap-result" id="snap-result" aria-live="polite"></p>
    <nav class="controls" aria-label="Drive playback">
      <button id="drive" class="primary" type="button">Play drive</button>
      <button id="play" type="button">Animate snap</button>
      <button id="prev" type="button">Previous</button>
      <button id="next" type="button">Next</button>
    </nav>
    <div class="player-info" id="player-info" aria-live="polite"></div>
    <div class="field" id="field" role="group" aria-label="Projected offensive alignment">
      <canvas id="surface" aria-hidden="true"></canvas>
      <div class="markers" id="markers"></div>
      <div class="ball-layer" aria-hidden="true"><span class="ball" id="ball" hidden></span></div>
      <span id="phase"></span>
    </div>
    <p class="legend">
      <span><i class="scrimmage"></i>Line of scrimmage</span>
      <span><i class="first-down"></i>Line to gain</span>
      <span id="trace-legend"><i class="route"></i>Illustrated path</span>
      <span>Offense moves up</span>
    </p>
  </div>
  <p id="empty" class="empty" hidden>No projected snaps are available.</p>
  <noscript><p class="empty">Enable JavaScript to replay the script on the field.</p></noscript>
</main>
<script id="plays" type="application/json">"""

_BODY = r"""</script>
<script>
"use strict";

const ui = Object.fromEntries(
  [...document.querySelectorAll("[id]")].map(element => [element.id, element])
);
const plays = JSON.parse(ui.plays.textContent);
const offense = plays[0]?.offense || "ATL";
const defense = plays[0]?.defense || "MIN";
const offenseName = (plays[0]?.offense_name || "Atlanta").toUpperCase();
const defenseName = (plays[0]?.defense_name || "Minnesota").toUpperCase();
const ctx = ui.surface.getContext("2d");
const theme = getComputedStyle(document.documentElement);
const color = name => theme.getPropertyValue("--color-" + name).trim();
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

  ctx.fillStyle = color("endzone");
  ctx.fillRect(0, 0, width, height);
  for (let yard = 0; yard < 100; yard += 5) {
    ctx.fillStyle = color(yard % 10 === 0 ? "turf" : "turf-alt");
    ctx.fillRect(0, y(yard + 5), width, y(yard) - y(yard + 5));
  }

  for (let yard = 0; yard <= 100; yard++) {
    if (yard < snap.bottom || yard > top) continue;
    const isGoal = yard === 0 || yard === 100;
    ctx.beginPath();
    ctx.strokeStyle = color(isGoal ? "ink" : "hash");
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
      ctx.fillStyle = color("ink");
      ctx.font = "600 13px " + theme.getPropertyValue("--font-measure");
      ctx.textAlign = "center";
      const label = String(Math.min(yard, 100 - yard));
      ctx.fillText(label, width * .09, y(yard) - 5);
      ctx.fillText(label, width * .91, y(yard) - 5);
    }
  }
  for (const [yard, marker] of [[snap.start, "scrimmage"], [snap.lineToGain, "to-gain"]]) {
    ctx.fillStyle = color(marker);
    ctx.fillRect(0, y(yard) - 1, width, 2);
  }

  ctx.font = "600 15px " + theme.getPropertyValue("--font-body");
  ctx.textAlign = "center";
  ctx.fillStyle = color("ink");
  if (top >= 104) ctx.fillText(defenseName, width / 2, y(105) + 5);
  if (snap.bottom <= -4) ctx.fillText(offenseName, width / 2, y(-5) + 5);

  if (motion?.trace) {
    const [first, ...rest] = motion.trace;
    ctx.beginPath();
    ctx.strokeStyle = color("route");
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 6]);
    ctx.moveTo(first.x * width, y(first.y));
    for (const point of rest) ctx.lineTo(point.x * width, y(point.y));
    ctx.stroke();
    ctx.setLineDash([]);
  }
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
  const name = document.createElement("strong");
  name.textContent = player.name || "Player unassigned";
  const status = document.createElement("span");
  status.textContent = [player.number == null
    || player.number === "" ? "" : "#" + player.number,
    player.position || slot, player.status || ""].filter(Boolean).join(" / ");
  const details = document.createElement("div");
  details.append(name, status);
  const panel = ui["player-info"];
  panel.replaceChildren(details);
  const photoUnavailable = () => {
    const message = document.createElement("span");
    message.textContent = "Headshot unavailable";
    details.append(message);
  };
  if (player.headshot_url) {
    const photo = document.createElement("img");
    photo.alt = "Headshot of " + player.name;
    photo.referrerPolicy = "no-referrer";
    photo.addEventListener("error", () => { photo.remove(); photoUnavailable(); }, { once: true });
    photo.src = player.headshot_url;
    panel.prepend(photo);
  } else if (player.name) {
    photoUnavailable();
  }
  for (const marker of snap.alignment) {
    marker.button.setAttribute("aria-pressed", String(marker === item));
  }
}

function resetMarkers() {
  snap.bottom = snap.initialBottom;
  ui.phase.textContent = "Pre-snap";
  pitch();
  for (const item of snap.alignment) place(item.button, item.x, snap.start - item.depth);
  ui.ball.hidden = false;
  place(ui.ball, .5, snap.start + 2.4);
}

function loadPlay(newIndex) {
  index = newIndex;
  const play = plays[index];
  const previous = plays[index - 1];
  const hasGain = Number.isFinite(play.gain);
  const start = clamp(100 - (Number(play.yards_to_goal) || 0), 0, 100);
  const lineToGain = clamp(start + (Number(play.distance) || 0), start, 100);
  const finish = clamp(start + (hasGain ? play.gain : 0), 0, 100);
  const span = 36;
  const initialBottom = clamp(start - 14, -14, 110 - span);
  const alignment = alignPlayers(play.players || [], play.formation || "");
  snap = { play, start, lineToGain, finish, initialBottom,
    bottom: initialBottom, span, hasGain, alignment };
  motion = hasGain ? prepareMotion() : null;
  ui["trace-legend"].hidden = !motion?.trace;
  ui.down.textContent = (ordinal[play.down] || "Down") + " & " +
    ((Number(play.distance) || 0) >= 100 - start ? "Goal" : play.distance);
  ui.spot.textContent = start === 50 ? "Midfield" :
    (start < 50 ? offense + " " + start : defense + " " + (100 - start));
  ui.snap.textContent = "Snap " + (index + 1) + " of " + plays.length;
  const gain = hasGain ? (play.gain > 0 ? "+" : "") + play.gain + " yd simulated" : "Gain unavailable";
  const call = play.call ? String(play.call).replace(/^./, letter => letter.toUpperCase()) : "";
  const callLabel = Number.isFinite(play.call_probability)
    ? call + " (" + Math.round(play.call_probability * 100) + "%)" : call;
  const result = call === "Pass" && play.gain === 0 ? "Completion unknown" : "";
  const nextSpot = 100 - play.next_yards_to_goal;
  const nextField = nextSpot === 50 ? "midfield" :
    (nextSpot < 50 ? offense + " " + nextSpot : defense + " " + (100 - nextSpot));
  const nextState = play.end_reason || (play.next_down
    ? "Next: " + ordinal[play.next_down] + " & " +
      (play.next_distance >= play.next_yards_to_goal ? "Goal" : play.next_distance) +
      " at " + nextField : "");
  ui["play-info"].textContent = [
    callLabel, play.personnel, play.formation, play.concept,
    play.overridden ? gain.replace("simulated", "entered") : gain, result, nextState,
  ].filter(Boolean).join(" / ");
  ui["snap-result"].textContent = previous?.overridden && previous.first_down
    ? "First down earned on snap " + index + " · Ball at " + ui.spot.textContent
    : play.first_down ? "Projected result: first down" : "";
  ui["player-info"].textContent = "Select a position for player details. Alignment and motion are illustrative.";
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

const waypoint = (at, x, y) => ({ at, x: clamp(x, .035, .965), y: clamp(y, -12, 108) });
const initialPosition = item => waypoint(0, item?.x ?? .5, snap.start - (item?.depth ?? 6));
const snapped = .11;

function positionAt(path, time) {
  const index = path.findIndex(point => time < point.at);
  if (index < 0) return path.at(-1);
  if (index === 0) return path[0];
  const from = path[index - 1];
  const to = path[index];
  const progress = (time - from.at) / (to.at - from.at);
  return { x: lerp(from.x, to.x, progress), y: lerp(from.y, to.y, progress) };
}

function prepareRun(concept, direction, qb, back) {
  const { start, finish } = snap;
  const option = /\brpo\b/.test(concept);
  const outside = /\b(end|stretch|outside|toss|sweep)\b/.test(concept);
  const offTackle = /\btackle\b/.test(concept);
  const handoff = option ? .39 : .27;
  const runner = back || qb;
  const origin = initialPosition(runner);
  const mesh = waypoint(handoff, .5 + direction * .08, start - 5.2);
  const lane = .5 + direction * (outside ? .39 : offTackle ? .24 : .125);
  const cutY = Math.max(mesh.y, Math.min(start + (outside ? -2 : 0), finish));
  const trace = [
    origin, mesh,
    waypoint(.56, outside ? lane : lerp(mesh.x, lane, .75), cutY),
    waypoint(.78, lane, lerp(cutY, finish, .44)),
    waypoint(1, lane, finish),
  ];
  const quarterback = initialPosition(qb);
  const pivot = waypoint(.28, .5 - direction * .025, quarterback.y);
  const qbPath = [quarterback, { ...quarterback, at: snapped }, ...(option ? [pivot] : []), mesh,
    waypoint(.68, .5 - direction * .18, start - 5.9)];
  const paths = new Map([[qb, qbPath], [runner, trace]]);
  const ball = [waypoint(0, .5, start + 1.2), { ...quarterback, at: snapped },
    ...(option ? [pivot] : []), ...trace.slice(1)];
  const phases = [[0, "Snap"], [snapped, option ? "Option mesh" : "Exchange"],
    [handoff, outside ? "To the edge" : offTackle ? "Off tackle" : "Inside lane"],
    [1, "Play ends"]];
  return { paths, trace, ball, phases, duration: option ? 2400 : 2000, lineAction: "run", direction };
}

function routeFor(concept) {
  if (/screen|swing|bubble/.test(concept)) return ["screen", 2];
  if (/slant|rpo/.test(concept)) return ["slant", 6];
  if (/hitch|curl|comeback/.test(concept)) return ["hitch", 7];
  if (/\bdig\b|\bin target/.test(concept)) return ["dig", 12];
  if (/cross|drag|middle/.test(concept)) return ["cross", 10];
  if (/\bout target|flat|short pass (left|right)/.test(concept)) return ["out", 6];
  if (/post|angle/.test(concept)) return ["post", 16];
  if (/corner|flag/.test(concept)) return ["corner", 15];
  if (/\bgo\b|fly|fade|deep|seam|wheel|vertical/.test(concept)) return ["vertical", 19];
  if (/play.action/.test(concept)) return ["cross", 12];
  return ["stem", 8];
}

function receiverRoute(receiver, route, depth, arrival, hasCatch) {
  const { start, finish } = snap;
  const origin = initialPosition(receiver);
  const inward = origin.x < .5 ? 1 : -1;
  const yard = hasCatch
    ? route === "screen" ? Math.max(-4, Math.min(finish - start, -2)) : Math.min(finish - start, depth)
    : route === "screen" ? -2 : depth;
  const targetY = clamp(start + yard, -2, 101);
  const stem = fraction => lerp(start, targetY, fraction);
  let breakPoint;
  let targetX = origin.x;
  switch (route) {
    case "screen":
      breakPoint = waypoint(arrival * .52, lerp(origin.x, .5, .11), start - 6);
      targetX -= inward * .23;
      break;
    case "slant":
      breakPoint = waypoint(arrival * .47, origin.x + inward * .04, stem(.25));
      targetX += inward * .25;
      break;
    case "hitch":
      breakPoint = waypoint(arrival * .73, origin.x + inward * .035, targetY + 3);
      targetX += inward * .065;
      break;
    case "cross":
      breakPoint = waypoint(arrival * .46, origin.x + inward * .08, stem(.42));
      targetX = .5 + inward * .21;
      break;
    case "dig":
      breakPoint = waypoint(arrival * .63, origin.x + inward * .045, targetY);
      targetX += inward * .37;
      break;
    case "out":
      breakPoint = waypoint(arrival * .53, origin.x + inward * .1, stem(.86));
      targetX -= inward * .028;
      break;
    case "post":
    case "corner":
      breakPoint = waypoint(arrival * .61, origin.x + inward * .075, stem(.58));
      targetX += inward * (route === "post" ? .29 : -.16);
      break;
    default:
      breakPoint = waypoint(arrival * .52, origin.x + inward * .022, stem(.48));
      targetX += inward * .045;
  }
  const target = waypoint(arrival, targetX, targetY);
  const path = [origin, { ...origin, at: .035 }, breakPoint, target];
  if (hasCatch) path.push(waypoint(1, target.x + inward * Math.min(.07, (finish - target.y) / 110), finish));
  return { path, target };
}

function preparePass(concept, direction, qb, back, receiver) {
  const { start, finish } = snap;
  const fake = /play.action/.test(concept);
  const option = /\brpo\b/.test(concept);
  const [route, depth] = routeFor(concept);
  const screen = route === "screen";
  const throwBall = Boolean(receiver) && (snap.play.gain >= 0 || screen);
  const hasCatch = snap.play.gain !== 0;
  const release = fake ? .59 : option ? .49 : screen ? .43 : .48;
  const arrival = release + (route === "vertical" || route === "post" || route === "corner" ? .24 : .19);
  const quarterback = initialPosition(qb);
  const mesh = waypoint(fake ? .32 : .29, .5 + direction * .10, start - 5.1);
  const set = waypoint(release, .5 - direction * (fake ? .16 : screen ? .025 : .05),
    quarterback.y - (fake ? 2.6 : screen ? 2.1 : 1.4));
  const qbPath = [quarterback, { ...quarterback, at: snapped }, ...(fake || option ? [mesh] : []), set];
  const paths = new Map([[qb, qbPath]]);
  const ball = [waypoint(0, .5, start + 1.2), ...qbPath.slice(1)];
  const phases = [[0, "Snap"], [snapped, fake ? "Run fake" : option ? "Option mesh" : "Dropback"]];
  let trace = null;
  if (back && back !== receiver && (fake || option)) {
    paths.set(back, [initialPosition(back), mesh,
      waypoint(.74, .5 + direction * .25, start + 3)]);
  }
  if (throwBall) {
    const { path, target } = receiverRoute(receiver, route, depth, arrival, hasCatch);
    paths.set(receiver, path);
    trace = path;
    ball.push(target, ...path.slice(4));
    phases.push([release, "Pass in flight"]);
    if (hasCatch && finish !== target.y) phases.push([arrival, "After the catch"]);
  } else {
    const end = waypoint(1, set.x, finish);
    qbPath.push(end);
    ball.push(end);
  }
  phases.push([1, !hasCatch && throwBall ? "Target shown" : "Play ends"]);
  return {
    paths, trace, ball, phases, duration: fake || option ? 2700 : screen ? 2200 : 2400,
    hideBallAtEnd: throwBall && !hasCatch, lineAction: screen ? "screen" : "pass", direction,
  };
}

function prepareMotion() {
  const concept = String(snap.play.concept || "").toLowerCase();
  const qb = snap.alignment.find(item => item.slot === "QB");
  const back = snap.alignment.find(item => /^(RB|FB)/.test(item.slot));
  const targets = snap.alignment.filter(item => /^(WR|TE|RB|FB|SK)/.test(item.slot));
  const wide = targets.filter(item => /^(WR|TE|SK)/.test(item.slot));
  const side = /\bleft\b/.test(concept) ? -1 : /\bright\b/.test(concept) ? 1 : 0;
  const backSide = back && back.x < .5 ? -1 : 1;
  if (!/^pass$/i.test(snap.play.call)) {
    const direction = /\b(middle|center)\b/.test(concept) ? 0 : side || backSide;
    return prepareRun(concept, direction, qb, back);
  }
  const candidates = wide.length ? wide : targets;
  const preferred = candidates.find(item => item.slot === "WR1") || candidates[0];
  const sideline = candidates.reduce((chosen, item) => (
    side * (item.x - chosen.x) > 0 ? item : chosen
  ), preferred);
  const receiver = /screen|swing/.test(concept) && back ? back : side ? sideline : preferred;
  return preparePass(concept, side || backSide, qb, back, receiver);
}

function drawMotion(t) {
  const { paths, ball, phases, hideBallAtEnd, lineAction, direction } = motion;
  const ballPoint = positionAt(ball, t);
  const camera = clamp(snap.initialBottom, ballPoint.y - (snap.span - 5), ballPoint.y - 4);
  const newBottom = clamp(camera, -14, 110 - snap.span);
  if (newBottom !== snap.bottom) {
    snap.bottom = newBottom;
    pitch();
  }
  const development = clamp((t - snapped) / (1 - snapped), 0, 1);
  for (const item of snap.alignment) {
    const origin = initialPosition(item);
    if (paths.has(item)) {
      const point = positionAt(paths.get(item), t);
      place(item.button, point.x, point.y);
    } else if (lineSlots.includes(item.slot)) {
      const advance = lineAction === "run" ? 1.7 : lineAction === "screen" ? 2.6 : -.9;
      const shift = lineAction === "pass" ? 0 : direction * .06;
      place(item.button, origin.x + shift * development, origin.y + advance * development);
    } else {
      const release = lineAction === "run" ? 2 : 4 + 7 * origin.x;
      place(item.button, origin.x, origin.y + release * development);
    }
  }
  place(ui.ball, ballPoint.x, ballPoint.y + 1.2);
  ui.ball.hidden = Boolean(hideBallAtEnd && t === 1);
  const phase = phases.findLast(([at]) => t >= at)[1];
  if (ui.phase.textContent !== phase) ui.phase.textContent = phase;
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
  if (reduceMotion.matches) {
    drawMotion(1);
    advanceDrive();
    return;
  }
  const startTime = performance.now();
  const { duration } = motion;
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
  loadPlay(Math.max(0, plays.findIndex(play => play.start_here)));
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
