// Draws the map: the ground, where a find is likely, where the agent and the drone are looking, and who was seen.
"use strict";

function fit(canvas) {
  const ratio = devicePixelRatio || 1, w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  return ratio;
}

function drawMap() {
  const canvas = $("map"), [wide, high] = state.info.area;
  canvas.style.aspectRatio = wide / high;
  const ratio = fit(canvas), c = canvas.getContext("2d"), k = canvas.width / wide, u = ratio;
  c.setTransform(1, 0, 0, 1, 0, 0);
  c.clearRect(0, 0, canvas.width, canvas.height);

  c.drawImage(groundFor(canvas.width, canvas.height, k), 0, 0);
  if ($("heat").checked && state.expect) c.drawImage(heatFor(state.expect), 0, 0, canvas.width, canvas.height);

  for (const p of state.photos) {  // what each model has covered so far
    const high = p.why === "wide", at = [(p.x - p.w / 2) * k, (p.y - p.h / 2) * k, p.w * k, p.h * k];
    c.fillStyle = COLOUR[high ? "high" : "low"]; c.globalAlpha = high ? .07 : .16; c.fillRect(...at);
    c.strokeStyle = c.fillStyle; c.globalAlpha = high ? .95 : .3; c.lineWidth = (high ? 1.5 : .8) * u;
    c.setLineDash(high ? [7 * u, 4 * u] : []); c.strokeRect(...at); c.setLineDash([]); c.globalAlpha = 1;
  }

  for (const [x0, y0, x1, y1] of state.info.no_fly) {
    c.save(); c.beginPath(); c.rect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k); c.clip();
    c.strokeStyle = "rgb(255 107 107 / .55)"; c.lineWidth = 1.5 * u; c.beginPath();
    for (let x = x0 - (y1 - y0); x < x1; x += 18 * u / k) { c.moveTo(x * k, y1 * k); c.lineTo((x + y1 - y0) * k, y0 * k); }
    c.stroke(); c.restore();
    c.strokeStyle = COLOUR.missed; c.lineWidth = 1.5 * u; c.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k);
  }
  const box = ([x0, y0, x1, y1], colour, width, dash = []) => {
    c.strokeStyle = colour; c.lineWidth = width * u; c.setLineDash(dash.map(d => d * u));
    c.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k); c.setLineDash([]);
  };
  for (const old of state.dropped) box(old.box, COLOUR.muted, 1.4, [3, 5]);
  for (const target of state.targets) box(target.box, COLOUR.agent, target.strength === "likely" ? 2.4 : 1.4);

  const sought = new Set(state.targets.map(t => t.place)), below = ([x0, , x1, y1]) => [x0, y1 + 12 * u / k, x1, y1 + 12 * u / k];
  const named = [...state.areas.values()].filter(a => a.box[2]).sort((a, b) => sought.has(b.place) - sought.has(a.place)).map(a => sought.has(a.place)  // numbered as in the table and the trace
    ? [`${a.number}  ${a.place}: ${[...a.who].join(", ")}`, below(a.box), COLOUR.agent] : [`${a.number}  ${a.place}${a.closed ? `: ${a.closed.toLowerCase()}` : ""}`, below(a.box), "#c9d1d5"]);
  const others = state.info.places.filter(p => !state.areas.has(p.name));
  labels(c, [...named, ...state.info.no_fly.map(box => ["no-fly zone", box, "#fff"]),
             ...($("names").checked ? others.map(p => [p.name, p.box, "#fff"]) : [])], k, u);

  const here = pose();
  c.strokeStyle = COLOUR.drone; c.lineWidth = 1.6 * u; c.lineJoin = "round"; c.globalAlpha = .75;
  c.beginPath(); c.moveTo(state.info.home[0] * k, state.info.home[1] * k);
  for (const p of state.poses) c.lineTo(p.x * k, p.y * k);
  c.lineTo(here.x * k, here.y * k); c.stroke(); c.globalAlpha = 1;

  const [hx, hy] = state.info.home;
  c.fillStyle = "#fff"; c.strokeStyle = "#14181b"; c.lineWidth = 2 * u;
  c.beginPath(); c.rect(hx * k - 5 * u, hy * k - 5 * u, 10 * u, 10 * u); c.fill(); c.stroke();

  if (state.debrief) for (const p of state.debrief.people) if (!p.found) cross(c, p.x * k, p.y * k, 7 * u, COLOUR.missed, 3 * u);
  for (const v of state.leads.values()) {
    pin(c, v.x * k, v.y * k, v.status, u);
    if (wrong(v)) cross(c, v.x * k, v.y * k, 5 * u, "#14181b", 2.5 * u);
  }

  if (here.altitude > 0) {  // what the camera sees, which model looks at it, and the drone above it
    const {w, h} = view(here), model = here.why === "wide" ? "high" : "low", working = !state.home && doing(state, here)[0] !== "Flying to";
    c.strokeStyle = working ? COLOUR[model] : "#fff"; c.lineWidth = 2.4 * u;
    c.strokeRect((here.x - w / 2) * k, (here.y - h / 2) * k, w * k, h * k);
    if (working) tag(c, NAMES[model], here.x * k, Math.min((here.y - h / 2) * k, here.y * k - 19 * u), COLOUR[model], u);  // clear of the wings
  }
  drone(c, here.x * k, here.y * k, (17 + here.altitude / 24) * u, heading(here), u);

  $("clock").textContent = clock(now);
  $("altitude").textContent = `${Math.round(here.altitude)} m`;
  const share = here.battery / state.info.battery, left = $("left");
  left.style.width = `${share * 100}%`; left.classList.toggle("low", here.battery < here.to_get_home + 60);
  $("battery").replaceChildren(percent(share), made("small", `about ${lasting(here.battery)}`));
}

// A name on a coloured ground, on top of whatever the drone is looking at.
function tag(c, text, x, y, colour, u) {
  c.font = `650 ${11.5 * u}px system-ui`; c.textAlign = "center"; c.textBaseline = "middle";
  const w = c.measureText(text).width + 12 * u, h = 17 * u, left = Math.min(Math.max(x - w / 2, 0), c.canvas.width - w), top = Math.max(y - h - 5 * u, 0);
  c.fillStyle = colour; c.fillRect(left, top, w, h);
  c.fillStyle = "#0d1113"; c.fillText(text, left + w / 2, top + h / 2 + u / 2);
}

// Names of places, each as close to its place as it can be without covering another name. One that fits nowhere is left out.
function labels(c, named, k, u) {
  c.font = `${12 * u}px system-ui`; c.textAlign = "center"; c.textBaseline = "middle"; c.lineJoin = "round";
  const taken = [], row = 15 * u;
  for (const [text, [x0, y0, x1, y1], colour] of named) {
    const half = c.measureText(text).width / 2 + 4 * u;
    const x = Math.min(Math.max((x0 + x1) / 2 * k, half), c.canvas.width - half);
    const free = y => y > row / 2 && y < c.canvas.height - row / 2
      && taken.every(t => Math.abs(t.x - x) >= t.half + half || Math.abs(t.y - y) >= row);
    const y = [0, 1, -1, 2, -2].map(n => (y0 + y1) / 2 * k + n * row).find(free);
    if (y === undefined) continue;
    taken.push({x, y, half});
    c.lineWidth = 3 * u; c.strokeStyle = "rgb(13 16 18 / .75)"; c.strokeText(text, x, y);
    c.fillStyle = colour; c.fillText(text, x, y);
  }
}

// The satellite picture, with the drone's own sharper view wherever it has taken a photo.
// Ground it has searched low is clear. The rest is darker, by how well a photo there would have shown a person.
let groundCanvas = document.createElement("canvas"), groundKey = "";
function groundFor(w, h, k) {
  const key = `${w}x${h}:${state.photos.length}:${Object.keys(ground)}:${state.info.title}`;
  if (key === groundKey) return groundCanvas;
  groundKey = key; groundCanvas.width = w; groundCanvas.height = h;
  const c = groundCanvas.getContext("2d"), {map, satellite} = ground;
  if (satellite || map) c.drawImage(satellite || map, 0, 0, w, h);
  c.fillStyle = `rgb(10 13 15 / ${satellite ? .38 : .62})`; c.fillRect(0, 0, w, h);
  if (!map) return groundCanvas;
  const s = map.naturalWidth / state.info.area[0];
  for (const p of [...state.photos].sort((a, b) => b.altitude - a.altitude)) {
    const x = Math.max(0, p.x - p.w / 2), y = Math.max(0, p.y - p.h / 2);
    const wide = Math.min(state.info.area[0], p.x + p.w / 2) - x, high = Math.min(state.info.area[1], p.y + p.h / 2) - y;
    const box = [x * k, y * k, wide * k, high * k];
    c.drawImage(map, x * s, y * s, wide * s, high * s, ...box);
    c.fillStyle = `rgb(10 13 15 / ${.45 * (1 - p.chance)})`; c.fillRect(...box);
  }
  return groundCanvas;
}

const heatCanvas = document.createElement("canvas");
function heatFor(e) {
  if (heatFor.of === e) return heatCanvas;
  heatFor.of = e;
  const bytes = Uint8Array.from(atob(e.rows), ch => ch.charCodeAt(0)), w = e.columns, h = bytes.length / w;
  heatCanvas.width = w; heatCanvas.height = h;
  const c = heatCanvas.getContext("2d"), picture = c.createImageData(w, h);
  const even = bytes.reduce((n, v) => n + (v > 128), 0) / bytes.length;  // fainter while it could be anywhere, so the map stays visible
  bytes.forEach((v, i) => picture.data.set([40 + v * .1, 90 + v * .25, 190 + v * .25, v < 40 ? 0 : (v - 40) * .8 * (1 - .75 * even)], i * 4));
  c.putImageData(picture, 0, 0);
  return heatCanvas;
}

// The way the drone flies, or last flew, from the last point of its path that is not where it is now.
function heading({x, y}) {
  const from = state.poses.findLast(p => Math.hypot(p.x - x, p.y - y) > 1);
  return from ? Math.atan2(y - from.y, x - from.x) : Math.PI / 2;
}

// A winged drone from above, pointing the way it flies. Half of its outline, from the nose to the V-shaped tail,
// in half wingspans: how far forward, how far to the side.
const OUTLINE = [[.62, 0], [.59, .07], [.5, .1], [.2, .085], [.12, 1], [-.03, 1], [-.08, .075], [-.42, .05], [-.68, .36], [-.8, .36], [-.62, 0]];
function drone(c, x, y, size, angle, u) {
  c.save(); c.translate(x, y); c.rotate(angle); c.beginPath();
  for (const [forward, side] of [...OUTLINE, ...OUTLINE.map(([f, s]) => [f, -s]).reverse()]) c.lineTo(forward * size, side * size);
  c.closePath(); c.lineJoin = "round";
  c.strokeStyle = "#14181b"; c.lineWidth = 3.6 * u; c.stroke();
  c.fillStyle = COLOUR.drone; c.fill(); c.restore();
}

function cross(c, x, y, r, colour, width) {
  c.strokeStyle = colour; c.lineWidth = width;
  c.beginPath(); c.moveTo(x - r, y - r); c.lineTo(x + r, y + r); c.moveTo(x + r, y - r); c.lineTo(x - r, y + r); c.stroke();
}

const wrong = lead => state.debrief?.wrong.includes(lead.id);

function pin(c, x, y, status, u) {
  if (status === "rejected") return cross(c, x, y, 3.5 * u, COLOUR.muted, 1.5 * u);
  c.fillStyle = COLOUR[STATUS[status]]; c.strokeStyle = "#14181b"; c.lineWidth = 2 * u;
  c.beginPath(); c.arc(x, y, (status === "confirmed" ? 8 : 6) * u, 0, 7); c.fill(); c.stroke();
}
