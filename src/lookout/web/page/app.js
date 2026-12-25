// Draws a mission from its list of timed events. Live or replayed, everything on screen
// is worked out from the events up to `now`, so moving the time slider just works.
"use strict";

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLOUR = Object.fromEntries(["drone", "agent", "high", "low", "found", "unsure", "missed", "muted"].map(n => [n, css("--" + n)]));
const STATUS = {confirmed: "found", unsure: "unsure", open: "drone", rejected: "muted"};

const where = window.replay ?? {photos: "api/photos", ground: "api/ground"};  // a page of recorded flights has files instead (replay.py)
let events = [], stream = null, ground = {}, photos = new Map(), colours = {};
let now = 0, follow = true, playing = true, flying = false, rate = 4;
let shown = 0, state = null, reading = false;  // reading: somebody has scrolled up in the trace

// ------------------------------------------------------------ keeping the page in step with `now`

const last = () => events.length ? events[events.length - 1].t : 0;

function catchUp() {
  let until = shown;
  while (until < events.length && events[until].t <= now + 1e-6) until++;
  while (until > 0 && events[until - 1].t > now + 1e-6) until--;
  if (until === shown) return;
  if (until < shown || !state) { state = blank(); shown = 0; clearTrace(); }
  for (; shown < until; shown++) apply(state, events[shown]);
  drawTrace(state);
  drawCameras();
  drawRescued();
  drawStatus();
  if (!reading) $("trace").scrollTop = newest();
}

// How far down the trace has to be for the area that the drone is searching now to be in sight, or else the latest entry.
function newest() {
  const trace = $("trace"), li = state?.leg && !state.leg.until ? state.leg.li : null, end = trace.scrollHeight - trace.clientHeight;
  return Math.max(0, li ? Math.min(end, li.offsetTop + li.offsetHeight - trace.offsetTop - trace.clientHeight + 4) : end);
}

function drawStatus() {
  const truth = state.debrief, [what, place] = doing(state);
  $("thinking").textContent = state.thinking ? "the agent is reading" : `agent: ${state.info.models.commander}`;
  $("thinking").classList.toggle("on", state.thinking);
  $("doing").textContent = what; $("place").textContent = capital(place || "Choosing where to go");
  const seen = tally([...state.seen.keys()].map(id => state.leads.get(id)));
  $("count").replaceChildren(truth ? `${truth.found} of ${truth.total}` : String(seen.sure), made("small", truth ? many(truth.false_alarms, "false alarm") : seen.unsure ? `${seen.unsure} not sure` : ""));
  $("people").textContent = truth ? "People found" : "People seen";
  $("legend").querySelector(".missed").hidden = !truth;
  if (drawStatus.photos === state.photos.length && drawStatus.trace === state.trace.length) return;
  [drawStatus.photos, drawStatus.trace] = [state.photos.length, state.trace.length];
  for (const [id, wide] of [["read", true], ["searched", false]]) {
    const [w, h] = state.info.area, share = covered([0, 0, w, h], state.photos.filter(p => (p.why === "wide") === wide), 8);
    $(id).replaceChildren(`${(share * w * h / 1e4).toFixed(1)} ha`, made("small", `${percent(share)} of map`));
  }
  drawAreas(state);
}

function pose() {
  const p = state.poses, a = p[p.length - 1];
  if (!a) return {x: state.info.home[0], y: state.info.home[1], altitude: 0, battery: state.info.battery, to_get_home: state.info.reserve};
  let next = null;
  for (let i = shown; i < events.length; i++) if (events[i].kind === "pose") { next = events[i]; break; }
  if (!next || next.t <= a.t) return a;
  const f = Math.min(1, Math.max(0, (now - a.t) / (next.t - a.t)));
  return {why: next.why, ...Object.fromEntries(["x", "y", "altitude", "battery", "to_get_home"].map(k => [k, a[k] + (next[k] - a[k]) * f]))};
}

function frame(stamp) {
  const passed = Math.min(.1, (stamp - (frame.before ?? stamp)) / 1000);
  frame.before = stamp;
  if (events.length) {
    if (playing) {
      if (follow && flying) now += (last() - now) * (1 - Math.exp(-passed * 3));
      else now = Math.min(last(), now + passed * rate);
      if (last() - now < .01) now = last();
      if (!flying && now === last()) setPlaying(false);
    }
    catchUp();
    if (state?.info) drawMap();
    drawMarks();
    if (document.activeElement !== $("scrub") || playing) { $("scrub").max = last(); $("scrub").value = now; }
  }
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------ drawing

const file = id => `${String(id).padStart(3, "0")}.jpg`;

function photo(name, then) {
  let img = photos.get(name);
  if (!img) { img = new Image(); img.src = `${where.photos}/${name}`; photos.set(name, img); }
  if (img.complete && img.naturalWidth) then(img);
  else img.addEventListener("load", () => then(img), {once: true});
}

// The latest photo of each model, side by side. The one that is working now is lit.
function drawCameras() {
  const latest = state.photos.at(-1);
  for (const which of ["high", "low"]) {
    const shot = state.photos.findLast(p => (p.why === "wide") === (which === "high")), canvas = $(`${which}-view`), c = canvas.getContext("2d");
    canvas.closest("figure").classList.toggle("on", !!shot && shot === latest && !state.home);
    if (drawCameras.drawn[which] === shot?.id) continue;
    drawCameras.drawn[which] = shot?.id;
    $(`${which}-at`).textContent = shot ? `${clock(shot.t)}, ${Math.round(shot.altitude)} m` : "";
    if (!shot) { c.clearRect(0, 0, canvas.width, canvas.height); $(`${which}-says`).textContent = "No photo yet"; continue; }
    const says = $(`${which}-says`), still = () => drawCameras.drawn[which] === shot.id;
    if (which === "high") says.replaceChildren(...Object.entries(shot.cover).sort((a, b) => b[1] - a[1]).map(([name, share]) => {
      const span = made("span", `${percent(share)} ${name}`); span.style.setProperty("--c", `rgb(${colours[name]})`); return span;
    }));
    else says.textContent = shot.sightings.length ? `Sees ${many(shot.sightings.length, "person")}` : "Sees nobody";
    photo(file(shot.id), img => {
      if (!still()) return;
      canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
      c.drawImage(img, 0, 0);
      if (which === "high") return photo(file(shot.id).replace(".jpg", "-cover.png"), cover => {
        if (still()) { c.globalAlpha = .42; c.imageSmoothingEnabled = false; c.drawImage(cover, 0, 0, canvas.width, canvas.height); c.globalAlpha = 1; }
      });
      const u = canvas.width / (canvas.clientWidth || canvas.width);  // so that lines and words keep their size on the screen
      for (const s of shot.sightings) {
        const size = Math.max(16 * u, s.size * 1.5);
        c.strokeStyle = COLOUR.found; c.lineWidth = 1.5 * u; c.strokeRect(s.px - size / 2, s.py - size / 2, size, size);
      }
      const best = [...shot.sightings].sort((a, b) => b.score - a.score)[0];
      if (best) closeUp(c, img, best, img.naturalWidth / shot.w, u);
    });
  }
}
drawCameras.drawn = {};

// The surest sighting of a photo, enlarged in the corner that is furthest from it: from 33 m a person is only a few pixels.
function closeUp(c, img, {px, py, score}, perMetre, u) {
  const {width, height} = c.canvas, from = 4.5 * perMetre, to = height * .46, gap = 8 * u;
  const x = px < width / 2 ? width - to - gap : gap, y = py < height / 2 ? height - to - gap : gap;
  c.strokeStyle = COLOUR.found; c.lineWidth = 1.5 * u;
  c.beginPath(); c.moveTo(px, py); c.lineTo(x + to / 2, y + to / 2); c.globalAlpha = .6; c.stroke(); c.globalAlpha = 1;
  c.drawImage(img, px - from / 2, py - from / 2, from, from, x, y, to, to); c.strokeRect(x, y, to, to);
  c.font = `600 ${12 * u}px system-ui`; c.textBaseline = "alphabetic"; c.fillStyle = COLOUR.found; c.shadowColor = "#000"; c.shadowBlur = 4 * u;
  c.fillText(`${percent(score)} sure`, x + 7 * u, y + to - 8 * u); c.shadowBlur = 0;
}

function crop(lead, metres, pixels) {  // a small picture of a sighting, cut out of the photo it is in
  const canvas = document.createElement("canvas"), shot = state.photos.find(p => p.id === lead.photo);
  canvas.width = canvas.height = pixels;
  if (shot) photo(file(lead.photo), img => {
    const perMetre = img.naturalWidth / shot.w, side = metres * perMetre;
    const from = (offset, size) => Math.min(Math.max(offset * perMetre + size / 2 - side / 2, 0), size - side);  // all of it inside the photo
    canvas.getContext("2d").drawImage(img, from(lead.x - shot.x, img.naturalWidth), from(lead.y - shot.y, img.naturalHeight), side, side, 0, 0, pixels, pixels);
  });
  return canvas;
}

// Over the time slider: when reports came in, when the agent changed the search, when the ground was read, and when somebody was seen.
function drawMarks() {
  const box = $("marks"), says = {report: "Report", agent: "The agent changes the search", high: "Scan from high up", found: "Person seen"}, kind = {report: () => "report", decision: e => changes(e) && "agent", photo: e => e.why === "wide" && "high", sighting: () => "found"};
  if (box.dataset.key === String(events.length)) return;
  box.dataset.key = events.length;
  box.replaceChildren(...events.filter(e => kind[e.kind]?.(e)).map(e => {
    const i = made("i", "", kind[e.kind](e)); i.style.left = `${e.t / (last() || 1) * 100}%`; i.title = `${clock(e.t)}  ${says[i.className]}`; return i;
  }));
}

function drawRescued() {  // whom a report can say was rescued: the people the agent has named who are still missing
  const box = $("rescued"), key = JSON.stringify(state.missing);
  if (box.dataset.key === key) return;
  const chosen = box.value;
  box.dataset.key = key; box.hidden = !state.missing.length;
  box.replaceChildren(new Option("Not a rescue", ""), ...state.missing.flatMap(({person, how_many}) =>
    Array.from({length: how_many}, (_, i) => how_many - i).map(n =>
      new Option(`Rescued: ${person}${how_many === 1 ? "" : n === how_many ? `, all ${n}` : `, ${n} of ${how_many}`}`, JSON.stringify([person, n])))));
  if ([...box.options].some(o => o.value === chosen)) box.value = chosen;
}

// ------------------------------------------------------------ talking to the server

async function send(what, data) {
  const answer = await fetch(`api/${what}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  if (!answer.ok) throw new Error((await answer.json()).error);
}

function listen() {
  stream?.close();
  events = []; photos = new Map(); state = null; shown = 0; now = 0; follow = playing = true; drawCameras.drawn = {}; groundKey = ""; reading = false;
  ground = {};
  for (const which of ["map", "satellite"]) {
    const img = new Image(), mine = ground;
    img.onload = () => mine[which] = img;
    img.src = `${where.ground}/${which}.jpg?${Date.now()}`;
  }
  setFlying(true);
  stream = new EventSource("api/events");
  stream.onopen = () => { events = []; state = null; shown = 0; };  // the server always starts from the beginning
  stream.onmessage = m => {
    events.push(JSON.parse(m.data));
    if (events.length > 1) return;
    const e = events[0];
    for (const [id, text] of Object.entries({mission: e.title, ...e.models}))  // after a reload, show what is flying
      for (const option of $(id).options) if (option.text === text) option.selected = true;
    $("when").textContent = e.satellite ? `satellite picture of ${e.satellite}, sharper where the drone has been` : "";
    $("credit").textContent = `${e.credit}. `
      + `The mission is made up: people are painted onto the map. Agent: ${e.models.commander}. High-altitude model: ${e.models.high}. `
      + `Low-altitude model: ${e.models.low}. Second look: ${e.models.judge}.`;
  };
  stream.addEventListener("over", () => { stream.close(); setFlying(false); });
}

function setFlying(on) {
  flying = on;
  $("recall").hidden = $("say").hidden = !on;
  $("launch").textContent = on ? "Restart" : "Launch";
  $("timeline").hidden = false;
}

function setPlaying(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : !flying && now >= last() ? "Replay" : "Play";
}

$("setup").addEventListener("submit", async e => {
  e.preventDefault();
  $("launch").disabled = true; $("launch").textContent = "Preparing";
  try {
    rate = +$("rate").value;
    await send("start", {rate, ...Object.fromEntries(["mission", "commander", "high", "low", "judge"].map(id => [id, $(id).value]))});
    listen(); setPlaying(true);
  } catch (error) { $("place").textContent = error.message; $("launch").textContent = "Launch"; }
  $("launch").disabled = false;
});
$("rate").addEventListener("change", () => { rate = +$("rate").value; if (flying) send("rate", {rate}); });
$("recall").addEventListener("click", () => send("recall", {}).catch(() => {}));
$("say").addEventListener("submit", async e => {
  e.preventDefault();
  const text = $("words").value.trim();
  if (!text) return;
  const [rescued, how_many] = $("rescued").value ? JSON.parse($("rescued").value) : [];
  try { await send("report", {text, rescued, how_many}); $("words").value = $("rescued").value = ""; } catch (error) { $("place").textContent = error.message; }
});
$("play").addEventListener("click", () => {
  if (!playing && now >= last() && !flying) { now = 0; follow = false; }
  setPlaying(!playing);
});
$("trace").addEventListener("scroll", () => { reading = $("trace").scrollTop < newest() - 30; });  // back at the bottom, it follows again
$("scrub").addEventListener("input", () => { follow = reading = false; now = +$("scrub").value; if (!playing) setPlaying(false); });
$("latest").addEventListener("click", () => { follow = true; reading = false; now = last(); setPlaying(flying); $("trace").scrollTop = newest(); });

(async () => {
  const c = await (await fetch("api/choices")).json();
  const fill = (id, entries, chosen) => $(id).replaceChildren(...entries.map(([v, text]) => new Option(text, v, v == chosen, v == chosen)));
  colours = c.colours;
  fill("mission", Object.entries(c.missions), "canoas-rooftops");
  for (const [role, entries] of Object.entries(c.models)) {
    const ready = Object.entries(entries).find(([, m]) => !m.problem)[0];
    fill(role, Object.entries(entries).map(([name, m]) => [name, m.problem ? `${m.label} (${m.problem})` : m.label]), ready);
    for (const option of $(role).options) option.disabled = !!entries[option.value].problem;
  }
  fill("rate", c.rates.map(r => [r, r === 1 ? "Real time" : `${r}× faster`]), 4);
  if (c.ready) listen();
  requestAnimationFrame(frame);
})();
