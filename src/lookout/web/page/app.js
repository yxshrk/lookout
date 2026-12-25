// Draws a mission from its list of timed events. Live or replayed, everything on screen
// is worked out from the events up to `now`, so moving the time slider just works.
"use strict";

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLOUR = Object.fromEntries(["drone", "agent", "found", "unsure", "missed", "muted"].map(n => [n, css("--" + n)]));
const STATUS = {confirmed: "found", unsure: "unsure", open: "drone", rejected: "muted"};

const where = window.replay ?? {photos: "api/photos", ground: "api/ground"};  // a page of recorded flights has files instead (replay.py)
let events = [], stream = null, ground = {}, photos = new Map(), colours = {};
let now = 0, follow = true, playing = true, flying = false, rate = 4;
let shown = 0, state = null;

// ------------------------------------------------------------ keeping the page in step with `now`

const last = () => events.length ? events[events.length - 1].t : 0;

function catchUp() {
  let until = shown;
  while (until < events.length && events[until].t <= now + 1e-6) until++;
  while (until > 0 && events[until - 1].t > now + 1e-6) until--;
  if (until === shown) return;
  const feed = $("feed"), reading = feed.scrollHeight - feed.scrollTop - feed.clientHeight > 60;  // scrolled up, to read something older
  if (until < shown || !state) { state = blank(); shown = 0; clearLog(); }
  for (; shown < until; shown++) {
    const before = state.likeliest;
    apply(state, events[shown]);
    writeLog(events[shown], state, before);
  }
  if (!reading) feed.scrollTop = feed.scrollHeight;
  $("thinking").hidden = !state.thinking;
  $("doing").textContent = state.doing;
  drawRescued();
  const people = state.seen.size, truth = state.debrief;
  $("legend").querySelector(".missed").hidden = !truth;
  $("count").textContent = truth ? `${truth.found} of ${truth.total}` : people;
  $("people").textContent = truth ? "people found" : people === 1 ? "person seen" : "people seen";
  drawCamera();
  drawFinds();
}

function pose() {
  const p = state.poses, a = p[p.length - 1];
  if (!a) return {x: state.info.home[0], y: state.info.home[1], altitude: 0, battery: state.info.battery, to_get_home: state.info.reserve};
  let next = null;
  for (let i = shown; i < events.length; i++) if (events[i].kind === "pose") { next = events[i]; break; }
  if (!next || next.t <= a.t) return a;
  const f = Math.min(1, Math.max(0, (now - a.t) / (next.t - a.t)));
  return Object.fromEntries(["x", "y", "altitude", "battery", "to_get_home"].map(k => [k, a[k] + (next[k] - a[k]) * f]));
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
    if (state) drawParts(state, now);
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

function drawCamera() {
  const shot = state.photos[state.photos.length - 1], canvas = $("camera"), c = canvas.getContext("2d");
  if (drawCamera.id === shot?.id) return;
  drawCamera.id = shot?.id;
  $("cover").hidden = !shot?.cover;
  if (!shot) { c.clearRect(0, 0, canvas.width, canvas.height); $("shot").textContent = ""; return; }
  $("shot").textContent = `from ${Math.round(shot.altitude)} m, ${shot.cover ? "reading the ground" : "looking for people"}`;
  if (shot.cover) $("cover").replaceChildren(...Object.entries(shot.cover).map(([name, share]) => {
    const li = document.createElement("li"); li.style.setProperty("--c", `rgb(${colours[name]})`); li.textContent = `${name} ${percent(share)}`; return li;
  }));
  photo(file(shot.id), img => {
    if (drawCamera.id !== shot.id) return;
    canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    c.drawImage(img, 0, 0);
    if (shot.cover) return photo(file(shot.id).replace(".jpg", "-cover.png"), cover => {
      if (drawCamera.id !== shot.id) return;
      c.globalAlpha = .42; c.imageSmoothingEnabled = false; c.drawImage(cover, 0, 0, canvas.width, canvas.height); c.globalAlpha = 1;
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

// Over the time slider: when reports came in, when the agent changed the search, and when somebody was seen.
function drawMarks() {
  const box = $("marks"), kinds = {report: "report", decision: "agent", sighting: "found"};
  if (box.dataset.key === String(events.length)) return;
  box.dataset.key = events.length;
  const marked = events.filter(e => kinds[e.kind] && (e.kind !== "decision" || changes(e)));
  box.replaceChildren(...marked.map(e => {
    const i = document.createElement("i"); i.className = kinds[e.kind]; i.style.left = `${e.t / (last() || 1) * 100}%`; return i;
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

function drawFinds() {
  const box = $("finds"), leads = [...state.leads.values()].filter(v => v.status !== "rejected");
  const key = leads.map(v => `${v.id}${v.status}${v.photo}${v.x}${wrong(v)}${JSON.stringify(state.seen.get(v.id)?.likely)}`).join();
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  if (!leads.length) {
    const p = document.createElement("p"); p.className = "empty"; p.textContent = "Nobody yet.";
    return box.replaceChildren(p);
  }
  box.replaceChildren(...leads.sort((a, b) => b.t - a.t).map(v => {
    const div = document.createElement("div"), b = document.createElement("b"), span = document.createElement("span"), seen = state.seen.get(v.id);
    div.className = `find ${wrong(v) ? "wrong" : v.status}`;
    b.textContent = wrong(v) ? "False alarm" : {confirmed: `${percent(v.score)} sure`, unsure: "Doubtful", open: "Checking"}[v.status];
    span.textContent = `${clock(v.t)}${v.wearing ? `, in ${v.wearing}` : ""}`;
    div.title = `${v.where}${seen ? `. ${who(seen.likely)}` : ""}`;
    div.append(crop(v, 7, 300), b, span);
    return div;
  }));
}

// ------------------------------------------------------------ talking to the server

async function send(what, data) {
  const answer = await fetch(`api/${what}`, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  if (!answer.ok) throw new Error((await answer.json()).error);
}

function listen() {
  stream?.close();
  events = []; photos = new Map(); state = null; shown = 0; now = 0; follow = playing = true; drawCamera.id = undefined; groundKey = "";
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
    $("brief").textContent = e.brief;
    $("credit").textContent = `${e.credit}. ${e.satellite ? `The satellite picture is from ${e.satellite}, and the map is sharper where the drone has been. ` : ""}`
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
  } catch (error) { $("doing").textContent = error.message; $("launch").textContent = "Launch"; }
  $("launch").disabled = false;
});
$("rate").addEventListener("change", () => { rate = +$("rate").value; if (flying) send("rate", {rate}); });
$("recall").addEventListener("click", () => send("recall", {}).catch(() => {}));
$("say").addEventListener("submit", async e => {
  e.preventDefault();
  const text = $("words").value.trim();
  if (!text) return;
  const [rescued, how_many] = $("rescued").value ? JSON.parse($("rescued").value) : [];
  try { await send("report", {text, rescued, how_many}); $("words").value = $("rescued").value = ""; } catch (error) { $("doing").textContent = error.message; }
});
$("play").addEventListener("click", () => {
  if (!playing && now >= last() && !flying) { now = 0; follow = false; }
  setPlaying(!playing);
});
$("scrub").addEventListener("input", () => { follow = false; now = +$("scrub").value; if (!playing) setPlaying(false); });
$("latest").addEventListener("click", () => { follow = true; now = last(); setPlaying(flying); });
$("all").addEventListener("click", () => showOnly(null));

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
  buildParts();
  requestAnimationFrame(frame);
})();
