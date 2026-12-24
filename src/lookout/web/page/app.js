// Draws a mission from its list of timed events. Live or replayed, everything on screen
// is worked out from the events up to `now`, so moving the time slider just works.
"use strict";

const $ = id => document.getElementById(id);
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COLOUR = Object.fromEntries(["drone", "agent", "found", "unsure", "missed", "muted"].map(n => [n, css("--" + n)]));
const STATUS = {confirmed: "found", unsure: "unsure", open: "drone", rejected: "muted"};
const clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const percent = v => `${Math.round(v * 100)}%`;

const where = window.replay ?? {photos: "api/photos", ground: "api/ground"};  // a page of recorded flights has files instead (replay.py)
let events = [], stream = null, ground = {}, photos = new Map(), colours = {};
let now = 0, follow = true, playing = true, flying = false, rate = 4;
let shown = 0, state = null;

function blank() {
  return {info: null, poses: [], photos: [], leads: new Map(), seen: new Map(), targets: [], missing: [], task: null, expect: null, doing: "Waiting for take-off", thinking: false, debrief: null};
}

// ------------------------------------------------------------ what each event means

function apply(s, e) {
  switch (e.kind) {
    case "start": s.info = e; break;
    case "pose":
      s.poses.push(e);
      s.doing = {home: "Flying home", check: "Going lower for a closer look", wide: `Flying high to ${s.task?.name || "new ground"} to see what is there`,
                 own: s.task ? `Searching low: ${s.task.name}` : "Choosing where to go"}[e.why];
      break;
    case "photo": s.photos.push(e); break;
    case "lead": s.leads.set(e.id, e); break;
    case "sighting": s.seen.set(e.lead, e); break;
    case "task": s.task = e; break;
    case "task_done": s.task = null; break;
    case "expect": s.expect = e; break;
    case "thinking": s.thinking = true; break;
    case "decision": s.targets = e.search; s.missing = e.missing || []; s.thinking = false; break;
    case "rescue": s.targets = e.search; s.missing = e.missing; break;
    case "agent_lost": case "dropped": case "no_answer": s.thinking = false; break;
    case "homeward": s.task = null; break;
    case "landed": s.doing = "Landed"; s.thinking = false; break;
    case "debrief": s.debrief = e; break;
  }
}

const source = s => /^\d+$/.test(s) ? (s === "0" ? "the brief" : `report ${s}`) : `${s[0] === "V" ? "visit" : "sighting"} ${s}`;
const who = likely => {  // who a sighting is most likely to be, in words
  const [name, chance] = Object.entries(likely || {}).sort((a, b) => b[1] - a[1])[0] || [];
  return name && chance >= .05 ? `${percent(chance)} likely one of ${name === "others" ? "the others missing" : `the ${name}`}` : "probably nobody who is missing";
};
function card(e) {
  const build = (cls, who, text, small, list = []) => {
    const li = document.createElement("li"), top = document.createElement("header"), time = document.createElement("time");
    li.className = cls; top.append(who); time.textContent = clock(e.t); top.append(time); li.append(top);
    if (text) { const p = document.createElement("p"); p.textContent = text; li.append(p); }
    if (list.length) {
      const ul = document.createElement("ul");
      for (const [kind, line] of list) { const item = document.createElement("li"); item.className = kind; item.textContent = line; ul.append(item); }
      li.append(ul);
    }
    if (small) { const s = document.createElement("small"); s.textContent = small; li.append(s); }
    return li;
  };
  const at = e.where || `(${Math.round(e.x)}, ${Math.round(e.y)})`, look = e.wearing ? `, wearing ${e.wearing}` : "";
  const few = n => n < .005 ? "under 0.01" : n.toFixed(2);
  const value = v => `${few(v.finds)} finds in ${Math.round(v.seconds)} s = ${few(60 * v.finds / v.seconds)} a minute`;
  switch (e.kind) {
    case "start": return build("report", "Brief", e.brief);
    case "report": return build("report", e.source, e.text);
    case "rescue": return build("report", "Rescue team", `${e.how_many} rescued: ${e.person} (${source(e.source)}).`);
    case "looked_up": return build("agent", "Agent looked it up", `“${e.query}”`, e.titles.join(", ") || "Nothing found");
    case "decision": {
      const person = p => `${p.person}${p.how_many ? ` (${p.how_many})` : ""}${p.wears.length ? `, wears ${p.wears.join(" and ")}` : ""}${p.status ? `, ${p.status}` : ""}`;
      const list = [...e.retract.map(r => ["off", `${source(r)} no longer counts`]),
                    ...e.people.map(p => [p.status === "safe" ? "off" : "go", `${person(p)} (${source(p.source)})`]),
                    ...e.targets.map(t => ["up", `${t.person}: ${t.strength} at ${t.place} (${source(t.source)})`]),
                    ...e.ground.map(g => ["go", `${g.person}: ${g.reading === "any" ? "search any ground" : "trust the ground reading again"} at ${g.place} (${source(g.source)})`]),
                    ...e.cleared.map(c => ["down", `${c.place} ruled out (${source(c.source)})`]),
                    ...e.refused.map(r => ["off", `Not used: ${r}`])];
      if (!list.length) list.push(["go", e.on_ground ? "Nothing more to change before take-off" : "Nothing to change"]);
      return build("agent", "Agent", e.thought, e.seconds >= .1 ? `Answered in ${e.seconds.toFixed(1)} s` : "", list);
    }
    case "dropped": return build("agent", "Agent", "Started again", `Its thought was about old news: ${e.why}.`);
    case "handed_over": return build("agent", "The keyword rules take over", "The model gave no answer. It is asked again, but until it answers, a place counts only if a report names it word for word.");
    case "handed_back": return build("agent", "The agent is back", "The model answers again. It reads every report it has missed.");
    case "no_answer": return build("agent", "Agent gave no answer", "The drone carries on with the targets it has.", e.why);
    case "sighting": return build("drone", `Sighting ${e.name}`, `In ${e.place}: ${who(e.likely)}.`);
    case "visit": return build("drone", `Visit ${e.name} ended`, `${e.place}: ${e.photos} photo${e.photos === 1 ? "" : "s"}, `
                               + `${e.sightings.length ? `saw ${e.sightings.join(", ")}` : "nobody seen"}, now ${percent(e.searched)} searched.`);
    case "task":
      if (e.wide) return null;
      return build("drone", "Why here", `${e.name}: expects ${value(e)} of battery.`,
                   e.others.length ? `Next best: ${e.others.map(o => `${o.name}, ${few(60 * o.finds / o.seconds)} a minute`).join("; ")}` : "");
    case "photo":
      if (e.why !== "wide") return null;
      return build("drone", "High-altitude model", Object.entries(e.cover).filter(([, v]) => v >= .05).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${percent(v)} ${k}`).join(", "));
    case "agent_lost": return build("agent", "Agent lost", "The drone carries on by itself.", e.why);
    case "lead":
      return {confirmed: () => build("found", "Person seen", `${percent(e.score)} sure it is a person, ${at}${look}`, e.note),
              unsure: () => build("drone", "Not settled", `Possible person, ${at}${look}`, e.note),
              open: () => build("drone", "Possible person", `${percent(e.score)}, ${at}${look}`, e.note),
              rejected: () => build("drone", "Ruled out", `The sighting ${at}`, e.note)}[e.status]();
    case "homeward": return build("drone", "Drone", `Flying home: ${e.reason}`);
    case "landed": return build("drone", "Drone", "Landed safely");
    case "crashed": return build("result", "The flight broke off", "Something in the program went wrong, so the result only covers the flight up to here.", e.why);
    case "debrief": return build("result", "Result", `Found ${e.found} of ${e.total} people, with ${e.false_alarms} false alarm${e.false_alarms === 1 ? "" : "s"}`,
                                 `${e.photos} photos, ${(e.distance / 1000).toFixed(1)} km flown`
                                 + (e.bystanders ? `. Also spotted ${e.bystanders} real ${e.bystanders === 1 ? "person" : "people"} who happened to be there when the map was photographed` : ""));
    default: return null;
  }
}

// ------------------------------------------------------------ keeping the page in step with `now`

const last = () => events.length ? events[events.length - 1].t : 0;

function catchUp() {
  let until = shown;
  while (until < events.length && events[until].t <= now + 1e-6) until++;
  while (until > 0 && events[until - 1].t > now + 1e-6) until--;
  if (until === shown) return;
  const feed = $("feed");
  if (until < shown || !state) { state = blank(); shown = 0; feed.replaceChildren(); }
  for (; shown < until; shown++) {
    apply(state, events[shown]);
    const li = card(events[shown]);
    if (li) feed.prepend(li);
  }
  $("thinking").hidden = !state.thinking;
  $("doing").textContent = state.doing;
  drawRescued();
  const people = [...state.leads.values()].filter(v => v.status === "confirmed").length, truth = state.debrief;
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
    if (document.activeElement !== $("scrub") || playing) { $("scrub").max = last(); $("scrub").value = now; }
  }
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------ drawing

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

  for (const [x0, y0, x1, y1] of state.info.no_fly) {
    c.save(); c.beginPath(); c.rect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k); c.clip();
    c.strokeStyle = "rgb(255 107 107 / .55)"; c.lineWidth = 1.5 * u; c.beginPath();
    for (let x = x0 - (y1 - y0); x < x1; x += 18 * u / k) { c.moveTo(x * k, y1 * k); c.lineTo((x + y1 - y0) * k, y0 * k); }
    c.stroke(); c.restore();
    c.strokeStyle = COLOUR.missed; c.lineWidth = 1.5 * u; c.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k);
  }
  labels(c, [...state.info.no_fly.map(box => ["no-fly zone", box]),
             ...($("names").checked ? state.info.places.map(p => [p.name, p.box]) : [])], k, u);

  for (const target of state.targets) {  // where the agent's reading of the reports puts somebody
    const [x0, y0, x1, y1] = target.box;
    c.strokeStyle = COLOUR.agent; c.lineWidth = (target.strength === "likely" ? 2.4 : 1.4) * u;
    c.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k);
  }
  if (state.task) {
    const [x0, y0, x1, y1] = state.task.box;
    c.strokeStyle = COLOUR.drone; c.lineWidth = 2 * u; c.setLineDash([8 * u, 5 * u]);
    c.strokeRect(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k); c.setLineDash([]);
  }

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

  if (here.altitude > 0) {  // what the camera sees, and the drone above it
    const w = here.altitude * 2 * Math.tan(35 * Math.PI / 180), h = w * .75;
    c.strokeStyle = "rgb(255 255 255 / .85)"; c.lineWidth = 1.2 * u;
    c.strokeRect((here.x - w / 2) * k, (here.y - h / 2) * k, w * k, h * k);
  }
  const r = (4 + here.altitude / 12) * u, x = here.x * k, y = here.y * k;
  c.strokeStyle = "#14181b"; c.lineWidth = 5 * u; rotors(c, x, y, r);
  c.strokeStyle = COLOUR.drone; c.lineWidth = 2.4 * u; rotors(c, x, y, r);

  $("clock").textContent = clock(now);
  $("altitude").textContent = `${Math.round(here.altitude)} m`;
  const all = state.info.battery, kept = Math.min(here.battery, here.to_get_home);
  $("left").style.width = `${here.battery / all * 100}%`;
  $("kept").style.width = `${kept / all * 100}%`;
  $("battery").textContent = `${Math.max(0, Math.round(here.battery - kept))} s left to search, ${Math.round(kept)} s kept to get home`;
}

// Names of places, each as close to its place as it can be without covering another name. One that fits nowhere is left out.
function labels(c, named, k, u) {
  c.font = `${12 * u}px system-ui`; c.textAlign = "center"; c.textBaseline = "middle"; c.lineJoin = "round";
  const taken = [], row = 15 * u;
  for (const [text, [x0, y0, x1, y1]] of named) {
    const half = c.measureText(text).width / 2 + 4 * u;
    const x = Math.min(Math.max((x0 + x1) / 2 * k, half), c.canvas.width - half);
    const free = y => y > row / 2 && y < c.canvas.height - row / 2
      && taken.every(t => Math.abs(t.x - x) >= t.half + half || Math.abs(t.y - y) >= row);
    const y = [0, 1, -1, 2, -2].map(n => (y0 + y1) / 2 * k + n * row).find(free);
    if (y === undefined) continue;
    taken.push({x, y, half});
    c.lineWidth = 3 * u; c.strokeStyle = "rgb(13 16 18 / .75)"; c.strokeText(text, x, y);
    c.fillStyle = "#fff"; c.fillText(text, x, y);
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
  bytes.forEach((v, i) => picture.data.set([255, 70 + v * .62, 40, v < 40 ? 0 : (v - 40) * .8 * (1 - .75 * even)], i * 4));
  c.putImageData(picture, 0, 0);
  return heatCanvas;
}

function rotors(c, x, y, r) {
  c.beginPath();
  for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    c.moveTo(x, y); c.lineTo(x + a * r, y + b * r);
    c.moveTo(x + a * r + r * .55, y + b * r); c.arc(x + a * r, y + b * r, r * .55, 0, 7);
  }
  c.stroke();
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
  $("shot").textContent = `${shot.cover ? "high-altitude" : "low-altitude"} model, from ${Math.round(shot.altitude)} m`;
  if (shot.cover) $("cover").replaceChildren(...Object.entries(shot.cover).map(([name, share]) => {
    const li = document.createElement("li"); li.style.setProperty("--c", `rgb(${colours[name]})`); li.textContent = `${name} ${percent(share)}`; return li;
  }));
  photo(file(shot.id), img => {
    if (drawCamera.id !== shot.id) return;
    canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
    c.drawImage(img, 0, 0);
    if (shot.cover) photo(file(shot.id).replace(".jpg", "-cover.png"), cover => {
      if (drawCamera.id !== shot.id) return;
      c.globalAlpha = .42; c.imageSmoothingEnabled = false; c.drawImage(cover, 0, 0, canvas.width, canvas.height); c.globalAlpha = 1;
    });
    c.font = "600 15px system-ui"; c.lineWidth = 2.5;
    for (const s of shot.sightings) {
      const size = Math.max(30, s.size * 1.5), x = s.px - size / 2, y = s.py - size / 2;
      c.strokeStyle = c.fillStyle = s.score >= .7 ? COLOUR.found : COLOUR.drone;
      c.strokeRect(x, y, size, size);
      c.shadowColor = "#000"; c.shadowBlur = 4;
      c.fillText(percent(s.score), Math.min(x, canvas.width - 40), y > 20 ? y - 6 : y + size + 16);
      c.shadowBlur = 0;
    }
  });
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
    const p = document.createElement("p"); p.className = "empty"; p.textContent = "Nothing spotted yet.";
    return box.replaceChildren(p);
  }
  box.replaceChildren(...leads.sort((a, b) => a.t - b.t).map(v => {
    const div = document.createElement("div"), canvas = document.createElement("canvas");
    const b = document.createElement("b"), span = document.createElement("span");
    div.className = `find ${v.status}`; canvas.width = canvas.height = 300;
    if (wrong(v)) div.className = "find wrong";
    b.textContent = wrong(v) ? "False alarm" : {confirmed: `Person, ${percent(v.score)} sure`, unsure: "Not settled", open: "Checking"}[v.status];
    const seen = state.seen.get(v.id);
    span.textContent = `${seen ? `${seen.name}: ` : ""}${v.where || "sighting"}${v.wearing ? `, wearing ${v.wearing}` : ""}, ${clock(v.t)}${seen ? `. ${who(seen.likely)}` : ""}`;
    div.append(canvas, b, span);
    const shot = state.photos.find(p => p.id === v.photo);
    if (shot) photo(file(v.photo), img => {
      const perMetre = img.naturalWidth / shot.w, side = 7 * perMetre;
      canvas.getContext("2d").drawImage(img, (v.x - shot.x) * perMetre + img.naturalWidth / 2 - side / 2,
        (v.y - shot.y) * perMetre + img.naturalHeight / 2 - side / 2, side, side, 0, 0, 300, 300);
    });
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
    $("credit").textContent = `${e.credit}. The mission is made up: people are painted onto the map. Commander: ${e.models.commander}. `
      + `High-altitude model: ${e.models.high}. Low-altitude model: ${e.models.low}. Second look: ${e.models.judge}.`;
    $("base").textContent = e.satellite ? `Satellite picture from ${e.satellite}. Sharper where the drone has been.` : "";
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
