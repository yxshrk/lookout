// The story of a mission: the parts of the system, what each event changes, and the log, in which every entry
// carries the part that took the step. The parts have the names they have in docs/how-it-works.svg.
"use strict";

const PARTS = {  // in the order a report travels through them: name, what is behind it, its job, what it has done so far
  rescue: ["Rescue team", "code", "sends reports, gets sightings", s => `${many(s.reports, "report")} in, ${many(s.seen.size, "sighting")} out`],
  agent: ["Agent", "language", "reads every report", s => s.thinking ? "thinking" : `changed the search ${times(s.changes)}`],
  mcp: ["MCP server", "code", "checks the agent's changes", s => `${s.lines - s.refused} passed, ${s.refused} refused`],
  search: ["Search map", "code", "keeps the chance of a find", s => s.likeliest ? `best: ${s.likeliest}` : "no place named yet"],
  planner: ["Planner", "code", "picks where to fly next", s => s.task ? `now: ${placeIn(s.task.name, s)}` : s.home ? "flying home" : "choosing"],
  high: ["High-altitude model", "vision", "reads the ground", s => many(s.wide, "wide photo")],
  low: ["Low-altitude model", "vision", "looks for people", s => `${many(s.low, "photo")}, ${s.spotted.size} seen`],
  second: ["Second look", "language", "checks doubtful spots", s => `${s.kept} kept, ${s.skipped} skipped`],
};
const GLOW_S = 4;  // for how long a part stays lit after a step, in seconds of flight

const many = (n, what) => `${n} ${n === 1 ? what : what.endsWith("person") ? what.replace("person", "people") : `${what}s`}`;
const times = n => n === 1 ? "once" : `${n} times`;
const clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const percent = v => `${Math.round(v * 100)}%`;
const capital = text => text[0].toUpperCase() + text.slice(1);
const few = n => n < .005 ? "under 0.01" : n.toFixed(2);

// ------------------------------------------------------------ what each event changes

function blank() {
  return {info: null, poses: [], photos: [], leads: new Map(), seen: new Map(), targets: [], dropped: [], missing: [], task: null, expect: null,
          doing: "Waiting for take-off", thinking: false, home: false, debrief: null, likeliest: null,
          safe: [], confirmed: [], reports: 0, changes: 0, lines: 0, refused: 0, wide: 0, low: 0, spotted: new Set(), kept: 0, skipped: 0, active: {}};
}

function apply(s, e) {
  const by = {report: ["rescue"], rescue: ["rescue"], sighting: ["rescue"], decision: ["agent", "mcp"], safe_call: ["mcp"], expect: ["search"], visit: ["search"],
              task: ["planner"], homeward: ["planner"], photo: [e.why === "wide" ? "high" : "low"], judge_asked: ["second"], judged: ["second"]}[e.kind];
  for (const part of by || []) s.active[part] = e.t;
  switch (e.kind) {
    case "start": s.info = e; break;
    case "pose":
      s.poses.push(e);
      s.doing = {home: "Flying home", check: "Going lower for a closer look", wide: `Flying high to ${s.task?.name || "new ground"} to see what is there`,
                 own: s.task ? `Searching ${placeIn(s.task.name, s)}` : "Choosing where to go"}[e.why];
      break;
    case "photo": s.photos.push(e); s[e.why === "wide" ? "wide" : "low"]++; break;
    case "lead": s.leads.set(e.id, e); if (e.status === "confirmed") s.spotted.add(e.id); break;
    case "sighting": s.seen.set(e.lead, e); break;
    case "judged": for (const answer of e.answers || []) s[answer === "person" ? "kept" : "skipped"]++; break;
    case "task": s.task = e; break;
    case "task_done": s.task = null; break;
    case "expect": s.expect = e; s.likeliest = s.targets.length ? likeliest(s, e) : null; break;
    case "thinking": s.thinking = true; break;
    case "report": s.reports++; break;
    case "safe_call": if (e.confirmed) s.safe.push(e.person); break;  // the answer it belongs to comes next. A refusal is in there
    case "decision": {
      const lines = changes(e);
      s.lines += lines; s.refused += e.refused.length; s.changes += lines > e.refused.length;
      const kept = new Set(e.search.map(t => t.place));
      if (e.retract.length) s.dropped.push(...s.targets.filter(t => !kept.has(t.place)));
      s.dropped = s.dropped.filter(t => !kept.has(t.place));
      s.targets = e.search; s.missing = e.missing || []; s.thinking = false;
      s.confirmed = s.safe; s.safe = [];
      break;
    }
    case "rescue": s.targets = e.search; s.missing = e.missing; break;
    case "agent_lost": case "dropped": case "no_answer": s.thinking = false; break;
    case "homeward": s.task = null; s.home = true; break;
    case "landed": s.doing = "Landed"; s.thinking = false; break;
    case "debrief": s.debrief = e; break;
  }
}

const changes = e => e.retract.length + e.people.length + e.targets.length + e.ground.length + e.cleared.length;

// The planner names small spots too, such as "ground around (858, 91) in dyke road, middle part". This is the place alone.
function placeIn(name, s) {
  const known = s.info.places.map(p => p.name).filter(place => name.includes(place)).sort((a, b) => b.length - a.length)[0];
  return known || "ground outside the named places";
}

function likeliest(s, e) {  // the named place with the largest share of what is still to be found
  const left = Uint8Array.from(atob(e.rows), c => c.charCodeAt(0)), cell = s.info.area[0] / e.columns;
  let best = null, most = 0;
  for (const {name, box: [x0, y0, x1, y1]} of s.info.places) {
    let sum = 0;
    for (let i = Math.floor(y0 / cell); i < y1 / cell; i++)
      for (let j = Math.floor(x0 / cell); j < x1 / cell; j++) sum += (left[i * e.columns + j] || 0) ** 2;  // the page is sent square roots
    if (sum > most) [best, most] = [name, sum];
  }
  return best;
}

// ------------------------------------------------------------ the log: what is written for each event

const source = s => /^\d+$/.test(s) ? (s === "0" ? "the brief" : `report ${s}`) : `${s[0] === "V" ? "visit" : "sighting"} ${s}`;
const whom = person => person === "others" ? "the others missing" : `the ${person}`;
const who = likely => {  // who a sighting is most likely to be, in words
  const [name, chance] = Object.entries(likely || {}).sort((a, b) => b[1] - a[1])[0] || [];
  return !name || chance < .05 ? "Probably nobody who is missing" : `${chance >= .5 ? "Probably" : "Could be"} ${name === "others" ? "one of " : ""}${whom(name)}`;
};

function headline(e) {  // what an answer of the agent comes to
  if (e.targets.length) return e.retract.length ? "Moves the search" : e.targets.length === 1 ? "Picks a place to search" : `Picks ${e.targets.length} places to search`;
  if (e.people.some(p => p.status === "safe")) return "Closes a case";
  if (e.cleared.length) return "Rules out a place";
  if (e.retract.length) return "Stops using a report";
  if (e.ground.length) return "Changes how to search a place";
  if (e.people.length) return "Notes who is missing";
  return e.on_ground ? "Is ready for take-off" : "Reads the news and changes nothing";
}

function decided(e) {  // its changes, line by line
  const person = p => `${p.person}${p.how_many ? ` (${p.how_many})` : ""}${p.wears.length ? `, wears ${p.wears.join(" and ")}` : ""}${p.status ? `, ${p.status}` : ""}`;
  const taken = p => !e.refused.some(line => line.startsWith(`Change to '${p.person}'`));
  return [...e.retract.map(r => ["off", `No longer counts: ${source(r)}`]),
          ...e.people.filter(taken).map(p => ["go", `Who: ${person(p)}`]),
          ...e.targets.map(t => ["go", `Look for ${whom(t.person)} in: ${t.place} (${source(t.source)}${t.strength === "likely" ? "" : ", less certain"})`]),
          ...e.ground.map(g => ["go", g.reading === "any" ? `Search water and trees too in: ${g.place}` : `Trust the ground reading again in: ${g.place}`]),
          ...e.cleared.map(c => ["off", `Nobody left in: ${c.place} (${source(c.source)})`])];
}

// What the log says about an event: a list of entries. `key` lets a later entry join an earlier one, such as one more empty photo.
// `quiet` entries leave what came before them open for that, and one that `stays` is open until its part does something else.
// `n` counts what has been joined.
function entries(e, s, before) {
  switch (e.kind) {
    case "start": return [{part: "rescue", title: "Briefs the agent", quote: e.brief}];
    case "report": return [{part: "rescue", title: `Report ${e.id}: ${e.source}`, quote: e.text, report: String(e.id)}];
    case "rescue": return [{part: "rescue", title: `Has rescued ${many(e.how_many, "person")}`, text: `${e.person} (${source(e.source)})`}];
    case "looked_up": return [{part: "agent", title: "Looks something up in the team's notes", quote: e.query, note: e.titles.join(", ") || "Nothing found"}];
    case "decision": {
      const lines = changes(e), out = [{part: "agent", title: headline(e), list: decided(e), thought: e.thought, note: e.seconds >= .1 ? `answered in ${e.seconds.toFixed(1)} s` : ""}];
      if (lines) out.push({part: "mcp", title: e.refused.length ? `Refuses ${e.refused.length} of ${many(lines, "change")}` : `Checks ${many(lines, "change")}: ${lines === 1 ? "passed" : "all passed"}`,
                           list: [...e.refused.map(why => ["off", why]), ...s.confirmed.map(person => ["go", `Rescue on record: ${person}`])]});
      return out;
    }
    case "dropped": return [{part: "agent", title: "Starts again with newer news", text: `It stopped because ${e.why}.`}];
    case "no_answer": return [{part: "agent", title: "Gives no answer", text: "The drone carries on with the places it has.", note: e.why}];
    case "handed_over": return [{part: "agent", title: "The keyword rules take over", text: "The model gave no answer. It is asked again, but until it answers, a place counts only if a report names it word for word."}];
    case "handed_back": return [{part: "agent", title: "The model is back", text: "It reads every report it has missed."}];
    case "agent_lost": return [{part: "agent", title: "Is lost", text: "The drone carries on by itself.", note: e.why}];
    case "expect":
      return s.likeliest && s.likeliest !== before ? [{part: "search", title: `Best chance now: ${s.likeliest}`, quiet: true, key: "best"}] : [];
    case "visit":
      return [{part: "search", title: `${capital(e.place)}: ${percent(e.searched)} searched`,
               text: `${many(e.photos, "photo")}, ${e.sightings.length ? many(e.sightings.length, "person") : "nobody"} seen. The chance there goes down.`}];
    case "task": {
      const place = placeIn(e.name, s), other = e.others.find(o => placeIn(o.name, s) !== place);
      const worth = `${few(e.finds)} finds expected in ${Math.round(e.seconds)}\u00a0s`;
      return [{part: "planner", key: `to ${place}`, quiet: true, stays: true, title: `Sends the drone to ${place}`,
               text: n => n > 1 ? `Spot by spot, ${n} choices so far. The latest: ${worth}` : `Best use of the battery: ${worth}`,
               note: other ? `next best: ${placeIn(other.name, s)}, ${few(other.finds)} in ${Math.round(other.seconds)}\u00a0s` : ""}];
    }
    case "photo":
      if (e.why === "wide") return [{part: "high", title: `Reads the ground from ${Math.round(e.altitude)} m`,
        text: Object.entries(e.cover).filter(([, v]) => v >= .05).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${percent(v)} ${k}`).join(", ")}];
      return e.sightings.length ? [] : [{part: "low", key: "empty", quiet: true, title: n => `Checks ${many(n, "photo")}: nobody seen`}];
    case "judged": {
      if (e.failed) return [{part: "second", title: "Gives no answer", text: "The doubtful spots in this photo stay unchecked.", note: e.failed}];
      const skipped = e.answers.filter(a => a !== "person");
      return skipped.length ? [{part: "second", key: "skips", quiet: true, n: skipped.length, title: n => `Skips ${many(n, "doubtful spot")}`,
                                reasons: skipped.map(a => a === "cannot tell" ? "can't tell what it is" : a)}] : [];
    }
    case "lead": {
      const second = e.note.startsWith("Second look"), found = {part: second ? "second" : "low", key: `${e.status} in photo ${e.photo}`, found: [e.id]};
      const where = capital(e.where.replace(/^in /, ""));
      return [{confirmed: {...found, title: n => `Spots ${many(n, "person")}`, text: where},
               unsure: {...found, title: n => second ? `Keeps ${many(n, "doubtful spot")}: ${n === 1 ? "a person" : "people"}` : `Can't settle ${many(n, "spot")}`, text: where},
               open: {part: "low", title: "Is not sure, so the drone goes lower", text: where},
               rejected: {part: "low", title: "Skips a spot after a closer look", text: "Not a person after all."}}[e.status]];
    }
    case "homeward": return [{part: "planner", title: "Brings the drone home", text: `Because ${e.reason}.`}];
    case "landed": return [{part: "planner", title: "Lands safely"}];
    case "crashed": return [{part: "result", title: "The flight broke off", text: "Something in the program went wrong, so the result only covers the flight up to here.", note: e.why}];
    case "debrief":
      return [{part: "result", title: `Found ${e.found} of ${many(e.total, "person")}, with ${many(e.false_alarms, "false alarm")}`,
               text: e.bystanders ? `The drone also spotted ${many(e.bystanders, "real person")} who happened to be there when the map was photographed.` : "",
               note: `${many(e.photos, "photo")}, ${(e.distance / 1000).toFixed(1)} km flown`}];
    default: return [];
  }
}

// ------------------------------------------------------------ the log on the page

const log = {open: {}, reports: {}, only: null};

function clearLog() { log.open = {}; log.reports = {}; $("feed").replaceChildren(); }

function writeLog(e, s, before) {
  for (const entry of entries(e, s, before)) {
    const old = log.open[entry.key];
    if (old) {
      old.n += entry.n || 1; old.text = entry.text; old.note = entry.note;
      old.found?.push(...entry.found); old.reasons?.push(...entry.reasons);
      drawEntry(old, s);
      continue;
    }
    for (const [key, open] of Object.entries(log.open)) if (open.stays ? open.part === entry.part : !entry.quiet) delete log.open[key];
    const li = document.createElement("li");
    Object.assign(entry, {n: entry.n || 1, t: e.t, li});
    li.className = PARTS[entry.part]?.[1] || "result"; li.dataset.part = entry.part;
    li.hidden = !!log.only && log.only !== entry.part;
    if (entry.key) log.open[entry.key] = entry;
    if (entry.report) log.reports[entry.report] = li;
    drawEntry(entry, s);
    $("feed").append(li);
  }
  if (e.kind === "decision") for (const r of e.retract) log.reports[r]?.classList.add("withdrawn");
  if (e.kind === "sighting") for (const entry of Object.values(log.open)) if (entry.found?.includes(e.lead)) drawEntry(entry, s);  // now it says who it may be
}

function drawEntry(entry, s) {
  const add = (tag, text, cls) => {
    if (!text) return null;
    const made = document.createElement(tag);
    made.textContent = typeof text === "function" ? text(entry.n) : text;
    if (cls) made.className = cls;
    entry.li.append(made);
    return made;
  };
  entry.li.replaceChildren();
  entry.li.classList.toggle("short", !(entry.quote || entry.text || entry.reasons || entry.found || entry.list?.length));  // fits on one line
  add("i", PARTS[entry.part]?.[0] || "Result"); add("time", clock(entry.t)); add("b", entry.title);
  if (entry.quote) add("q", entry.quote);
  if (entry.found) {
    const seen = new Set(entry.found.map(id => s.seen.get(id)).filter(Boolean).map(v => who(v.likely)));
    add("p", [entry.text, ...seen].join(". "));
    entry.li.append(...entry.found.slice(0, 5).map(id => crop(s.leads.get(id), 6, 120)));
  } else add("p", entry.reasons ? [...new Set(entry.reasons)].join(", ") : entry.text);
  if (entry.list?.length) {
    const ul = add("ul", " "); ul.textContent = "";
    for (const [kind, line] of entry.list) { const li = document.createElement("li"); li.className = kind; li.textContent = line; ul.append(li); }
  }
  if (entry.thought) add("q", entry.thought, "thought").tabIndex = 0;  // two lines of it, and all of it when it is clicked
  add("small", entry.note);
}

// ------------------------------------------------------------ the parts, and what each is doing

function buildParts() {
  $("parts").replaceChildren(...Object.entries(PARTS).map(([part, [name, kind, job]]) => {
    const li = document.createElement("li"), button = document.createElement("button");
    li.className = kind; li.id = `part-${part}`; button.type = "button"; button.title = `Show only what this part did: ${name}`;
    for (const [tag, text] of [["b", name], ["span", job], ["em", ""]]) { const made = document.createElement(tag); made.textContent = text; button.append(made); }
    button.onclick = () => showOnly(log.only === part ? null : part);
    li.append(button);
    return li;
  }));
}

function showOnly(part) {
  log.only = part;
  for (const li of $("feed").children) li.hidden = !!part && li.dataset.part !== part;
  for (const each of Object.keys(PARTS)) $(`part-${each}`).firstChild.setAttribute("aria-pressed", each === part);
  $("all").hidden = !part;
  $("feed").scrollTop = $("feed").scrollHeight;
}

function drawParts(s, now) {
  for (const [part, [, , , did]] of Object.entries(PARTS)) {
    const li = $(`part-${part}`), text = s.info ? did(s) : "";
    li.classList.toggle("lit", now - s.active[part] < GLOW_S || (part === "agent" && s.thinking));
    if (li.firstChild.lastChild.textContent !== text) li.firstChild.lastChild.textContent = text;
  }
}
