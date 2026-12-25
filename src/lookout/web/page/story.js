// What a mission has come to so far, worked out from its events: the areas, and the trace, which tells the search step by step.
// A report comes in, the agent picks an area, the drone flies there, the high-altitude model reads the ground, and the low-altitude
// model looks for people. Everything the drone does in one area is one `leg` of the trace.
"use strict";

const NAMES = {rescue: "Rescue team", agent: "Agent", mcp: "MCP server", search: "Search map", planner: "Planner",
               high: "High-altitude model", low: "Low-altitude model", second: "Second look"};  // as in docs/how-it-works.svg
const ELSEWHERE = "Ground outside the named places";

const many = (n, what) => `${n} ${n === 1 ? what : what.endsWith("person") ? what.replace("person", "people") : `${what}s`}`;
const clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const lasting = s => s < 60 ? `${Math.round(s)}\u00a0s` : `${+(s / 60).toFixed(1)}\u00a0min`;
const percent = v => `${v > 0 && v < .01 ? "<1" : Math.round(v * 100)}%`;
const few = n => n < .005 ? "under 0.01" : n.toFixed(2);
const capital = text => text[0].toUpperCase() + text.slice(1);
const source = s => /^\d+$/.test(s) ? (s === "0" ? "briefing" : `report ${s}`) : `${s[0] === "V" ? "visit" : "sighting"} ${s}`;
const whom = person => person === "others" ? "the others missing" : `the ${person}`;

function blank() {
  return {info: null, poses: [], photos: [], leads: new Map(), seen: new Map(), targets: [], dropped: [], missing: [], task: null, expect: null,
          thinking: false, rules: false, home: false, landed: false, debrief: null, safe: [], areas: new Map(), trace: [], leg: null};
}

// ------------------------------------------------------------ what each event changes

function apply(s, e) {
  const add = item => { s.trace.push({t: e.t, changed: true, ...item}); };
  const note = (part, title, text) => add({kind: "note", part, title, text});
  const leg = s.leg;
  if (leg) leg.changed = true;
  switch (e.kind) {
    case "start": s.info = e; add({kind: "report", tag: "Briefing", title: "Before take-off", quote: e.brief}); break;
    case "pose": s.poses.push(e); break;
    case "expect": s.expect = e; break;
    case "thinking": s.thinking = true; break;

    // the reports, and what the agent makes of them
    case "report": add({kind: "report", id: String(e.id), tag: `Report ${e.id}`, title: e.source, quote: e.text}); break;
    case "safe_call": if (e.confirmed) s.safe.push(e.person); break;  // the answer it belongs to comes next. A refusal is in there
    case "decision": {
      const took = accepted(e);
      add({kind: "agent", part: s.rules ? "Keyword rules" : NAMES.agent, answer: e, took, confirmed: s.safe});
      s.safe = []; s.thinking = false; s.missing = e.missing || [];
      for (const r of took.retract) for (const item of s.trace) if (item.id === r) item.withdrawn = item.changed = true;
      redirect(s, e.search, took);
      break;
    }
    case "rescue":
      add({kind: "report", tag: NAMES.rescue, title: `${many(e.how_many, "person")} rescued`, quote: `${e.person} (${source(e.source)})`});
      s.missing = e.missing; redirect(s, e.search, {retract: [], cleared: [], people: [{person: e.person, status: "safe"}]});
      break;
    case "looked_up": note("agent", `Looks up “${e.query}” in the team's notes`, e.titles.join(", ") || "Nothing found"); break;
    case "dropped": s.thinking = false; note("agent", "Starts reading again", `${capital(e.why)}.`); break;
    case "no_answer": s.thinking = false; note("agent", "No answer", `The drone keeps to the areas it already has. ${e.why}`); break;
    case "handed_over": s.rules = true; note("agent", "The keyword rules take over", "The agent isn't answering. Until it does, the drone searches a place only if a report names it word for word."); break;
    case "handed_back": s.rules = false; note("agent", "Back again", "It reads every report it missed."); break;
    case "agent_lost": s.thinking = false; note("agent", "Stopped working", `The drone carries on by itself. ${e.why}`); break;

    // the drone
    case "task": {
      s.task = e;
      const place = placeOf(e, s), other = e.others.find(o => placeIn(o.name, s) !== placeIn(e.name, s));
      const odds = o => `${few(o.finds)} expected finds in ${lasting(o.seconds)}`;
      const worth = `Best return: ${odds(e)}${other ? `. Next best: ${placeIn(other.name, s)}, ${odds(other)}` : ""}`;
      const all = area(s, place, e.box);
      if (place.startsWith(BESIDE) || place === ELSEWHERE) all.box = all.box.map((edge, i) => (i < 2 ? Math.min : Math.max)(edge, e.box[i]));  // it has no box of its own
      const box = e.box.map((edge, i) => (i < 2 ? Math.max : Math.min)(edge, all.box[i]));  // the part of the area that this visit is for
      if (leg?.place === place && !leg.until) { leg.box = box; break; }
      if (leg) leg.until ??= e.t;
      add({kind: "leg", place, box, worth, again: s.trace.some(i => i.place === place), number: all.number, arrived: null, wide: [], low: [], found: [], kept: 0, skipped: 0, asked: new Map(), until: null, searched: null});
      s.leg = s.trace.at(-1);
      break;
    }
    case "task_done": s.task = null; break;
    case "photo":
      s.photos.push(e);
      if (!leg) break;
      leg[e.why === "wide" ? "wide" : "low"].push(e);
      if (shows(e, leg.box)) leg.arrived ??= e.t;  // it takes photos on the way as well
      break;
    case "judge_asked": if (leg) leg.asked.set(e.photo, e.spots); break;
    case "judged": {
      const of = s.trace.find(i => i.asked?.has(e.photo));  // the drone may have moved on by now
      if (of) { of.asked.delete(e.photo); of.changed = true; }
      for (const answer of of && e.answers || []) of[answer === "person" ? "kept" : "skipped"]++;
      if (e.failed) note("second", "No answer", `The unclear spots in that photo were not checked. ${e.failed}`);
      break;
    }
    case "lead":
      s.leads.set(e.id, e);
      for (const of of s.trace) if (of.low?.some(p => p.id === e.photo)) { of.changed = true; if (!s.trace.some(i => i.found?.includes(e.id))) of.found.push(e.id); }
      break;
    case "sighting": s.seen.set(e.lead, e); break;
    case "visit": {
      const of = s.trace.findLast(i => i.kind === "leg" && i.place === e.place);
      if (of) [of.searched, of.changed] = [e.searched, true];
      break;
    }
    case "homeward": s.task = null; s.home = true; if (leg) leg.until ??= e.t; note("planner", "Flies home", `${capital(e.reason)}.`); break;
    case "landed": s.landed = true; s.thinking = false; note("planner", "Lands"); break;
    case "crashed": note("planner", "Flight stopped early", `The program failed, so the result only covers the flight up to here. ${e.why}`); break;
    case "debrief":
      s.debrief = e;
      for (const item of s.trace) if (item.found?.length) item.changed = true;  // which of them were false alarms is known now
      add({kind: "result", title: `${e.found} of ${many(e.total, "person")} found, ${many(e.false_alarms, "false alarm")}`,
           text: `${many(e.photos, "photo")}, ${(e.distance / 1000).toFixed(1)} km flown.${e.bystanders ? ` It also picked out ${many(e.bystanders, "real person")} in the original photos of the city.` : ""}`});
      break;
  }
}

// The lines of an answer that the MCP server let through. A refusal starts by naming its line (search/casefile.py, roster.py and sources.py).
function accepted(e) {
  const quoted = text => text.includes("'") && !text.includes('"') ? `"${text}"` : `'${text}'`;  // as Python writes it
  const kept = (lines, ...starts) => lines.filter(line => !e.refused.some(why => starts.some(start => why.startsWith(start(line)))));
  return {
    retract: kept(e.retract, r => `Nothing taken back: there is no report or sighting ${quoted(r)}`, r => `Visit ${r} cannot`, r => r === "0" ? "The brief cannot" : "\0"),
    people: kept(e.people, p => `Change to ${quoted(p.person)} refused`, p => `${quoted(p.person)} stays `),
    targets: kept(e.targets, t => `Target for ${quoted(t.person)} at ${quoted(t.place)} refused`),
    ground: kept(e.ground, g => `Ground reading for ${quoted(g.person)} at ${quoted(g.place)} refused`),
    cleared: kept(e.cleared, c => `${quoted(c.place)} not cleared`),
  };
}

// The agent, or a rescue, has changed what the search rests on.
function redirect(s, search, {retract, people, cleared}) {
  const now = new Set(search.map(t => t.place)), safe = new Set(people.filter(p => p.status === "safe").map(p => p.person));
  for (const t of s.targets) if (!now.has(t.place)) {
    const all = area(s, t.place);
    all.closed = [...all.who].every(p => safe.has(p)) ? "Called off, rescued" : retract.length ? "Report no longer trusted" : "Called off";
    if (retract.length) s.dropped.push(t);
  }
  s.dropped = s.dropped.filter(t => !now.has(t.place));
  for (const t of search) { const all = area(s, t.place); all.box = t.box; all.who.add(t.person); all.closed = null; }
  for (const c of cleared) if (!now.has(c.place)) area(s, c.place).closed = `Nobody there (${source(c.source)})`;
  s.targets = search;
}

function area(s, place, box) {  // what is known about one area, from the first time that it matters. The agent can make one up, such as "north of rusty roof"
  if (!s.areas.has(place)) s.areas.set(place, {place, number: s.areas.size + 1, box: s.info.places.find(p => p.name === place)?.box ?? box ?? [0, 0, 0, 0], who: new Set(), closed: null});
  return s.areas.get(place);
}

// How many changes the agent asked for in one answer.
const changes = e => e.retract.length + e.people.length + e.targets.length + e.ground.length + e.cleared.length;

// The planner names small spots too, such as "ground around (858, 91) in dyke road, middle part". This is the area alone.
const placeIn = (name, s) => [...s.info.places.map(p => p.name), ...s.areas.keys()].filter(place => name.includes(place)).sort((a, b) => b.length - a.length)[0] || ELSEWHERE;

// Where a visit goes: to the place it is named after if its middle lies there, and else to the ground beside it, such as "ground
// around (858, 91) 40 m from arched hall". A search of the place that runs over its edge is still a search of the place.
const BESIDE = "near ";
function placeOf({name, box: [x0, y0, x1, y1]}, s) {
  const place = placeIn(name, s), box = s.info.places.find(p => p.name === place)?.box ?? s.areas.get(place)?.box;
  const reaches = (left, top, right, bottom) => left < box[2] && right > box[0] && top < box[3] && bottom > box[1], x = (x0 + x1) / 2, y = (y0 + y1) / 2;
  const already = s.leg?.place === place && !s.leg.until;
  return !box || reaches(x, y, x, y) || already && reaches(x0, y0, x1, y1) ? place : BESIDE + place;
}

// Which area each sighting belongs to: the one it lies in, or else the one that the drone was searching when it took the photo.
function seenIn(s) {
  const seen = new Map([...s.areas.keys()].map(place => [place, []]));
  for (const id of s.seen.keys()) {
    const lead = s.leads.get(id), of = s.trace.find(i => i.found?.includes(id))?.place;
    const around = [...s.areas.values()].filter(({box: [x0, y0, x1, y1]}) => lead.x >= x0 && lead.x <= x1 && lead.y >= y0 && lead.y <= y1).map(a => a.place);
    seen.get(around.includes(of) ? of : around[0] ?? of)?.push(lead);
  }
  return seen;
}

// Sightings in words, with the ones the drone is sure of apart from the others.
function tally(leads) {
  const unsure = leads.filter(v => v.status === "unsure").length, sure = leads.length - unsure;
  return {sure, unsure, words: [sure && `${many(sure, "person")} seen`, unsure && (sure ? `${unsure} not sure` : `${many(unsure, "possible person")} seen`)].filter(Boolean).join(", ") || "Nobody seen"};
}

const shows = (p, [x0, y0, x1, y1]) => p.x - p.w / 2 < x1 && p.x + p.w / 2 > x0 && p.y - p.h / 2 < y1 && p.y + p.h / 2 > y0;

// How much of a box is in at least one of these photos.
function covered(box, photos, step) {
  const [x0, y0, x1, y1] = box, near = photos.filter(p => shows(p, box)).map(p => [p.x - p.w / 2, p.y - p.h / 2, p.x + p.w / 2, p.y + p.h / 2]);
  let inside = 0, all = 0;
  for (let y = y0 + step / 2; y < y1; y += step)
    for (let x = x0 + step / 2; x < x1; x += step) { all++; inside += near.some(p => x >= p[0] && x <= p[2] && y >= p[1] && y <= p[3]); }
  return inside / all;
}

// The ground that the camera sees from where the drone is.
const view = ({x, y, altitude}) => { const w = altitude * 2 * Math.tan(35 * Math.PI / 180); return {x, y, w, h: w * .75}; };

// What the drone is doing, in a few words, and where.
function doing(s, here = s.poses.at(-1)) {
  if (s.landed) return ["Landed", s.info.title];
  if (!here) return ["On the ground", s.info.title];
  if (s.home) return ["Flying home", "Launch point"];
  if (!s.leg) return ["In the air", "Choosing where to go"];
  const there = s.leg.arrived !== null || shows(view(here), s.leg.box);
  return [!there ? "Flying to" : here.why === "wide" ? "Scanning from high up" : here.why === "check" ? "Taking a closer look" : "Searching up close", s.leg.place];
}
