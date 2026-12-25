// Draws the trace and the table of areas from what story.js has worked out.
"use strict";

function made(tag, text, cls) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (cls) element.className = cls;
  return element;
}

const who = likely => {  // who a sighting is most likely to be, in words
  const [name, chance] = Object.entries(likely || {}).sort((a, b) => b[1] - a[1])[0] || [];
  return !name || chance < .05 ? "Probably nobody on the missing list" : `${chance >= .5 ? "Probably" : "Could be"} ${name === "others" ? "one of " : ""}${whom(name)}`;
};

const mistakes = (wrong, of) => wrong < of ? `${wrong} of the ${of} turned out to be ${wrong === 1 ? "a false alarm" : "false alarms"}`
  : of === 1 ? "it turned out to be a false alarm" : `${of === 2 ? "both" : `all ${of}`} turned out to be false alarms`;

// ------------------------------------------------------------ the trace

function clearTrace() { $("trace").replaceChildren(); }

function drawTrace(s) {
  for (const item of s.trace) {
    if (!item.changed) continue;
    item.changed = false;
    const li = {report: reportItem, agent: agentItem, leg: legItem, note: noteItem, result: resultItem}[item.kind](item, s);
    li.classList.add(item.kind);
    li.prepend(made("time", clock(item.t)));
    if (item.li) item.li.replaceWith(li); else $("trace").append(li);
    item.li = li;
  }
}

function reportItem({tag, title, quote, withdrawn}) {
  const li = made("li");
  li.append(made("i", tag), made("b", title), made("q", quote));
  if (withdrawn) { li.classList.add("withdrawn"); li.append(made("small", "The agent no longer trusts this report")); }
  return li;
}

function agentItem({part, answer: e, took, confirmed}) {
  const li = made("li"), list = made("ul"), lines = changes(e);
  const line = (cls, text) => list.append(made("li", text, cls)), wears = p => p.wears.length ? `, wearing ${p.wears.join(" and ")}` : "";
  const orders = took.targets, order = t => `${t.place} for ${whom(t.person)}`, from = t => `${source(t.source)}${t.strength === "likely" ? "" : ", not certain"}`;
  for (const r of took.retract) line("off", `No longer trusts ${source(r)}`);
  if (orders.length > 1) for (const t of orders) line("go", `Search ${order(t)} (${from(t)})`);
  for (const c of took.cleared) line("off", `Cross off ${c.place}: nobody left there (${source(c.source)})`);
  for (const g of took.ground) line("go", g.reading === "any" ? `Search water and trees too in ${g.place}` : `Trust the scan again in ${g.place}`);
  for (const p of took.people) if (p.status === "safe") line("go", `${capital(whom(p.person))}: rescued`);
  const named = took.people.filter(p => p.status !== "safe");
  if (named.length) line("go", `Look for ${named.map(p => `${p.person}${p.how_many ? ` (${p.how_many})` : ""}${wears(p)}`).join("; ")}`);
  const title = orders.length === 1 ? `Search ${order(orders[0])}` : orders.length ? `Search ${orders.length} areas` : list.children.length ? "Updates the search" : lines ? "Asks for changes that are refused" : "Nothing to change";
  li.append(made("i", part), made("b", title));
  if (orders.length === 1) li.append(made("p", `From ${from(orders[0])}`));
  if (list.children.length) li.append(list);
  if (e.thought) li.append(made("q", e.thought, "thought"));  // two lines of it, or none if nothing changed. All of it on a click
  li.tabIndex = 0; li.title = "Click to read all of its reasoning";
  if (!lines) li.classList.add("quiet");
  else if (!e.refused.length) li.append(made("small", `${NAMES.mcp}: checked, OK${confirmed.map(p => `. The rescue of ${whom(p)} is on record`).join("")}`));
  else li.append(made("small", `${NAMES.mcp}: refused ${e.refused.length} of ${many(lines, "change")}`), ...e.refused.map(why => made("small", why, "why")));
  return li;
}

const noteItem = ({part, title, text}) => { const li = made("li"); li.append(made("i", NAMES[part]), made("b", title)); if (text) li.append(made("p", text)); return li; };
const resultItem = ({title, text}) => { const li = made("li"); li.append(made("i", "Result"), made("b", title), made("p", text)); return li; };

// One area: always the same steps in the same order, so that every visit reads alike.
function legItem(leg, s) {
  const li = made("li"), steps = made("ol"), live = !leg.until, latest = s.photos.at(-1), arrived = leg.arrived !== null;
  const step = (part, state, when, title, text, extra) => {
    const row = made("li", "", `${part} ${state}`);
    row.append(made("i", NAMES[part]), made("span", title), made("u", when)); if (text) row.append(made("p", text)); if (extra) row.append(extra);
    steps.append(row);
  };
  const during = shots => [...new Set([shots[0], shots.at(-1)].map(p => clock(p.t)))].join(" – ");

  step("planner", live && !arrived ? "on" : "done", arrived ? clock(leg.arrived) : "", arrived ? "Arrived" : live ? "Flying there" : "Turned away before reaching it", leg.worth);

  if (leg.wide.length) {
    const {altitude, cover} = leg.wide.at(-1), ground = Object.entries(cover).filter(([, v]) => v >= .05).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${percent(v)} ${k}`);
    step("high", live && latest?.why === "wide" ? "on" : "done", during(leg.wide), `Scanned the ground from ${Math.round(altitude)} m`, ground.join(", "));
  } else if (arrived) {
    const before = covered(leg.box, s.photos.filter(p => p.why === "wide" && p.t < leg.t), 5);
    step("high", "off", "", before > .95 ? "Already scanned" : before ? "Partly scanned before" : "Not used here");
  }

  if (leg.low.length) {
    const kept = leg.found.map(id => s.leads.get(id)).filter(v => v.status !== "rejected"), box = made("div", "", "found"), way = leg.low.filter(p => p.t < (leg.arrived ?? Infinity)).length;
    box.append(...kept.map(v => { const c = crop(v, 6, 120); c.className = wrong(v) ? "wrong" : v.status; c.title = `${clock(v.t)}, ${v.where}. ${who(s.seen.get(v.id)?.likely)}`; return c; }));
    const names = [...new Set(kept.map(v => s.seen.get(v.id)).filter(Boolean).map(v => who(v.likely)))], bad = kept.filter(wrong).length;
    step("low", live && latest?.why !== "wide" ? "on" : "done", during(leg.low), `${tally(kept).words} in ${many(leg.low.length, "photo")}${way ? `, ${way === leg.low.length ? "all" : way} on the way` : ""}`,
         kept.length ? `${names.join(". ") || "Being checked"}${bad ? `. After landing: ${mistakes(bad, kept.length)}` : ""}` : "", kept.length ? box : null);
  } else if (live && leg.wide.length) step("low", "wait", "", "Next: goes down to look for people");

  const asked = [...leg.asked.values()].reduce((a, b) => a + b, 0), checked = leg.kept + leg.skipped;
  if (checked + asked) step("second", asked ? "on" : "done", "", checked ? `Checked ${many(checked, "unclear spot")}: ${leg.kept ? `${leg.kept} kept, ${leg.skipped} dropped` : checked === 1 ? "dropped" : "all dropped"}` : `Checking ${many(asked, "unclear spot")}`, checked && asked ? `${asked} more being checked` : "");
  li.append(made("i", `Area ${leg.number}${leg.again ? ", again" : ""}`), made("b", capital(leg.place)), made("em", live ? "now" : `left at ${clock(leg.until)}`), steps);
  if (leg.searched !== null) li.append(made("small", `${NAMES.search}: ${percent(leg.searched)} chance that anyone here would have been seen by the time the drone left`));
  if (live) li.classList.add("live");
  return li;
}

// ------------------------------------------------------------ the areas

function drawAreas(s) {
  const current = s.leg && !s.home ? s.leg.place : null, found = seenIn(s), sought = new Set(s.targets.map(t => t.place));
  $("missing").textContent = s.missing.length ? `still on the missing list: ${s.missing.map(m => `${m.person} (${m.how_many})`).join(", ")}` : "";
  if (!s.areas.size) return;
  $("areas").replaceChildren(...[...s.areas.values()].map(a => {
    const here = s.photos.filter(p => shows(p, a.box)), low = here.filter(p => p.why !== "wide"), share = covered(a.box, low, 5), seen = tally(found.get(a.place));
    const state = a.place === current ? [s.poses.length ? doing(s)[0].replace("Flying to", "On the way") : "Up first", "on"] : a.closed ? [a.closed, "off"] : !low.length ? [here.length ? "Only scanned" : s.home ? "Not reached" : "Not searched yet", "open"] : share > .95 ? ["Photographed", "off"] : ["Partly photographed", sought.has(a.place) ? "open" : "off"];
    const row = made("tr"), cell = (text, cls) => row.append(made("td", text, cls));
    cell(String(a.number)); cell(capital(a.place)); cell([...a.who].join(", ") || (a.closed ? "–" : "anyone")); cell(low.length < here.length ? percent(covered(a.box, here.filter(p => p.why === "wide"), 5)) : "–", "n");
    cell(low.length ? `${percent(share)}, ${many(low.length, "photo")}` : "–", "n"); cell([seen.sure, seen.unsure && `${seen.unsure} not sure`].filter(Boolean).join(", ") || "–", "n"); cell(state[0], `state ${state[1]}`);
    if (state[1] === "on") row.className = "current";
    return row;
  }));
}
