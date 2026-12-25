// Reads the events of a flight from stdin, runs the live page's own story.js and trace.js over them, and prints what the page then says.
// There is no browser here, only the few parts of one that these two scripts use.
const fs = require("fs"), path = require("path"), vm = require("vm");

class Element {
  constructor() { this.children = []; this.style = {}; this.classList = {add() {}, toggle() {}}; }
  append(...more) { this.children.push(...more); }
  prepend(...more) { this.children.unshift(...more); }
  replaceChildren(...all) { this.children = all; }
  replaceWith() {}
  set textContent(text) { this.children = [String(text)]; }
  get textContent() { return this.children.map(i => i.textContent ?? i).join(" | "); }
}
const byId = {}, page = {document: {createElement: () => new Element()}, $: id => byId[id] ??= new Element(), wrong: lead => state.debrief?.wrong.includes(lead.id), crop: () => new Element()};
vm.createContext(page);
for (const name of ["story", "trace"]) vm.runInContext(fs.readFileSync(path.join(__dirname, `../src/lookout/web/page/${name}.js`), "utf8"), page);

const events = JSON.parse(fs.readFileSync(0, "utf8")), state = page.blank(), doing = [];
for (const event of events) {
  page.apply(state, event);
  page.drawTrace(state); page.drawAreas(state);
  doing.push(page.doing(state).join(": "));
}
const kept = events.filter(e => e.kind === "decision").map(e => page.accepted(e));
console.log(JSON.stringify({trace: state.trace.map(item => item.li.textContent), areas: page.$("areas").children.map(row => row.children.map(cell => cell.textContent)), doing, kept}));
