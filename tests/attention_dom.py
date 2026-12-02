"""Dependency-free Node DOM checks for offline self-attention animations."""

import shutil
import subprocess

NODE_SCRIPT = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(0, "utf8");
const configText = html.match(/const config = (.*);\n/)[1];
const config = JSON.parse(configText);
const script = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
  .map((match) => match[1])
  .find((code) => code.includes("const config ="));
const ids = [...html.matchAll(/id="([^"]+)"/g)].map((match) => match[1]);
const timers = new Map();
let nextTimer = 1;

function element(id) {
  return {
    id,
    textContent: "",
    className: "",
    title: "",
    disabled: false,
    children: [],
    listeners: {},
    addEventListener(event, callback) { this.listeners[event] = callback; },
    click() { this.listeners.click(); },
    appendChild(child) { this.children.push(child); },
    replaceChildren() { this.children = []; }
  };
}

const elements = Object.fromEntries(ids.map((id) => [id, element(id)]));
const document = {
  getElementById(id) {
    assert(elements[id], `Missing element #${id}`);
    return elements[id];
  },
  createElement(tag) { return element(tag); }
};
const context = {
  document,
  console,
  setInterval(callback, interval) {
    assert(interval > 0);
    const id = nextTimer++;
    timers.set(id, callback);
    return id;
  },
  clearInterval(id) { timers.delete(id); }
};
vm.runInNewContext(script, context);

function advance() {
  [...timers.values()].forEach((callback) => callback());
}

for (const name of ["circuit", "prediction"]) {
  const byId = (id) => document.getElementById(id);
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 1 of ${config.frames.length}`);
  assert.strictEqual(byId(`${name}-prev`).disabled, true);
  assert.strictEqual(byId(`${name}-next`).disabled, false);
  assert.strictEqual(byId(`${name}-pause`).disabled, true);
  assert.strictEqual(byId(`${name}-play`).disabled, false);
  assert(byId(`${name}-token-${config.frames[0].query}`).className.includes("current-query"));
  assert(byId(`${name}-token-${config.frames[0].previousSource}`).className.includes("previous-source"));
  assert(byId(`${name}-token-${config.frames[0].inductionSource}`).className.includes("induction-source"));

  byId(`${name}-next`).click();
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 2 of ${config.frames.length}`);
  assert(byId(`${name}-token-${config.frames[1].query}`).className.includes("current-query"));
  assert.strictEqual(byId(`${name}-prev`).disabled, false);
  byId(`${name}-prev`).click();
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 1 of ${config.frames.length}`);

  byId(`${name}-play`).click();
  assert.strictEqual(timers.size, 1);
  assert.strictEqual(byId(`${name}-play`).disabled, true);
  assert.strictEqual(byId(`${name}-pause`).disabled, false);
  advance();
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 2 of ${config.frames.length}`);
  byId(`${name}-pause`).click();
  assert.strictEqual(timers.size, 0);
  assert.strictEqual(byId(`${name}-pause`).disabled, true);

  for (let index = 1; index < config.frames.length; index += 1) {
    byId(`${name}-next`).click();
  }
  assert.strictEqual(byId(`${name}-status`).textContent, `Step ${config.frames.length} of ${config.frames.length}`);
  assert.strictEqual(byId(`${name}-next`).disabled, true);
  byId(`${name}-play`).click();
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 1 of ${config.frames.length}`);
  advance();
  assert.strictEqual(byId(`${name}-status`).textContent, `Step 2 of ${config.frames.length}`);
  byId(`${name}-pause`).click();
  assert.strictEqual(timers.size, 0);
}
for (let head = 0; head < config.headNames.length; head += 1) {
  assert.notStrictEqual(document.getElementById(`circuit-head-${head}-attention`).textContent, "");
  assert.notStrictEqual(document.getElementById(`circuit-head-${head}-contribution`).textContent, "");
  assert.notStrictEqual(document.getElementById(`prediction-head-${head}-contribution`).textContent, "");
}
assert(document.getElementById("prediction-probability-body").children.length > 0);
console.log("DOM animation checks passed");
"""


def run_animation_dom_checks(html: str) -> None:
    """Execute both animation scripts with mocked DOM and timer implementations."""
    if shutil.which("node") is None:
        return
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT],
        input=html,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "DOM animation checks passed" in completed.stdout
