"""Dependency-free Node DOM checks for offline self-attention animations."""

import shutil
import subprocess

import pytest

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

const byId = (id) => document.getElementById(id);
const fixed = (value) => Number(value).toFixed(6);
const tokenLabel = (token) => {
  if (token === config.ordinaryVocabSize) return "BOS";
  if (token === config.ordinaryVocabSize + 1) return "PAD";
  return `t${token}`;
};

function advance() {
  [...timers.values()].forEach((callback) => callback());
}

function checkProbabilityTable(frame) {
  const body = byId("prediction-probability-body");
  assert.strictEqual(body.children.length, frame.probabilities.length);
  frame.probabilities.forEach((view, index) => {
    const actual = body.children[index].children.map((cell) => cell.textContent);
    assert.deepStrictEqual(actual, [
      tokenLabel(view.token),
      fixed(view.baseline),
      fixed(view.withoutInduction),
      fixed(view.withoutPrevious)
    ]);
  });
}

function checkFrame(name, index) {
  const frame = config.frames[index];
  assert.strictEqual(
    byId(`${name}-status`).textContent,
    `Step ${index + 1} of ${config.frames.length}`
  );
  assert(
    byId(`${name}-token-${frame.query}`).className.includes("current-query")
  );
  assert(
    byId(`${name}-token-${frame.previousSource}`).className.includes(
      "previous-source"
    )
  );
  assert(
    byId(`${name}-token-${frame.inductionSource}`).className.includes(
      "induction-source"
    )
  );
  config.headNames.forEach((unused, head) => {
    assert.strictEqual(
      byId(`${name}-head-${head}-contribution`).textContent,
      fixed(frame.headContributions[head])
    );
    if (name === "circuit") {
      assert.strictEqual(
        byId(`circuit-head-${head}-attention`).textContent,
        fixed(frame.inductionAttention[head])
      );
    }
  });
  if (name === "circuit") {
    const description = byId("circuit-previous-link").textContent;
    assert(description.includes(`induction source position ${frame.inductionSource}`));
    assert(description.includes(`previous position ${frame.previousSource}`));
  } else {
    assert.strictEqual(
      byId("prediction-normal-target").textContent,
      fixed(frame.targetProbability)
    );
    assert.strictEqual(
      byId("prediction-no-induction-target").textContent,
      fixed(frame.withoutInductionProbability)
    );
    assert.strictEqual(
      byId("prediction-no-previous-target").textContent,
      fixed(frame.withoutPreviousProbability)
    );
    assert.strictEqual(
      byId("prediction-target-logit").textContent,
      fixed(frame.targetLogit)
    );
    assert.strictEqual(
      byId("prediction-no-induction-logit").textContent,
      fixed(frame.withoutInductionTargetLogit)
    );
    checkProbabilityTable(frame);
  }
}

for (const name of ["circuit", "prediction"]) {
  assert.strictEqual(byId(`${name}-prev`).disabled, true);
  assert.strictEqual(byId(`${name}-next`).disabled, false);
  assert.strictEqual(byId(`${name}-pause`).disabled, true);
  assert.strictEqual(byId(`${name}-play`).disabled, false);
  checkFrame(name, 0);

  byId(`${name}-next`).click();
  checkFrame(name, 1);
  assert.strictEqual(byId(`${name}-prev`).disabled, false);
  byId(`${name}-prev`).click();
  checkFrame(name, 0);

  byId(`${name}-play`).click();
  assert.strictEqual(timers.size, 1);
  assert.strictEqual(byId(`${name}-play`).disabled, true);
  assert.strictEqual(byId(`${name}-pause`).disabled, false);
  advance();
  checkFrame(name, 1);
  byId(`${name}-pause`).click();
  assert.strictEqual(timers.size, 0);
  assert.strictEqual(byId(`${name}-pause`).disabled, true);

  for (let index = 1; index < config.frames.length; index += 1) {
    byId(`${name}-next`).click();
  }
  checkFrame(name, config.frames.length - 1);
  assert.strictEqual(byId(`${name}-next`).disabled, true);
  byId(`${name}-play`).click();
  checkFrame(name, 0);
  advance();
  checkFrame(name, 1);
  byId(`${name}-pause`).click();
  assert.strictEqual(timers.size, 0);
}
console.log("DOM animation checks passed");
"""


def run_animation_dom_checks(html: str) -> None:
    """Execute both animation scripts with mocked DOM and timer implementations."""
    if shutil.which("node") is None:
        pytest.skip("Node.js is required for animation DOM checks")
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT],
        input=html,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "DOM animation checks passed" in completed.stdout
