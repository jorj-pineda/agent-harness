// A browser copy of the example in the ZIP: calc.py has add and divide, test_calc.py checks each once.
const versions = {
  original: () => 0,
  patched: (a, b) => {
    if (b === 0) throw new RangeError("ZeroDivisionError");
    return a / b;
  },
};

const $ = id => document.getElementById(id);
const machine = $("machine");
const tape = $("tape");
const hints = {
  original: {
    failed: "This calculator can't divide. Apply the edit and try it again.",
    stale: "The bug is back. The last check covered the other version, so run it again.",
  },
  patched: {
    stale: "It divides now. The file changed after the last check, so that check is stale. Run it again.",
    passed: "Both tests pass, and they try only one division. Try 8 ÷ 0.",
  },
};

let version = "original";
let checked = "original";

// Numbers keep Python's int or float type, so 6 / 2 prints 3.0 and 1 + 2 prints 3.
const int = value => ({ value, float: false });
let sum = { a: int(6), op: "/", b: int(2), result: { value: 0, float: true } };

function print({ value, float }) {
  if (value !== 0 && Math.abs(value) < 1e-4) {
    return value.toExponential().replace(/e-(\d)$/, "e-0$1");
  }
  return float && Number.isInteger(value) ? `${value}.0` : String(value);
}

function calculate({ a, op, b }) {
  if (op === "+") return { value: a.value + b.value, float: a.float || b.float };
  try {
    return { value: versions[version](a.value, b.value), float: true };
  } catch (error) {
    return { error: error.message };
  }
}

const row = (left, right = "", tone = "") => ({ left, right, tone });

function feed(rows) {
  for (const { left, right, tone } of rows) {
    const line = document.createElement("li");
    const start = document.createElement("span");
    start.textContent = left;
    line.append(start);
    if (right) {
      const end = document.createElement("b");
      end.textContent = right;
      end.className = tone;
      line.append(end);
    }
    tape.append(line);
  }
  while (tape.children.length > 24) tape.firstElementChild.remove();
  tape.style.setProperty("--feed", `${rows.length * 25}px`);
  tape.classList.remove("feed");
  void tape.offsetWidth; // restarts the animation when lines print back to back
  tape.classList.add("feed");
}

// Seven bars per digit, drawn in a 40 by 70 box. The letters spell Error.
const bars = {
  a: "M8 2h24l-5 7H13z",
  b: "M35 5v27l-4 2-3-3V12z",
  c: "M35 65V38l-4-2-3 3v19z",
  d: "M8 68h24l-5-7H13z",
  e: "M5 65V38l4-2 3 3v19z",
  f: "M5 5v27l4 2 3-3V12z",
  g: "M10 35l4-3.500h12l4 3.500-4 3.500H14z",
};
const glyphs = {
  0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc",
  8: "abcdefg", 9: "abcdfg", E: "afged", r: "eg", o: "cdeg", e: "abdefg", "-": "g",
};

function show(text) {
  const short = text.length <= 9 ? text
    : text.includes("e") ? text.replace(/^(.{1,4}).*(e.*)$/, "$1$2")
    : text.slice(0, 9);
  let x = 0;
  let art = "";
  for (const char of short) {
    if (char === ".") {
      art += `<path class="on" transform="translate(${x})" d="M1 60h8v8H1z"/>`;
      x += 13;
      continue;
    }
    const lit = glyphs[char];
    art += `<g transform="translate(${x})">${Object.entries(bars)
      .map(([bar, d]) => `<path${lit.includes(bar) ? ' class="on"' : ""} d="${d}"/>`).join("")}</g>`;
    x += 44;
  }
  $("digits").innerHTML = `<svg viewBox="0 0 ${x} 70" aria-hidden="true">${art}</svg>`;
  $("digits").setAttribute("aria-label", text);
}

function render() {
  const { a, op, b, result } = sum;
  const sign = op === "/" ? "÷" : op;
  $("sum").textContent = [print(a).slice(0, 7), sign, b && print(b), result && "="].filter(Boolean).join(" ");
  show(result ? (result.error ? "Error" : print(result)) : print(b ?? a));

  const patched = version === "patched";
  const state = checked !== version ? "stale" : patched ? "passed" : "failed";
  machine.classList.toggle("patched", patched);
  machine.querySelector(".new").hidden = !patched;
  machine.querySelector(".old u").textContent = patched ? "−" : "";
  $("edit").textContent = patched ? "Reverse the edit" : "Apply the edit";
  $("lamp").dataset.state = state;
  $("lamp").querySelector("strong").textContent = state;
  $("hint").textContent = sum.result?.error
    ? "Python can't divide by zero, and neither test tries it. This is why you read the diff too."
    : hints[version][state];
}

function equals() {
  sum.result = calculate(sum);
  const { a, op, b, result } = sum;
  const call = `${op === "/" ? "divide" : "add"}(${print(a)}, ${print(b)})`;
  // The full error name fills the tape, so it gets a line of its own.
  feed(result.error
    ? [row(call), row("", result.error, "bad"), row("no test covers this")]
    : [row(call, print(result))]);
}

function press(key) {
  if (/^\d$/.test(key)) {
    if (sum.result) sum = { a: int(0) };
    const slot = sum.op ? "b" : "a";
    const current = sum[slot];
    if (current?.float) return;
    if (!current || String(current.value).length < 4) sum[slot] = int((current?.value ?? 0) * 10 + Number(key));
  } else if (key === "+" || key === "/") {
    if (sum.b && !sum.result) equals();
    if (sum.result?.error) return render();
    sum = { a: sum.result ?? sum.a, op: key };
  } else if (key === "=") {
    if (sum.b && !sum.result) equals();
  } else if (key === "C") {
    sum = { a: int(0) };
  }
  render();
}

function toggleEdit() {
  version = version === "original" ? "patched" : "original";
  feed([row("calc.py", version === "patched" ? "edited" : "reversed")]);
  if (sum.op !== "/" || !sum.b) sum = { a: int(6), op: "/", b: int(2) };
  equals();
  render();
}

function runCheck() {
  const added = calculate({ a: int(1), op: "+", b: int(2) });
  const divided = calculate({ a: int(6), op: "/", b: int(2) });
  const works = divided.value === 3;
  checked = version;
  feed([
    row("pytest -q test_calc.py"),
    added.value === 3 ? row("test_add", "passed", "ok") : row("test_add", "failed", "bad"),
    works ? row("test_divide", "passed", "ok") : row("test_divide", "failed", "bad"),
    works ? row("2 passed") : row("got 0.0", "want 3.0"),
  ]);
  render();
}

$("keys").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (button) press(button.dataset.key);
});
$("edit").addEventListener("click", toggleEdit);
$("check").addEventListener("click", runCheck);

machine.addEventListener("keydown", event => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = { Escape: "C", Backspace: "C", c: "C" }[event.key] ?? event.key;
  const button = [...$("keys").children].find(item => item.dataset.key === key);
  if (!button) return;
  event.preventDefault();
  button.classList.add("down");
  setTimeout(() => button.classList.remove("down"), 110);
  press(key);
});

if (navigator.clipboard) {
  for (const block of document.querySelectorAll(".steps pre")) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.textContent = "Copy";
    button.setAttribute("aria-label", `Copy ${block.getAttribute("aria-label").toLowerCase()}`);
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(block.textContent);
        button.textContent = "Copied";
      } catch {
        button.textContent = "Copy failed";
      }
      setTimeout(() => { button.textContent = "Copy"; }, 1600);
    });
    block.before(button);
  }
}

render();
