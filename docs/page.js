"use strict";
const $ = id => document.getElementById(id), still = matchMedia("(prefers-reduced-motion: reduce)");

// Measured errors in percent (velocity, pressure, temperature), from the README of the library.
const TRIED = [
  { "3D flows": [["Round pipe", 13, .2, .6], ["Square channel", 12, .2, .7], ["Bend", 32, 1.2, 1.6], ["Hot ball in a channel", 11, 1.0, 1.7, 1.2], ["Step", 29, 1.0, 1.2], ["Cube on the floor", 19, 2.4, 3.1], ["Cube in the middle", 11, 2.5, 1.9], ["Hot ball, faster", 113, 1.9, 4.9, 4.0], ["Box with a moving lid", 10, 4.5, 8.1]],
    "Warm fluid that rises": [["Square, one side hot", "Ra 10,000", .2, .2, .1], ["Square, one side hot", "Ra 100,000", .5, .2, .2], ["Square, one side hot", "Ra 1,000,000", 2.8, .9, .7], ["Square, heat flux", "Ra 100,000", .2, .1, .3], ["Hot pipe in a cold box", "Ra 100,000", .6, .5, .4], ["Square heated from below", "Ra 10,000", .1, .8, .8], ["Open shaft, hot walls", "Ra 10,000", 2.6, 7.7, .8], ["3D: hot ball in a box", "Ra 23,000", 3.4, 1.3, 2.6], ["3D: cube, one side hot", "Ra 10,000", 2.3, 4.5, 1.4], ["3D: open shaft, fast mode", "Ra 8,000", 1.1, 5.3, 4.9]],
    "Solids heating over time": [["Square, heat flux", , , , 0], ["Square, heat inside", , , , .4], ["Square, suddenly cooled", , , , .6], ["Plate with a hot hole", , , , .8], ["Wavy start temperature", , , , 1.4], ["3D block", , , , 7.6]],
    "Flat flows over time, fast mode": [["Channel, inlet changes", 56, .4, 1.1], ["Channel, warm walls", 56, .3, 1.3, 1.3], ["Channel", 38, .2, 1.3], ["Hot pipe in a channel", 35, .6, 2.0, 2.0], ["Square, one side hot", "Ra 10,000", 1.0, .7, 3.4], ["Pipe in a channel", 105, 1.6, 3.1], ["Step", 70, 1.3, 3.0]] },
  { "Flat flows": [["Moving wall", 40, 0, 0, 0], ["Nozzle", 39, .1, .2, .6], ["Two cylinders", 51, .1, .4, .5], ["Two streams mixing", 39, .4, .4, .4], ["Outline only, no inner points", 53, .3, .9, 1.6], ["Box with a moving lid", 50, 1.8, .6, 1.2], ["Tee with two outlets", 40, .2, .3, 1.4], ["Bend", 76, .5, 1.0, 1.1], ["Bank of tubes", 45, .6, .7, 1.7], ["Square bar", 54, .7, .8, 1.4], ["Gap in a partition", 20, 1.6, 1.8, 1.4], ["Air past a bar", 249, .4, 1.1, 1.6], ["Step", 112, .2, 1.1, .9], ["Tilted thin plate", 55, .5, 1.7, 1.1], ["Thin wing, faster", 112, .2, 1.7], ["Water past a hot pipe", 105, .2, .4, 3.1], ["Thin wing", 22, .2, 2.0]],
    "Steady heat": [["Flat part", , , , .1], ["Channel with a given flow", , , , .2], ["3D part", , , , .6], ["Thin plate, three channels", , , , 1.4], ["Plate with the word easypinn", , , , 2.7], ["Thin plate under a hot chip", , , , 3.5]],
    "3D flows over time, fast mode": [["Square channel, hot walls", 12, .8, 5.1, 2.5], ["Square channel", 12, 1.1, 5.0], ["Hot ball in a channel", 11, 2.0, 6.8, 2.5], ["Box with a moving lid", 10, 5.8, 6.3], ["Ball gets hot in a box", "Ra 23,000", 8.7, 2.3, 5.5]],
    "Heat in a stream, over time": [["Channel giving off heat", , , , 1.0], ["Warm front", , , , 1.1], ["Warm fluid for a while", , , , 1.1], ["Walls become hot", , , , 1.2], ["Same, three times as long", , , , 1.5], ["3D channel", , , , 2.4], ["Cold fluid, hot walls", , , , 2.9]] },
];
{
  const at = v => (Math.log10(Math.max(v, .1)) + 1) * 50, names = ["velocity", "pressure", "temperature"];
  const worst = row => Math.max(...row.slice(2).filter(v => v !== undefined));
  const line = ([name, re, ...e]) => {
    const got = e.map((v, i) => [v, i]).filter(([v]) => v !== undefined), words = got.map(([v, i]) => `${names[i]} ${v || "under 0.1"}%`).join(", ");
    return `<div class="row"><span>${name}${re ? ` <small>${typeof re === "number" ? `Re ${re}` : re}</small>` : ""}</span><div class="track" role="img" aria-label="${words}" title="${words}">${got.map(([v, i]) => `<i class="dot ${"vpt"[i]}" style="left:${at(v)}%"></i>`).join("")}</div></div>`;
  };
  const ticks = [["0.1%", 0], ["1%", 50], ["5%", 84.95], ["10%", 100, "last"]].map(([t, x, k]) => `<span class="${k || ""}" style="left:${x}%">${t}</span>`).join("");
  $("charts").innerHTML = TRIED.map(column => `<div>${Object.entries(column).map(([title, rows]) =>
    `<h3>${title}</h3>${rows.sort((a, b) => worst(a) - worst(b)).map(line).join("")}<div class="row"><span></span><div class="ticks">${ticks}</div></div>`).join("")}</div>`).join("");
}

$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("commands").textContent); $("copy").textContent = "Copied"; }
  catch (_) { getSelection().selectAllChildren($("commands")); $("copy").textContent = "Selected, press Ctrl+C"; }
  setTimeout(() => $("copy").textContent = "Copy commands", 2000);
});

const DATA = window.EASYPINN;
$("minutes").textContent = (DATA.ball.seconds / 60).toFixed(1);

// ---- the plate with sensors
{
  const s = DATA.sensors, c = $("plate"); $("found").textContent = s.found.toFixed(1); $("classical").textContent = s.classical.toFixed(1); $("margin").textContent = s.margin.toFixed(1);
  const [nx, ny] = s.voxels, small = document.createElement("canvas"); small.width = nx; small.height = ny;
  const colors = ramp(VIRIDIS), raw = atob(s.values), img = new ImageData(nx, ny);
  for (let i = 0; i < nx * ny; i++) { const k = raw.charCodeAt(i) * 4, o = ((ny - 1 - Math.floor(i / nx)) * nx + i % nx) * 4; for (let j = 0; j < 4; j++) img.data[o + j] = colors[k + j]; }
  small.getContext("2d").putImageData(img, 0, 0);
  const draw = () => {
    const w = c.clientWidth, h = w / 2, d = Math.min(2, devicePixelRatio || 1), x = c.getContext("2d"), k = w / 2, font = Math.max(13, Math.min(17, w / 36)); if (!w) return;
    c.width = w * d; c.height = c.clientHeight * d; x.scale(d, d); x.imageSmoothingQuality = "high";
    x.save(); x.beginPath(); x.roundRect(0, 0, w, h, 6); x.moveTo(.8 * k + .22 * k, h / 2); x.arc(.8 * k, .5 * k, .22 * k, 0, 7); x.clip("evenodd"); x.drawImage(small, 0, 0, w, h); x.restore();
    x.font = `600 ${font}px Barlow, sans-serif`; x.textBaseline = "middle";
    for (const [a, b, t] of s.sensors) {
      const px = a * k, py = h - b * k; x.beginPath(); x.arc(px, py, 5, 0, 7); x.fillStyle = "#fff"; x.fill(); x.lineWidth = 2; x.strokeStyle = "#21122e"; x.stroke();
      const left = px > w - 60; x.textAlign = left ? "right" : "left"; x.lineWidth = 3.5; x.lineJoin = "round"; x.strokeStyle = "#21122ecc"; const tx = px + (left ? -10 : 10); x.strokeText(t.toFixed(1), tx, py); x.fillStyle = "#fff"; x.fillText(t.toFixed(1), tx, py);
    }
    x.textAlign = "center"; x.fillStyle = "#fff"; x.fillText("heat in", .8 * k, h / 2);
  };
  new ResizeObserver(draw).observe(c); document.fonts?.ready.then(draw);
}

// ---- the 3D pictures
(async () => {
  let lab;
  try {
    lab = new View($("cutview"), { turn: -64, tilt: 26, shift: [0, .05] });
  } catch (_) {
    $("wait").textContent = "Your browser cannot show 3D pictures (WebGL 2 is needed)."; return;
  }
  // The pulses along the flow lines run only while they are shown and on the screen.
  let seen = false, last = 0, waiting = false;
  const tick = t => { waiting = false; if (!seen || !lab.look.whole || still.matches || document.hidden) { last = 0; return; } if (last) lab.clock += Math.min(.05, (t - last) / 1000) * .55; last = t; lab.draw(); go(); };
  const go = () => { if (!waiting) { waiting = true; requestAnimationFrame(tick); } };
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) go(); }).observe($("cutview")); document.addEventListener("visibilitychange", go);

  const show = (v, f) => (Math.abs(v) < f.step / 2 ? 0 : v).toFixed(f.digits).replace("-", "\u2212"), tip = $("tip");
  const paint = (id, stops) => { const x = $(id).getContext("2d"); x.putImageData(new ImageData(new Uint8ClampedArray(ramp(stops)), 256, 1), 0, 0); };
  function refresh() {
    const d = lab.data, f = d.fields[lab.what], [a, b] = lab.scale(), plus = lab.mode === 2 ? "+" : "";
    paint("ramp", lab.mode === 2 ? MISS : VIRIDIS); $("low").textContent = show(a, f) + (plus && " or less"); $("high").textContent = plus + show(b, f) + (plus && " or more");
    $("unit").textContent = lab.mode === 2 ? `network minus finite elements, ${f.unit}` : `${f.name}, ${f.unit}`;
    $("verdict").innerHTML = `<b>${f.error}%</b>typical (RMS) error of the ${f.of}, as a share of ${f.of === "velocity" ? "its size" : "how much it varies"}`; tip.hidden = true; lab.draw();
  }
  async function open(name) {
    const d = DATA[name]; $("wait").hidden = false; await lab.show(d); $("wait").hidden = true;
    lab.look.whole = false; $("cut").disabled = false; $("lines").hidden = !d.streams; lab.axis = d.solid ? 2 : 1; lab.cut = .5; $("cut").value = 50; document.querySelectorAll("#axis input")[lab.axis].checked = true; // the cut that shows most
    $("what").innerHTML = d.fields.map((f, i) => `<label><input type="radio" name="what" value="${i}"${i ? "" : " checked"}><span>${f.name[0].toUpperCase() + f.name.slice(1)}</span></label>`).join("");
    $("about").textContent = d.about; refresh();
  }
  const load = name => DATA[name] ? Promise.resolve() : new Promise((done, fail) => { const s = document.createElement("script"); s.src = `data/${name}.js?v=1cec09b8`; s.onload = done; s.onerror = fail; document.body.append(s); });
  let asked = 0;
  $("problem").addEventListener("change", async e => {
    const mine = ++asked, name = e.target.value; $("wait").textContent = "Loading the result"; $("wait").hidden = false;
    try { await load(name); if (mine === asked) await open(name); } catch (_) { $("wait").textContent = "The result did not load. Choose it again to retry."; }
  });
  $("toair").addEventListener("click", () => document.querySelector("#problem input[value=air]").click());
  $("what").addEventListener("change", e => { lab.what = +e.target.value; refresh(); });
  $("mode").addEventListener("change", e => { lab.mode = +e.target.value; refresh(); });
  $("axis").addEventListener("change", e => { const a = +e.target.value; lab.look.whole = a === 3; if (a < 3) lab.axis = a; $("cut").disabled = a === 3; tip.hidden = true; lab.draw(); go(); });
  $("cut").addEventListener("input", e => { lab.cut = e.target.value / 100; tip.hidden = true; lab.draw(); });
  lab.onturn = () => { tip.hidden = true; };
  const point = e => {
    const p = lab.look.whole ? null : lab.pick(e.clientX, e.clientY); tip.hidden = !p; if (!p) return;
    const f = lab.data.fields[lab.what], v = lab.value(p), box = document.querySelector(".stage").getBoundingClientRect();
    tip.innerHTML = `<b>Network ${show(v.net, f)} ${f.unit}</b><br>Finite elements ${show(v.check, f)} ${f.unit}`;
    tip.style.left = Math.max(6, Math.min(box.width - tip.offsetWidth - 6, e.clientX - box.left + 16)) + "px"; tip.style.top = Math.max(6, e.clientY - box.top - tip.offsetHeight - 14) + "px";
  };
  $("cutview").addEventListener("pointermove", e => { if (!e.buttons) point(e); }); $("cutview").addEventListener("click", point); $("cutview").addEventListener("pointerleave", e => { if (e.pointerType === "mouse") tip.hidden = true; });
  window.lab = lab;
  await open("ball");
})();
