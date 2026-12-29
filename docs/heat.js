// Four things change with time. The temperature at 31 moments of each stage is what the network found; between them it is interpolated.
"use strict";
{
  const ALL = window.EASYPINN.heat, $ = id => document.getElementById(id), c = $("heatplate"), g = $("heatgraph"), slider = $("heattime"), play = $("heatplay"), GOAL = 40;
  // hole: its temperature at a moment; place: where the curve starts
  const ABOUT = {
    plate: { place: [1.2, .5], start: 1800, hole: () => 100, play: "Play the hour", alt: "Temperature of a steel plate with a hot hole.", text: "The steel plate is 2 m by 1 m and starts at 20 °C. Its hole is held at 100 °C, its left and right edges stay at 20 °C, and no heat leaves through the other two." },
    heater: { place: [1.2, .5], start: 1500, hole: t => t < 1200 ? 100 : 20, play: "Play the hour", alt: "Temperature of a steel plate whose hole is hot for twenty minutes and cold afterwards.", text: "The same plate, but the hole goes back to 20 °C after 20 minutes. In conditions.csv the line reads “hole,temperature,100; 1200: 20”. Farther away the plate still warms for a while.", check: " The finite element solution may itself be off by about as much." },
    channel: { place: [2, 0], start: 120, play: "Play ten minutes", alt: "Temperature of a fluid that flows through a channel with hot walls.", text: "A slow stream enters a channel from the left at 20 °C. The channel is 4 m by 1 m. Its walls are suddenly at 100 °C, and the speed of the stream is given beforehand." },
    setout: { place: [2, .5], start: 1.6, hole: () => 80, play: "Play four seconds", alt: "Temperature and flow in a channel with a hot pipe across it, while the flow sets out from rest.", text: "Here the flow is found too. The fluid is at rest and at 20 °C, then it sets out from the left around a pipe of 80 °C. The arrows show its speed. The channel is 4 m by 1 m, the Reynolds number is about 10." },
  };
  const colors = ramp(VIRIDIS), picture = document.createElement("canvas"), x = c.getContext("2d"), y = g.getContext("2d"), clock = t => end < 60 ? `${t.toFixed(1)} s` : t < 120 ? `${Math.round(t)} s` : `${Math.round(t / 60)} min`;
  let H, A, field, img, w, h, many, wide, high, cold, hot, end, place, moment, s = 0, gw = 0, gh = 0, running = false, last = 0, wanted;
  const inside = (a, b) => H.hole && Math.hypot(a - H.hole[0], b - H.hole[1]) < H.hole[2], fields = {};
  // The moments are closer at the start of a stage: number k is at its share (k / last) squared. A curve is never drawn across the border of two stages.
  const between = t => { let q = 0; while (q < H.stages.length - 2 && t >= H.stages[q + 1]) q++; const a = H.stages[q], b = H.stages[q + 1], k = Math.min(many - 1.001, Math.sqrt((t - a) / (b - a)) * (many - 1)), i = Math.floor(k); return [q * many, i, k - i]; };
  const read = (a, b, t) => {
    const [first, m, f] = between(t), p = Math.max(0, Math.min(w - 1.001, a / wide * (w - 1))), q = Math.max(0, Math.min(h - 1.001, (1 - b / high) * (h - 1))), i = Math.floor(p), j = Math.floor(q), u = p - i, v = q - j;
    const at = n => { const o = 4 * (((first + n) * h + j) * w + i); return (field[o] * (1 - u) + field[o + 4] * u) * (1 - v) + (field[o + 4 * w] * (1 - u) + field[o + 4 * w + 4] * u) * v; };
    const o = at(Math.max(0, m - 1)), l = at(m), r = at(m + 1), z = at(Math.min(many - 1, m + 2));  // a smooth curve through four moments
    return cold + Math.max(0, l + f / 2 * (r - o + f * (2 * o - 5 * l + 4 * r - z + f * (3 * (l - r) + z - o)))) / 255 * (hot - cold);
  };
  function plate() {
    const [first, m, f] = between(moment), one = 4 * (first + m) * w * h, two = one + 4 * w * h;
    for (let i = 0; i < 4 * w * h; i += 4) { const t = 4 * Math.round(field[one + i] * (1 - f) + field[two + i] * f); img.data[i] = colors[t]; img.data[i + 1] = colors[t + 1]; img.data[i + 2] = colors[t + 2]; img.data[i + 3] = 255; }
    picture.getContext("2d").putImageData(img, 0, 0); x.imageSmoothingQuality = "high"; x.drawImage(picture, 0, 0, s, s * high / wide);
    const k = s / wide;
    if (H.hole) {
      x.fillStyle = "#fff"; x.beginPath(); x.arc(H.hole[0] * k, (high - H.hole[1]) * k, H.hole[2] * k, 0, 7); x.fill();
      x.fillStyle = "#21122e"; x.font = "600 15px Barlow, sans-serif"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(`${A.hole(moment)} °C`, H.hole[0] * k, (high - H.hole[1]) * k);
    }
    if (H.fast) for (let b = 1; b < 14; b += 2) for (let a = 1; a < 56; a += 2) {  // arrows, as long as the fluid is fast
      const X = a / 56 * wide, Y = b / 14 * high, o = 4 * (Math.round((1 - Y / high) * (h - 1)) * w + Math.round(X / wide * (w - 1))); if (inside(X, Y)) continue;
      const [q, i, t] = between(moment), part = c => ((field[4 * (q + i) * w * h + o + c] * (1 - t) + field[4 * (q + i + 1) * w * h + o + c] * t) / 127.5 - 1), u = part(1), v = part(2), long = Math.hypot(u, v); if (long < .03) continue;
      const L = s / 30, x1 = X * k - u * L / 2, y1 = (high - Y) * k + v * L / 2, x2 = X * k + u * L / 2, y2 = (high - Y) * k - v * L / 2, tip = Math.min(5, long * L / 2.5), turn = Math.atan2(y2 - y1, x2 - x1);
      x.strokeStyle = "#fff"; x.lineWidth = Math.max(1, s / 600); x.beginPath(); x.moveTo(x1, y1); x.lineTo(x2, y2); for (const side of [-2.6, 2.6]) { x.moveTo(x2, y2); x.lineTo(x2 + tip * Math.cos(turn + side), y2 + tip * Math.sin(turn + side)); } x.stroke();
    }
    x.beginPath(); x.arc(place[0] * k, (high - place[1]) * k, 8, 0, 7); x.lineWidth = 5; x.strokeStyle = "#21122e"; x.stroke(); x.lineWidth = 2.5; x.strokeStyle = "#fff"; x.stroke();
  }
  function graph() {
    const L = 46, R = 14, T = 14, B = 34, X = t => L + t / end * (gw - L - R), Y = v => T + (hot - v) / (hot - cold) * (gh - T - B);
    y.clearRect(0, 0, gw, gh); y.font = "15px Barlow, sans-serif"; y.lineWidth = 1; y.textBaseline = "middle"; y.textAlign = "right";
    for (let v = cold; v <= hot; v += 20) { y.strokeStyle = "#d9d4e2"; y.beginPath(); y.moveTo(L, Y(v)); y.lineTo(gw - R, Y(v)); y.stroke(); y.fillStyle = "#61566e"; y.fillText(`${v}°`, L - 8, Y(v)); }
    y.textAlign = "center"; const unit = end < 60 ? 1 : 60; for (let m = 0; m < 4; m++) y.fillText(+(end / 4 / unit * m).toFixed(1), X(end / 4 * m), gh - 14); y.textAlign = "right"; y.fillText(`${end / unit} ${unit == 1 ? "s" : "min"}`, gw - R + 6, gh - 14);
    y.strokeStyle = "#46307e"; y.lineWidth = 3; y.lineJoin = "round"; y.beginPath(); for (let i = 0; i <= 300; i++) { const t = end * i / 300; y.lineTo(X(t), Y(read(...place, t))); } y.stroke();
    const now = read(...place, moment); y.lineWidth = 1.5; y.strokeStyle = "#21122e"; y.beginPath(); y.moveTo(X(moment), T); y.lineTo(X(moment), gh - B); y.stroke();
    y.fillStyle = "#fde725"; y.beginPath(); y.arc(X(moment), Y(now), 7, 0, 7); y.fill(); y.stroke();
  }
  function words() {
    const now = read(...place, moment); let when = null; for (let i = 0; i <= 1200 && when === null; i++) { const t = end * (i / 1200) ** 2; if (read(...place, t) >= GOAL) when = t; }
    $("heatnow").textContent = `${now.toFixed(0)} °C after ${clock(moment)}`;
    $("heatwhen").textContent = when === null ? `This place does not reach ${GOAL} °C in this time.` : `This place reaches ${GOAL} °C after ${clock(when)}.`;
    slider.value = moment / end * 100; slider.setAttribute("aria-valuetext", clock(moment));
  }
  const show = () => { if (s) { plate(); graph(); words(); } };
  const stop = () => { running = false; play.textContent = A.play; };
  function tick(t) { if (!running) return; moment = Math.min(end, moment + (last ? Math.min(.05, (t - last) / 1000) : 0) * end / 9); last = t; show(); if (moment >= end) stop(); else requestAnimationFrame(tick); }
  play.addEventListener("click", () => { if (running) return stop(); running = true; last = 0; if (moment >= end) moment = 0; play.textContent = "Pause"; requestAnimationFrame(tick); });
  slider.addEventListener("input", () => { stop(); moment = slider.value / 100 * end; show(); });
  const move = (a, b) => { a = Math.max(0, Math.min(wide, a)); b = Math.max(0, Math.min(high, b)); if (!inside(a, b)) { place = [a, b]; show(); } };
  c.addEventListener("click", e => { const r = c.getBoundingClientRect(); move((e.clientX - r.left) / r.width * wide, (1 - (e.clientY - r.top) / r.height) * high); });
  c.addEventListener("keydown", e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (d) { e.preventDefault(); move(place[0] + d[0] * wide / 40, place[1] + d[1] * wide / 40); } });
  const fit = () => { const d = Math.min(2, devicePixelRatio || 1); s = c.clientWidth; gw = g.clientWidth; gh = g.clientHeight; if (!s || !H) return; c.width = s * d; c.height = s * high / wide * d; g.width = gw * d; g.height = gh * d; x.setTransform(d, 0, 0, d, 0, 0); y.setTransform(d, 0, 0, d, 0, 0); show(); };
  async function choose(name) {
    wanted = name; const got = fields[name] ||= await unpack(ALL[name].field); if (wanted !== name) return;
    H = ALL[name]; A = ABOUT[name]; field = got; [w, h, many] = H.grid; [wide, high] = H.size; [cold, hot] = H.heat; end = H.stages[H.stages.length - 1]; img = new ImageData(w, h); picture.width = w; picture.height = h;
    place = [A.place[0], A.place[1] - H.low[1]]; moment = A.start; stop(); c.style.aspectRatio = wide / high; c.setAttribute("aria-label", A.alt + " The arrow keys move the chosen place.");
    $("heaterror").textContent = `${A.text} ${H.errors ? `Against finite elements at 12 moments, the velocity is at worst ${H.errors.velocity}% off, the pressure ${H.errors.pressure}% and the temperature ${H.errors.temperature}%, in fast mode.` : `Against finite elements at 13 moments, the worst is ${H.worst}% off.`}${A.check || ""} The calculation took ${H.took < 100 ? `${H.took} s` : `${(H.took / 60).toFixed(0)} minutes`} on a processor.`; fit();
  }
  for (const box of document.querySelectorAll("input[name=heating]")) box.addEventListener("change", () => choose(box.value));
  new ResizeObserver(fit).observe(c); document.fonts.ready.then(fit); choose(document.querySelector("input[name=heating]:checked").value);
}
