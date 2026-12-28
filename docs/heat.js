// A steel plate heats up for an hour. The temperature at 31 moments is what the network found; between them it is interpolated.
"use strict";
{
  const H = window.EASYPINN.heat, $ = id => document.getElementById(id), c = $("heatplate"), g = $("heatgraph"), slider = $("heattime"), play = $("heatplay"), [w, h, many] = H.grid, [wide, high] = H.size;
  const [cold, hot] = H.heat, GOAL = 40, clock = t => t < 120 ? `${Math.round(t)} s` : `${Math.round(t / 60)} min`;
  $("heaterror").textContent = `Against finite elements at 13 moments, the worst is ${H.worst}% off.`;
  unpack(H.field).then(field => {
    const colors = ramp(VIRIDIS), picture = document.createElement("canvas"); picture.width = w; picture.height = h;
    const img = new ImageData(w, h), x = c.getContext("2d"), y = g.getContext("2d"), inside = (a, b) => Math.hypot(a - H.hole[0], b - H.hole[1]) < H.hole[2];
    let place = [1.2, .5], moment = 1800, s = 0, gw = 0, gh = 0, running = false, last = 0;
    // The moments are closer at the start: number k is at the hour times (k / 30) squared
    const between = t => { const k = Math.min(many - 1.001, Math.sqrt(t / H.seconds) * (many - 1)), i = Math.floor(k); return [i, k - i]; };
    const read = (a, b, t) => {
      const [m, f] = between(t), p = Math.max(0, Math.min(w - 1.001, a / wide * (w - 1))), q = Math.max(0, Math.min(h - 1.001, (1 - b / high) * (h - 1))), i = Math.floor(p), j = Math.floor(q), u = p - i, v = q - j;
      const at = n => { const o = 4 * ((n * h + j) * w + i); return (field[o] * (1 - u) + field[o + 4] * u) * (1 - v) + (field[o + 4 * w] * (1 - u) + field[o + 4 * w + 4] * u) * v; };
      const o = at(Math.max(0, m - 1)), l = at(m), r = at(m + 1), z = at(Math.min(many - 1, m + 2));  // a smooth curve through four moments
      return cold + Math.max(0, l + f / 2 * (r - o + f * (2 * o - 5 * l + 4 * r - z + f * (3 * (l - r) + z - o)))) / 255 * (hot - cold);
    };
    function plate() {
      const [m, f] = between(moment), one = 4 * m * w * h, two = one + 4 * w * h;
      for (let i = 0; i < 4 * w * h; i += 4) { const t = 4 * Math.round(field[one + i] * (1 - f) + field[two + i] * f); img.data[i] = colors[t]; img.data[i + 1] = colors[t + 1]; img.data[i + 2] = colors[t + 2]; img.data[i + 3] = 255; }
      picture.getContext("2d").putImageData(img, 0, 0); x.imageSmoothingQuality = "high"; x.drawImage(picture, 0, 0, s, s * high / wide);
      const k = s / wide; x.fillStyle = "#fff"; x.beginPath(); x.arc(H.hole[0] * k, (high - H.hole[1]) * k, H.hole[2] * k, 0, 7); x.fill();
      x.fillStyle = "#21122e"; x.font = "600 15px Barlow, sans-serif"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(`${hot} °C`, H.hole[0] * k, (high - H.hole[1]) * k);
      x.beginPath(); x.arc(place[0] * k, (high - place[1]) * k, 8, 0, 7); x.lineWidth = 5; x.strokeStyle = "#21122e"; x.stroke(); x.lineWidth = 2.5; x.strokeStyle = "#fff"; x.stroke();
    }
    function graph() {
      const L = 46, R = 14, T = 14, B = 34, X = t => L + t / H.seconds * (gw - L - R), Y = v => T + (hot - v) / (hot - cold) * (gh - T - B);
      y.clearRect(0, 0, gw, gh); y.font = "15px Barlow, sans-serif"; y.lineWidth = 1; y.textBaseline = "middle"; y.textAlign = "right";
      for (let v = cold; v <= hot; v += 20) { y.strokeStyle = "#d9d4e2"; y.beginPath(); y.moveTo(L, Y(v)); y.lineTo(gw - R, Y(v)); y.stroke(); y.fillStyle = "#61566e"; y.fillText(`${v}°`, L - 8, Y(v)); }
      y.textAlign = "center"; for (const m of [0, 15, 30, 45]) y.fillText(m, X(m * 60), gh - 14); y.textAlign = "right"; y.fillText("60 min", gw - R + 6, gh - 14);
      y.strokeStyle = "#46307e"; y.lineWidth = 3; y.lineJoin = "round"; y.beginPath(); for (let i = 0; i <= 150; i++) { const t = H.seconds * (i / 150) ** 2; y.lineTo(X(t), Y(read(...place, t))); } y.stroke();
      const now = read(...place, moment); y.lineWidth = 1.5; y.strokeStyle = "#21122e"; y.beginPath(); y.moveTo(X(moment), T); y.lineTo(X(moment), gh - B); y.stroke();
      y.fillStyle = "#fde725"; y.beginPath(); y.arc(X(moment), Y(now), 7, 0, 7); y.fill(); y.stroke();
    }
    function words() {
      const now = read(...place, moment); let when = null; for (let i = 0; i <= 1200 && when === null; i++) { const t = H.seconds * (i / 1200) ** 2; if (read(...place, t) >= GOAL) when = t; }
      $("heatnow").textContent = `${now.toFixed(0)} °C after ${clock(moment)}`;
      $("heatwhen").textContent = when === null ? `This place does not reach ${GOAL} °C within the hour.` : `This place reaches ${GOAL} °C after ${clock(when)}.`;
      slider.value = moment / 60; slider.setAttribute("aria-valuetext", clock(moment));
    }
    const show = () => { if (s) { plate(); graph(); words(); } };
    const stop = () => { running = false; play.textContent = "Play the hour"; };
    function tick(t) { if (!running) return; moment = Math.min(H.seconds, moment + (last ? Math.min(.05, (t - last) / 1000) : 0) * H.seconds / 9); last = t; show(); if (moment >= H.seconds) stop(); else requestAnimationFrame(tick); }
    play.addEventListener("click", () => { if (running) return stop(); running = true; last = 0; if (moment >= H.seconds) moment = 0; play.textContent = "Pause"; requestAnimationFrame(tick); });
    slider.addEventListener("input", () => { stop(); moment = slider.value * 60; show(); });
    const move = (a, b) => { a = Math.max(0, Math.min(wide, a)); b = Math.max(0, Math.min(high, b)); if (!inside(a, b)) { place = [a, b]; show(); } };
    c.addEventListener("click", e => { const r = c.getBoundingClientRect(); move((e.clientX - r.left) / r.width * wide, (1 - (e.clientY - r.top) / r.height) * high); });
    c.addEventListener("keydown", e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (d) { e.preventDefault(); move(place[0] + d[0] * wide / 40, place[1] + d[1] * wide / 40); } });
    const fit = () => { const d = Math.min(2, devicePixelRatio || 1); s = c.clientWidth; gw = g.clientWidth; gh = g.clientHeight; if (!s) return; c.width = s * d; c.height = s * high / wide * d; g.width = gw * d; g.height = gh * d; x.setTransform(d, 0, 0, d, 0, 0); y.setTransform(d, 0, 0, d, 0, 0); show(); };
    new ResizeObserver(fit).observe(c); document.fonts.ready.then(fit);
  });
}
