// The first picture: a cold plate with the word easypinn in it, held hot. The temperature is the one the network found, the streaks follow the heat it gives.
"use strict";
{
  const W = window.EASYPINN.word, [L, R, B, T] = W.box, [nx, ny] = W.grid, $w = id => document.getElementById(id), calm = matchMedia("(prefers-reduced-motion: reduce)");
  const cloud = numbers(W.points), count = cloud.length / 2, px = i => L + cloud[2 * i] / 65535 * (R - L), py = i => B + cloud[2 * i + 1] / 65535 * (T - B);
  const trace = (loops, x, y) => { const p = new Path2D(); for (const l of loops) { l.forEach(([a, b], i) => i ? p.lineTo(x(a), y(b)) : p.moveTo(x(a), y(b))); p.closePath(); } return p; };
  $w("count").textContent = count.toLocaleString("en"); $w("rows").textContent = W.rows.join("\n");
  const e = W.errors; $w("worderror").textContent = `Against the finite element solution the network is off by ${e.temperature}%. Training took ${Math.round(W.seconds / 60)} minutes on three processor cores.`;

  unpack(W.field).then(field => {
    const picture = document.createElement("canvas"); picture.width = nx; picture.height = ny;
    const colors = ramp(VIRIDIS), img = new ImageData(nx, ny);
    for (let i = 0; i < nx * ny; i++) { const t = Math.max(0, Math.min(255, Math.round((field[4 * i] / 255 * (W.heat[1] - W.heat[0]) + W.heat[0] - 20) / 60 * 255))); img.data.set(colors.subarray(4 * t, 4 * t + 4), 4 * i); }
    picture.getContext("2d").putImageData(img, 0, 0);
    const read = (a, b) => {
      const g = Math.max(0, Math.min(nx - 1.001, (a - L) / (R - L) * (nx - 1))), h = Math.max(0, Math.min(ny - 1.001, (T - b) / (T - B) * (ny - 1))), i = Math.floor(g), j = Math.floor(h), f = g - i, k = h - j, o = 4 * (j * nx + i), out = [0, 0, 0];
      for (let c = 0; c < 3; c++) out[c] = ((field[o + c] * (1 - f) + field[o + 4 + c] * f) * (1 - k) + (field[o + 4 * nx + c] * (1 - f) + field[o + 4 * nx + 4 + c] * f) * k) / 255;
      return [W.heat[0] + out[0] * (W.heat[1] - W.heat[0]), -W.fast + out[1] * 2 * W.fast, -W.fast + out[2] * 2 * W.fast];
    };

    // ---- the large picture
    const c = $w("word"), x = c.getContext("2d"), tip = $w("wordtip"); let w, h, s, d, left, body, rings;
    const X = a => (a - left) * s, Y = b => (T - b) * s;
    let shown = calm.matches ? 1 : 0, goal = 1, wait = calm.matches ? 0 : 1.1, last = 0, seen = true, busy = false;
    const N = 520, LONG = 13, flies = Array.from({ length: N }, () => ({ at: [], age: Math.random() * 6 }));
    const born = (f, first) => { const i = Math.floor(Math.random() * W.letters), a = Math.random() * 6.3; f.at = [[px(i) + .03 * Math.cos(a), py(i) + .03 * Math.sin(a)]]; f.age = 0; if (first) f.age = Math.random() * 3; };
    const inside = document.createElement("canvas").getContext("2d");
    function size() {
      d = Math.min(2, devicePixelRatio || 1); w = c.clientWidth; h = c.clientHeight; if (!w) return; c.width = w * d; c.height = h * d;
      const wide = w < 760 ? 9.15 : R - L; s = w / wide; left = (L + R) / 2 - wide / 2; body = trace(W.solid, X, Y); rings = trace(W.holes, X, Y); draw();
    }
    function draw() {
      x.setTransform(d, 0, 0, d, 0, 0); x.fillStyle = VIRIDIS[0]; x.fillRect(0, 0, w, h);
      const front = shown * h * 1.02;
      if (shown < 1) { // the points of the file
        x.fillStyle = "#cfb6da"; const r = Math.max(.7, s * .0095);
        for (let i = W.outline; i < count; i++) { const v = Y(py(i)); if (v > front && v < h) x.fillRect(X(px(i)) - r, v - r, 2 * r, 2 * r); }
        x.fillStyle = VIRIDIS[8]; for (let i = 0; i < W.outline; i++) { const v = Y(py(i)); if (v > front && v < h) { x.beginPath(); x.arc(X(px(i)), v, Math.max(1, s * .017), 0, 7); x.fill(); } }
      }
      if (shown > 0) {
        x.save(); x.beginPath(); x.rect(0, 0, w, front); x.clip(); x.imageSmoothingQuality = "high";
        x.drawImage(picture, X(L), Y(T), (R - L) * s, (T - B) * s);
        x.lineCap = "round"; x.lineWidth = Math.max(1, s * .011);
        for (const f of flies) for (let i = 1; i < f.at.length; i++) { x.strokeStyle = `rgba(255,255,255,${.42 * i / LONG})`; x.beginPath(); x.moveTo(X(f.at[i - 1][0]), Y(f.at[i - 1][1])); x.lineTo(X(f.at[i][0]), Y(f.at[i][1])); x.stroke(); }
        x.fillStyle = VIRIDIS[0]; x.fill(body); x.fillStyle = VIRIDIS[8]; x.fill(rings); x.restore();
      }
    }
    const blocked = (a, b) => { inside.setTransform(1, 0, 0, 1, 0, 0); return inside.isPointInPath(body, X(a), Y(b)); };
    function step(dt) {
      for (const f of flies) {
        const p = f.at[f.at.length - 1]; f.age += dt; if (!p || f.age > 7 || p[1] < B || p[1] > T || p[0] < L || p[0] > R || read(...p)[0] < 21.5 || blocked(...p)) { born(f); if (blocked(...f.at[0])) f.at = []; continue; }
        const [, u, v] = read(...p); f.at.push([p[0] + u * dt * .8, p[1] + v * dt * .8]); if (f.at.length > LONG) f.at.shift();
      }
    }
    function tick(t) {
      busy = false; if (!seen || document.hidden) { last = 0; return; } const dt = last ? Math.min(.05, (t - last) / 1000) : .016; last = t;
      if (wait > 0) wait -= dt; else if (shown !== goal) shown = goal > shown ? Math.min(1, shown + dt / 1.7) : Math.max(0, shown - dt / 1.1);
      if (shown > 0 && !calm.matches) step(dt); draw(); if (!calm.matches && (shown > 0 || shown !== goal || wait > 0)) go();
    }
    const go = () => { if (!busy) { busy = true; requestAnimationFrame(tick); } };
    if (calm.matches) { size(); if (w) for (let i = 0; i < 70; i++) step(.05); } else for (const f of flies) f.age = 9;
    new ResizeObserver(size).observe(c); new IntersectionObserver(([v]) => { seen = v.isIntersecting; if (seen) go(); }).observe(c); document.addEventListener("visibilitychange", go); go();
    $w("swap").addEventListener("click", () => {
      goal = goal ? 0 : 1; wait = 0; tip.hidden = true; $w("swap").textContent = goal ? "Show the points" : "Show the result"; $w("swap").setAttribute("aria-pressed", String(!goal));
      if (calm.matches) { shown = goal; draw(); } else { last = 0; go(); }
    });
    const point = q => {
      const r = c.getBoundingClientRect(), a = (q.clientX - r.left) / s + left, b = T - (q.clientY - r.top) / s; if (shown < 1 || b < B) { tip.hidden = true; return; }
      const [heat] = read(a, b), solid = blocked(a, b); tip.hidden = false; tip.innerHTML = solid ? "<b>80 °C</b><br>edge of the letter" : `<b>${Math.max(20, Math.min(80, heat)).toFixed(0)} °C</b>`;
      tip.style.left = Math.min(w - tip.offsetWidth - 6, q.clientX - r.left + 16) + "px"; tip.style.top = Math.max(0, q.clientY - r.top - tip.offsetHeight - 12) + "px";
    };
    c.addEventListener("pointermove", point); c.addEventListener("click", point); c.addEventListener("pointerleave", () => { tip.hidden = true; });
    window.wordShow = v => { shown = goal = v; wait = 0; for (let i = 0; i < 70; i++) step(.05); draw(); };

    // ---- one letter in three states
    for (const k of document.querySelectorAll("[data-step]")) {
      const paint = () => {
        const q = k.getContext("2d"), w = k.clientWidth, h = k.clientHeight, d = Math.min(2, devicePixelRatio || 1); if (!w) return; k.width = w * d; k.height = h * d; q.scale(d, d);
        const s = h / 3.3, mid = 4.1, x = a => (a - mid) * s + w / 2, y = b => (1.4 - b) * s, n = +k.dataset.step, solid = trace(W.solid, x, y);
        q.fillStyle = "#fff"; q.fillRect(0, 0, w, h);
        if (n === 0) {
          for (let i = count - 1; i >= 0; i--) { const own = i < W.outline; q.fillStyle = own ? "#46307e" : "#a79db5"; q.beginPath(); q.arc(x(px(i)), y(py(i)), own ? 3.1 : 1.9, 0, 7); q.fill(); }
        } else if (n === 1) {
          q.fillStyle = "#f1edf5"; q.fill(solid); q.lineWidth = 4; q.strokeStyle = "#46307e"; q.stroke(solid); q.fillStyle = q.strokeStyle = "#21122e"; q.lineWidth = 2; q.font = "600 16px Barlow, sans-serif"; q.textAlign = "center";
          q.fillText("letters: 80 °C", w / 2, y(-.95)); q.beginPath(); q.moveTo(0, h - 5); q.lineTo(w, h - 5); q.lineWidth = 4; q.strokeStyle = "#46307e"; q.stroke(); q.fillText("edge: 20 °C", w / 2, h - 20);
        } else {
          q.imageSmoothingQuality = "high"; q.drawImage(picture, x(L), y(T), (R - L) * s, (T - B) * s); q.fillStyle = "#f1edf5"; q.fill(solid); q.fillStyle = VIRIDIS[8]; q.fill(trace(W.holes, x, y));
        }
      };
      new ResizeObserver(paint).observe(k); document.fonts?.ready.then(paint);
    }
  });
}
