// Air in a closed box around a hot pipe. It moves only because warm air is lighter; the temperature and the velocity are those the network found.
"use strict";
{
  const W = window.EASYPINN.box, c = document.getElementById("warmbox"), tip = document.getElementById("warmtip"), n = W.grid, calm = matchMedia("(prefers-reduced-motion: reduce)");
  const e = W.errors; document.getElementById("warmerror").textContent = `Against the finite element solution the velocity is off by ${e.velocity}%, the pressure by ${e.pressure}% and the temperature by ${e.temperature}%.`;
  unpack(W.field).then(field => {
    const picture = document.createElement("canvas"); picture.width = picture.height = n;
    const colors = ramp(VIRIDIS), img = new ImageData(n, n), heat = v => W.store[0] + v / 255 * (W.store[1] - W.store[0]);
    for (let i = 0; i < n * n; i++) { const t = Math.max(0, Math.min(255, Math.round((heat(field[4 * i]) - W.heat[0]) / (W.heat[1] - W.heat[0]) * 255))); img.data.set(colors.subarray(4 * t, 4 * t + 4), 4 * i); }
    picture.getContext("2d").putImageData(img, 0, 0);
    // a and b run from 0 to 1, to the right and up
    const read = (a, b) => {
      const g = Math.max(0, Math.min(n - 1.001, a * (n - 1))), h = Math.max(0, Math.min(n - 1.001, (1 - b) * (n - 1))), i = Math.floor(g), j = Math.floor(h), f = g - i, k = h - j, o = 4 * (j * n + i);
      return [0, 1, 2].map(q => (field[o + q] * (1 - f) + field[o + 4 + q] * f) * (1 - k) + (field[o + 4 * n + q] * (1 - f) + field[o + 4 * n + 4 + q] * f) * k);
    };
    const speed = v => Math.abs(v - 127.5) < .8 ? 0 : v / 127.5 - 1, pipe = W.pipe.map(v => v / W.size), solid = (a, b) => Math.hypot(a - pipe[0], b - pipe[1]) < pipe[2];
    const x = c.getContext("2d"), LONG = 26, flies = Array.from({ length: 260 }, () => ({ at: [], age: 9 }));
    let s = 0, last = 0, seen = false, busy = false;
    function step(dt) {
      for (const f of flies) {
        const p = f.at[f.at.length - 1]; f.age += dt;
        if (!p || f.age > f.end || solid(...p) || Math.min(...p) < .008 || Math.max(...p) > .992) { const q = [Math.random(), Math.random()]; f.at = solid(...q) ? [] : [q]; f.age = 0; f.end = 3 + Math.random() * 4; continue; }
        const [, u, v] = read(...p); f.at.push([p[0] + speed(u) * dt * .42, p[1] + speed(v) * dt * .42]); if (f.at.length > LONG) f.at.shift();
      }
    }
    function draw() {
      x.imageSmoothingQuality = "high"; x.drawImage(picture, 0, 0, s, s); x.lineCap = "round"; x.lineWidth = Math.max(1.2, s / 420);
      for (const f of flies) for (let i = 1; i < f.at.length; i++) { x.strokeStyle = `rgba(255,255,255,${.6 * i / LONG})`; x.beginPath(); x.moveTo(f.at[i - 1][0] * s, (1 - f.at[i - 1][1]) * s); x.lineTo(f.at[i][0] * s, (1 - f.at[i][1]) * s); x.stroke(); }
      x.fillStyle = VIRIDIS[0]; x.beginPath(); x.arc(pipe[0] * s, (1 - pipe[1]) * s, pipe[2] * s, 0, 7); x.fill();
    }
    const go = () => { if (!busy) { busy = true; requestAnimationFrame(tick); } };
    function tick(t) { busy = false; if (!seen || document.hidden || calm.matches) { last = 0; return; } step(last ? Math.min(.05, (t - last) / 1000) : .016); last = t; draw(); go(); }
    for (let i = 0; i < 90; i++) step(.04);
    new ResizeObserver(() => { const d = Math.min(2, devicePixelRatio || 1); s = c.clientWidth; if (!s) return; c.width = c.height = s * d; x.setTransform(d, 0, 0, d, 0, 0); draw(); }).observe(c);
    new IntersectionObserver(([v]) => { seen = v.isIntersecting; if (seen) go(); }).observe(c); document.addEventListener("visibilitychange", go);
    const point = q => {
      const r = c.getBoundingClientRect(), a = (q.clientX - r.left) / s, b = 1 - (q.clientY - r.top) / s, [t, u, v] = read(a, b); tip.hidden = false;
      tip.innerHTML = solid(a, b) ? `<b>${W.heat[1]} °C</b><br>the pipe` : `<b>${heat(t).toFixed(1)} °C</b><br>${(Math.hypot(speed(u), speed(v)) * W.fast * 100).toFixed(1)} cm/s`;
      tip.style.left = Math.max(0, Math.min(s - tip.offsetWidth, q.clientX - r.left + 16)) + "px"; tip.style.top = Math.max(0, q.clientY - r.top - tip.offsetHeight - 12) + "px";
    };
    c.addEventListener("pointermove", point); c.addEventListener("click", point); c.addEventListener("pointerleave", () => { tip.hidden = true; });
  });
}
