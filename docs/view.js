// A small WebGL2 viewer for results of easypinn: a cut through a solid, a body, streamlines.
// No libraries. Every colour comes from numbers computed beforehand, see data/.
"use strict";

const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"];
const MISS = ["#1f4e9c", "#7fa6d6", "#f4f3f6", "#eba57c", "#b5401a"];

function rgb(hex) { return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)); }
function ramp(stops) {
  const out = new Uint8Array(256 * 4), c = stops.map(rgb);
  for (let i = 0; i < 256; i++) {
    const t = i / 255 * (c.length - 1), k = Math.min(c.length - 2, Math.floor(t)), f = t - k;
    for (let j = 0; j < 3; j++) out[4 * i + j] = c[k][j] + (c[k + 1][j] - c[k][j]) * f;
    out[4 * i + 3] = 255;
  }
  return out;
}

const SOLID_VS = `#version 300 es
in vec3 at; in vec3 normal; uniform mat4 eye; out vec3 p; out vec3 n;
void main() { p = at; n = normal; gl_Position = eye * vec4(at, 1.); }`;

// kind: 0 an outer face, 1 the cut, 2 the wall of a hole or of a body
const SOLID_FS = `#version 300 es
precision highp float; precision highp sampler3D;
in vec3 p; in vec3 n; out vec4 color;
uniform sampler3D net, fine, miss; uniform sampler2D colors;
uniform vec3 size, voxels, light, toEye; uniform vec4 plane, ball; uniform vec4 hole[3]; uniform int holes, kind, what, mode;
uniform vec2 full, off; uniform vec2 shown; uniform float lines;
void main() {
  if (kind != 1 && dot(plane.xyz, p) > plane.w) discard;
  if (kind != 2) for (int i = 0; i < holes; i++) if (distance(p.xz, hole[i].xy) < hole[i].z) discard;
  if (kind == 1 && ball.w > 0. && distance(p, ball.xyz) < ball.w) { color = vec4(.80, .79, .84, 1.); return; }
  vec3 q = (p / size * (voxels - 1.) + .5) / voxels;
  float a = mix(full.x, full.y, (texture(net, q)[what] * 16. + texture(fine, q)[what]) * 255. / 4095.), d = mix(off.x, off.y, texture(miss, q)[what]);
  float v = mode == 0 ? a : mode == 1 ? a - d : d;
  float t = clamp((v - shown.x) / (shown.y - shown.x), 0., 1.);
  vec3 c = texture(colors, vec2((t * 255. + .5) / 256., .5)).rgb;
  if (lines > 0. && mode < 2 && kind < 2) {
    float s = t * lines, w = fwidth(s), near = abs(fract(s + .5) - .5);
    c = mix(c, c * .72, (1. - smoothstep(w * .6, w * 1.5, near)) * step(.02, t) * step(t, .98) * step(w, .4));
  }
  vec3 m = normalize(n); if (dot(m, toEye) < 0.) m = -m;
  float shade = kind == 1 ? 1. : .70 + .32 * max(0., dot(m, light));
  color = vec4(c * shade, 1.);
}`;

const LINE_VS = `#version 300 es
in vec3 at; in vec3 next; in vec2 side; in vec2 val; uniform mat4 eye; uniform vec2 px; uniform float wide;
out float t; out float when; out float edge; out float deep;
void main() {
  vec4 a = eye * vec4(at, 1.), b = eye * vec4(next, 1.);
  vec2 d = (b.xy / b.w - a.xy / a.w) * px; d = length(d) > 1e-5 ? normalize(d) : vec2(1., 0.);
  gl_Position = a + vec4(vec2(-d.y, d.x) * side.x * wide / px * a.w, 0., 0.);
  t = val.x; when = val.y; edge = side.x; deep = a.w;
}`;
const LINE_FS = `#version 300 es
precision highp float; in float t; in float when; in float edge; in float deep; out vec4 color;
uniform sampler2D colors; uniform vec4 flat_; uniform float now, period; uniform vec2 depth;
void main() {
  float soft = 1. - smoothstep(.55, 1., abs(edge));
  if (flat_.a > 0.) { color = vec4(flat_.rgb, 1.) * flat_.a * soft; return; }
  vec3 c = texture(colors, vec2(.22 + .78 * min(1., t * 1.6), .5)).rgb;
  float age = fract((now - when) / period), glow = exp(-age * 7.);
  float far = mix(1., .5, clamp((deep - depth.x) / (depth.y - depth.x), 0., 1.));
  color = vec4(mix(c, vec3(1.), glow * .25), 1.) * soft * far * (.72 + .28 * glow);
}`;

const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = a => { const l = Math.hypot(...a); return a.map(x => x / l); };

// The numbers travel as PNG pictures: red, green and blue are three quantities, slices lie one below the other.
// "fine" holds the last 4 of 12 bits, so that contour lines come out smooth.
function unpack(png) {
  return new Promise((done, fail) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
      const x = c.getContext("2d", { willReadFrequently: true, colorSpace: "srgb" }); x.drawImage(img, 0, 0);
      done(new Uint8Array(x.getImageData(0, 0, img.width, img.height).data.buffer));
    };
    img.onerror = fail; img.src = "data:image/png;base64," + png;
  });
}
function numbers(text) {
  const raw = atob(text), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Uint16Array(bytes.buffer);
}

class View {
  constructor(canvas, look) {
    this.canvas = canvas; this.look = Object.assign({ turn: -58, tilt: 24, zoom: 1, shift: [0, 0], fov: 26 }, look);
    const gl = this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
    if (!gl) throw new Error("no WebGL2");
    this.home = { turn: this.look.turn, tilt: this.look.tilt };
    this.solid = this.program(SOLID_VS, SOLID_FS); this.line = this.program(LINE_VS, LINE_FS);
    this.viridis = this.flat(ramp(VIRIDIS)); this.missing = this.flat(ramp(MISS));
    this.axis = 1; this.cut = .5; this.what = 0; this.mode = 0; this.clock = 0; this.ready = false;
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("webglcontextlost", e => e.preventDefault());
    this.hands();
  }
  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [kind, code] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(kind); gl.shaderSource(s, code); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p); const u = {};
    for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name.replace("[0]", "")] = gl.getUniformLocation(p, name); }
    return { p, u };
  }
  flat(data) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    return t;
  }
  volume(data, [x, y, z]) {
    const gl = this.gl, t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D, t);
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.RGBA8, x, y, z, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_3D, k, gl.LINEAR);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, k, gl.CLAMP_TO_EDGE);
    return t;
  }
  mesh(prog, parts, index) {
    const gl = this.gl, v = gl.createVertexArray(); gl.bindVertexArray(v);
    for (const [name, size, data] of parts) {
      const at = gl.getAttribLocation(prog.p, name); if (at < 0) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, size, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(index), gl.STATIC_DRAW);
    gl.bindVertexArray(null); return { v, n: index.length };
  }

  async show(data) {
    const k = this.k = 1 / data.size[0]; // everything is drawn with length 1
    const [net, fine, miss] = await Promise.all([data.net, data.fine, data.miss].map(unpack));
    this.ready = false; this.what = 0;
    this.data = data; this.size = data.size.map(s => s * k);
    this.net = net; this.fine = fine; this.miss = miss;
    for (const t of this.volumes || []) this.gl.deleteTexture(t);
    this.volumes = [net, fine, miss].map(d => this.volume(d, data.voxels));
    this.ball = data.ball ? data.ball.map(s => s * k) : [0, 0, 0, 0];
    this.holes = (data.holes || []).map(h => [h[0] * k, h[1] * k, h[2] * k, 0]);
    this.faces = data.solid ? this.boxMesh() : null;
    this.body = data.ball ? this.ballMesh() : this.holes.length ? this.pipeMesh() : null;
    this.slices = [0, 1, 2].map(a => this.sliceMesh(a));
    this.frame = this.lineMesh(this.frameLines());
    this.streams = data.streams ? this.lineMesh(this.streamLines(data.streams)) : null;
    this.ready = true; this.draw();
  }
  quad(a, b, c, d, n) { return { at: [...a, ...b, ...c, ...d], normal: [...n, ...n, ...n, ...n] }; }
  boxMesh() {
    const [x, y, z] = this.size, at = [], normal = [], index = [];
    const add = (q) => { const s = at.length / 3; at.push(...q.at); normal.push(...q.normal); index.push(s, s + 1, s + 2, s, s + 2, s + 3); };
    add(this.quad([0, 0, 0], [x, 0, 0], [x, 0, z], [0, 0, z], [0, -1, 0])); add(this.quad([0, y, 0], [x, y, 0], [x, y, z], [0, y, z], [0, 1, 0]));
    add(this.quad([0, 0, 0], [0, y, 0], [0, y, z], [0, 0, z], [-1, 0, 0])); add(this.quad([x, 0, 0], [x, y, 0], [x, y, z], [x, 0, z], [1, 0, 0]));
    add(this.quad([0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, 0, -1])); add(this.quad([0, 0, z], [x, 0, z], [x, y, z], [0, y, z], [0, 0, 1]));
    return this.mesh(this.solid, [["at", 3, at], ["normal", 3, normal]], index);
  }
  sliceMesh(a) {
    const s = this.size, o = [0, 0, 0], u = [0, 0, 0], w = [0, 0, 0], n = [0, 0, 0]; const [b, c] = [0, 1, 2].filter(i => i !== a);
    u[b] = s[b]; w[c] = s[c]; n[a] = 1; const uw = [0, 1, 2].map(i => u[i] + w[i]);
    const q = this.quad(o, u, uw, w, n);
    return this.mesh(this.solid, [["at", 3, q.at], ["normal", 3, q.normal]], [0, 1, 2, 0, 2, 3]);
  }
  ballMesh() {
    const [cx, cy, cz, r] = this.ball, at = [], normal = [], index = [], N = 48, M = 96;
    for (let i = 0; i <= N; i++) for (let j = 0; j <= M; j++) {
      const a = i / N * Math.PI, b = j / M * 2 * Math.PI, n = [Math.sin(a) * Math.cos(b), Math.sin(a) * Math.sin(b), Math.cos(a)];
      normal.push(...n); at.push(cx + r * n[0], cy + r * n[1], cz + r * n[2]);
      if (i < N && j < M) { const s = i * (M + 1) + j; index.push(s, s + 1, s + M + 1, s + 1, s + M + 2, s + M + 1); }
    }
    return this.mesh(this.solid, [["at", 3, at], ["normal", 3, normal]], index);
  }
  pipeMesh() {
    const at = [], normal = [], index = [], M = 64, L = 24;
    for (const [x, z, r] of this.holes) {
      const first = at.length / 3;
      for (let i = 0; i <= L; i++) for (let j = 0; j <= M; j++) {
        const b = j / M * 2 * Math.PI, c = Math.cos(b), s = Math.sin(b); at.push(x + r * c, i / L * this.size[1], z + r * s); normal.push(c, 0, s);
        if (i < L && j < M) { const q = first + i * (M + 1) + j; index.push(q, q + 1, q + M + 1, q + 1, q + M + 2, q + M + 1); }
      }
    }
    return this.mesh(this.solid, [["at", 3, at], ["normal", 3, normal]], index);
  }
  frameLines() {
    const [x, y, z] = this.size, c = [[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, 0, z], [x, 0, z], [x, y, z], [0, y, z]];
    return [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]].map(e => e.map(i => [...c[i], 0, 0]));
  }
  streamLines({ count, length, values, time }) {
    const v = numbers(values), out = [];
    for (let i = 0; i < count; i++) {
      const path = [];
      for (let j = 0; j < length; j++) {
        const s = (i * length + j) * 5, q = [v[s] / 65535 * this.size[0], v[s + 1] / 65535 * this.size[1], v[s + 2] / 65535 * this.size[2], v[s + 3] / 65535, v[s + 4] / 65535 * time + (i * .618 % 1) * 1.6];
        const l = path[path.length - 1]; if (l && Math.hypot(q[0] - l[0], q[1] - l[1], q[2] - l[2]) < 1e-5) break; path.push(q);
      }
      if (path.length > 2) out.push(path);
    }
    return out;
  }
  lineMesh(paths) {
    const at = [], next = [], side = [], val = [], index = [];
    for (const path of paths) path.forEach((q, j) => {
      const s = at.length / 3, a = path[j + 1] || q, b = path[j + 1] ? q : path[j - 1], ahead = q.slice(0, 3).map((c, i) => c + a[i] - b[i]);
      for (const e of [-1, 1]) { at.push(q[0], q[1], q[2]); next.push(...ahead); side.push(e, 0); val.push(q[3], q[4]); }
      if (path[j + 1]) index.push(s, s + 1, s + 2, s + 1, s + 3, s + 2);
    });
    return this.mesh(this.line, [["at", 3, at], ["next", 3, next], ["side", 2, side], ["val", 2, val]], index);
  }

  camera() {
    const { turn, tilt, zoom, shift, fov } = this.look, w = this.canvas.width, h = this.canvas.height, a = turn * Math.PI / 180, b = tilt * Math.PI / 180;
    const dir = [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)], mid = this.size.map(s => s / 2), f = 1 / Math.tan(fov * Math.PI / 360);
    const right = unit(cross([0, 0, 1], dir)), up = cross(dir, right);
    // Far enough for all corners to fit.
    let away = 0; const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(i => this.size.map((s, k) => (i >> k & 1 ? 1 : -1) * s / 2));
    if (this.look.steady) away = this.look.steady * f * Math.max(1, h / w * (this.look.wide || 1.9)) ;
    else for (const c of corners) away = Math.max(away, dot(c, dir) + f * Math.max(Math.abs(dot(c, up)) / .92, Math.abs(dot(c, right)) * h / w / .96));
    away /= zoom; const eye = mid.map((m, i) => m + dir[i] * away);
    const see = new Float32Array([right[0], up[0], dir[0], 0, right[1], up[1], dir[1], 0, right[2], up[2], dir[2], 0, -dot(right, eye), -dot(up, eye), -dot(dir, eye), 1]);
    const near = away * .05, far = away * 4, lens = new Float32Array([f * h / w, 0, 0, 0, 0, f, 0, 0, -shift[0], -shift[1], (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
    return { m: mul(lens, see), dir, eye, right, up, f, away };
  }
  draw() {
    const gl = this.gl, c = this.canvas, dpr = Math.min(2, window.devicePixelRatio || 1), w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
    if (!w || !h || !this.ready) return; if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const cam = this.camera(), { p, u } = this.solid, a = this.axis, at = this.cut * this.size[a];
    // The half between the viewer and the cut is taken away.
    const s = this.look.whole ? 0 : Math.sign(cam.eye[a] - at) || 1, plane = [0, 0, 0, 1e9]; if (s) { plane[a] = s; plane[3] = s * at + 1e-4; }
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.useProgram(p); gl.uniformMatrix4fv(u.eye, false, cam.m);
    gl.uniform3fv(u.size, this.size); gl.uniform3fv(u.toEye, cam.dir); gl.uniform3fv(u.light, unit(cam.dir.map((d, i) => d * .7 + cam.up[i] * .6 - cam.right[i] * .35)));
    gl.uniform4fv(u.plane, plane); gl.uniform4fv(u.ball, this.ball); gl.uniform1i(u.holes, this.holes.length); if (this.holes.length) gl.uniform4fv(u.hole, this.holes.flat());
    gl.uniform1i(u.what, this.what); gl.uniform1i(u.mode, this.mode); gl.uniform1i(u.net, 0); gl.uniform1i(u.fine, 1); gl.uniform1i(u.miss, 2); gl.uniform1i(u.colors, 3);
    {
      const q = this.data.fields[this.what]; gl.uniform3fv(u.voxels, this.data.voxels); gl.uniform2fv(u.full, q.range); gl.uniform2fv(u.off, q.miss); gl.uniform2fv(u.shown, this.scale());
      this.volumes.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_3D, t); });
    }
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.mode === 2 ? this.missing : this.viridis); gl.uniform1f(u.lines, this.look.whole ? 0 : 12);
    const put = (m, kind) => { if (!m) return; gl.uniform1i(u.kind, kind); gl.bindVertexArray(m.v); gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_INT, 0); };
    put(this.faces, 0); put(this.body, 2);
    if (s) { this.slide(a, at); put(this.slices[a], 1); }
    const L = this.line; gl.useProgram(L.p); gl.uniformMatrix4fv(L.u.eye, false, cam.m); gl.uniform2f(L.u.px, w, h); gl.uniform1i(L.u.colors, 3);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    gl.uniform4fv(L.u.flat_, this.look.frame || [.13, .1, .23, .45]); gl.uniform1f(L.u.wide, 1.6 * dpr); gl.bindVertexArray(this.frame.v); gl.drawElements(gl.TRIANGLES, this.frame.n, gl.UNSIGNED_INT, 0);
    if (this.streams && this.look.whole) {
      gl.bindTexture(gl.TEXTURE_2D, this.viridis); gl.uniform4f(L.u.flat_, 0, 0, 0, 0); gl.uniform1f(L.u.wide, (this.look.thick || 2) * dpr); gl.uniform1f(L.u.now, this.clock); gl.uniform1f(L.u.period, 1.6);
      gl.uniform2f(L.u.depth, cam.away - .45, cam.away + .5); gl.bindVertexArray(this.streams.v); gl.drawElements(gl.TRIANGLES, this.streams.n, gl.UNSIGNED_INT, 0);
    }
    gl.depthMask(true); gl.bindVertexArray(null);
  }
  slide(a, at) { // moves the quad of the cut to its place
    const gl = this.gl, v = this.slices[a]; if (v.at === at) return; v.at = at;
    const s = this.size, [b, c] = [0, 1, 2].filter(i => i !== a), corner = (p, q) => { const o = [0, 0, 0]; o[a] = at; o[b] = p; o[c] = q; return o; };
    gl.bindVertexArray(v.v); const buffer = v.buffer || (v.buffer = gl.createBuffer()); gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([corner(0, 0), corner(s[b], 0), corner(s[b], s[c]), corner(0, s[c])].flat()), gl.DYNAMIC_DRAW);
    gl.vertexAttribPointer(gl.getAttribLocation(this.solid.p, "at"), 3, gl.FLOAT, false, 0, 0);
  }
  scale() { const f = this.data.fields[this.what]; return this.mode === 2 ? f.missShown : f.shown; }

  // Values at one place of the shape, in its own units.
  value(place) {
    const [nx, ny, nz] = this.data.voxels, f = this.data.fields[this.what], g = place.map((c, i) => Math.min(1, Math.max(0, c / this.size[i])) * (this.data.voxels[i] - 1));
    const read = d => {
      let sum = 0; const o = g.map((c, i) => Math.min(this.data.voxels[i] - 2, Math.floor(c)));
      for (let i = 0; i < 8; i++) { const e = [i & 1, i >> 1 & 1, i >> 2], w = e.reduce((s, b, k) => s * (b ? g[k] - o[k] : 1 - g[k] + o[k]), 1); sum += w * d[4 * (o[0] + e[0] + nx * (o[1] + e[1] + ny * (o[2] + e[2]))) + this.what]; }
      return sum / 255;
    };
    const mix = (r, t) => r[0] + (r[1] - r[0]) * t, net = mix(f.range, (read(this.net) * 16 + read(this.fine)) * 255 / 4095), miss = mix(f.miss, read(this.miss));
    return { net, check: net - miss, miss };
  }
  // Where a point of the screen meets the cut; null beside it and in the holes.
  pick(clientX, clientY) {
    if (!this.ready) return null; const r = this.canvas.getBoundingClientRect(), cam = this.camera(), x = (clientX - r.left) / r.width * 2 - 1 , y = 1 - (clientY - r.top) / r.height * 2;
    const X = (x - this.look.shift[0]) * r.width / r.height / cam.f, Y = (y - this.look.shift[1]) / cam.f, ray = cam.dir.map((d, i) => -d + X * cam.right[i] + Y * cam.up[i]);
    const a = this.axis, t = (this.cut * this.size[a] - cam.eye[a]) / ray[a]; if (!(t > 0)) return null;
    const p = cam.eye.map((e, i) => e + t * ray[i]);
    if (p.some((c, i) => c < -1e-6 || c > this.size[i] + 1e-6)) return null;
    if (this.ball[3] && Math.hypot(...p.map((c, i) => c - this.ball[i])) < this.ball[3]) return null;
    if (this.holes.some(h => Math.hypot(p[0] - h[0], p[2] - h[1]) < h[2])) return null;
    return p;
  }

  hands() {
    const c = this.canvas; let from = null;
    const turn = (dx, dy) => { this.look.turn -= dx; this.look.tilt = Math.max(-15, Math.min(80, this.look.tilt + dy)); this.draw(); if (this.onturn) this.onturn(); };
    c.style.touchAction = "pan-y"; c.tabIndex = 0;
    c.addEventListener("pointerdown", e => { from = [e.clientX, e.clientY]; try { c.setPointerCapture(e.pointerId); } catch (_) { } c.classList.add("held"); });
    c.addEventListener("pointermove", e => { if (!from) return; turn((e.clientX - from[0]) * .4, (e.clientY - from[1]) * .3); from = [e.clientX, e.clientY]; });
    for (const end of ["pointerup", "pointercancel"]) c.addEventListener(end, () => { from = null; c.classList.remove("held"); });
    c.addEventListener("keydown", e => { const k = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] }[e.key]; if (k) { e.preventDefault(); turn(...k); } });
  }
}
