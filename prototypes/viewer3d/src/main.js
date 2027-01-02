import * as THREE from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {EffectComposer} from "three/examples/jsm/postprocessing/EffectComposer.js";
import {RenderPass} from "three/examples/jsm/postprocessing/RenderPass.js";
import {UnrealBloomPass} from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import {OutputPass} from "three/examples/jsm/postprocessing/OutputPass.js";
import {ShaderPass} from "three/examples/jsm/postprocessing/ShaderPass.js";
import {createWorld, SUN} from "./world.js";
import {createUnit} from "./units.js";
import {loadAssets} from "./assets.js";
import {createMatch} from "./match.js";
import {createEffects} from "./effects.js";
import {createDirector} from "./director.js";
import {createSound} from "./sound.js";
import {words} from "./words.js";

const $ = id => document.getElementById(id), site = $("site") && JSON.parse($("site").textContent);
// A web site loads its matches. An offline page contains one.
const chosen = site && (site.matches.find(m => m.id === new URLSearchParams(location.search).get("match")) ?? site.matches[0]);
let ready = false;
for (const type of ["error", "unhandledrejection"]) addEventListener(type, () => {
  if (!ready) $("about").textContent = (words[document.documentElement.lang] ?? words.en).failed;
});
const data = site ? await (await fetch(chosen.file)).json() : JSON.parse($("match-data").textContent), W = words[data.lang] ?? words.en;
document.querySelectorAll("[data-w]").forEach(e => { e.textContent = W[e.dataset.w]; });
document.querySelectorAll("[data-t]").forEach(e => { e.title = W[e.dataset.t]; e.setAttribute("aria-label", W[e.dataset.t]); });
document.documentElement.lang = data.lang;
document.title = $("title").textContent = data.title;
$("about").textContent = data.intro;
for (const other of site?.matches ?? []) if (other !== chosen) {
  const link = Object.assign(document.createElement("a"), {href: `?match=${other.id}`, textContent: other.name});
  $("others").append($("others").hidden ? `${W.others} ` : ", ", link);
  $("others").hidden = false;
}
for (const frame of data.replay.frames) for (const o of Object.values(frame.observers)) {
  o.bits = Uint8Array.from(atob(o.vision), c => c.charCodeAt(0));
}

const TEAM = [new THREE.Color(0.10, 0.42, 1.0), new THREE.Color(1.0, 0.16, 0.07)], CSS = ["#4aa3ff", "#ff5a3c"];
const assets = await loadAssets(site?.assets, part => { $("load").style.width = `${part * 100}%`; });
const match = createMatch(data), names = data.names, touch = matchMedia("(pointer: coarse)").matches;
const END = match.last + 9;  // Let the last explosion burn before the result.
const label = u => `${W[u.type]} ${u.number}`;
const colored = u => `<b style="color:${CSS[u.team]}">${label(u)}</b>`;
const state = {time: 0, playing: false, speed: 1, camera: "director", view: "all", shots: "none", unit: null,
  vision: false, grid: false, tags: true, choices: true, slow: true, sound: false, quality: touch ? "medium" : "high"};

const renderer = new THREE.WebGLRenderer({canvas: $("scene"), antialias: false, powerPreference: "high-performance"});
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(42, 1, 0.05, 900);
scene.fog = new THREE.Fog(0x9fb0c0, 30, 420);
const world = createWorld(scene, data.replay, TEAM, assets);
match.setHeight(world.height);

const pmrem = new THREE.PMREMGenerator(renderer), room = new THREE.Scene(), home = world.sky.parent;
room.add(world.sky);
scene.environment = pmrem.fromScene(room, 0.02, 1, 900).texture;
scene.environmentIntensity = 1.25;
home.add(world.sky);
const sun = new THREE.DirectionalLight(0xffe0bd, 5.2);
sun.position.copy(SUN).multiplyScalar(40);
sun.castShadow = true;
Object.assign(sun.shadow.camera, {left: -19, right: 19, top: 17, bottom: -17, near: 5, far: 80});
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.018;
scene.add(sun, new THREE.HemisphereLight(0x9db9d8, 0x5a5040, 0.7));

const ringShape = new THREE.RingGeometry(0.955, 1, 64).rotateX(-Math.PI / 2);
for (const unit of match.units) {
  unit.model = createUnit(unit.type, unit.team, assets, world.uniforms.uNoise.value, TEAM[unit.team]);
  scene.add(unit.model.root);
  unit.ring = new THREE.Mesh(ringShape, new THREE.MeshBasicMaterial({color: TEAM[unit.team].clone().multiplyScalar(1.5), transparent: true, opacity: 0.75, depthWrite: false}));
  unit.ring.scale.setScalar(unit.model.ring);
  unit.ring.renderOrder = 3;
  scene.add(unit.ring);
  unit.tag = document.createElement("div");
  unit.tag.className = "tag";
  unit.tag.style.setProperty("--team", CSS[unit.team]);
  unit.tag.innerHTML = `<em></em><span>${label(unit)}</span><i><s></s></i>`;
  $("tags").append(unit.tag);
  [unit.choice, , unit.bar] = [unit.tag.querySelector("em"), 0, unit.tag.querySelector("s")];
  unit.bar.style.background = CSS[unit.team];
}
const effects = createEffects(scene, world, match, TEAM);
const director = createDirector(match, world, END), sound = createSound(match);

const target = new THREE.WebGLRenderTarget(1, 1, {type: THREE.HalfFloatType, samples: 4});
const composer = new EffectComposer(renderer, target), bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.2, 0.4, 1.4);
const grade = new ShaderPass({
  uniforms: {tDiffuse: {value: null}, uTime: {value: 0}, uPixel: {value: new THREE.Vector2()}, uBars: {value: 0}},
  vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
  fragmentShader: `varying vec2 vUv; uniform sampler2D tDiffuse; uniform float uTime, uBars; uniform vec2 uPixel;
    void main() {
      vec2 d = vUv - 0.5; float edge = dot(d, d);
      vec3 c = texture2D(tDiffuse, vUv).rgb;
      c.r = texture2D(tDiffuse, vUv + d * edge * 0.006).r; c.b = texture2D(tDiffuse, vUv - d * edge * 0.006).b;
      vec3 blur = (texture2D(tDiffuse, vUv + vec2(uPixel.x, 0.0)).rgb + texture2D(tDiffuse, vUv - vec2(uPixel.x, 0.0)).rgb
                 + texture2D(tDiffuse, vUv + vec2(0.0, uPixel.y)).rgb + texture2D(tDiffuse, vUv - vec2(0.0, uPixel.y)).rgb) * 0.25;
      c += clamp(c - blur, -0.08, 0.08) * 0.55;
      float l = dot(c, vec3(0.299, 0.587, 0.114));
      c = mix(vec3(l), c, 1.1);
      c += mix(vec3(-0.012, 0.004, 0.022), vec3(0.024, 0.006, -0.02), smoothstep(0.15, 0.75, l));
      c = mix(c, c * c * (3.0 - 2.0 * c), 0.22);
      c *= 1.0 - edge * 0.5;
      c += (fract(sin(dot(gl_FragCoord.xy + fract(uTime) * 91.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) * 0.018;
      gl_FragColor = vec4(c, 1.0);
    }`,
});
composer.addPass(new RenderPass(scene, camera));
composer.addPass(bloom);
composer.addPass(new OutputPass());
composer.addPass(grade);

const controls = new OrbitControls(camera, renderer.domElement);
Object.assign(controls, {enableDamping: true, dampingFactor: 0.07, maxPolarAngle: 1.5, minDistance: 0.5, maxDistance: 60});
let width = 0, box = 0;
const SCALE = {low: 0.7, medium: 1, high: 1.5, ultra: 2};
let lens = 0;
function resize() {
  width = innerWidth; box = innerHeight;
  const ratio = Math.min(devicePixelRatio * (state.quality === "ultra" ? 1.25 : 1), SCALE[state.quality]);
  renderer.setPixelRatio(ratio);
  renderer.setSize(width, box, false);
  composer.setPixelRatio(ratio);
  composer.setSize(width, box);
  grade.uniforms.uPixel.value.set(1 / (width * ratio), 1 / (box * ratio));
  camera.aspect = width / box;
  lens = 0;
  drawTimeline();
}
function setQuality(value) {
  state.quality = value;
  $("quality").value = value;
  const size = {low: 1024, medium: 2048, high: 4096, ultra: 4096}[value];
  sun.shadow.mapSize.set(size, size);
  sun.shadow.map?.dispose();
  sun.shadow.map = null;
  const samples = value === "low" ? 0 : 4;
  for (const t of [composer.renderTarget1, composer.renderTarget2]) if (t.samples !== samples) { t.samples = samples; t.dispose(); }
  bloom.enabled = value !== "low";
  resize();
}

// Fields of view, one team or one unit.
let shaded = "";
function updateVision(tick) {
  const single = state.camera === "chase" ? null : state.unit, side = state.view === "all" ? -1 : Number(state.view), key = [tick, side, single?.id, state.vision].join();
  if (key === shaded) return;
  shaded = key;
  const pixels = world.vision.image.data, observers = data.replay.frames[tick].observers;
  pixels.fill(0);
  const seen = new Set();
  for (const unit of match.units) {
    const report = observers[unit.id];
    if (!report || unit.health[tick] <= 0) continue;
    const mine = side < 0 || unit.team === side;
    if (mine) report.current.forEach(id => seen.add(id));
    const show = single ? unit === single : state.vision && mine;
    for (let i = 0; i < pixels.length / 4; i++) if (report.bits[i >> 3] >> (i & 7) & 1) {
      if (show) pixels[i * 4 + unit.team] = 255;
      if (mine) pixels[i * 4 + 3] = 1;
    }
  }
  for (let i = 0; i < pixels.length; i += 4) { pixels[i + 2] = side >= 0 && !pixels[i + 3] ? 255 : 0; }
  world.vision.needsUpdate = true;
  for (const unit of match.units) unit.hidden = side >= 0 && unit.team !== side && !seen.has(unit.id) && unit.health[tick] > 0;
}

// Names behind a hill stay hidden.
function clearView(at, up) {
  const eye = camera.position;
  for (let i = 1; i < 26; i++) { const k = i / 26, y = eye.y + (at.y + up - eye.y) * k; if (y < 3.2 && world.height(eye.x + (at.x - eye.x) * k, eye.z + (at.z - eye.z) * k) > y + 0.03) return false; }
  return true;
}
const point = new THREE.Vector3(), other = new THREE.Vector3(), tilt = new THREE.Quaternion(), yaw = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
function updateUnits(time, clock) {
  const tick = Math.min(match.last, Math.floor(time + 1e-6));
  for (const unit of match.units) {
    const {model} = unit, {root} = model, dead = time - unit.fall, h = match.heading(unit, time);
    match.position(unit, time, root.position);
    yaw.setFromAxisAngle(UP, -h);
    root.visible = !unit.hidden && !(unit.type === "drone" && dead > 1.5 && root.position.y < 0) && !(unit.type === "ship" && dead > 14);
    if (unit.type === "tank") {
      const {x, z} = root.position, e = 0.16;
      other.set(world.height(x - e, z) - world.height(x + e, z), 2 * e, world.height(x, z - e) - world.height(x, z + e)).normalize();
      root.quaternion.copy(tilt.setFromUnitVectors(UP, other)).multiply(yaw);
    } else if (unit.type === "ship") {
      const sink = Math.min(1, Math.max(0, dead / 14));
      root.position.y += Math.sin(clock * 1.1 + unit.number * 2) * 0.012;
      root.quaternion.copy(yaw).multiply(tilt.setFromEuler(new THREE.Euler(Math.sin(clock * 0.8 + unit.number) * 0.018 + sink * 0.55, 0, Math.sin(clock + unit.number * 3) * 0.025 + sink * 0.7)));
      
    } else {
      const before = match.position(unit, time - 0.25, other), ahead = match.position(unit, time + 0.25, point);
      const vx = ahead.x - before.x, vz = ahead.z - before.z, forward = vx * Math.sin(h) - vz * Math.cos(h), aside = vx * Math.cos(h) + vz * Math.sin(h);
      if (dead <= 0) root.position.y += Math.sin(clock * 2.1 + unit.number * 1.9 + unit.team) * 0.02;
      const fall = Math.max(0, Math.min(dead, 1.8));
      root.quaternion.copy(yaw).multiply(tilt.setFromEuler(new THREE.Euler(-forward * 0.3 + fall * 1.1, fall * 3.4, -aside * 0.3 + fall * 0.8)));
      model.rotors.forEach((r, i) => { r.rotation.y = dead > 0 ? i : clock * 61 * (i % 3 ? 1 : -1); });
    }
    model.turret.rotation.y = -match.aim(unit, time);
    if (model.gun) {
      let recoil = 0;
      for (const s of unit.shots) { const t = time - s.time + (unit.type === "tank" ? 0.32 : 0.7); if (t > 0 && t < 1.2) recoil = Math.max(recoil, Math.min(1, t * 14) * (1 - t / 1.2) ** 2); }
      model.gun.position.z = model.rest.z + recoil * 0.05;
      unit.kick = recoil;
    }
    model.setWreck(dead > 0 ? 1 : 0);
    unit.ring.visible = root.visible && dead <= 0 && state.unit === unit;
    if (unit.ring.visible) {
      unit.ring.position.copy(root.position);
      unit.ring.position.y = unit.type === "ship" ? 0.03 : Math.max(world.height(root.position.x, root.position.z), 0.01) + 0.035;
      unit.ring.material.opacity = state.unit === unit ? 1 : 0.55;
      unit.ring.scale.setScalar(unit.model.ring * (state.unit === unit ? 1.15 + 0.05 * Math.sin(clock * 5) : 1));
    }
    point.copy(root.position);
    point.y += model.tag;
    point.project(camera);
    const show = state.tags && root.visible && dead <= 0 && point.z < 1 && Math.abs(point.x) < 1.05 && Math.abs(point.y) < 1.05 && (state.unit === unit || clearView(root.position, model.tag));
    unit.screen = point.z < 1 && root.visible && dead <= 0 ? [(point.x + 1) / 2 * width, (1 - point.y) / 2 * box] : null;
    unit.tag.style.display = show ? "" : "none";
    if (show) {
      const far = camera.position.distanceTo(root.position);
      unit.tag.style.transform = `translate(${unit.screen[0].toFixed(1)}px,${unit.screen[1].toFixed(1)}px) translate(-50%,-100%) scale(${Math.min(1.05, Math.max(0.6, 7 / far)).toFixed(2)})`;
      unit.tag.classList.toggle("far", far > 9);
      const health = match.health(unit, time) / unit.max;
      if (unit.shown !== health) { unit.shown = health; unit.bar.style.width = `${health * 100}%`; }
      const choice = state.choices ? data.choices?.[tick]?.[unit.id] ?? "" : "";
      if (unit.said !== choice) { unit.said = choice; unit.choice.textContent = choice; }
    }
  }
}

// Floating damage numbers.
const damages = match.shots.map(shot => {
  const e = document.createElement("div");
  e.className = "damage";
  e.textContent = `−${shot.damage}`;
  e.style.display = "none";
  $("tags").append(e);
  return e;
});
function updateDamage(time) {
  match.shots.forEach((shot, i) => {
    const age = (time - shot.time) / 3, e = damages[i], show = age >= 0 && age < 1 && state.tags && !shot.to.hidden && camera.position.distanceTo(shot.goal) < 9;
    if (!show) { if (e.style.display !== "none") e.style.display = "none"; return; }
    point.copy(shot.goal);
    point.y += 0.35 + age * 0.55;
    point.project(camera);
    e.style.display = point.z < 1 ? "" : "none";
    e.style.opacity = Math.min(1, 2.4 * (1 - age));
    e.style.transform = `translate(${(point.x + 1) / 2 * width}px,${(1 - point.y) / 2 * box}px) translate(-50%,-50%) scale(${1 + Math.max(0, 0.25 - age) * 2})`;
  });
}

// Header, combat feed and battle log.
const story = [...match.shots.map(shot => ({tick: shot.time, shot})), ...match.deaths.map(({unit, time}) => ({tick: time + 0.01, dead: unit}))].sort((a, b) => a.tick - b.tick || (a.dead ? 1 : -1));
const clockText = tick => { const s = Math.floor(tick / 2); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
names.forEach((name, i) => { $(`name${i}`).textContent = name; });
const ICON = {tank: "M2 13h20l-2 5H4zM6 8h9v4H6zM15 9h8v1.6h-8z", ship: "M1 14h22l-4 6H5zM8 8h7v5H8zM11 3h1.5v5H11z", drone: "M9 10h6v4H9zM2 6h7v1.6H2zM15 6h7v1.6h-7zM2 16h7v1.6H2zM15 16h7v1.6h-7zM5 7l5 4-1 1-5-4zM19 7l-5 4 1 1 5-4zM5 17l5-4-1-1-5 4zM19 17l-5-4 1-1 5 4z"};
// Large teams get smaller icons, on several rows.
document.body.classList.toggle("many", match.units.length > 16);
for (const unit of match.units) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  e.setAttribute("viewBox", "0 0 24 24");
  e.innerHTML = `<title>${label(unit)}</title><path d="${ICON[unit.type]}"/>`;
  e.style.fill = CSS[unit.team];
  e.onclick = () => select(unit);
  $(`army${unit.team}`).append(e);
  unit.icon = e;
}
$("log-list").innerHTML = story.map((s, i) => `<button data-i="${i}" class="${s.dead ? "kill" : ""}"><time>${clockText(s.tick)}</time><span>${s.dead
  ? `✕ ${colored(s.dead)} ${W.destroyed}` : `${colored(s.shot.from)} → ${colored(s.shot.to)} <i>−${s.shot.damage}</i>`}</span></button>`).join("");
$("log-list").onclick = event => {
  const button = event.target.closest("button");
  if (button) { const s = story[button.dataset.i]; seek(Math.max(0, s.tick - 1.6)); }
};
let told = -1, lastTick = -1, frameCount = 0;
function updateText(time) {
  const tick = Math.min(match.last, Math.floor(time + 1e-6));
  if (tick !== lastTick) {
    lastTick = tick;
    const frame = data.replay.frames[tick];
    data.replay.teams.forEach((id, i) => { $(`score${i}`).textContent = Math.round(50 + 50 * frame.scores[id]) + " %"; });
    $("balance").style.width = `${50 + 50 * frame.scores[data.replay.teams[0]]}%`;
    for (const u of match.units) u.icon.classList.toggle("lost", u.health[tick] <= 0);
    if (state.unit) describe(tick);
  }
  $("clock").textContent = `${clockText(Math.min(time, match.last))} / ${clockText(match.last)}`;
  let upto = -1;
  while (upto + 1 < story.length && story[upto + 1].tick <= time) upto++;
  if (upto !== told) {
    told = upto;
    const buttons = $("log-list").children;
    for (let i = 0; i < buttons.length; i++) buttons[i].classList.toggle("past", i <= upto);
    if (upto >= 0 && $("log").open) $("log-list").scrollTop = buttons[upto].offsetTop - $("log-list").clientHeight / 2;
    $("feed").innerHTML = story.slice(0, upto + 1).filter(s => s.tick > time - 9 && (s.dead || s.shot.from.type !== "drone")).slice(-4).map(s =>
      `<p class="${s.dead ? "kill" : ""}">${s.dead ? `✕ ${colored(s.dead)} ${W.destroyed}` : `${colored(s.shot.from)} ${W.hits} ${colored(s.shot.to)} <i>−${s.shot.damage}</i>`}</p>`).join("");
  }
  const over = time >= END - 3, result = data.replay.frames.at(-1).outcome;
  $("end").classList.toggle("open", over);
  if (over && !$("end").dataset.ready) {
    $("end").dataset.ready = 1;
    const winner = data.replay.teams.indexOf(result?.winner);
    const left = i => match.units.filter(u => u.team === i && u.death === Infinity).length;
    $("end-title").textContent = winner < 0 ? W.draw : `${W.victory} ${names[winner]}`;
    $("end-title").style.color = winner < 0 ? "" : CSS[winner];
    $("end-text").textContent = `${W.left} ${names[0]} ${left(0)}/${match.units.filter(u => u.team === 0).length} · ${names[1]} ${left(1)}/${match.units.filter(u => u.team === 1).length}`;
  }
}
function describe(tick) {
  const u = state.unit, seen = data.replay.frames[tick].observers[u.id]?.current ?? [], alive = u.health[tick] > 0;
  $("card").style.setProperty("--team", CSS[u.team]);
  $("card-name").textContent = `${label(u)} · ${names[u.team]}`;
  $("card-text").innerHTML = !alive ? W.gone : `${u.health[tick]} / ${u.max} ${W.health}<br>${seen.length ? `${W.sees} ${seen.map(id => colored(match.byId.get(id))).join(", ")}` : W.blind}`;
}
function select(unit) {
  state.unit = unit && unit !== state.unit ? unit : null;
  $("card").classList.toggle("open", Boolean(state.unit));
  if (state.unit) describe(Math.min(match.last, Math.floor(state.time)));
  if (!state.unit && state.camera === "chase") setCamera("free");
}

// Timeline with every shot and every loss.
function drawTimeline() {
  const canvas = $("marks"), ratio = Math.min(2, devicePixelRatio), w = canvas.clientWidth, h = canvas.clientHeight, c = canvas.getContext("2d");
  if (!w) return;
  canvas.width = w * ratio; canvas.height = h * ratio;
  c.scale(ratio, ratio);
  for (const {tick, from} of match.shots) {
    c.fillStyle = CSS[from.team]; c.globalAlpha = 0.75;
    const x = tick / END * w, size = from.type === "drone" ? 4 : 8;
    c.fillRect(x - 0.75, from.team ? h / 2 + 2 : h / 2 - 2 - size, 1.5, size);
  }
  c.globalAlpha = 1; c.lineWidth = 2;
  for (const {tick, unit} of match.deaths) {
    const x = tick / END * w, y = unit.team ? h - 4 : 4;
    c.strokeStyle = CSS[unit.team];
    c.beginPath(); c.moveTo(x - 3, y - 3); c.lineTo(x + 3, y + 3); c.moveTo(x + 3, y - 3); c.lineTo(x - 3, y + 3); c.stroke();
  }
}
let jumped = true;
function seek(time) { state.time = Math.min(END, Math.max(0, time)); jumped = true; }
function play(on) {
  if (on && state.time >= END) seek(0);
  state.playing = on;
  $("play").classList.toggle("on", on);
  $("intro").classList.remove("open");
}
function setCamera(mode) {
  if (mode === "chase" && !state.unit) state.unit = null, select(match.units.find(u => u.team === data.trained && u.fall > state.time) ?? match.units[0]);
  state.camera = mode;
  $("camera").value = mode;
  jumped = true;
}
const jump = way => {
  const ticks = [...new Set(match.shots.map(s => s.time))], t = state.time + 1.6;
  const next = way > 0 ? ticks.find(k => k > t + 0.05) : ticks.findLast(k => k < t - 0.6);
  if (next !== undefined) seek(next - 1.6);
};
$("play").onclick = () => play(!state.playing);
$("start").onclick = () => play(true);
$("again").onclick = () => { seek(0); play(true); };
$("next").onclick = () => jump(1);
$("back").onclick = () => jump(-1);
$("seek").max = END;
$("seek").oninput = event => seek(Number(event.target.value));
$("speed").onchange = event => { state.speed = Number(event.target.value); };
$("shots").value = state.shots;
$("camera").onchange = event => setCamera(event.target.value);
$("view").append(...names.map((name, i) => new Option(`${W.seenBy} ${name}`, i)));
$("view").onchange = event => { state.view = event.target.value; };
$("shots").onchange = event => { state.shots = event.target.value; };
$("quality").onchange = event => setQuality(event.target.value);
$("card-close").onclick = () => select(null);
$("card-follow").onclick = () => setCamera("chase");
for (const key of ["vision", "grid", "tags", "choices", "slow", "sound"]) {
  const input = $(key === "tags" ? "tags-on" : key);
  input.checked = state[key];
  input.onchange = event => { state[key] = event.target.checked; if (key === "sound") sound.enable(state.sound); };
}
if (!data.choices) $("choices").parentElement.remove();
$("choices-note").hidden = !data.choices;
// Keys that move the free camera: right, up, forward, turn. They are places on the keyboard, not
// letters, so the same fingers work on QWERTY (WASD, Q and E) and AZERTY (ZQSD, A and E).
const MOVES = {KeyW: [0, 0, 1, 0], KeyS: [0, 0, -1, 0], KeyA: [-1, 0, 0, 0], KeyD: [1, 0, 0, 0],
  KeyQ: [0, 0, 0, -1], KeyE: [0, 0, 0, 1], KeyR: [0, 1, 0, 0], KeyF: [0, -1, 0, 0]};
const held = new Set();
function freeCamera() { if (state.camera !== "free") { state.camera = "free"; $("camera").value = "free"; } }
addEventListener("keydown", event => {
  if (!MOVES[event.code] || event.ctrlKey || event.metaKey || event.altKey) return;
  event.preventDefault();  // A focused menu would otherwise jump to an option.
  held.add(event.code);
  freeCamera();
});
addEventListener("keyup", event => {
  held.delete(event.code);
  if (event.key === "Meta") held.clear();  // macOS does not report keys released during a shortcut.
});
addEventListener("blur", () => held.clear());
let sprint = false;
for (const type of ["keydown", "keyup"]) addEventListener(type, event => { sprint = event.shiftKey; });
addEventListener("keydown", event => {
  if (event.target.matches("select, input:not([type=range])")) return;
  const act = {" ": () => play(!state.playing), ArrowRight: () => seek(state.time + 1), ArrowLeft: () => seek(state.time - 1),
    n: () => jump(1), p: () => jump(-1), v: () => $("vision").click(), h: () => document.body.classList.toggle("clean")}[event.key];
  if (act) { event.preventDefault(); act(); }
});
let awake = performance.now();
for (const type of ["pointermove", "pointerdown", "keydown", "input"]) addEventListener(type, () => { awake = performance.now(); });
let press = null;
renderer.domElement.addEventListener("pointerdown", e => { press = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener("pointermove", e => {
  if (press && e.buttons && Math.hypot(e.clientX - press[0], e.clientY - press[1]) > 6) freeCamera();
});
renderer.domElement.addEventListener("wheel", freeCamera, {passive: true});
renderer.domElement.addEventListener("pointerup", e => {
  if (press && Math.hypot(e.clientX - press[0], e.clientY - press[1]) < 6) {
    let best = null, reach = touch ? 48 : 38;
    for (const u of match.units) if (u.screen) {
      const d = Math.hypot(u.screen[0] - e.clientX, u.screen[1] + 14 - e.clientY);
      if (d < reach) { reach = d; best = u; }
    }
    if (best || state.unit) select(best);
  }
  press = null;
});
addEventListener("resize", resize);

// At most three short slow motions: the first loss, the last one and the largest double loss.
const slow = [];
for (const d of [match.deaths.at(-1), match.deaths[0], match.deaths.find((d, i) => match.deaths[i + 1]?.tick === d.tick && d.tick)]) {
  if (d && slow.length < 3 && slow.every(t => Math.abs(t - d.time) > 14)) slow.push(d.time);
}
const pace = time => state.slow && slow.some(t => time > t - 0.3 && time < t + 0.7) ? 0.35 : 1;

let previous = performance.now(), slowFrames = 0, rate = 1;
const goalTarget = new THREE.Vector3(), goalAt = new THREE.Vector3();
const speed = new THREE.Vector3(), wish = new THREE.Vector3(), EDGE = data.replay.size / 2 + 12;
let turn = 0;
// Move the camera and the point it looks at together, faster from high above. Turn on the spot.
function travel(dt) {
  wish.set(0, 0, 0);
  for (const code of held) wish.add(point.fromArray(MOVES[code]));
  const far = camera.position.distanceTo(controls.target), angle = Math.atan2(controls.target.x - camera.position.x, camera.position.z - controls.target.z);
  wish.normalize().multiplyScalar((sprint ? 2.5 : 1) * Math.min(24, 1.5 + far * 0.9));
  speed.lerp(wish, 1 - Math.exp(-dt * 9));
  let spin = 0;
  for (const code of held) spin += MOVES[code][3];
  turn += (spin * (sprint ? 2.2 : 1.1) - turn) * (1 - Math.exp(-dt * 9));
  if (Math.abs(turn) > 0.002) controls.target.sub(camera.position).applyAxisAngle(UP, -turn * dt).add(camera.position);
  if (speed.length() < 0.01) return;
  const at = camera.position, sin = Math.sin(angle), cos = Math.cos(angle), bound = v => Math.min(EDGE, Math.max(-EDGE, v));
  point.set(bound(at.x + (speed.x * cos + speed.z * sin) * dt), Math.min(40, Math.max(0.1, at.y + speed.y * dt)), bound(at.z + (speed.x * sin - speed.z * cos) * dt)).sub(at);
  at.add(point);
  controls.target.add(point);
}
function moveCamera(dt, clock) {
  if (state.camera !== "free") { speed.set(0, 0, 0); turn = 0; }
  if (state.camera === "free") { controls.enabled = true; if (jumped) jumped = false; travel(dt); controls.update(); camera.position.y = Math.max(camera.position.y, world.height(camera.position.x, camera.position.z) + 0.1, 0.08); return; }
  const u = state.unit;
  if (state.camera === "chase" && u) {
    const h = match.heading(u, state.time) + match.aim(u, state.time) * 0.6, back = {tank: 1.05, ship: 1.7, drone: 0.75}[u.type];
    match.position(u, state.time, goalTarget);
    goalAt.set(goalTarget.x - Math.sin(h) * back, goalTarget.y + {tank: 0.36, ship: 0.55, drone: 0.2}[u.type], goalTarget.z + Math.cos(h) * back);
    goalTarget.add(point.set(Math.sin(h) * 1.4, 0.12, -Math.cos(h) * 1.4));
  } else if (director.frame(state.time, clock, goalAt, goalTarget, camera.aspect)) jumped = true;
  goalAt.y = Math.max(goalAt.y, world.height(goalAt.x, goalAt.z) + 0.16, 0.14);
  const k = jumped ? 1 : 1 - Math.exp(-dt * 2.6);
  camera.position.lerp(goalAt, k);
  controls.target.lerp(goalTarget, jumped ? 1 : 1 - Math.exp(-dt * 3.4));
  camera.lookAt(controls.target);
  jumped = false;
}
function render(clock, dt) {
  const time = state.time, tick = Math.min(match.last, Math.floor(time + 1e-6));
  world.uniforms.uTime.value = clock;
  world.uniforms.uTick.value = time;
  world.uniforms.uGrid.value = state.grid ? 1 : 0;
  moveCamera(dt, clock);
  const carrier = state.camera === "director" ? director.carrier() : null, fov = (camera.aspect < 1 ? 58 : 42) + (carrier ? 12 : 0);
  if (lens !== fov) { lens = camera.fov = fov; camera.updateProjectionMatrix(); }
  const flying = state.camera === "director" && director.flying();
  $("onboard").hidden = !carrier && !flying;
  if (carrier) $("onboard-name").innerHTML = `${W.onboard} ${colored(carrier)}`;
  else if (flying) $("onboard-name").textContent = W.flying;
  let shake = 0;
  for (const d of match.deaths) { const a = time - d.time; if (a > 0 && a < 2) shake += (1 - a / 2) ** 3 * 0.9 / Math.max(3, camera.position.distanceTo(match.position(d.unit, d.time, point))); }
  camera.updateMatrixWorld();
  world.uniforms.uFocus.value.copy(controls.target);
  world.plants.update(camera.position, {low: 0, medium: 5, high: 9, ultra: 14}[state.quality]);
  updateVision(tick);
  updateUnits(time, clock);
  updateDamage(time);
  effects.update(time, state.shots);
  updateText(time);
  $("seek").value = time;
  $("done").style.width = `${time / END * 100}%`;
  if (shake > 0.002) { const s = Math.min(shake, 0.12) * 0.22; camera.rotation.x += Math.sin(clock * 71) * s; camera.rotation.y += Math.sin(clock * 57 + 1) * s; camera.updateMatrixWorld(); }
  grade.uniforms.uTime.value = clock;
  composer.render();
}
function loop(now) {
  requestAnimationFrame(loop);
  const real = (now - previous) / 1000, dt = Math.min(0.1, real);
  previous = now;
  if (state.playing) {
    rate += (pace(state.time) - rate) * Math.min(1, dt * 9);
    const before = state.time;
    state.time = Math.min(END, state.time + dt * 2 * state.speed * rate);
    sound.play(before, state.time, camera.position);
    if (state.time >= END) play(false);
    // Lower the quality when the machine cannot follow.
    slowFrames = real > 0.045 ? slowFrames + 1 : Math.max(0, slowFrames - 2);
    if (slowFrames > 70 && !document.hidden) {
      slowFrames = 0;
      const lower = {ultra: "high", high: "medium", medium: "low"}[state.quality];
      if (lower) setQuality(lower);
    }
  }
  document.body.classList.toggle("idle", state.playing && now - awake > 2600 && !document.querySelector("details[open]"));
  render(now / 1000, dt);
}
setQuality(state.quality);
jumped = true;
window.viewer = {world, state, seek, play, setCamera, select, setQuality, match, camera, controls, render, director, effects, renderer};
if (location.hash !== "#test") requestAnimationFrame(loop);
ready = true;
$("start").disabled = false;
document.body.classList.add("ready");
