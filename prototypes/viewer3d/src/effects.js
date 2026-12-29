// Shots, impacts, explosions and smoke. Every effect is a function of the match time,
// so the player can pause inside an explosion, slow it down or play it backwards.
import * as THREE from "three";
import {random, SUN} from "./world.js";

const FLASH = 0, FIRE = 1, SMOKE = 2, DUST = 3, SPARK = 4, SPLASH = 5, TRAIL = 6, WAKE = 7, RING = 8, BLAZE = 9;

const SIZE = 0.66;  // Effects follow the scale of the vehicles.

class Particles {
  constructor() { this.items = []; }
  // Times are in ticks, distances in cells. `period` makes a particle repeat.
  add(kind, at, velocity, start, life, from, to, seed, {period = 0, gravity = 0, drag = 1.2} = {}) {
    this.items.push([...at, start, ...velocity.map(v => v * SIZE), life, from * SIZE, to * SIZE, kind, seed, period, gravity * SIZE, drag, 0]);
  }
  build(uniforms) {
    const quad = new THREE.PlaneGeometry(1, 1), g = new THREE.InstancedBufferGeometry(), count = this.items.length;
    g.index = quad.index;
    g.setAttribute("position", quad.attributes.position);
    ["aStart", "aMove", "aLook", "aLaw"].forEach((name, k) => {
      const data = new Float32Array(count * 4);
      this.items.forEach((item, i) => data.set(item.slice(k * 4, k * 4 + 4), i * 4));
      g.setAttribute(name, new THREE.InstancedBufferAttribute(data, 4));
    });
    g.instanceCount = count;
    const mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      uniforms: {uTick: uniforms.uTick, uNoise: uniforms.uNoise, uSun: {value: SUN}},
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      vertexShader: `
        attribute vec4 aStart, aMove, aLook, aLaw; uniform float uTick;
        varying vec2 vUv; flat varying float vAge, vKind, vSeed; varying float vNear; varying vec3 vRight, vUp;
        void main() {
          float kind = aLook.z, life = aMove.w, age = uTick - aStart.w;
          if (aLaw.x > 0.0 && age > 0.0) age = mod(age, aLaw.x);
          float n = age / life;
          vUv = position.xy + 0.5; vAge = n; vKind = kind; vSeed = aLook.w;
          if (n <= 0.0 || n >= 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
          float k = aLaw.z;
          vec3 v = aMove.xyz, p = aStart.xyz + v * (1.0 - exp(-k * age)) / k;
          p.y -= 0.5 * aLaw.y * age * age;
          if (kind == ${SMOKE}.0 || kind == ${TRAIL}.0 || kind == ${BLAZE}.0) p += vec3(0.055, 0.0, -0.03) * age * n * 2.0;
          if (kind == ${SPARK}.0) p.y = max(p.y, 0.03);
          float size = mix(aLook.x, aLook.y, kind == ${FLASH}.0 ? n : 1.0 - pow(1.0 - n, 2.4));
          float a = vSeed * 6.283 + (kind == ${SMOKE}.0 || kind == ${TRAIL}.0 ? (vSeed - 0.5) * age * 0.35 : 0.0);
          vec2 q = mat2(cos(a), sin(a), -sin(a), cos(a)) * position.xy * size;
          vec4 view = viewMatrix * vec4(p, 1.0);
          if (kind == ${WAKE}.0 || kind == ${RING}.0) view = viewMatrix * vec4(p + vec3(q.x, 0.0, q.y), 1.0);
          else if (kind == ${SPARK}.0) {
            vec3 now = v * exp(-k * age) - vec3(0.0, aLaw.y * age, 0.0);
            vec3 d = (viewMatrix * vec4(now, 0.0)).xyz; float speed = length(d.xy) + 1e-4;
            vec2 along = d.xy / speed;
            view.xy += along * position.y * size * (1.0 + 5.0 * min(speed, 3.0)) + vec2(-along.y, along.x) * position.x * size;
          } else view.xy += q;
          vRight = vec3(cos(a), sin(a), 0.0); vUp = vec3(-sin(a), cos(a), 0.0);
          view.z += (kind < 2.0 ? 0.1 : 0.03) + size * (kind == 2.0 || kind == 3.0 || kind == 6.0 ? 0.28 : 0.1);
          vNear = smoothstep(0.15, 0.9, -view.z);
          gl_Position = projectionMatrix * view;
        }`,
      fragmentShader: `
        uniform sampler2D uNoise; uniform vec3 uSun;
        varying vec2 vUv; flat varying float vAge, vKind, vSeed; varying float vNear; varying vec3 vRight, vUp;
        vec3 heat(float t) {
          return mix(mix(vec3(0.10, 0.02, 0.005), vec3(2.6, 0.55, 0.06), smoothstep(0.1, 0.5, t)), vec3(4.2, 2.5, 0.95), smoothstep(0.5, 1.0, t));
        }
        void main() {
          vec2 c = vUv * 2.0 - 1.0; float r = length(c), n = vAge;
          vec4 t = texture2D(uNoise, vUv * 0.42 + vec2(vSeed * 7.3, vSeed * 3.1) + n * 0.03);
          vec4 t2 = texture2D(uNoise, vUv * 1.3 + vec2(vSeed * 3.7, vSeed * 9.1) - n * 0.05);
          float puff = (1.0 - smoothstep(0.15, 1.0, r + (t.r - 0.5) * 1.3 + (t2.g - 0.5) * 0.7)) * (1.0 - smoothstep(0.55, 0.98, r));
          vec3 color; float alpha, glow = 0.0;
          if (vKind == ${FLASH}.0) {
            float star = max(0.0, 1.0 - r) + 0.6 * pow(max(0.0, 1.0 - abs(c.x * c.y) * 14.0), 3.0) * (1.0 - r);
            color = vec3(2.6, 1.45, 0.58) * star * star * (1.0 - n); alpha = 0.0; glow = r < 1.0 ? 1.0 : 0.0;
          } else if (vKind == ${FIRE}.0 || vKind == ${BLAZE}.0) {
            float hot = (1.15 - n * 1.25) * (0.55 + t.g * 0.9) * (1.15 - r * 0.6);
            color = heat(clamp(hot, 0.0, 1.0)); alpha = puff * (1.0 - smoothstep(0.5, 1.0, n)) * 0.9; glow = alpha;
            color *= vKind == ${BLAZE}.0 ? 0.75 : 1.0;
          } else if (vKind == ${SPARK}.0) {
            alpha = 0.0; glow = max(0.0, 1.0 - abs(c.x)) * (1.0 - c.y * c.y); color = vec3(8.0, 3.6, 0.9) * (1.0 - n);
          } else if (vKind == ${RING}.0) {
            float band = (1.0 - smoothstep(0.0, 0.16, abs(r - 0.82))) * (1.0 - n);
            color = vec3(1.5, 1.2, 0.9); alpha = 0.0; glow = band * 0.05;
          } else if (vKind == ${WAKE}.0) {
            color = vec3(0.78, 0.82, 0.80); alpha = puff * 0.5 * (1.0 - n) * smoothstep(0.0, 0.08, n); glow = alpha;
          } else {
            vec3 bump = normalize(vRight * c.x + vUp * c.y + vec3((t.g - 0.5) * 1.5 + (t2.r - 0.5) * 1.3, (t.b - 0.5) * 1.5 + (t2.b - 0.5) * 1.3, 0.75));
            float lit = 0.5 + 0.5 * dot(bump, normalize((viewMatrix * vec4(uSun, 0.0)).xyz));
            vec3 tone = vKind == ${SMOKE}.0 ? vec3(0.085, 0.08, 0.078) : vKind == ${DUST}.0 ? vec3(0.34, 0.26, 0.175)
                      : vKind == ${SPLASH}.0 ? vec3(0.80, 0.86, 0.88) : vec3(0.42, 0.40, 0.38);
            color = tone * mix(vec3(0.50, 0.56, 0.68), vec3(1.55, 1.3, 1.02), lit * lit);
            if (vKind == ${SMOKE}.0) color += vec3(1.6, 0.42, 0.06) * (1.0 - smoothstep(0.0, 0.16, n)) * t.g;
            float body = vKind == ${SMOKE}.0 ? 0.62 : vKind == ${TRAIL}.0 ? 0.30 : 0.5;
            alpha = puff * body * smoothstep(0.0, 0.07, n) * pow(1.0 - n, 1.3); glow = alpha;
          }
          alpha *= vNear; glow *= vNear;
          if (alpha + glow < 0.004) discard;
          gl_FragColor = vec4(color * glow, alpha);
        }`,
    }));
    mesh.frustumCulled = false;
    mesh.renderOrder = 5;
    return mesh;
  }
}

const FLIGHT = {tank: 0.32, ship: 0.7, drone: 0.16};
const ROUNDS = {tank: 1, ship: 2, drone: 6};
export const leadTime = {tank: 0.32, ship: 0.95, drone: 0.75};

export function createEffects(scene, world, match, teams) {
  const rng = random(23), p = new Particles(), v = new THREE.Vector3(), spin = () => rng() * Math.PI * 2;
  const burst = (kind, at, count, speed, up, start, life, from, to, options = {}) => {
    for (let i = 0; i < count; i++) {
      const a = spin(), s = speed * (0.25 + 0.75 * rng());
      const spread = options.spread ?? 0;
      p.add(kind, [at.x + (rng() - 0.5) * spread, at.y + rng() * spread * 0.5, at.z + (rng() - 0.5) * spread],
        [Math.cos(a) * s, up * (0.3 + 0.7 * rng()), Math.sin(a) * s], start + rng() * (options.stagger ?? 0),
        life * (0.6 + 0.4 * rng()), from, to * (0.7 + 0.5 * rng()), rng(), options);
    }
  };
  const jet = (kind, at, dir, count, speed, wide, start, life, from, to, options) => {
    for (let i = 0; i < count; i++) {
      const s = speed * (0.2 + 0.8 * rng());
      p.add(kind, [at.x, at.y, at.z], [dir.x * s + (rng() - 0.5) * wide, dir.y * s + rng() * wide * 0.6, dir.z * s + (rng() - 0.5) * wide],
        start, life * (0.5 + 0.5 * rng()), from, to * (0.7 + 0.6 * rng()), rng(), options);
    }
  };

  const bolts = [], arcs = [], lights = [];
  const boltShape = new THREE.CylinderGeometry(1, 0.35, 1, 6).rotateX(Math.PI / 2);
  for (const shot of match.shots) {
    const {type} = shot.from, rounds = ROUNDS[type], flight = FLIGHT[type];
    const goal = match.position(shot.to, shot.time - 0.01).clone();
    goal.y += {tank: 0.09, ship: 0.1, drone: 0.05}[shot.to.type];
    const muzzle = at => match.muzzle(shot.from, at, goal);
    const lift = {tank: 0.015, ship: 0.16, drone: 0}[type], wet = shot.to.type === "ship";
    shot.goal = goal;
    for (let k = 0; k < rounds; k++) {
      const hit = shot.time - (type === "drone" ? (rounds - 1 - k) * 0.105 : (rounds - 1 - k) * 0.24), fire = hit - flight;
      const from = muzzle(fire), to = goal.clone();
      if (rounds > 1) to.add(v.set(rng() - 0.5, (rng() - 0.5) * 0.6, rng() - 0.5).multiplyScalar(0.16));
      const reach = from.distanceTo(to), path = s => new THREE.Vector3().lerpVectors(from, to, s).add(new THREE.Vector3(0, 4 * s * (1 - s) * reach * lift, 0));
      const dir = path(0.05).sub(from).normalize();
      const bolt = new THREE.Mesh(boltShape, new THREE.MeshBasicMaterial({color: new THREE.Color(...(shot.from.team ? [9, 2.6, 0.9] : [3.2, 6, 9])), blending: THREE.AdditiveBlending, transparent: true, depthWrite: false}));
      bolt.visible = false;
      bolt.renderOrder = 6;
      scene.add(bolt);
      bolts.push({bolt, fire, hit, path, length: {tank: 0.5, ship: 0.32, drone: 0.34}[type], width: {tank: 0.011, ship: 0.011, drone: 0.0045}[type]});
      if (type === "drone") {
        p.add(FLASH, from.toArray(), [0, 0, 0], fire, 0.11, 0.1, 0.22, rng());
        jet(SPARK, to, dir.clone().negate(), 5, 1.6, 1.6, hit, 0.7, 0.012, 0.006, {gravity: 1.6});
        p.add(TRAIL, to.toArray(), [0, 0.1, 0], hit, 1.2, 0.05, 0.22, rng());
        lights.push({at: from, tick: fire, power: 1.2, life: 0.1});
      } else {
        const big = type === "tank" ? 1 : 0.72;
        for (let i = 0; i < 3; i++) p.add(FLASH, path(0.03 + i * 0.03).toArray(), [0, 0, 0], fire, 0.22, 0.25 * big, (0.75 - i * 0.18) * big, rng());
        jet(FIRE, from, dir, 9, 2.6 * big, 0.5, fire, 0.4, 0.05, 0.22 * big, {drag: 5});
        jet(TRAIL, from, dir, 16, 2.4 * big, 0.7, fire, 3.4, 0.06, 0.5 * big, {drag: 3.2});
        jet(SPARK, from, dir, 8, 4 * big, 1.2, fire, 0.5, 0.012, 0.004, {drag: 3});
        if (type === "tank") burst(DUST, new THREE.Vector3(from.x, world.height(from.x, from.z) + 0.03, from.z), 14, 1.1, 0.25, fire, 2.6, 0.08, 0.5, {drag: 3, spread: 0.2});
        const puffs = Math.ceil(reach * 5);
        for (let i = 1; i < puffs; i++) p.add(TRAIL, path(i / puffs).toArray(), [(rng() - 0.5) * 0.05, 0.03, (rng() - 0.5) * 0.05], fire + flight * i / puffs, 2.6, 0.03, 0.13 * big, rng());
        for (let i = 0; i < 2; i++) p.add(FLASH, to.toArray(), [0, 0, 0], hit, 0.3, 0.3, (0.8 - i * 0.35) * big, rng());
        burst(FIRE, to, 16, 1.0 * big, 0.9, hit, 0.95, 0.08, 0.42 * big, {drag: 3.5, spread: 0.12});
        burst(SMOKE, to, 11, 0.45, 0.6, hit + 0.12, 4.2, 0.1, 0.62 * big, {drag: 1.6, spread: 0.15});
        burst(SPARK, to, 26, 2.4 * big, 2.1, hit, 1.5, 0.016, 0.005, {gravity: 1.9, drag: 1.1});
        if (wet) burst(SPLASH, new THREE.Vector3(to.x, 0.02, to.z), 14, 0.5, 1.7, hit, 1.6, 0.06, 0.3, {gravity: 1.7, drag: 0.8, spread: 0.25});
        else if (shot.to.type === "tank") burst(DUST, new THREE.Vector3(to.x, to.y - 0.15, to.z), 10, 0.9, 0.6, hit, 2.6, 0.08, 0.45, {drag: 2.4});
        p.add(RING, [to.x, to.y - 0.08, to.z], [0, 0, 0], hit, 0.7, 0.2, 1.7 * big, 0);
        lights.push({at: from, tick: fire, power: 1.2 * big, life: 0.28}, {at: to, tick: hit, power: 1.6 * big, life: 0.55});
      }
      if (k === 0 || type === "ship") {
        const curve = new THREE.CatmullRomCurve3(Array.from({length: 13}, (_, i) => path(i / 12)));
        const arc = new THREE.Mesh(new THREE.TubeGeometry(curve, 28, 0.007, 5), new THREE.ShaderMaterial({
          uniforms: {uColor: {value: teams[shot.from.team]}, uHead: {value: 0}, uAlpha: {value: 0}},
          transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
          vertexShader: "varying float vAt; void main() { vAt = uv.x; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
          fragmentShader: `varying float vAt; uniform vec3 uColor; uniform float uHead, uAlpha;
            void main() { if (vAt > uHead) discard; gl_FragColor = vec4(uColor * (1.1 + 1.4 * vAt), uAlpha * (0.35 + 0.65 * vAt)); }`,
        }));
        arc.visible = false;
        arc.renderOrder = 4;
        scene.add(arc);
        arcs.push({arc, fire, hit, tick: shot.time});
      }
    }
  }

  // Destruction: a fireball, debris and a burning wreck that smokes until the end.
  match.deaths.forEach((death, i) => {
    const at = match.position(death.unit, death.time - 0.01).clone(), t = death.time, {type} = death.unit;
    const big = {tank: 1.15, ship: 1.35, drone: 0.62}[type];
    at.y += type === "drone" ? 0 : 0.16;
    for (let k = 0; k < 3; k++) p.add(FLASH, at.toArray(), [0, 0, 0], t + k * 0.05, 0.45, 0.5, (1.7 - k * 0.45) * big, rng());
    burst(FIRE, at, 46, 1.9 * big, 1.7, t, 1.7, 0.15, 0.85 * big, {drag: 3.4, spread: 0.25, stagger: 0.35});
    burst(SMOKE, at, 30, 1.0 * big, 1.2, t + 0.25, 9, 0.25, 1.35 * big, {drag: 1.5, spread: 0.3, stagger: 0.8});
    burst(SPARK, at, 80, 4.4 * big, 3.9, t, 3.0, 0.024, 0.006, {gravity: 1.7, drag: 0.8});
    for (let k = 0; k < 9; k++) {  // Burning debris, each with its own smoke trail.
      const a = spin(), s = 1.1 + rng() * 1.2, up = 1.6 + rng() * 1.5, g = 1.5;
      for (let j = 0; j < 12; j++) {
        const age = j * 0.13;
        p.add(j % 3 ? TRAIL : FIRE, [at.x + Math.cos(a) * s * age * big, Math.max(0.03, at.y + up * age - g * age * age / 2), at.z + Math.sin(a) * s * age * big],
          [0, 0.05, 0], t + age, j % 3 ? 2.4 : 0.5, 0.05, j % 3 ? 0.2 : 0.13, rng());
      }
    }
    for (let k = 0; k < 2; k++) p.add(RING, [at.x, at.y - 0.1 + k * 0.06, at.z], [0, 0, 0], t + k * 0.06, 1.3, 0.3, (4.6 - k * 1.4) * big, 0);
    lights.push({at: at.clone().add(new THREE.Vector3(0, 0.4, 0)), tick: t, power: 4 * big, life: 1.4});
    if (type === "ship") burst(SPLASH, new THREE.Vector3(at.x, 0.03, at.z), 60, 1.1, 3.3, t, 2.4, 0.1, 0.55, {gravity: 2.1, drag: 0.6, spread: 0.7});
    else burst(DUST, at, 26, 2.2 * big, 0.4, t, 4, 0.15, 0.9 * big, {drag: 2.4});
    const rest = match.wreck(death.unit), land = type === "drone" ? t + 1.7 : t;
    if (type === "drone") {
      for (let k = 0; k < 16; k++) {
        const q = match.position(death.unit, t + k * 0.1);
        p.add(TRAIL, q.toArray(), [0, 0.1, 0], t + k * 0.1, 3.4, 0.06, 0.32, rng());
      }
    }
    if (rest.y > 0.02 || type === "ship") {
      const smoke = type === "drone" ? 9 : 30, life = type === "drone" ? 5 : 12;
      for (let k = 0; k < smoke; k++) p.add(SMOKE, [rest.x + (rng() - 0.5) * 0.16, Math.max(rest.y, 0) + 0.16, rest.z + (rng() - 0.5) * 0.16],
        [(rng() - 0.5) * 0.06, (type === "drone" ? 0.22 : 0.4) * (0.7 + 0.5 * rng()), (rng() - 0.5) * 0.06], land + 0.4 + k * life / smoke, life, 0.1, type === "drone" ? 0.4 : 1.15, rng(), {period: life * 1.001, drag: 0.16});
      if (type !== "ship") for (let k = 0; k < (type === "tank" ? 14 : 5); k++) p.add(BLAZE, [rest.x + (rng() - 0.5) * 0.2, rest.y + 0.1, rest.z + (rng() - 0.5) * 0.24],
        [0, 0.24, 0], land + 0.2 + k * 0.13, 1.8, 0.1, 0.24, rng(), {period: 1.82, drag: 0.4});
      if (type !== "ship") world.burns[i % 16].set(rest.x, rest.z, land, type === "tank" ? 0.85 : 0.4);
    }
  });

  // Dust behind tanks and wakes behind ships.
  for (const {unit, move} of match.moves) {
    if (unit.type === "drone") continue;
    const count = unit.type === "ship" ? 9 : 5;
    for (let k = 0; k < count; k++) {
      const at = move.start + (move.end - move.start) * (k + rng()) / count, q = match.position(unit, at), h = match.heading(unit, at);
      const back = unit.type === "ship" ? 0.55 : 0.26, x = q.x - Math.sin(h) * back, z = q.z + Math.cos(h) * back;
      if (unit.type === "ship") {
        p.add(WAKE, [x, 0.012, z], [0, 0, 0], at, 5.5, 0.12, 0.6, rng());
        for (const s of [-1, 1]) p.add(WAKE, [q.x + Math.sin(h) * 0.5, 0.014, q.z - Math.cos(h) * 0.5], [Math.cos(h) * s * 0.16, 0, Math.sin(h) * s * 0.16], at, 3.6, 0.05, 0.24, rng(), {drag: 0.3});
      } else p.add(DUST, [x + (rng() - 0.5) * 0.3, world.height(x, z) + 0.04, z + (rng() - 0.5) * 0.3], [0, 0.07, 0], at, 3.2, 0.06, 0.42, rng());
    }
  }

  const cloud = p.build(world.uniforms);
  scene.add(cloud);
  const lamps = Array.from({length: 4}, () => { const l = new THREE.PointLight(0xffa050, 0, 7, 1.6); scene.add(l); return l; });
  const ahead = new THREE.Vector3();
  return {
    count: p.items.length, cloud,
    update(time, mode) {
      for (const {bolt, fire, hit, path, length, width} of bolts) {
        const s = (time - fire) / (hit - fire);
        bolt.visible = s >= 0 && s <= 1;
        if (!bolt.visible) continue;
        bolt.position.copy(path(s));
        ahead.copy(path(s + 0.05));
        bolt.lookAt(ahead);
        bolt.scale.set(width, width, length);
      }
      for (const {arc, fire, hit, tick} of arcs) {
        const age = time - tick, all = mode === "all";
        arc.visible = mode !== "none" && time >= fire && (all || age < 4);
        if (!arc.visible) continue;
        arc.material.uniforms.uHead.value = Math.min(1, (time - fire) / (hit - fire));
        arc.material.uniforms.uAlpha.value = all ? Math.max(0.28, 0.95 - Math.max(0, age) * 0.15) : Math.min(1, 1.15 - Math.max(0, age) / 4);
      }
      const active = [];
      for (const l of lights) {
        const n = (time - l.tick) / l.life;
        if (n >= 0 && n < 1) active.push([l.power * (1 - n) ** 2, l.at]);
      }
      active.sort((a, b) => b[0] - a[0]);
      lamps.forEach((lamp, i) => {
        lamp.intensity = active[i]?.[0] ?? 0;
        if (active[i]) lamp.position.copy(active[i][1]);
      });
    },
  };
}
