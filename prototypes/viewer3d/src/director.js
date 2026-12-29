// Automatic camera. It cuts to each fight, a little before the first shot.
import * as THREE from "three";
import {SUN} from "./world.js";

export function createDirector(match, world) {
  const scenes = [], a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const middle = shot => match.position(shot.from, shot.time).clone().lerp(match.position(shot.to, shot.time - 0.01, b), 0.5);
  // The closest pair of enemies, to follow the approach between two fights.
  const closest = time => {
    let best = Infinity, pair = null;
    for (const u of match.units) for (const v of match.units) {
      if (u.team !== 0 || v.team !== 1 || u.fall <= time || v.fall <= time) continue;
      const d = match.position(u, time, a).distanceTo(match.position(v, time, b));
      if (d < best) { best = d; pair = [u, v]; }
    }
    return pair;
  };
  const add = (start, end, actors, tight) => {
    if (end - start < 0.5) return;
    scenes.push({start, end, actors, tight});
  };
  let time = 0;
  const first = match.shots[0]?.time ?? match.last, opening = Math.min(6, Math.max(0, first - 3));
  if (opening > 1) { scenes.push({start: 0, end: opening, wide: true}); time = opening; }
  while (time < match.last) {
    const next = match.shots.find(s => s.time >= time + 0.4);
    if (!next) { const pair = closest(time); if (pair) add(time, match.last, pair, false); break; }
    if (next.time - 2.2 > time + 4) {
      const pair = closest(time + 2) ?? [next.from, next.to];
      add(time, next.time - 2.2, pair, false);
      time = next.time - 2.2;
    }
    const center = middle(next), group = match.shots.filter(s => s.time >= next.time && s.time <= next.time + 7 && middle(s).distanceTo(center) < 4.5);
    const kill = group.find(s => s.kills);
    // Keep at most four units in the frame, starting with a unit about to be destroyed.
    const actors = [...new Set([...(kill ? [kill.to, kill.from] : []), ...group.flatMap(s => [s.from, s.to])])].slice(0, 3);
    const end = Math.min(match.last, Math.max(next.time + 3, kill ? kill.time + 3.4 : group.at(-1).time + 1.6));
    add(time, end, actors, true);
    time = end;
  }

  const focus = (scene, time, out) => {
    out.set(0, 0, 0);
    for (const u of scene.actors) out.add(match.position(u, Math.min(time, u.fall), c));
    return out.divideScalar(scene.actors.length);
  };
  const clear = (from, to) => {
    let hidden = 0;
    for (let i = 1; i < 14; i++) { c.lerpVectors(from, to, i / 14); hidden += Math.max(0, world.height(c.x, c.z) + 0.05 - c.y); }
    return hidden;
  };
  // Compare shots from behind either duelist with shots from the side, and keep the clearest one.
  const eye = new THREE.Vector3(), look = new THREE.Vector3();
  const place = (scene, shot, time, at, target) => {
    const s = (time - scene.start) / (scene.end - scene.start);
    if (shot.kind === "shoulder") {
      const [u, v] = shot.flip ? [scene.actors[1], scene.actors[0]] : scene.actors;
      const p = match.position(u, Math.min(time, u.fall), a), q = match.position(v, Math.min(time, v.fall), b);
      const d = Math.atan2(q.x - p.x, -(q.z - p.z)), back = {tank: 0.95, ship: 1.5, drone: 0.75}[u.type] * (1.08 - 0.14 * s), gap = Math.min(1.6, p.distanceTo(q) * 0.55);
      at.set(p.x - Math.sin(d) * back + Math.cos(d) * shot.side, p.y + {tank: 0.36, ship: 0.52, drone: 0.17}[u.type], p.z + Math.cos(d) * back + Math.sin(d) * shot.side);
      target.set(p.x + Math.sin(d) * gap, p.y * 0.55 + q.y * 0.45 + 0.1, p.z - Math.cos(d) * gap);
    } else {
      const angle = shot.angle + (s - 0.5) * 0.26, r = scene.radius * (1.05 - 0.12 * s);
      focus(scene, time, target);
      at.set(target.x + Math.sin(angle) * Math.cos(shot.pitch) * r, target.y + Math.sin(shot.pitch) * r, target.z + Math.cos(angle) * Math.cos(shot.pitch) * r);
      target.y += 0.08;
    }
  };
  let before = "";
  scenes.forEach((scene, index) => {
    if (scene.wide) return;
    const times = [0.15, 0.5, 0.85].map(k => scene.start + (scene.end - scene.start) * k);
    let spread = 0;
    for (const t of times) {
      const f = focus(scene, t, a).clone();
      for (const u of scene.actors) spread = Math.max(spread, match.position(u, Math.min(t, u.fall), b).distanceTo(f));
    }
    scene.radius = Math.max(scene.tight ? 1.3 : 2.2, spread * 1.45 + 0.8);
    const shots = [];
    if (scene.actors.length > 1) for (const flip of [false, true]) for (const side of [-0.34, 0.34]) shots.push({kind: "shoulder", flip, side, cost: scene.tight ? 0 : 0.1});
    for (let i = 0; i < 24; i++) shots.push({kind: "side", angle: i / 24 * Math.PI * 2, pitch: [0.12, 0.2, 0.3][(i + index) % 3], cost: 0.45});
    let best = Infinity;
    for (const shot of shots) {
      let cost = shot.cost + (shot.kind + shot.flip === before ? 0.5 : 0);
      for (const t of times) {
        place(scene, shot, t, eye, look);
        cost += Math.max(0, world.height(eye.x, eye.z) + 0.16 - eye.y) * 9;
        for (const u of scene.actors.slice(0, 2)) {
          const p = match.position(u, Math.min(t, u.fall), b).clone();
          p.y += 0.12;
          cost += Math.min(1.5, clear(eye, p) * 5);
        }
      }
      // Avoid looking straight into the sun, but keep some backlight.
      place(scene, shot, times[1], eye, look);
      const toward = look.sub(eye).normalize().dot(SUN);
      cost += Math.max(0, toward - 0.55) * 2.2 + 0.25 * Math.abs(toward);
      if (cost < best) { best = cost; scene.shot = shot; }
    }
    before = scene.shot.kind + scene.shot.flip;
  });

  let current = null;
  return {
    scenes,
    // Place the camera. Return true when the picture must cut instead of glide.
    frame(time, clock, at, target, aspect) {
      const scene = scenes.findLast(s => s.start <= time) ?? scenes[0], old = current;
      current = scene;
      const fit = aspect < 1 ? 1.35 : 1;
      if (!scene || scene.wide) {
        const t = scene ? time / scene.end : 0, angle = 2.75 + t * 0.35 + (time === 0 ? Math.sin(clock * 0.08) * 0.25 : 0), r = (25 - 10 * t) * fit;
        target.set(0, 0, 1.5);
        at.set(Math.sin(angle) * r * 0.9, 6.5 - 3 * t, -Math.cos(angle) * r * 0.9);
        return old !== scene;
      }
      place(scene, scene.shot, time, at, target);
      if (fit > 1) at.sub(target).multiplyScalar(fit).add(target);
      return old !== scene;
    },
  };
}
