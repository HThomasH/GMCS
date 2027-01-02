// Automatic camera. It knows the whole match, so it plans the edit before the first picture:
// important moments are filmed from a little before they happen until their consequences show.
import * as THREE from "three";
import {SUN} from "./world.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const STEP = 0.5;  // Planning step, in ticks. One tick is half a second.
const REACH = 3.2;  // Events this close, in cells, fit in one picture.
const INTRO = 3;  // Length of the aerial shot that opens a fight in a new place.
const LIFT = {tank: 0.36, ship: 0.52, drone: 0.17}, BACK = {tank: 0.95, ship: 1.5, drone: 0.75};

export function createDirector(match, world, end = match.last) {
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), eye = new THREE.Vector3(), look = new THREE.Vector3();
  const where = (unit, time, out) => match.position(unit, Math.min(time, unit.fall), out);

  // How much each shot matters: damage, units left nearly dead, losses and changes of leader.
  const lead = tick => { const s = Object.values(match.frames[clamp(tick, 0, match.last)].scores); return Math.sign(Math.round((s[0] - s[1]) * 1e6)); };
  for (const shot of match.shots) {
    const left = match.health(shot.to, shot.time) / shot.to.max;
    shot.weight = 1.2 * shot.damage / shot.to.max + (left > 0 && left < 0.35 ? 0.6 : 0);
    if (shot.kills) {
      shot.weight += shot.to.type === "drone" ? 3.5 : 6;
      if (lead(shot.tick) !== lead(shot.tick - 1)) shot.weight += 2;
      if (shot.to === match.deaths.at(-1).unit) shot.weight += 3;
    }
    shot.middle = where(shot.from, shot.time, new THREE.Vector3()).lerp(where(shot.to, shot.time, b), 0.5);
  }

  const scenes = plan();
  scenes.forEach((scene, i) => cast(scene, scenes.slice(i + 1).find(s => s.kind === "fight")));
  let last = null, onboard = -Infinity, flights = 0;
  for (const scene of scenes) {
    if (scene.kind === "opening") continue;
    scene.shot = frameShot(scene, last);
    if (["drone", "flight"].includes(scene.shot.kind)) { onboard = scene.end; flights++; }
    last = scene;
  }

  // Choose the sequence of scenes that shows the most, over the whole match at once.
  function plan() {
    const first = match.shots[0]?.time ?? match.last, opening = Math.floor(clamp(first - 3, 0, 7) / STEP) * STEP;
    const count = Math.max(1, Math.round((match.last - opening) / STEP));
    // One option per shot: film what happens around it. Each also exists with an aerial opening.
    const options = [{calm: true}];
    for (const anchor of match.shots) {
      const near = match.shots.filter(s => Math.abs(s.time - anchor.time) <= 14 && s.middle.distanceTo(anchor.middle) < REACH);
      for (const intro of [0, INTRO]) options.push({anchor, near, intro});
    }
    const worth = (option, start, stop) => {
      const length = stop - start;
      if (option.calm) return length >= 6 ? 0.13 * length : -Infinity;
      if (length < 4.5 + option.intro) return -Infinity;
      let sum = 0;
      for (const shot of option.near) {
        if (shot.time < start + option.intro || shot.time > stop) continue;
        // A loss needs time before it, to see it coming, and time after it.
        const before = clamp((shot.time - start - option.intro) / (shot.kills ? 3 : 1.2), 0, 1), after = clamp((stop - shot.time) / (shot.kills ? 2.5 : 1), 0, 1);
        if (shot.kills && stop - shot.time < 1.6 && stop < end) sum -= 3;  // Never cut on an explosion.
        sum += shot.weight * (0.3 + 0.7 * before) * (0.1 + 0.9 * after);
      }
      return sum;
    };
    const cut = (from, to) => {
      if (from.calm || to.calm) return 0.9;
      const far = from.anchor.middle.distanceTo(to.anchor.middle) > 6;
      return to.intro ? far ? 0.5 : 1.6 : far ? 1.5 : 0.55;
    };
    const best = Array.from({length: count + 1}, () => options.map(() => ({value: -Infinity})));
    const arrive = [];
    for (let i = 0; i <= count; i++) {
      const known = best[i].map((state, k) => [state.value, k]).filter(([value]) => value > -Infinity);
      arrive[i] = options.map(option => {
        if (i === 0) return {value: 0, from: -1};
        let top = {value: -Infinity};
        for (const [value, k] of known) { const v = value - cut(options[k], option); if (v > top.value) top = {value: v, from: k}; }
        return top;
      });
      if (i === count) break;
      options.forEach((option, k) => {
        const {value, from} = arrive[i][k];
        if (value === -Infinity) return;
        const longest = Math.min(count, i + (option.calm ? 16 : 13 + option.intro) / STEP);
        for (let j = i + 1; j <= longest; j++) {
          const start = opening + i * STEP, stop = j === count ? end : opening + j * STEP;
          if (!option.calm && (option.anchor.time < start + option.intro || option.anchor.time > stop)) continue;
          const v = value + worth(option, start, stop);
          if (v > best[j][k].value) best[j][k] = {value: v, start: i, from};
        }
      });
    }
    const list = [];
    let k = best[count].reduce((top, state, i) => state.value > best[count][top].value ? i : top, 0), j = count;
    while (j > 0 && best[j][k].value > -Infinity) {
      const {start: i, from} = best[j][k], option = options[k], start = opening + i * STEP, stop = j === count ? end : opening + j * STEP;
      if (option.calm) list.unshift({kind: "calm", start, end: stop});
      else {
        const events = option.near.filter(s => s.time >= start && s.time <= stop);
        list.unshift({kind: "fight", start: start + option.intro, end: stop, events});
        if (option.intro) list.unshift({kind: "aerial", start, end: start + option.intro, events});
      }
      j = i;
      k = from;
    }
    if (!list.length) list.push({kind: "calm", start: opening, end});
    if (opening) list.unshift({kind: "opening", start: 0, end: opening});
    return list;
  }

  // Decide who is filmed. The first two are the duelists of the main event.
  function cast(scene, next) {
    if (scene.kind === "opening") return;
    const events = scene.events ?? next?.events.slice(0, 1) ?? [];
    const main = events.reduce((top, s) => !top || s.weight > top.weight ? s : top, null), weights = new Map();
    scene.main = scene.events ? main : null;
    if (main) for (const s of events) {
      weights.set(s.to, (weights.get(s.to) ?? 0) + s.weight);
      weights.set(s.from, (weights.get(s.from) ?? 0) + s.weight * 0.6);
    }
    else {  // Nothing left to anticipate: follow the closest enemies.
      let near = Infinity, pair = match.units.slice(0, 1);
      for (const u of match.units) for (const v of match.units) {
        if (u.team !== 0 || v.team !== 1 || u.fall <= scene.start || v.fall <= scene.start) continue;
        const d = where(u, scene.start, a).distanceTo(where(v, scene.start, b));
        if (d < near) { near = d; pair = [u, v]; }
      }
      for (const u of pair) weights.set(u, 1);
    }
    const duel = main ? [main.from, main.to] : [...weights.keys()];
    const others = [...weights].filter(([u]) => !duel.includes(u)).sort((x, y) => y[1] - x[1]).map(([u]) => u);
    const lost = events.filter(s => s.kills).map(s => s.to);
    scene.actors = [...new Set([...duel, ...lost, ...others.slice(0, 1)])].slice(0, 5);
    // Moments when the view must be good: the main event counts most.
    const inside = k => scene.start + (Math.min(scene.end, match.last) - scene.start) * k;
    scene.checks = [inside(0.12), inside(0.5), inside(0.88)].map(time => ({time, units: duel, weight: 1}));
    // Every loss of the scene must be seen, and above all the main event.
    for (const shot of scene.events ?? []) if (shot === main || shot.kills) for (const delay of [-1.5, -0.1, 1]) {
      scene.checks.push({time: clamp(shot.time + delay, scene.start, scene.end), units: shot === main ? [shot.to, shot.from] : [shot.to], weight: shot === main ? 1.6 : 1.3});
    }
    let spread = 0;
    for (const {time, units} of scene.checks) {
      const f = focus(scene, time, a).clone();
      for (const u of units) spread = Math.max(spread, where(u, time, b).distanceTo(f));
    }
    const [least, wide, margin] = {fight: [1.3, 1.45, 0.75], calm: [2.4, 1.5, 1.4], aerial: [5.5, 1.7, 3]}[scene.kind];
    scene.radius = clamp(spread * wide + margin, least, scene.kind === "fight" ? 6.5 : 13);
  }

  // The point to look at. Attention moves from one event of the scene to the next.
  function focus(scene, time, out) {
    let total = 0;
    out.set(0, 0, 0);
    for (const u of scene.actors) {
      let share = scene.actors.indexOf(u) < 2 ? 0.5 : 0.1;
      for (const s of scene.events ?? []) if (s.from === u || s.to === u) share += s.weight * (s.to === u ? 1 : 0.6) * Math.exp(-(((time - s.time) / 1.8) ** 2));
      out.addScaledVector(where(u, time, c), share);
      total += share;
    }
    return out.divideScalar(total);
  }
  function clear(from, to) {
    let hidden = 0;
    for (let i = 1; i < 16; i++) { c.lerpVectors(from, to, i / 16); hidden += Math.max(0, world.height(c.x, c.z) + 0.05 - c.y); }
    return hidden;
  }

  // Put the camera of one shot. Fights are filmed close, calm moments slide slowly.
  function place(scene, shot, time, at, target) {
    const s = clamp((time - scene.start) / (Math.min(scene.end, match.last + 2) - scene.start), 0, 1), away = Math.max(0, time - match.last - 1.5);
    if (shot.kind === "shoulder") {
      const [u, v] = shot.flip ? [scene.actors[1], scene.actors[0]] : scene.actors, p = where(u, time, a), q = where(v, time, b);
      const d = Math.atan2(q.x - p.x, -(q.z - p.z)), back = BACK[u.type] * (1.1 - 0.16 * s) + away * 0.18, gap = Math.min(1.6, p.distanceTo(q) * 0.55);
      at.set(p.x - Math.sin(d) * back + Math.cos(d) * shot.side, p.y + LIFT[u.type] + away * 0.07, p.z + Math.cos(d) * back + Math.sin(d) * shot.side);
      target.set(p.x + Math.sin(d) * gap, p.y * 0.55 + q.y * 0.45 + 0.1, p.z - Math.cos(d) * gap);
      return;
    }
    if (shot.kind === "flight") {
      // Fly from the attacker toward its target, above every obstacle on the way.
      at.lerpVectors(shot.from, shot.to, s);
      target.lerpVectors(shot.to, shot.goal, 0.55 + 0.45 * s);
      return;
    }
    if (shot.seen) { target.set(0, 0, 0); for (const u of shot.seen) target.addScaledVector(where(u, time, c), 1 / shot.seen.length); }
    else focus(scene, time, target);
    if (shot.kind === "drone") {
      // The lens hangs under the nose of a drone that is really there.
      const p = where(shot.unit, time, a), x = target.x - p.x, z = target.z - p.z, far = Math.hypot(x, z) || 1;
      at.set(p.x + x / far * 0.2, p.y - 0.05, p.z + z / far * 0.2);
      return;
    }
    const turn = {fight: 0.24, calm: 0.34, aerial: 0.2}[scene.kind];
    const angle = shot.angle + (s - 0.5) * turn, r = scene.radius * (scene.kind === "aerial" ? 1.15 - 0.3 * s : 1.06 - 0.14 * s) + away * 0.35, flat = Math.cos(shot.pitch) * r;
    at.set(target.x + Math.sin(angle) * flat, target.y + Math.sin(shot.pitch) * r, target.z + Math.cos(angle) * flat);
    target.y += 0.08;
  }

  // Compare the possible cameras of a scene and keep the best one.
  function frameShot(scene, before) {
    const shots = [], {kind, actors} = scene, middle = (scene.start + Math.min(scene.end, match.last)) / 2;
    if (kind !== "aerial" && actors.length > 1) for (const flip of [false, true]) for (const side of [-0.34, 0.34]) shots.push({kind: "shoulder", flip, side, cost: kind === "fight" ? 0 : 0.15});
    const pitches = {fight: [0.12, 0.2, 0.3], calm: [0.16, 0.3, 0.42], aerial: [0.5, 0.6, 0.7]}[kind];
    for (let i = 0; i < 24; i++) for (const pitch of pitches) shots.push({kind: "side", angle: i / 24 * Math.PI * 2, pitch, cost: kind === "fight" ? 0.4 : 0.2});
    // From time to time, look through a drone. It must live long enough and stay near the action.
    if (flights < 4 && scene.start - onboard > 18 && kind !== "aerial") for (const unit of match.units) {
      if (unit.type !== "drone" || unit.fall < scene.end + 1) continue;
      if (kind === "fight") { if (!actors.slice(0, 2).includes(unit)) shots.push({kind: "drone", unit, cost: 0.2}); continue; }
      // In a calm moment, it shows the units that it flies over.
      const from = where(unit, middle, eye), seen = match.units.filter(u => {
        if (u === unit || u.type === "drone" || u.fall < scene.end) return false;
        const p = where(u, middle, b).clone(), far = Math.hypot(p.x - from.x, p.z - from.z);
        p.y += 0.12;
        return far > 0.8 && far < 9 && clear(from, p) < 0.02;
      }).sort((u, v) => where(u, middle, a).distanceTo(from) - where(v, middle, b).distanceTo(from)).slice(0, 3);
      if (seen.length) shots.push({kind: "drone", unit, seen, cost: -0.6 - 0.15 * seen.length});
    }
    if (kind === "calm" && actors.length > 1 && flights < 4 && scene.start - onboard > 18) {
      const goal = where(actors[1], middle, b).clone(), way = goal.clone().sub(where(actors[0], middle, a)).setY(0), far = clamp(way.length(), 4, 12);
      way.normalize();
      // Several approaches: straight along the duel, or from either side of it.
      for (const turn of [0, -0.45, 0.45, -0.9, 0.9, -1.4, 1.4]) {
        const line = way.clone().applyAxisAngle(THREE.Object3D.DEFAULT_UP, turn);
        const start = goal.clone().addScaledVector(line, -far - 2.4), stop = goal.clone().addScaledVector(line, -Math.max(2.6, far * 0.55));
        let top = 0;
        for (let i = 0; i <= 12; i++) { c.lerpVectors(start, stop, i / 12); top = Math.max(top, world.height(c.x, c.z)); }
        start.y = top + 1.5;
        stop.y = top + 0.8;
        shots.push({kind: "flight", from: start, to: stop, goal, cost: -0.5 + Math.abs(turn) * 0.1});
      }
    }
    let best = Infinity, chosen = shots[0];
    for (const shot of shots) {
      const share = 1 / scene.checks.length;
      let cost = shot.cost;
      if (before?.shot && shot.kind === before.shot.kind && shot.flip === before.shot.flip && shot.kind !== "drone") cost += 0.35;
      for (const {time, units, weight} of scene.checks) {
        place(scene, shot, time, eye, look);
        cost += Math.max(0, world.height(eye.x, eye.z) + 0.16 - eye.y) * 9;
        if (shot.kind === "drone" && !shot.seen) { const far = eye.distanceTo(look); cost += share * (Math.max(0, far - 6) * 0.2 + Math.max(0, 1 - far) * 2); }
        look.sub(eye).normalize();
        for (const u of shot.seen ?? (shot.kind === "flight" ? actors.slice(1, 2) : units)) {
          const p = where(u, time, b).clone();
          p.y += 0.12;
          cost += weight * Math.min(1.5, clear(eye, p) * 5) * 0.6;
          // Keep both duelists well inside the picture.
          cost += weight * 2.5 * Math.max(0, 0.88 - p.sub(eye).normalize().dot(look));
        }
      }
      place(scene, shot, middle, eye, look);
      // Blue stays on the left and red on the right, so that a cut never swaps the sides.
      const [u, v] = actors[0].team === 0 ? actors : [actors[1], actors[0]];
      look.sub(eye).normalize();
      if (u && v && u.team !== v.team && (kind === "fight" || shot.kind !== "drone") && shot.kind !== "flight") {
        const across = p => (p.x - eye.x) * -look.z + (p.z - eye.z) * look.x;
        if (across(where(u, middle, a)) > across(where(v, middle, b))) cost += before && before.actors.includes(u) && before.actors.includes(v) ? 1.4 : 0.8;
      }
      // Avoid looking straight into the sun, but keep some backlight.
      const toward = look.dot(SUN);
      cost += Math.max(0, toward - 0.55) * 2.2 + (shot.kind === "flight" ? 1.2 * Math.max(0, toward) : 0.25 * Math.abs(toward));
      if (cost < best) { best = cost; chosen = shot; }
    }
    return {...chosen, total: best};
  }

  // A tall screen steps back to keep the action in the picture, unless a hill would then hide it.
  function stepBack(scene) {
    const hidden = k => scene.checks.reduce((sum, {time}) => {
      place(scene, scene.shot, time, eye, look);
      eye.sub(look).multiplyScalar(k).add(look);
      return sum + clear(eye, look) + Math.max(0, world.height(eye.x, eye.z) + 0.16 - eye.y) * 9;
    }, 0), least = hidden(1);
    return [1.35, 1.25, 1.15].find(k => hidden(k) <= least + 0.02) ?? 1;
  }

  let current = null;
  return {
    scenes,
    // The drone that carries the camera, if any.
    carrier: () => current?.shot?.kind === "drone" ? current.shot.unit : null,
    // True during a fly-over by a camera drone that is not part of the match.
    flying: () => current?.shot?.kind === "flight",
    // Place the camera. Return true when the picture must cut instead of glide.
    frame(time, clock, at, target, aspect) {
      const scene = scenes.findLast(s => s.start <= time) ?? scenes[0], old = current;
      current = scene;
      const tall = aspect < 1;
      if (scene.kind === "opening") {
        const t = time / scene.end, angle = 2.75 + t * 0.35 + (time === 0 ? Math.sin(clock * 0.08) * 0.25 : 0), r = (25 - 10 * t) * (tall ? 1.35 : 1);
        target.set(0, 0, 1.5);
        at.set(Math.sin(angle) * r * 0.9, 6.5 - 3 * t, -Math.cos(angle) * r * 0.9);
      } else {
        place(scene, scene.shot, time, at, target);
        if (tall && scene.shot.kind !== "drone") at.sub(target).multiplyScalar(scene.back ??= stepBack(scene)).add(target);
      }
      return old !== scene;
    },
  };
}
