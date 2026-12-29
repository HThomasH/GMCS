// The match as continuous functions of time, rebuilt from the recorded ticks.
import * as THREE from "three";

const SPEED = {tank: 1, ship: 2, drone: 3};  // Cells per second. One tick is half a second.
const ease = t => t * t * (3 - 2 * t), clamp = (v, a, b) => Math.min(b, Math.max(a, v));

export function createMatch(data) {
  const {replay} = data, half = replay.size / 2, frames = replay.frames, last = frames.length - 1;
  const units = new Map(), deaths = [], moves = [], order = {tank: 0, ship: 0, drone: 0};
  let height = () => 0;
  for (const u of frames[0].units) {
    const team = replay.teams.indexOf(u.team);
    units.set(u.id, {id: u.id, type: u.type, team, max: u.max_health, health: [], moves: [], turns: [], shots: [], death: Infinity});
  }
  const count = {};
  for (const unit of units.values()) {
    const key = unit.team + unit.type;
    unit.number = count[key] = (count[key] ?? 0) + 1;
    order[unit.type]++;
    let before = null, cellSince = 0, turnEnd = -1;
    frames.forEach((frame, tick) => {
      const now = frame.units.find(u => u.id === unit.id);
      if (!now) {
        if (before) { unit.death = tick; deaths.push({unit, tick}); before = null; }
        unit.health.push(0);
        return;
      }
      unit.health.push(now.health);
      const at = new THREE.Vector2(now.cell[1] + 0.5 - half, now.cell[0] + 0.5 - half), heading = now.orientation * Math.PI / 180;
      if (!before) { unit.start = at; unit.heading = heading; }
      else {
        const from = unit.moves.at(-1)?.to ?? unit.start;
        let begin = tick - 1;
        if (!from.equals(at)) {
          begin = Math.max(cellSince, tick - from.distanceTo(at) / SPEED[unit.type] * 2);
          const move = {start: begin, end: tick, from, to: at};
          unit.moves.push(move);
          moves.push({unit, move});
          cellSince = tick;
        }
        if (now.orientation !== before.orientation) {
          const old = unit.turns.at(-1)?.to ?? unit.heading;
          const delta = ((heading - old + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
          const start = Math.max(turnEnd, begin - 0.4), end = Math.max(start + 0.35, begin + 0.45);
          unit.turns.push({start, end, from: old, to: old + delta});
          turnEnd = end;
        }
      }
      before = now;
    });
  }
  const shots = data.shots.map(([tick, from, to, damage]) => ({tick, from: units.get(String(from)), to: units.get(String(to)), damage}));
  // The simulator resolves every shot of a tick at once. Spread them inside their half second,
  // units that die in it first, so that the fight reads as continuous fire.
  for (const tick of new Set(shots.map(s => s.tick))) {
    const same = shots.filter(s => s.tick === tick).sort((a, b) => (a.from.death === tick ? 0 : 1) - (b.from.death === tick ? 0 : 1));
    same.forEach((shot, i) => { shot.time = tick - 0.46 + 0.9 * (i + 0.5 * Math.abs(Math.sin(tick * 12.9 + i * 7.3))) / same.length; });
    for (const shot of same) if (shot.from.death === tick) shot.time = tick - 0.46 + 0.05 * same.indexOf(shot);
  }
  for (const shot of shots) {
    shot.from.shots.push(shot);
    if (shot.to.death === shot.tick) shot.to.fall = Math.max(shot.to.fall ?? 0, shot.time);
  }
  for (const unit of units.values()) {
    unit.fall ??= unit.death;
    unit.hits = shots.filter(s => s.to === unit);
    unit.shots.sort((a, b) => a.time - b.time);
  }
  for (const shot of shots) shot.kills = shot.to.death === shot.tick && shot.time === shot.to.fall;
  shots.sort((a, b) => a.time - b.time);
  for (const death of deaths) death.time = death.unit.fall;
  // Health when the shells land. It equals the recorded health at the end of every tick.
  const health = (unit, time) => Math.max(0, unit.max - unit.hits.reduce((sum, s) => sum + (s.time <= time ? s.damage : 0), 0));
  for (const unit of units.values()) unit.health.forEach((value, tick) => {
    if (health(unit, tick + 0.47) !== value) throw new Error(`Health of unit ${unit.id} differs at tick ${tick}`);
  });

  const latest = (list, time) => {
    let low = 0, high = list.length;
    while (low < high) { const mid = (low + high) >> 1; if (list[mid].start <= time) low = mid + 1; else high = mid; }
    return list[low - 1];
  };
  const flat = (unit, time, out) => {
    const move = latest(unit.moves, time);
    if (!move) return out.set(unit.start.x, 0, unit.start.y);
    const s = clamp((time - move.start) / (move.end - move.start), 0, 1);
    return out.set(move.from.x + (move.to.x - move.from.x) * s, 0, move.from.y + (move.to.y - move.from.y) * s);
  };
  // Vehicles have mass: average the recorded path over a short time to round corners, starts and stops.
  const SPREAD = {tank: 0.8, ship: 1.7, drone: 1.3}, WEIGHTS = [1, 2, 3, 2, 1], probe = new THREE.Vector3(), spot = new THREE.Vector3();
  const glide = (unit, time, out) => {
    const t = Math.min(time, unit.fall);
    let x = 0, z = 0;
    WEIGHTS.forEach((w, i) => { flat(unit, t + (i - 2) / 2 * SPREAD[unit.type], probe); x += probe.x * w / 9; z += probe.z * w / 9; });
    return out.set(x, 0, z);
  };
  const cruise = (x, z) => {
    let top = 0;
    for (const [a, b] of [[0, 0], [0.8, 0], [-0.8, 0], [0, 0.8], [0, -0.8]]) top += Math.max(0, height(x + a, z + b)) / 5;
    return Math.max(top, height(x, z) * 0.85) + 0.72;
  };
  // Drones climb before the relief and come down after it: take the highest point nearby, then smooth it.
  const altitude = unit => {
    const raw = Array.from({length: replay.frames.length * 10 + 1}, (_, i) => { glide(unit, i / 10, spot); return cruise(spot.x, spot.z); });
    const near = (list, i, reach, f, start) => { let v = start; for (let j = i - reach; j <= i + reach; j++) v = f(v, list[clamp(j, 0, list.length - 1)], j - i); return v; };
    const high = raw.map((_, i) => near(raw, i, 18, (top, v) => Math.max(top, v), 0));
    return high.map((_, i) => near(high, i, 18, (sum, v, d) => sum + v * (19 - Math.abs(d)) / 361, 0));
  };
  const position = (unit, time, out = new THREE.Vector3()) => {
    glide(unit, time, out);
    const ground = height(out.x, out.z), dead = time - unit.fall;
    if (unit.type === "tank") out.y = ground;
    else if (unit.type === "ship") out.y = dead > 0 ? -0.34 * ease(clamp(dead / 14, 0, 1)) : 0;
    else {
      const track = unit.air ??= altitude(unit), k = clamp(Math.min(time, unit.fall) * 10, 0, track.length - 1), i = Math.min(track.length - 2, Math.floor(k));
      const air = track[i] + (track[i + 1] - track[i]) * (k - i);
      if (dead > 0) { const h = heading(unit, unit.fall), s = Math.min(dead, 1.6) * 0.16; out.x += Math.sin(h) * s; out.z -= Math.cos(h) * s; }
      out.y = dead > 0 ? Math.max(Math.max(height(out.x, out.z), -0.3) + 0.02, air - 0.3 * dead * dead) : air;
    }
    return out;
  };
  const turned = (unit, time) => {
    const turn = latest(unit.turns, time);
    if (!turn) return unit.heading;
    return turn.from + (turn.to - turn.from) * ease(clamp((time - turn.start) / (turn.end - turn.start), 0, 1));
  };
  const heading = (unit, time) => {
    const t = Math.min(time, unit.fall);
    let sum = 0;
    WEIGHTS.forEach((w, i) => { sum += turned(unit, t + (i - 2) / 2 * SPREAD[unit.type]) * w / 9; });
    return sum;
  };
  // Turrets follow the nearest enemy that the unit really sees, and its target when it fires.
  const STEP = 0.125, RATE = {tank: 0.95, ship: 0.8, drone: 2.4};
  const track = unit => {
    const list = [], count = Math.ceil(last / STEP) + 1, me = new THREE.Vector3(), them = new THREE.Vector3();
    let yaw = 0;
    for (let i = 0; i < count; i++) {
      const time = i * STEP;
      if (time < unit.fall) {
        const shot = unit.shots.find(s => s.time > time - 0.5 && s.time < time + 2.4);
        glide(unit, time, me);
        let goal = shot && glide(shot.to, Math.min(time, shot.time), them);
        if (!goal) {
          let near = Infinity;
          for (const id of frames[Math.floor(time)].observers[unit.id]?.current ?? []) {
            const other = units.get(String(id));
            if (!other || other.team === unit.team || other.fall <= time) continue;
            const d = glide(other, time, probe2).distanceTo(me);
            if (d < near) { near = d; goal = them.copy(probe2); }
          }
        }
        const wish = goal ? Math.atan2(goal.x - me.x, -(goal.z - me.z)) - heading(unit, time) : 0.35 * Math.sin(time * 0.11 + unit.number * 2.1 + unit.team);
        const gap = Math.atan2(Math.sin(wish - yaw), Math.cos(wish - yaw)), rate = RATE[unit.type] * STEP * (goal ? 1 : 0.3);
        yaw += clamp(gap * 0.4, -rate, rate);
      }
      list.push(yaw);
    }
    return list;
  };
  const probe2 = new THREE.Vector3();
  const aim = (unit, time) => {
    unit.track ??= track(unit);
    const t = clamp(time / STEP, 0, unit.track.length - 1.001), i = Math.floor(t);
    return unit.track[i] + (unit.track[i + 1] - unit.track[i]) * (t - i);
  };
  const muzzle = (unit, time, goal) => {
    const p = position(unit, time), h = heading(unit, time), {muzzle: [reach, up], mount = 0} = unit.model;
    if (mount) { p.x -= Math.sin(h) * mount; p.z += Math.cos(h) * mount; }
    const d = Math.atan2(goal.x - p.x, -(goal.z - p.z));
    return p.add(new THREE.Vector3(Math.sin(d) * reach, up, -Math.cos(d) * reach));
  };
  deaths.sort((a, b) => a.time - b.time);
  return {units: [...units.values()], byId: units, shots, deaths, moves, last, frames, position, heading, aim, muzzle, health,
    wreck: unit => position(unit, unit.fall + 60), setHeight: f => { height = f; }};
}
