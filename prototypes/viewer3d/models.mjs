// Real vehicles and trees, published on Sketchfab under CC BY 4.0. See CREDITS.md.
// `turn` maps the source axes to -z forward, y up. Boxes are relative to the whole model:
// x from left to right, y from bottom to top, z from front to back.
const middle = (a, b, axis) => (a[axis] + b[axis]) / 2;

export const MODELS = {
  abrams: {
    id: "2577a4ec", turn: (x, y, z) => [-z, y, x], length: 0.98, texture: 2048,
    part: (a, b) => a[1] > 0.37 && b[1] < 0.47 && a[0] > 0.44 && b[0] < 0.56 && a[2] < 0.1 ? "gun" : a[1] > 0.3 && b[1] > 0.33 && a[2] > 0.25 && middle(a, b, 2) < 0.87 ? "turret" : "hull",
    pivots: {turret: [0.5, 0.3, 0.58], gun: [0.5, 0.42, 0.42]},
  },
  t90: {
    id: "9bb8af88", turn: (x, y, z) => [z, y, -x], length: 0.98, triangles: 60000,
    paint: name => ["lambert3", "lambert16", "lambert15", "lambert23"].includes(name),
    part: (a, b) => a[0] > 0.42 && b[0] < 0.58 && a[2] < 0.3 && a[1] > 0.3 && b[2] < 0.6 ? "gun" : (a[1] > 0.29 || b[1] > 0.4) && middle(a, b, 2) > 0.3 && middle(a, b, 2) < 0.84 ? "turret" : "hull",
    pivots: {turret: [0.5, 0.3, 0.57], gun: [0.5, 0.36, 0.42]},
  },
  burke: {
    id: "17be09c3", turn: (x, y, z) => [-x, y, -z], length: 1.9, sink: 0.17, texture: 2048,
    part: (a, b) => a[1] > 0.32 && a[0] > 0.42 && b[0] < 0.58 && a[2] > 0.14 && b[2] < 0.225 ? "turret" : "hull",
    pivots: {turret: [0.5, 0.33, 0.205]},
  },
  lider: {
    id: "dc650194", turn: (x, y, z) => [x, y, z], length: 1.9, sink: 0.2, triangles: 70000,
    paint: name => name === "Hull" || name === "Radome",
    part: (a, b) => a[1] > 0.3 && a[0] > 0.3 && b[0] < 0.7 && a[2] > 0.1 && b[2] < 0.28 ? "turret" : "hull",
    pivots: {turret: [0.5, 0.4, 0.2]},
  },
  matrice: {
    id: "6677d02d", turn: (x, y, z) => [-x, y, -z], length: 0.5, triangles: 34000,
    paint: () => false, drop: name => /^lambert3[2-5]$|Copper/.test(name),
    part: (a, b, name, count) => {
      if (name === "lambert19" && count > 5000) return "drop";  // Hidden motor windings.
      const x = middle(a, b, 0), z = middle(a, b, 2);
      if (name === "lambert20" && Math.abs(x - 0.5) > 0.16) return `rotor${(x > 0.5 ? 1 : 0) + (z > 0.5 ? 2 : 0)}`;
      return b[1] < 0.42 && a[0] > 0.38 && b[0] < 0.62 && b[2] < 0.47 ? "turret" : "hull";
    },
    pivots: {turret: [0.5, 0.4, 0.36], rotor0: [0.12, 0.6, 0.215], rotor1: [0.88, 0.6, 0.215], rotor2: [0.175, 0.6, 0.79], rotor3: [0.825, 0.6, 0.79]},
  },
  fir: {id: "3f39aa54", turn: (x, y, z) => [x, y, z], height: 1, texture: 1024},
  pine: {id: "d45218a3", turn: (x, y, z) => [x, y, z], height: 1, texture: 1024},
  birch: {id: "aa842dff", turn: (x, y, z) => [x, y, z], height: 1, texture: 512},
};
