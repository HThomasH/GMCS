// The vehicles: real models with moving turrets, guns and rotors.
import * as THREE from "three";

export const SCALE = 0.64;  // A tank is about 10 m long and a cell about 16 m wide.
const TYPES = {
  tank: {files: ["abrams", "t90"], muzzle: [0.34, 0.112], ring: 0.36, tag: 0.33},
  ship: {files: ["burke", "lider"], muzzle: [0.1, 0.15], mount: -0.36, ring: 0.64, tag: 0.46},
  drone: {files: ["matrice", "matrice"], muzzle: [0.05, -0.02], ring: 0.24, tag: 0.17},
};
// Base paint, second and third camouflage colors, and how much each covers.
const PAINT = {
  t90: [0x4a5136, 0x6d6143, 0x25261f], lider: [0x7d858a, 0x5f676d, 0x6b7277], matrice: [0x2b2d30, 0x2b2d30, 0x2b2d30],
};

const PAINT_GLSL = `
  uniform sampler2D uNoise; uniform vec3 uPaint[3], uMark; uniform float uWreck, uCamo; varying vec3 vPart;
  vec3 weather(vec3 c, float mask) {
    vec4 a = texture2D(uNoise, vPart.zy * 0.55 + vPart.x * 0.35), b = texture2D(uNoise, vPart.xz * 2.7 + vPart.y);
    if (uCamo > 0.0 && mask > 0.5) {
      float p = texture2D(uNoise, vPart.xz * 0.62 + vPart.y * 0.3).r, q = texture2D(uNoise, vPart.zx * 0.71 + 0.37).g;
      vec3 coat = mix(uPaint[0], uPaint[1], smoothstep(0.53, 0.55, p));
      coat = mix(coat, uPaint[2], smoothstep(0.57, 0.585, q));
      c = coat * (0.5 + 0.5 * min(c.g / 0.14, 1.25));
    }
    float grime = smoothstep(0.35, 0.75, b.b * 0.6 + a.a * 0.4);
    c *= mix(1.0, 0.68, grime);
    return c;
  }`;

function dress(source, name, noise, wreck, mark) {
  const material = source.clone(), painted = Boolean(PAINT[name]);
  material.side = THREE.DoubleSide;
  if (material.transparent) { material.transparent = false; material.alphaTest = 0.4; }
  if (painted) {
    material.vertexColors = true;
    material.roughness = name === "matrice" ? 0.45 : 0.72;
    material.metalness = name === "matrice" ? 0.25 : 0.18;
  }
  if (source.name === "Material_002") { material.color.setScalar(0.4); material.metalness = 0.3; }
  if (name === "burke") { material.metalness = 0.15; material.roughness = 0.75; }
  const uniforms = {
    uNoise: {value: noise}, uWreck: wreck, uMark: {value: mark}, uCamo: {value: painted ? 1 : 0},
    uPaint: {value: (PAINT[name] ?? [0, 0, 0]).map(v => new THREE.Color(v))},
  };
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vPart;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvPart = transformed;");
    shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `#include <common>\n${PAINT_GLSL}`)
      .replace("#include <color_fragment>", `
        #ifdef USE_COLOR_ALPHA
          vec3 base = min(vColor.rgb * vColor.rgb, vec3(0.45)); float mask = vColor.a; if (mask < 0.5) base *= 0.6;
        #else
          vec3 base = diffuseColor.rgb; float mask = 0.0;
        #endif
        diffuseColor.rgb = weather(base, mask);
        float soot = texture2D(uNoise, vPart.xz * 1.7 + vPart.y).g;
        diffuseColor.rgb = mix(diffuseColor.rgb, mix(vec3(0.012, 0.011, 0.010), vec3(0.075, 0.045, 0.028), smoothstep(0.5, 0.75, soot)), uWreck * 0.94);`)
      .replace("#include <roughnessmap_fragment>", "#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 1.0, uWreck * 0.8);");
  };
  material.customProgramCacheKey = () => `unit-${painted}`;
  return material;
}

export function createUnit(type, team, assets, noise, color) {
  const spec = TYPES[type], name = spec.files[team], root = new THREE.Group(), wreck = {value: 0}, materials = new Map(), parts = {};
  const model = assets.models[name].clone(true);
  model.traverse(node => {
    if (["turret", "gun"].includes(node.name) || node.name.startsWith("rotor")) parts[node.name] = node;
    if (!node.isMesh) return;
    if (!materials.has(node.material)) materials.set(node.material, dress(node.material, name, noise, wreck, color));
    node.material = materials.get(node.material);
    node.castShadow = node.receiveShadow = true;
  });
  model.scale.setScalar(SCALE);
  root.add(model);
  root.updateMatrixWorld(true);
  const {turret} = parts;
  if (parts.gun) turret.attach(parts.gun);
  // A small strobe in the team color, as on real vehicles, tells the sides apart from afar.
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.0032, 8, 6), new THREE.MeshBasicMaterial({color: color.clone().multiplyScalar(4)}));
  beacon.position.set(0, {tank: 0.185, ship: 0.345, drone: 0.143}[type], {tank: 0.06, ship: type === "ship" && team ? -0.02 : -0.13, drone: 0.05}[type]);
  root.add(beacon);
  const rotors = [0, 1, 2, 3].map(i => parts[`rotor${i}`]).filter(Boolean);
  if (rotors.length) {
    const disc = new THREE.MeshBasicMaterial({color: 0x20242a, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false});
    for (const rotor of rotors) {
      const blur = new THREE.Mesh(new THREE.CircleGeometry(0.118, 32).rotateX(-Math.PI / 2), disc);
      blur.position.copy(rotor.position).multiplyScalar(SCALE);
      blur.position.y -= 0.002;
      blur.scale.setScalar(SCALE);
      root.add(blur);
    }
  }
  return {root, turret, gun: parts.gun, rotors, rest: parts.gun?.position.clone(), beacon, ...spec,
    setWreck: value => { wreck.value = value; beacon.visible = !value; }};
}
