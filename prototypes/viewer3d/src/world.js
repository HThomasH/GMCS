// Terrain, sea, sky and vegetation, shaped by the replay's terrain grid and covered with photographs.
import * as THREE from "three";

export const SUN = new THREE.Vector3(-0.72, 0.4, 0.56).normalize();
// The sun in the sky photograph, as a fraction of its width.
const SUN_U = 0.638;
const LAND = 0, WATER = 1, MOUNTAIN = 2;

export function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Tileable value noise with four independent channels, used by every shader.
function noisePixels(size) {
  const rng = random(7), out = new Float32Array(size * size * 4);
  for (let c = 0; c < 4; c++) {
    let amplitude = 0.5, total = 0;
    for (let cells = 4 << (c === 3 ? 2 : 0); cells <= size / 2; cells *= 2) {
      const lattice = Float32Array.from({length: cells * cells}, rng);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
        const u = x / size * cells, v = y / size * cells, i = Math.floor(u), j = Math.floor(v);
        const fx = u - i, fy = v - j, a = fx * fx * (3 - 2 * fx), b = fy * fy * (3 - 2 * fy);
        const at = (p, q) => lattice[(q % cells) * cells + (p % cells)];
        const top = at(i, j) * (1 - a) + at(i + 1, j) * a;
        const low = at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a;
        out[(y * size + x) * 4 + c] += amplitude * (top * (1 - b) + low * b);
      }
      total += amplitude;
      amplitude *= 0.55;
    }
    for (let k = c; k < out.length; k += 4) out[k] /= total;
  }
  return out;
}

export const SKY_GLSL = `
  uniform sampler2D uNoise, uSky; uniform vec3 uSun; uniform float uTime;
  vec3 skyColor(vec3 d, float blur) {
    float turn = (atan(d.x, -d.z) - atan(uSun.x, -uSun.z)) / 6.2831853;
    vec3 c = textureLod(uSky, vec2(fract(turn + ${SUN_U}), clamp(asin(clamp(d.y, 0.0, 1.0)) / 1.5707963, 0.004, 0.996)), blur).rgb;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(l), c, 0.72);
    return c * (0.82 + 1.5 * l * l * l);
  }`;

// Colored fields of view, shared by the ground and the sea.
export const VISION_GLSL = `
  uniform sampler2D uVision; uniform float uSize, uGrid; uniform vec3 uTeam[2];
  vec4 cellAt(vec2 c) {
    if (c.x < 0.0 || c.y < 0.0 || c.x >= uSize || c.y >= uSize) return vec4(0.0);
    return texture2D(uVision, (c + 0.5) / uSize);
  }
  vec3 applyVision(vec3 color, vec2 world) {
    vec2 g = world + uSize * 0.5, cell = floor(g), f = fract(g);
    vec4 here = cellAt(cell);
    if (g.x > 0.0 && g.y > 0.0 && g.x < uSize && g.y < uSize) color *= mix(1.0, 0.32, here.b);
    vec4 l = cellAt(cell - vec2(1, 0)), r = cellAt(cell + vec2(1, 0));
    vec4 u = cellAt(cell - vec2(0, 1)), d = cellAt(cell + vec2(0, 1));
    float w = max(fwidth(g.x), fwidth(g.y));
    for (int t = 0; t < 2; t++) {
      float inside = t == 0 ? here.r : here.g;
      vec4 near = t == 0 ? vec4(l.r, r.r, u.r, d.r) : vec4(l.g, r.g, u.g, d.g);
      if (inside > 0.5) {
        vec4 e = (1.0 - near) * (1.0 - smoothstep(vec4(0.035), vec4(0.035 + w * 1.5),
                                                  vec4(f.x, 1.0 - f.x, f.y, 1.0 - f.y)));
        float edge = max(max(e.x, e.y), max(e.z, e.w));
        float k = t == 0 ? g.x + g.y : g.x - g.y;
        float hatch = smoothstep(0.42, 0.5, abs(fract(k * 1.5) - 0.5));
        color = mix(color, uTeam[t], 0.07 + 0.08 * hatch);
        color = mix(color, uTeam[t] * 1.5, edge * 0.8);
      }
    }
    vec2 q = min(f, 1.0 - f);
    return color * (1.0 - uGrid * 0.35 * (1.0 - smoothstep(0.008, 0.008 + w * 1.4, min(q.x, q.y))));
  }`;

export function createWorld(scene, replay, teams, assets) {
  const n = replay.size, cells = replay.terrain, half = n / 2;
  const pixels = noisePixels(256);
  const noiseAt = (x, y, c) => {
    const u = ((x % 1) + 1) % 1 * 256, v = ((y % 1) + 1) % 1 * 256, i = Math.floor(u), j = Math.floor(v);
    const a = u - i, b = v - j, at = (p, q) => pixels[((q & 255) * 256 + (p & 255)) * 4 + c];
    return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b;
  };
  const noise = new THREE.DataTexture(Uint8Array.from(pixels, v => v * 255), 256, 256);
  noise.wrapS = noise.wrapT = THREE.RepeatWrapping;
  noise.minFilter = THREE.LinearMipmapLinearFilter;
  noise.magFilter = THREE.LinearFilter;
  noise.generateMipmaps = true;
  noise.anisotropy = 8;
  noise.needsUpdate = true;

  // Smooth the grid, so that coasts and slopes do not follow square cells.
  const code = (r, c) => r < 0 || c < 0 || r >= n || c >= n ? WATER : cells[r * n + c];
  const mask = (x, z, test) => {
    const c0 = Math.floor(x), r0 = Math.floor(z);
    let sum = 0, total = 0;
    for (let r = r0 - 2; r <= r0 + 2; r++) for (let c = c0 - 2; c <= c0 + 2; c++) {
      const w = Math.exp(-((x - c - 0.5) ** 2 + (z - r - 0.5) ** 2) / 0.36);
      total += w;
      if (test(code(r, c))) sum += w;
    }
    return sum / total;
  };
  const smooth = (a, b, v) => { const t = Math.min(1, Math.max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
  // Distance in cells to the edge of a mountain: positive inside, negative outside.
  const inside = (x, z) => {
    const c0 = Math.floor(x), r0 = Math.floor(z), rock = code(r0, c0) === MOUNTAIN;
    for (let reach = 1, best = 9; ; reach += 2) {
      for (let r = r0 - reach; r <= r0 + reach; r++) for (let c = c0 - reach; c <= c0 + reach; c++) {
        if ((code(r, c) === MOUNTAIN) !== rock) best = Math.min(best, Math.hypot(Math.max(r - z, 0, z - r - 1), Math.max(c - x, 0, x - c - 1)));
      }
      if (best <= reach || !rock || reach > 4) return rock ? best : -best;
    }
  };
  const ridged = (x, z, k, c) => 1 - Math.abs(noiseAt(x * k, z * k, c) * 2 - 1);
  // Mountains rise from their edge to a crest, higher when they are wider.
  const raw = (x, z) => {
    const wx = x + (noiseAt(x * 0.06, z * 0.06, 0) - 0.5) * 0.9, wz = z + (noiseAt(x * 0.06, z * 0.06, 1) - 0.5) * 0.9;
    const land = mask(wx, wz, v => v !== WATER);
    const h = -1.1 + 1.3 * smooth(0.18, 0.72, land) + (noiseAt(x * 0.05, z * 0.05, 2) - 0.5) * 0.5 * smooth(0.6, 1, land)
      + (ridged(x, z, 1.15, 3) - 0.6) * 0.02 * smooth(0.5, 1, land);
    const d = inside(wx + (noiseAt(x * 0.17, z * 0.17, 2) - 0.5) * 0.7, wz + (noiseAt(x * 0.17, z * 0.17, 3) - 0.5) * 0.7);
    if (d < -0.5) return [h, 0];
    const crest = 0.62 + 0.75 * ridged(x, z, 0.085, 1) * ridged(x, z, 0.19, 0), up = Math.max(0, d);
    const rise = 0.14 * smooth(-0.5, 0.25, d) + 1.55 * crest * up ** 0.9;
    return [h + rise * (0.86 + 0.28 * ridged(x, z, 0.31, 2)) + 0.1 * smooth(0, 0.8, d) * (ridged(x, z, 0.8, 0) - 0.5), smooth(-0.5, 0, d)];
  };

  const step = 11, side = n * step + 1, heights = new Float32Array(side * side);
  const rocky = new Float32Array(side * side), hold = rocky.map((_, k) => 0.7 + 1.6 * noiseAt((k % side) / step * 0.23, Math.floor(k / side) / step * 0.23, 1));
  for (let j = 0; j < side; j++) for (let i = 0; i < side; i++) [heights[j * side + i], rocky[j * side + i]] = raw(i / step, j / step);
  const crags = rocky.map((_, k) => {
    const x = k % side / step, z = Math.floor(k / side) / step, d = Math.max(0, heights[k] - 0.2);
    return Math.min(1, d * 1.5) * (0.17 * (ridged(x, z, 0.62, 0) ** 2 - 0.35) + 0.09 * (ridged(x, z, 1.4, 1) - 0.5) + 0.05 * (ridged(x, z, 3.1, 3) - 0.5));
  });
  erode(heights, rocky, hold, crags, side, step);
  const height = (x, z) => {
    const u = Math.min(side - 1.001, Math.max(0, (x + half) * step)), v = Math.min(side - 1.001, Math.max(0, (z + half) * step));
    const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, k = j * side + i;
    return (heights[k] * (1 - a) + heights[k + 1] * a) * (1 - b) + (heights[k + side] * (1 - a) + heights[k + side + 1] * a) * b;
  };
  const heightMap = new THREE.DataTexture(Uint16Array.from(heights, THREE.DataUtils.toHalfFloat), side, side, THREE.RedFormat, THREE.HalfFloatType);
  heightMap.minFilter = heightMap.magFilter = THREE.LinearFilter;
  heightMap.needsUpdate = true;

  const vision = new THREE.DataTexture(new Uint8Array(n * n * 4), n, n);
  vision.minFilter = vision.magFilter = THREE.NearestFilter;
  const burns = Array.from({length: 16}, () => new THREE.Vector4(0, 0, 1e9, 0));
  const uniforms = {
    uNoise: {value: noise}, uSun: {value: SUN}, uTime: {value: 0}, uTick: {value: 0},
    uVision: {value: vision}, uSize: {value: n}, uGrid: {value: 0}, uTeam: {value: teams},
    uHeight: {value: heightMap}, uBurn: {value: burns}, uSky: {value: assets.images.sky}, uFocus: {value: new THREE.Vector3()},
  };
  const photos = Object.fromEntries(["grass", "dirt", "rock", "sand", "meadow", "alpine"].flatMap(name => [
    [`t_${name}`, {value: assets.images[name]}], [`n_${name}`, {value: assets.images[`${name}-normal`]}]]).filter(([, v]) => v.value));

  const geometry = new THREE.PlaneGeometry(n, n, side - 1, side - 1).rotateX(-Math.PI / 2);
  geometry.attributes.position.array.forEach((_, k, a) => { if (k % 3 === 1) a[k] = heights[(k - 1) / 3]; });
  geometry.computeVertexNormals();
  const ground = new THREE.MeshStandardMaterial({roughness: 0.95, metalness: 0});
  ground.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms, photos);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vWorld; varying vec3 vUp;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWorld = position; vUp = normal;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
        varying vec3 vWorld; varying vec3 vUp;
        uniform sampler2D uNoise, t_grass, t_dirt, t_rock, t_sand, t_meadow, t_alpine, n_grass, n_dirt, n_rock, n_meadow, n_alpine;
        uniform float uTick; uniform vec4 uBurn[16];
        vec4 gWeight; float gRough;
        // Two scales of the same photograph hide its repetition.
        vec3 layer(sampler2D t, vec2 p) { return mix(texture2D(t, p).rgb, texture2D(t, p.yx * 0.29 + 0.4).rgb, 0.42); }
        // Fine grain of a photograph, around 1, for what is close to the camera.
        vec3 grain(sampler2D t, vec2 p, vec3 mean) { return texture2D(t, p).rgb / mean; }
        // Project a photograph from three sides. Explicit derivatives allow it inside a branch.
        vec3 dxW, dyW, side3;
        vec3 tri(sampler2D t, float k) {
          return textureGrad(t, vWorld.zy * k, dxW.zy * k, dyW.zy * k).rgb * side3.x + textureGrad(t, vWorld.xy * k, dxW.xy * k, dyW.xy * k).rgb * side3.z
            + textureGrad(t, vWorld.xz * k, dxW.xz * k, dyW.xz * k).rgb * side3.y;
        }
        vec3 bump(sampler2D t, float k) {
          vec3 x = textureGrad(t, vWorld.zy * k, dxW.zy * k, dyW.zy * k).xyz * 2.0 - 1.0, z = textureGrad(t, vWorld.xy * k, dxW.xy * k, dyW.xy * k).xyz * 2.0 - 1.0,
            y = textureGrad(t, vWorld.xz * k, dxW.xz * k, dyW.xz * k).xyz * 2.0 - 1.0;
          return vec3(0.0, x.y, x.x) * side3.x + vec3(z.x, z.y, 0.0) * side3.z + vec3(y.x, 0.0, -y.y) * side3.y;
        }
        vec3 tilt(sampler2D t, vec2 p) { return texture2D(t, p).xyz * 2.0 - 1.0; }
        ${VISION_GLSL}`)
      .replace("#include <color_fragment>", `
        vec4 big = texture2D(uNoise, vWorld.xz * 0.045), mid = texture2D(uNoise, vWorld.xz * 0.31), tiny = texture2D(uNoise, vWorld.xz * 1.9);
        vec3 up = normalize(vUp), side = pow(abs(up), vec3(4.0)); side /= side.x + side.y + side.z;
        dxW = dFdx(vWorld); dyW = dFdy(vWorld); side3 = side;
        float slope = 1.0 - up.y, h = vWorld.y + (mid.r - 0.5) * 0.1;
        vec2 q = vWorld.xz * 1.15;
        float close = 1.0 - smoothstep(1.5, 7.0, length(vWorld - cameraPosition));
        vec2 m = vWorld.xz * 0.37;
        vec3 meadow = layer(t_meadow, m), grass = layer(t_grass, q * 1.7);
        grass = mix(meadow * vec3(0.78, 0.86, 0.95), grass * vec3(0.62, 0.62, 0.42) * (0.5 + 1.7 * dot(meadow, vec3(0.6))), 0.45);
        grass = mix(grass, grass * vec3(1.12, 1.02, 0.78), smoothstep(0.4, 0.7, big.g)) * mix(vec3(1.0), grain(t_grass, q * 5.3, vec3(0.288,0.245,0.116)), 0.75 * close);
        vec3 dirt = layer(t_dirt, q * 1.4) * vec3(0.46, 0.50, 0.54) * mix(vec3(1.0), grain(t_dirt, q * 4.1, vec3(0.307,0.178,0.080)), 0.7 * close);
        vec3 sand = layer(t_sand, q * 0.6) * vec3(0.98, 0.88, 0.72);
        float kd = smoothstep(0.50, 0.60, mid.g * 0.55 + big.r * 0.45 + (dirt.r - grass.g) * 0.12);
        float ks = 1.0 - smoothstep(0.045, 0.13, h + (tiny.g - 0.5) * 0.05);
        float kr = clamp(smoothstep(0.13, 0.25, slope + (mid.r - 0.5) * 0.14 + (tiny.r - 0.5) * 0.08) + smoothstep(0.8, 1.4, h + (mid.g - 0.5) * 0.9), 0.0, 1.0);
        vec3 c = mix(mix(grass, dirt, kd), sand, ks);
        if (kr > 0.01) {
          vec3 chip = tri(t_rock, 3.7) / vec3(0.231,0.145,0.083), alp = tri(t_alpine, 0.45), rock = mix(tri(t_rock, 1.1), tri(t_rock, 0.32), 0.42) * (0.5 + 0.85 * mid.a);
          rock = mix(rock, vec3(dot(rock, vec3(0.33))), 0.55) * vec3(0.80, 0.80, 0.81) * mix(vec3(1.0), chip, 0.6 + 0.3 * close);
          rock *= mix(1.0, dot(alp, vec3(1.35)) + 0.25, 0.75);
          rock *= mix(0.8, 1.08, smoothstep(0.35, 0.65, textureLod(uNoise, vec2((vWorld.x + vWorld.z) * 0.05, vWorld.y * 0.9), 0.0).r));  // Strata.
          // Ledges and lower slopes: rock and moss seen from the air.
          float ka = (1.0 - smoothstep(0.28, 0.46, slope + (mid.g - 0.5) * 0.25)) * (1.0 - smoothstep(0.9, 1.7, h + (mid.r - 0.5) * 0.8));
          c = mix(c, mix(rock, alp * vec3(0.92, 0.95, 1.0) * mix(vec3(1.0), chip, 0.6 * close), ka), kr);
        }
        gWeight = vec4((1.0 - kd) * (1.0 - ks) * (1.0 - kr), kd * (1.0 - ks) * (1.0 - kr), kr, ks * (1.0 - kr));
        float wet = 1.0 - smoothstep(-0.02, 0.055, h);
        c *= mix(1.0, 0.42, wet); gRough = mix(0.94, 0.35, wet);
        for (int i = 0; i < 16; i++) {
          float age = uTick - uBurn[i].z;
          if (age > 0.0) {
            float r = length(vWorld.xz - uBurn[i].xy) + (mid.g - 0.5) * 0.7;
            c *= mix(1.0, 0.13, smoothstep(uBurn[i].w, uBurn[i].w * 0.25, r) * min(age * 3.0, 1.0));
          }
        }
        diffuseColor.rgb = c;`)
      .replace("#include <normal_fragment_maps>", `#include <normal_fragment_maps>
        vec3 flatN = (tilt(n_grass, q * 1.7) + tilt(n_grass, q * 5.3) * close * 0.8 + tilt(n_meadow, m) * 0.7) * gWeight.x + (tilt(n_dirt, q * 1.4) + tilt(n_dirt, q * 4.1) * close * 0.7) * gWeight.y;
        vec3 bend = vec3(flatN.x, 0.0, -flatN.y) * 1.1;
        if (gWeight.z > 0.01) bend += (mix(bump(n_rock, 1.1), bump(n_alpine, 0.45), 0.5) + bump(n_rock, 3.7) * 0.5 * close) * gWeight.z * 2.3;
        normal = normalize(normal + (viewMatrix * vec4(bend, 0.0)).xyz);`)
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = gRough;")
      .replace("#include <opaque_fragment>", `outgoingLight = applyVision(outgoingLight, vWorld.xz);
        #include <opaque_fragment>`);
  };
  const terrain = new THREE.Mesh(geometry, ground);
  terrain.receiveShadow = terrain.castShadow = true;
  scene.add(terrain);

  const sea = new THREE.Mesh(new THREE.PlaneGeometry(900, 900).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    uniforms, transparent: true,
    vertexShader: "varying vec3 vWorld; void main() { vWorld = position; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.0); }",
    fragmentShader: `
      varying vec3 vWorld; uniform sampler2D uHeight; ${SKY_GLSL} ${VISION_GLSL}
      vec2 slopeAt(vec2 p, float k, vec2 move) {
        vec2 e = vec2(1.0 / 256.0, 0.0), q = p * k + move * uTime;
        return vec2(texture2D(uNoise, q + e.xy).g - texture2D(uNoise, q - e.xy).g,
                    texture2D(uNoise, q + e.yx).g - texture2D(uNoise, q - e.yx).g);
      }
      void main() {
        vec2 p = vWorld.xz, map = (p + uSize * 0.5) / uSize;
        float inside = step(0.0, map.x) * step(0.0, map.y) * step(map.x, 1.0) * step(map.y, 1.0);
        float depth = inside > 0.5 ? -texture2D(uHeight, map).r : 1.1;
        vec3 v = cameraPosition - vWorld; float far = length(v); v /= far;
        vec2 s = slopeAt(p, 0.055, vec2(0.004, 0.003)) * 1.6 + slopeAt(p, 0.17, vec2(-0.009, 0.006)) * 1.1
               + slopeAt(p, 0.53, vec2(0.016, -0.013)) * 0.7 + slopeAt(p, 1.7, vec2(-0.03, 0.024)) * 0.35;
        s *= 1.0 / (1.0 + far * 0.018);
        vec3 nrm = normalize(vec3(-s.x, 1.0, -s.y) * vec3(2.4, 1.0, 2.4));
        vec3 r = reflect(-v, nrm); r.y = abs(r.y);
        float fresnel = 0.03 + 0.97 * pow(1.0 - max(dot(v, nrm), 0.0), 5.0);
        vec3 body = mix(vec3(0.055, 0.17, 0.165), vec3(0.006, 0.030, 0.046), smoothstep(0.05, 1.0, depth));
        body *= 0.75 + 0.7 * max(dot(nrm, uSun), 0.0);
        vec3 c = mix(body, min(skyColor(r, 2.5), vec3(1.6)), fresnel * 0.92);
        c += vec3(1.0, 0.86, 0.66) * pow(max(dot(r, uSun), 0.0), 420.0) * 6.0;
        float f = texture2D(uNoise, p * 0.4 + uTime * 0.01).b, bands = sin(depth * 26.0 + uTime * 1.1 + f * 6.0);
        float foam = smoothstep(0.17, 0.0, depth) * smoothstep(0.35, 0.62, f + 0.22 * bands);
        foam += smoothstep(0.045, 0.0, depth) * 0.7;
        c = mix(c, vec3(0.80, 0.80, 0.76), clamp(foam, 0.0, 0.9));
        c = applyVision(c, p);
        c = mix(c, skyColor(normalize(vec3(-v.x, 0.012, -v.z)), 3.0) * 0.9, smoothstep(50.0, 330.0, far));
        gl_FragColor = vec4(c, clamp(smoothstep(-0.02, 0.32, depth) * 0.75 + 0.25 + foam, 0.0, 1.0));
      }`,
  }));
  sea.renderOrder = 1;
  scene.add(sea);

  const sky = new THREE.Mesh(new THREE.SphereGeometry(400, 48, 24), new THREE.ShaderMaterial({
    uniforms, side: THREE.BackSide, depthWrite: false,
    vertexShader: "varying vec3 vDir; void main() { vDir = position; gl_Position = projectionMatrix * viewMatrix * vec4(position + cameraPosition, 1.0); }",
    fragmentShader: `varying vec3 vDir; ${SKY_GLSL}
      void main() { gl_FragColor = vec4(skyColor(normalize(vDir), 0.0), 1.0); }`,
  }));
  sky.frustumCulled = false;
  scene.add(sky);

  const plants = plant(scene, n, code, height, noiseAt, uniforms, assets);
  return {plants, height, uniforms, vision, burns, sky, size: n};
}

// Rain on the mountains: every drop carves its way down and leaves its load where it slows.
function erode(heights, rocky, hold, crags, side, step) {
  const rng = random(5), before = heights.slice(), sources = [];
  rocky.forEach((v, k) => { if (v > 0.9) sources.push(k); });
  const at = (x, z) => {
    const i = Math.floor(x), j = Math.floor(z), a = x - i, b = z - j, k = j * side + i;
    const p = heights[k], q = heights[k + 1], r = heights[k + side], s = heights[k + side + 1];
    return [(p * (1 - a) + q * a) * (1 - b) + (r * (1 - a) + s * a) * b, (q - p) * (1 - b) + (s - r) * b, (r - p) * (1 - a) + (s - q) * a, k, a, b];
  };
  const rain = drops => { for (let drop = 0; drop < drops; drop++) {
    const start = sources[Math.floor(rng() * sources.length)];
    let x = start % side + rng(), z = Math.floor(start / side) + rng(), dx = 0, dz = 0, speed = 1, water = 1, load = 0;
    for (let life = 0; life < 45; life++) {
      if (x < 2 || z < 2 || x > side - 4 || z > side - 4) break;
      const [h, gx, gz, k, a, b] = at(x, z);
      if (rocky[k] < 0.02) break;
      dx = dx * 0.15 - gx * step * 0.85; dz = dz * 0.15 - gz * step * 0.85;
      const l = Math.hypot(dx, dz);
      if (l < 1e-5) break;
      dx /= l; dz /= l; x += dx; z += dz;
      const fall = at(x, z)[0] - h, room = Math.max(-fall, 0.002) * speed * water * 1.6;
      if (fall > 0 || load > room) {
        const left = fall > 0 ? Math.min(fall, load) : (load - room) * 0.25;
        load -= left;
        heights[k] += left * (1 - a) * (1 - b); heights[k + 1] += left * a * (1 - b);
        heights[k + side] += left * (1 - a) * b; heights[k + side + 1] += left * a * b;
      } else {
        const cut = Math.min((room - load) * 0.22, -fall);
        load += cut;
        for (let r = -1; r <= 2; r++) for (let c = -1; c <= 2; c++) heights[k + r * side + c] -= cut * Math.max(0, 1.6 - Math.hypot(c - a, r - b)) / 4.3;
      }
      speed = Math.min(3, Math.sqrt(Math.max(0, speed * speed - fall * step * 0.5)));
      water *= 0.97;
    }
  } };
  // Rocks fall from the slopes that are too steep to hold them.
  const near = [-1, 1, -side, side];
  const slide = passes => { for (let pass = 0; pass < passes; pass++) for (const k of sources) {
    let low = k;
    for (const d of near) if (heights[k + d] < heights[low]) low = k + d;
    const extra = heights[k] - heights[low] - hold[k] / step;
    if (extra > 0) { heights[k] -= extra * 0.45; heights[low] += extra * 0.45; }
  } };
  rain(sources.length * 1.2);
  slide(24);
  // Outcrops, then thin gullies between them.
  for (const k of sources) heights[k] += crags[k] * rocky[k];
  rain(sources.length * 0.5);
  slide(3);
  const sharp = heights.slice();
  for (const k of sources) heights[k] = sharp[k] * 0.6 + near.reduce((sum, d) => sum + sharp[k + d], 0) * 0.1;
  // The plain keeps its level: units stand there.
  for (let k = 0; k < heights.length; k++) heights[k] = before[k] + (heights[k] - before[k]) * rocky[k];
}

// Keep one leaf card in two and enlarge it. Keep only the largest pieces of wood.
function thin(geometry, leaves) {
  const index = geometry.index.array, P = geometry.attributes.position, parent = Array.from({length: P.count}, (_, i) => i), first = new Map();
  const find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  for (let i = 0; i < P.count; i++) {
    const key = [P.getX(i), P.getY(i), P.getZ(i)].map(v => v.toFixed(4)).join();
    if (first.has(key)) parent[find(i)] = find(first.get(key)); else first.set(key, i);
  }
  for (let i = 0; i < index.length; i += 3) { parent[find(index[i])] = find(index[i + 1]); parent[find(index[i + 1])] = find(index[i + 2]); }
  const pieces = new Map();
  for (let i = 0; i < index.length; i += 3) { const r = find(index[i]); if (!pieces.has(r)) pieces.set(r, []); pieces.get(r).push(index[i], index[i + 1], index[i + 2]); }
  const all = [...pieces.values()], kept = leaves ? all.filter((_, i) => i % 2 === 0) : all.sort((a, b) => b.length - a.length).slice(0, 2);
  const out = geometry.clone(), Q = out.attributes.position;
  if (leaves) for (const piece of kept) {
    const own = [...new Set(piece)], c = [0, 0, 0];
    for (const i of own) { c[0] += P.getX(i) / own.length; c[1] += P.getY(i) / own.length; c[2] += P.getZ(i) / own.length; }
    for (const i of own) Q.setXYZ(i, c[0] + (P.getX(i) - c[0]) * 1.45, c[1] + (P.getY(i) - c[1]) * 1.45, c[2] + (P.getZ(i) - c[2]) * 1.45);
  }
  out.setIndex(kept.flat());
  return out;
}

function plant(scene, n, code, height, noiseAt, uniforms, assets) {
  const rng = random(11), half = n / 2, matrix = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  const near = (r, c, kind) => [[0, 1], [1, 0], [0, -1], [-1, 0]].some(([a, b]) => r + a >= 0 && c + b >= 0 && r + a < n && c + b < n && code(r + a, c + b) === kind);
  const spots = {tree: [], bush: [], rock: []};
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    if (code(r, c) === WATER) continue;
    const clump = noiseAt(c * 0.045, r * 0.045, 3), rocky = near(r, c, MOUNTAIN);
    const put = (kind, count, low, high, margin) => {
      for (let k = 0; k < count; k++) {
        // Keep the middle of each cell clear: units stand there.
        const a = rng() * Math.PI * 2, d = margin + rng() * (0.68 - margin);
        const x = c + 0.5 + Math.cos(a) * d - half, z = r + 0.5 + Math.sin(a) * d - half, y = height(x, z);
        const steep = Math.hypot(height(x + 0.12, z) - height(x - 0.12, z), height(x, z + 0.12) - height(x, z - 0.12)) / 0.24;
        if (steep < (kind === "tree" ? 0.7 : 0.9) && y > 0.13 && y < 1.9) spots[kind].push([x, y, z, low + rng() * (high - low)]);
      }
    };
    if (code(r, c) === LAND) {
      put("tree", clump > 0.54 ? 3 : rocky && rng() < 0.45 ? 1 : 0, 0.42, 0.78, 0.5);
      put("bush", rng() < 0.4 ? 2 : 0, 0.09, 0.2, 0.44);
      put("rock", rocky ? 5 : rng() < 0.3 ? 2 : 0, 0.2, 0.9, 0.42);
    } else { put("tree", rng() < 0.4 ? 1 : 0, 0.3, 0.55, 0.3); put("rock", 2, 0.4, 1.3, 0.2); }
  }
  const place = (geometry, material, list, squash = 0) => {
    const mesh = new THREE.InstancedMesh(geometry, material, list.length), color = new THREE.Color();
    list.forEach(([x, y, z, s], i) => {
      q.setFromAxisAngle(up, rng() * 6.28);
      mesh.setMatrixAt(i, matrix.compose(new THREE.Vector3(x, y - 0.01, z), q, new THREE.Vector3(s, s * (1 - squash * rng()), s)));
      mesh.setColorAt(i, color.setScalar(0.72 + rng() * 0.5));
    });
    scene.add(mesh);
    return mesh;
  };
  const sway = (material, strength, clear = true) => {
    material.onBeforeCompile = shader => {
      shader.uniforms.uTime = uniforms.uTime;
      shader.uniforms.uFocus = uniforms.uFocus;
      shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\nuniform float uTime; uniform vec3 uFocus;")
        .replace("#include <begin_vertex>", `#include <begin_vertex>
          transformed.xz += ${strength} * position.y * position.y * vec2(
            sin(uTime * 1.7 + instanceMatrix[3].x * 1.3), cos(uTime * 1.3 + instanceMatrix[3].z * 1.7));
          // Clear the plants that stand between the camera and what it films.
          vec2 eye = cameraPosition.xz, line = uFocus.xz - eye, off = instanceMatrix[3].xz - eye;
          float along = clamp(dot(off, line) / max(dot(line, line), 1e-4), 0.0, 0.85);
          float low = step(cameraPosition.y, instanceMatrix[3].y + 1.0);
          transformed *= ${clear ? "mix(1.0, smoothstep(0.17, 0.34, length(off - line * along)), low)" : "1.0"};`);
      // Small mipmaps lose thin needles. Raise their opacity with the distance.
      if (material.alphaTest) shader.fragmentShader = shader.fragmentShader.replace("#include <alphatest_fragment>", `
          vec2 du = dFdx(vMapUv) * 1024.0, dv = dFdy(vMapUv) * 1024.0;
          diffuseColor.a *= 1.0 + 0.28 * max(0.0, 0.5 * log2(max(dot(du, du), dot(dv, dv))));
          // Leaves next to the lens would hide the fight.
          if (vViewPosition.z < 0.34 + 0.16 * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453)) discard;
          #include <alphatest_fragment>`);
    };
    return material;
  };

  // Real tree models, drawn as instances. Bushes are small birches sunk into the ground.
  // Trees far from the camera use fewer, larger leaf cards.
  const woods = [], wood = (name, list, sink, always) => {
    const total = list.length, start = rng() * 1e9, parts = [], matrices = [], tints = [], far = [];
    const make = (geometry, material) => {
      const mesh = new THREE.InstancedMesh(geometry, material, total);
      mesh.setColorAt(0, new THREE.Color());
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      scene.add(mesh);
      return mesh;
    };
    const model = assets.models[name], instances = random(start);
    model.updateMatrixWorld(true);
    model.traverse(node => {
      if (!node.isMesh) return;
      const leaves = node.material.alphaTest > 0, material = node.material.clone();
      if (leaves) Object.assign(material, {side: THREE.DoubleSide, alphaTest: 0.5, alphaToCoverage: true, roughness: 0.9});
      material.color.set(leaves ? {fir: 0x8d9a72, pine: 0x98a079, birch: 0x9a9c62}[name] : 0x9a8f86);
      sway(material, "0.012");
      const geometry = node.geometry.clone(), packed = geometry.attributes.position;
      // The file stores positions as short integers, which cannot hold transformed values.
      geometry.setAttribute("position", new THREE.Float32BufferAttribute(Array.from({length: packed.count * 3}, (_, i) => packed.getComponent(i / 3 | 0, i % 3)), 3));
      geometry.applyMatrix4(node.matrixWorld);
      parts.push({near: always ? null : make(geometry, material), far: make(thin(geometry, leaves), material)});
    });
    list.forEach(([x, y, z, s], i) => {
      q.setFromAxisAngle(up, instances() * 6.28);
      matrices.push(new THREE.Matrix4().compose(new THREE.Vector3(x, y - s * sink - 0.012, z), q, new THREE.Vector3(s, s * (0.88 + 0.24 * instances()), s)));
      tints.push(new THREE.Color().setScalar(0.68 + instances() * 0.5));
    });
    woods.push({parts, matrices, tints, list, always});
  };
  const last = new THREE.Vector3(1e9, 0, 0);
  let reach = -1, sow = () => {};
  const update = (eye, distance) => {
    if (distance === reach && eye.distanceToSquared(last) < 0.09) return;
    last.copy(eye);
    reach = distance;
    sow(eye, distance);
    for (const {parts, matrices, tints, list, always} of woods) for (const {near, far} of parts) {
      let a = 0, b = 0;
      list.forEach(([x, , z], i) => {
        const close = !always && Math.hypot(x - eye.x, z - eye.z) < distance, mesh = close ? near : far, k = close ? a++ : b++;
        mesh.setMatrixAt(k, matrices[i]);
        mesh.setColorAt(k, tints[i]);
      });
      for (const [mesh, count] of [[near, a], [far, b]]) if (mesh) {
        mesh.count = count;
        mesh.instanceMatrix.needsUpdate = mesh.instanceColor.needsUpdate = true;
      }
    }
  };
  const kinds = {fir: [], pine: []};
  for (const spot of spots.tree) kinds[rng() < (noiseAt(spot[0] * 0.09, spot[2] * 0.09, 0) > 0.52 ? 0.35 : 0.8) ? "fir" : "pine"].push(spot);
  for (const [name, list] of Object.entries(kinds)) wood(name, list, 0, false);
  wood("birch", spots.bush, 0.3, true);
  const stone = new THREE.MeshStandardMaterial({color: 0xc3ccd8, roughness: 0.95, map: assets.images.rock, normalMap: assets.images["rock-normal"], normalScale: new THREE.Vector2(1.4, 1.4)});
  for (let k = 0; k < 4; k++) {
    const rocks = place(boulder(rng, noiseAt), stone, spots.rock.filter((_, i) => i % 4 === k), 0.45);
    rocks.castShadow = rocks.receiveShadow = true;
  }

  const blades = [];
  for (let i = 0; i < 16; i++) {
    const w = 0.0014 + rng() * 0.0010, h = 0.010 + rng() * 0.022, lean = (rng() - 0.5) * 0.022, g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute([-w, 0, 0, w, 0, 0, lean, h, lean], 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute([0, 1, 0, 0, 1, 0, 0, 1, 0], 3));
    blades.push(g.rotateY(rng() * 6.28).translate((rng() - 0.5) * 0.1, 0, (rng() - 0.5) * 0.1));
  }
  // Grass grows around the camera only. Farther away the photographs are enough.
  const grass = new THREE.InstancedMesh(merge(blades), sway(new THREE.MeshStandardMaterial({color: 0x5d6230, roughness: 1, side: THREE.DoubleSide}), "2.0", false), 16000);
  grass.setColorAt(0, new THREE.Color());
  grass.receiveShadow = true;
  grass.frustumCulled = false;
  scene.add(grass);
  const cells = new Map(), shade = new THREE.Color();
  // Tufts of one cell, made when the camera first comes near. None on bare earth, as in the ground shader.
  const tufts = (r, c) => {
    const key = r * n + c;
    if (!cells.has(key)) {
      const list = [], own = random(key + 77);
      if (code(r, c) === LAND) for (let k = 0; k < 520; k++) {
        const x = c + own() - half, z = r + own() - half, y = height(x, z), size = 0.55 + own() * 0.8, light = 0.6 + own() * 0.7, rank = own(), angle = own() * 6.28;
        const bare = noiseAt(x * 0.31, z * 0.31, 1) * 0.55 + noiseAt(x * 0.045, z * 0.045, 0) * 0.45;
        if (y < 0.13 || y > 0.7 || bare > 0.5 + own() * 0.08) continue;
        q.setFromAxisAngle(up, angle);
        list.push([x, z, new THREE.Matrix4().compose(new THREE.Vector3(x, y - 0.008, z), q, new THREE.Vector3(size, size, size)), light, rank]);
      }
      cells.set(key, list);
    }
    return cells.get(key);
  };
  sow = (eye, distance) => {
    let k = 0;
    const reach = eye.y > 6 ? 0 : Math.min(3.6, distance * 0.4), limit = Math.ceil(reach);
    for (let i = -limit; i <= limit; i++) for (let j = -limit; j <= limit; j++) {
      for (const [x, z, matrix, light, rank] of tufts(Math.floor(eye.z + half) + j, Math.floor(eye.x + half) + i)) {
        // Thin out with the distance, so that no edge shows.
        if (k < 16000 && Math.hypot(x - eye.x, z - eye.z) < reach * (0.3 + 0.7 * rank)) { grass.setMatrixAt(k, matrix); grass.setColorAt(k++, shade.setRGB(light * 1.05, light, light * 0.8)); }
      }
    }
    grass.count = k;
    grass.instanceMatrix.needsUpdate = grass.instanceColor.needsUpdate = true;
  };
  return {update, grass};
}

// A block of stone: a ball cut by random planes, then roughened.
function boulder(rng, noiseAt) {
  const geometry = new THREE.IcosahedronGeometry(1, 9), p = geometry.attributes.position, v = new THREE.Vector3(), out = new THREE.Vector3();
  const cuts = Array.from({length: 11}, () => [new THREE.Vector3(rng() - 0.5, rng() - 0.5, rng() - 0.5).normalize(), 0.55 + rng() * 0.3]);
  for (let i = 0; i < p.count; i++) {
    out.copy(v.fromBufferAttribute(p, i));
    for (const [n, d] of cuts) { const over = v.dot(n) - d; if (over > 0) v.addScaledVector(n, -over * 0.93); }
    v.addScaledVector(out, (noiseAt(v.x * 0.35 + v.y * 0.2, v.z * 0.35 - v.y * 0.2, 0) - 0.5) * 0.16);
    p.setXYZ(i, v.x * 0.06, v.y * 0.05, v.z * 0.06);
  }
  // Shared points give smooth shading, while the cuts stay sharp.
  const sums = new Map(), key = i => [p.getX(i), p.getY(i), p.getZ(i)].map(x => x.toFixed(5)).join();
  geometry.computeVertexNormals();
  const N = geometry.attributes.normal;
  for (let i = 0; i < p.count; i++) { const k = key(i); if (!sums.has(k)) sums.set(k, new THREE.Vector3()); sums.get(k).add(v.fromBufferAttribute(N, i)); }
  for (let i = 0; i < p.count; i++) { v.copy(sums.get(key(i))).normalize(); N.setXYZ(i, v.x, v.y, v.z); }
  return geometry;
}

export function merge(parts) {
  const flat = parts.map(g => g.index ? g.toNonIndexed() : g), out = new THREE.BufferGeometry();
  for (const [name, size] of [["position", 3], ["normal", 3]]) {
    const total = flat.reduce((sum, g) => sum + g.attributes[name].array.length, 0), data = new Float32Array(total);
    let at = 0;
    for (const g of flat) { data.set(g.attributes[name].array, at); at += g.attributes[name].array.length; }
    out.setAttribute(name, new THREE.BufferAttribute(data, size));
  }
  return out;
}
