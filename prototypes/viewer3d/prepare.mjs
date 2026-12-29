// Turn the downloaded models into small game models: node prepare.mjs SOURCE_DIR OUTPUT_DIR [NAME...]
// Each output faces -z, stands on y = 0 and keeps its moving parts in separate nodes.
import {Document, NodeIO} from "@gltf-transform/core";
import {ALL_EXTENSIONS, EXTMeshoptCompression, EXTTextureWebP, KHRMeshQuantization} from "@gltf-transform/extensions";
import {quantize, reorder, dequantize} from "@gltf-transform/functions";
import {MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier} from "meshoptimizer";
import sharp from "sharp";
import {MODELS} from "./models.mjs";

const [source, output, ...only] = process.argv.slice(2);
await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({"meshopt.decoder": MeshoptDecoder, "meshopt.encoder": MeshoptEncoder});

// Read every triangle in world space, turned so that the model faces -z.
function triangles(document, turn) {
  const list = [];
  document.getRoot().getDefaultScene().traverse(node => {
    const mesh = node.getMesh();
    if (!mesh) return;
    const m = node.getWorldMatrix();
    for (const p of mesh.listPrimitives()) {
      if (p.getMode() !== 4) continue;
      const P = p.getAttribute("POSITION"), N = p.getAttribute("NORMAL"), T = p.getAttribute("TEXCOORD_0"), count = P.getCount();
      const position = new Float32Array(count * 3), normal = new Float32Array(count * 3), uv = T && new Float32Array(count * 2), v = [];
      for (let i = 0; i < count; i++) {
        P.getElement(i, v);
        position.set(turn(m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12], m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13], m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14]), i * 3);
        if (N) {
          N.getElement(i, v);
          const n = turn(m[0] * v[0] + m[4] * v[1] + m[8] * v[2], m[1] * v[0] + m[5] * v[1] + m[9] * v[2], m[2] * v[0] + m[6] * v[1] + m[10] * v[2]);
          const l = Math.hypot(...n) || 1;
          normal.set(n.map(x => x / l), i * 3);
        }
        if (uv) { T.getElement(i, v); uv.set([v[0], v[1]], i * 2); }
      }
      const index = p.getIndices() ? Uint32Array.from(p.getIndices().getArray()) : Uint32Array.from({length: count}, (_, i) => i);
      list.push({position, normal, uv, index, material: p.getMaterial(), name: p.getMaterial()?.getName() ?? ""});
    }
  });
  return list;
}

// Split a primitive into groups of touching triangles.
function islands({position, index}, grid) {
  const count = position.length / 3, parent = Uint32Array.from({length: count}, (_, i) => i), seen = new Map();
  const find = i => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  for (let i = 0; i < count; i++) {
    const key = `${Math.round(position[i * 3] / grid)},${Math.round(position[i * 3 + 1] / grid)},${Math.round(position[i * 3 + 2] / grid)}`;
    const other = seen.get(key);
    if (other === undefined) seen.set(key, i); else parent[find(i)] = find(other);
  }
  for (let i = 0; i < index.length; i += 3) { parent[find(index[i])] = find(index[i + 1]); parent[find(index[i + 1])] = find(index[i + 2]); }
  const groups = new Map();
  for (let i = 0; i < index.length; i += 3) {
    const root = find(index[i]);
    let g = groups.get(root);
    if (!g) groups.set(root, g = {index: [], low: [Infinity, Infinity, Infinity], high: [-Infinity, -Infinity, -Infinity]});
    for (let k = 0; k < 3; k++) {
      const v = index[i + k];
      g.index.push(v);
      for (let a = 0; a < 3; a++) { g.low[a] = Math.min(g.low[a], position[v * 3 + a]); g.high[a] = Math.max(g.high[a], position[v * 3 + a]); }
    }
  }
  return [...groups.values()];
}

for (const [name, model] of Object.entries(MODELS)) {
  if (only.length && !only.includes(name)) continue;
  const input = await io.read(`${source}/${model.id}.glb`), list = triangles(input, model.turn);
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (const p of list) if (!model.drop?.(p.name)) for (const i of p.index) for (let a = 0; a < 3; a++) {
    low[a] = Math.min(low[a], p.position[i * 3 + a]); high[a] = Math.max(high[a], p.position[i * 3 + a]);
  }
  const span = high.map((v, a) => v - low[a]), relative = p => p.map((v, a) => (v - low[a]) / span[a]);
  const parts = new Map(), report = [];
  for (const p of list) {
    if (model.drop?.(p.name)) continue;
    const groups = model.part ? islands(p, Math.max(...span) * 2e-5) : [{index: [...p.index], low, high}];
    for (const g of groups) {
      const a = relative(g.low), b = relative(g.high), part = model.part?.(a, b, p.name, g.index.length / 3) ?? "body";
      if (part === "drop") continue;
      if (process.env.DUMP && g.index.length > 3 * Number(process.env.DUMP)) report.push([g.index.length / 3, p.name, part, a.map(v => v.toFixed(2)).join(" "), b.map(v => v.toFixed(2)).join(" ")]);
      // Models without textures become one mesh per part, with a color and a paint mask per vertex.
      const label = model.paint ? "painted" : p.name, key = part + "|" + label;
      if (!parts.has(key)) parts.set(key, {part, source: p.material, name: label, chunks: []});
      parts.get(key).chunks.push([p, g.index]);
    }
  }
  report.sort((a, b) => b[0] - a[0]).slice(0, 60).forEach(r => console.log(r.join(" | ")));

  const scale = model.height ? model.height / span[1] : model.length / span[2], origin = [(low[0] + high[0]) / 2, low[1] + (model.sink ?? 0) * span[1], (low[2] + high[2]) / 2];
  const out = new Document(), buffer = out.createBuffer(), scene = out.createScene(), nodes = new Map(), materials = new Map();
  out.createExtension(EXTTextureWebP).setRequired(true);
  out.createExtension(KHRMeshQuantization).setRequired(true);
  out.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({method: EXTMeshoptCompression.EncoderMethod.FILTER});
  const total = [...parts.values()].reduce((sum, p) => sum + p.chunks.reduce((s, c) => s + c[1].length / 3, 0), 0);
  const ratio = Math.min(1, (model.triangles ?? Infinity) / total), textures = new Map();
  const texture = async (t, size, quality) => {
    if (!t) return null;
    if (!textures.has(t)) {
      const image = sharp(t.getImage()).resize(size, size, {fit: "inside", withoutEnlargement: true});
      textures.set(t, out.createTexture(t.getName()).setMimeType("image/webp").setImage(new Uint8Array(await image.webp({quality, alphaQuality: 90}).toBuffer())));
    }
    return textures.get(t);
  };
  const pivotOf = part => {
    const at = model.pivots?.[part];
    if (at) return at.map((v, a) => (low[a] + v * span[a] - origin[a]) * scale);
    return [0, 0, 0];
  };
  let kept = 0;
  for (const {part, source: s, name: label, chunks} of parts.values()) {
    const map = new Map(), P = [], N = [], T = [], C = [], index = [], pivot = pivotOf(part);
    chunks.forEach(([p, list]) => {
      const color = p.material?.getBaseColorFactor() ?? [1, 1, 1, 1], tint = [...color.slice(0, 3).map(v => Math.round(Math.sqrt(Math.min(1, v)) * 255)), model.paint?.(p.name) ? 255 : 0];
      for (const v of list) {
      const key = tint.join() + p.position.subarray(v * 3, v * 3 + 3).join() + p.normal.subarray(v * 3, v * 3 + 3).join() + (p.uv ? p.uv.subarray(v * 2, v * 2 + 2).join() : "");
      let k = map.get(key);
      if (k === undefined) {
        map.set(key, k = P.length / 3);
        for (let a = 0; a < 3; a++) { P.push((p.position[v * 3 + a] - origin[a]) * scale - pivot[a]); N.push(p.normal[v * 3 + a]); }
        if (p.uv) T.push(p.uv[v * 2], p.uv[v * 2 + 1]);
        C.push(...tint);
      }
      index.push(k);
      }
    });
    let position = Float32Array.from(P), triangles = Uint32Array.from(index);
    if (ratio < 1) {
      const attributes = new Float32Array(N), target = Math.max(12, Math.floor(triangles.length * ratio / 3) * 3);
      const [first, error] = MeshoptSimplifier.simplifyWithAttributes(triangles, position, 3, attributes, 3, [0.4, 0.4, 0.4], null, target, 0.02, ["Prune"]);
      triangles = first;
      if (triangles.length > target * 1.25 && (model.paint || !T.length)) triangles = MeshoptSimplifier.simplifySloppy(triangles, position, 3, null, target, 0.01)[0];
    }
    kept += triangles.length / 3;
    if (!triangles.length) continue;
    const used = new Map(), order = [];
    for (let i = 0; i < triangles.length; i++) { let k = used.get(triangles[i]); if (k === undefined) { used.set(triangles[i], k = order.length); order.push(triangles[i]); } triangles[i] = k; }
    const pick = (list, size) => Float32Array.from({length: order.length * size}, (_, i) => list[order[Math.floor(i / size)] * size + i % size]);
    const primitive = out.createPrimitive()
      .setAttribute("POSITION", out.createAccessor().setType("VEC3").setArray(pick(P, 3)).setBuffer(buffer))
      .setAttribute("NORMAL", out.createAccessor().setType("VEC3").setArray(pick(N, 3)).setBuffer(buffer))
      .setIndices(out.createAccessor().setType("SCALAR").setArray(triangles).setBuffer(buffer));
    if (model.paint) primitive.setAttribute("COLOR_0", out.createAccessor().setType("VEC4").setNormalized(true)
      .setArray(Uint8Array.from({length: order.length * 4}, (_, i) => C[order[i >> 2] * 4 + i % 4])).setBuffer(buffer));
    if (T.length === P.length / 3 * 2 && s?.getBaseColorTexture() && !model.paint) primitive.setAttribute("TEXCOORD_0", out.createAccessor().setType("VEC2").setArray(pick(T, 2)).setBuffer(buffer));
    if (!materials.has(label)) {
      const size = model.texture ?? 1024, m = out.createMaterial(label);
      if (s && !model.paint) {
        m.setBaseColorFactor(s.getBaseColorFactor()).setMetallicFactor(s.getMetallicFactor()).setRoughnessFactor(s.getRoughnessFactor())
          .setDoubleSided(s.getDoubleSided()).setAlphaMode(s.getAlphaMode()).setAlphaCutoff(s.getAlphaCutoff())
          .setBaseColorTexture(await texture(s.getBaseColorTexture(), size, 84)).setNormalTexture(await texture(s.getNormalTexture(), size, 88))
          .setMetallicRoughnessTexture(await texture(s.getMetallicRoughnessTexture(), size / 2, 80));
      }
      materials.set(label, m);
    }
    primitive.setMaterial(materials.get(label));
    if (!nodes.has(part)) {
      const node = out.createNode(part).setMesh(out.createMesh(part)).setTranslation(pivot);
      scene.addChild(node);
      nodes.set(part, node);
    }
    nodes.get(part).getMesh().addPrimitive(primitive);
  }
  await out.transform(reorder({encoder: MeshoptEncoder}), quantize({quantizePosition: 14, quantizeNormal: 10, quantizeTexcoord: 12}));
  await io.write(`${output}/${name}.glb`, out);
  const size = (await import("node:fs")).statSync(`${output}/${name}.glb`).size;
  console.log(name, "triangles", Math.round(total), "->", Math.round(kept), "bytes", size, "size", span.map(v => +(v * scale).toFixed(3)), "parts", [...nodes.keys()].join(" "));
}
