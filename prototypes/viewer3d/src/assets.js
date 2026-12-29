// Models and photographs. A web site lists their files. An offline page stores them as base64.
import * as THREE from "three";
import {GLTFLoader} from "three/examples/jsm/loaders/GLTFLoader.js";
import {MeshoptDecoder} from "three/examples/jsm/libs/meshopt_decoder.module.js";

const bytes = async name => {
  const node = document.getElementById(`asset-${name}`), response = await fetch(`data:application/octet-stream;base64,${node.textContent}`).catch(() => null);
  const data = response ? await response.arrayBuffer() : Uint8Array.from(atob(node.textContent), c => c.charCodeAt(0)).buffer;
  node.remove();
  return data;
};
const names = extension => [...document.querySelectorAll(`[id$=".${extension}"]`)].map(e => e.id.slice(6));

const download = async file => {
  const response = await fetch(file);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return response.arrayBuffer();
};

export async function loadAssets(files, progress) {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), models = {}, images = {}, all = files ?? [...names("glb"), ...names("webp")];
  let done = 0;
  await Promise.all(all.map(async name => {
    const data = await (files ? download(name) : bytes(name)), key = name.split("/").pop().split(".")[0];
    if (name.endsWith("glb")) models[key] = (await loader.parseAsync(data, "")).scene;
    else {
      const bitmap = await createImageBitmap(new Blob([data], {type: "image/webp"}), {imageOrientation: "flipY", colorSpaceConversion: "none"});
      const texture = images[key] = new THREE.Texture(bitmap);
      texture.flipY = false;
      texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
      texture.anisotropy = 8;
      if (!key.endsWith("normal")) texture.colorSpace = THREE.SRGBColorSpace;
      texture.needsUpdate = true;
    }
    progress(++done / all.length);
  }));
  images.sky.wrapT = THREE.ClampToEdgeWrapping;
  return {models, images};
}
