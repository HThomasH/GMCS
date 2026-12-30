// Shrink the sky and ground photographs: node images.mjs SKY_JPEG TEXTURE_DIR AERIAL_DIR OUTPUT_DIR
import sharp from "sharp";

const [sky, textures, aerial, output] = process.argv.slice(2);
const {width, height} = await sharp(sky, {limitInputPixels: false}).metadata();
await sharp(sky, {limitInputPixels: false}).extract({left: 0, top: 0, width, height: height / 2}).webp({quality: 92}).toFile(`${output}/sky.webp`);
const GROUND = {grass: "forrest_ground_01", dirt: "dry_ground_rocks", rock: "rock_face_03", sand: "aerial_beach_01"};
for (const [name, id] of Object.entries(GROUND)) {
  await sharp(`${textures}/${id}_diff_1k.jpg`).webp({quality: 78}).toFile(`${output}/${name}.webp`);
  if (name !== "sand") await sharp(`${textures}/${id}_nor_gl_1k.jpg`).webp({quality: 80}).toFile(`${output}/${name}-normal.webp`);
}
// Aerial photographs come in 8K. They cover several cells, so they keep more pixels.
for (const [name, id] of Object.entries({meadow: "aerial_grass_rock", alpine: "aerial_rocks_02"})) {
  for (const [end, file, quality] of [["", "Diffuse", 80], ["-normal", "nor_gl", 78]]) {
    await sharp(`${aerial}/${id}_${file}.jpg`, {limitInputPixels: false}).resize(2048).webp({quality}).toFile(`${output}/${name}${end}.webp`);
  }
}
