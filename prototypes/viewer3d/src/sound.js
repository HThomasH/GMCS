// Synthesized gunfire and explosions. Silent until the viewer turns the sound on.
export function createSound(match) {
  let audio = null, on = false, noise, out;
  const events = [...match.shots.flatMap(s => {
    const drone = s.from.type === "drone", lead = {tank: 0.32, ship: 0.94, drone: 0.7}[s.from.type];
    return drone ? Array.from({length: 6}, (_, i) => ({tick: s.time - lead + i * 0.105, at: s.goal, kind: "burst"}))
      : [{tick: s.time - lead, at: s.goal, kind: s.from.type}, {tick: s.time, at: s.goal, kind: "impact"}];
  }), ...match.deaths.map(d => ({tick: d.time, at: match.position(d.unit, d.time).clone(), kind: "blast"}))];
  const SOUND = {tank: [0.55, 900, 60, 0.9], ship: [0.5, 700, 70, 0.7], burst: [0.07, 2600, 400, 0.22], impact: [0.6, 600, 50, 0.7], blast: [2.6, 420, 28, 1.5]};
  const fire = ({kind, at}, ear) => {
    const [length, high, low, gain] = SOUND[kind], now = audio.currentTime, source = audio.createBufferSource(), filter = audio.createBiquadFilter(), amp = audio.createGain();
    const volume = gain / (1 + ear.distanceTo(at) * 0.16);
    source.buffer = noise;
    source.playbackRate.value = 0.8 + Math.random() * 0.4;
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(high, now);
    filter.frequency.exponentialRampToValueAtTime(low, now + length);
    amp.gain.setValueAtTime(volume, now);
    amp.gain.exponentialRampToValueAtTime(0.0008, now + length);
    source.connect(filter).connect(amp).connect(out);
    source.start(now, Math.random(), length + 0.05);
    if (kind !== "burst") {
      const boom = audio.createOscillator(), body = audio.createGain();
      boom.frequency.setValueAtTime(kind === "blast" ? 85 : 130, now);
      boom.frequency.exponentialRampToValueAtTime(26, now + length * 0.7);
      body.gain.setValueAtTime(volume * 0.9, now);
      body.gain.exponentialRampToValueAtTime(0.0008, now + length * 0.8);
      boom.connect(body).connect(out);
      boom.start(now);
      boom.stop(now + length);
    }
  };
  return {
    enable(value) {
      on = value;
      if (!on) return;
      if (!audio) {
        audio = new AudioContext();
        noise = audio.createBuffer(1, audio.sampleRate * 4, audio.sampleRate);
        noise.getChannelData(0).forEach((_, i, d) => { d[i] = Math.random() * 2 - 1; });
        out = audio.createDynamicsCompressor();
        out.connect(audio.destination);
      }
      audio.resume();
    },
    play(from, to, ear) {
      if (on && to - from < 1) for (const e of events) if (e.tick > from && e.tick <= to) fire(e, ear);
    },
  };
}
