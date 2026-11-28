export const Color = Object.freeze({ WHITE: 'white', BLACK: 'black' });
export const pieces = '.PNBRQKpnbrqk';
export const size = 644;
const whiteViewCosine = Math.fround(Math.cos(100 * Math.PI / 180));

export async function load(ort, bytes, options = {}) {
  const session = await ort.InferenceSession.create(bytes, options);
  const [input] = session.inputMetadata;
  const [batch, channels, height, width] = input?.shape ?? [];
  const outputs = session.outputNames;
  const hasDirection = outputs.includes('direction');
  if (session.inputMetadata.length !== 1 || input.name !== 'image' || input.type !== 'float32' ||
      input.shape.length !== 4 || batch !== 1 || channels !== 3 ||
      !Number.isInteger(height) || height <= 0 || height !== width ||
      !outputs.includes('logits') || outputs.length !== (hasDirection ? 2 : 1)) {
    await session.release();
    throw new Error('Unsupported board model signature');
  }
  return {
    size: height,
    dispose: () => session.release(),
    async predict(image) {
      if (!(image instanceof Float32Array) || image.length !== 3 * height * width)
        throw new Error(`Expected a float32 RGB CHW image at ${height} × ${width}`);
      const input = new ort.Tensor('float32', image, [1, 3, height, width]);
      let output;
      try {
        output = await session.run({ image: input });
        const logits = output.logits?.data, direction = output.direction?.data;
        if (output.logits?.type !== 'float32' || output.logits?.dims.join(',') !== '1,64,13' ||
            logits?.length !== 64 * pieces.length || !logits.every(Number.isFinite))
          throw new Error('Invalid model output');
        if (hasDirection && (output.direction?.type !== 'float32' ||
            output.direction.dims.join(',') !== '1,2' || direction?.length !== 2 ||
            !direction.every(Number.isFinite) || direction.some(value => Math.abs(value) > 1) ||
            Math.abs(Math.hypot(...direction) - 1) > 1e-4))
          throw new Error('Invalid model output');
        const labels = Array.from({ length: 64 }, (_, square) => {
          const offset = square * pieces.length;
          let best = 0;
          for (let i = 1; i < pieces.length; i++)
            if (logits[offset + i] > logits[offset + best]) best = i;
          return best;
        });
        const placement = Array.from({ length: 8 }, (_, rank) =>
          labels.slice(rank * 8, rank * 8 + 8).map(i => pieces[i]).join('')
            .replace(/\.+/g, empty => String(empty.length))).join('/');
        const position = { labels, fen: `${placement} w - - 0 1` };
        if (!hasDirection) return position;
        return { ...position, viewing_direction: { cos: direction[0], sin: direction[1] },
          orientation: direction[0] < whiteViewCosine ? Color.BLACK : Color.WHITE };
      } finally {
        input.dispose();
        for (const tensor of Object.values(output ?? {})) tensor.dispose();
      }
    },
  };
}
