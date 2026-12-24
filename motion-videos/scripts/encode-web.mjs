// Transcode the 1080p masters in out/ into lighter 720p H.264 web versions
// for the docs page (docs/assets/videos/). Requires ffmpeg on PATH.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = resolve(root, "out");
const docsDir = resolve(root, "..", "docs", "assets", "videos");
mkdirSync(docsDir, { recursive: true });

const names = ["roofline", "prefill-decode", "continuous-batching"];
for (const name of names) {
  const src = resolve(outDir, `${name}.mp4`);
  if (!existsSync(src)) {
    console.error(`Missing ${src} — render the composition first.`);
    process.exit(1);
  }
  const dst = resolve(docsDir, `${name}.mp4`);
  console.log(`Encoding ${name} → ${dst}`);
  const result = spawnSync(
    "ffmpeg",
    [
      "-y", "-v", "error", "-i", src,
      "-vf", "scale=1280:720:flags=lanczos:in_range=full:out_range=tv,format=yuv420p",
      "-c:v", "libx264", "-preset", "slow", "-crf", "24",
      "-pix_fmt", "yuv420p", "-color_range", "tv",
      "-movflags", "+faststart", "-an", dst,
    ],
    { stdio: "inherit" },
  );
  if (result.status !== 0) process.exit(result.status ?? 1);
}
