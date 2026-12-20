import { build } from "esbuild";
import { readFile, writeFile, copyFile, mkdir } from "node:fs/promises";

const target = "../src/cursive_htr/web";
await mkdir(target, { recursive: true });
await build({
  entryPoints: ["src/app.jsx"],
  bundle: true,
  minify: true,
  outdir: target,
  jsx: "automatic",
  target: "es2020",
  define: { "process.env.NODE_ENV": '"production"' },
  assetNames: "[name]",
  loader: { ".woff2": "file" },
  legalComments: "none",
});
const fonts = [
  "@fontsource-variable/dm-sans",
  "@fontsource-variable/newsreader",
  "@fontsource/caveat",
];
const licenses = await Promise.all(
  [...fonts, "react", "react-dom", "scheduler", "lucide-react"].map(
    async (name) =>
      name +
      "\n" +
      (await readFile("node_modules/" + name + "/LICENSE", "utf8")),
  ),
);
await writeFile(
  target + "/credits.txt",
  licenses.join("\n\n") +
    "\n\n" +
    (await readFile("../examples/iiit/README.md", "utf8")),
);
for (const [name, file] of Object.entries({
  en: "images/kat1.jpeg",
  hi: "examples/iiit/10_194_22.jpg",
  kn: "examples/iiit/10389.jpg",
}))
  await copyFile("../" + file, target + "/" + name + ".jpg");
