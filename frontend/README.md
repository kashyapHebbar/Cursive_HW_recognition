# Inkline editor

React runs in the browser and calls the existing FastAPI service on the same origin. No model or external font downloads are made by the browser. When the server first encounters a language, it may fetch the corresponding ONNX weights. The app uses the real recognition endpoint even for examples.

## Run locally

Use `make setup` and `make serve` at the repository root. Open [Inkline](http://127.0.0.1:8000/). On a Mac with the project environment installed, double-click **Launch Inkline.command** for port 8765. The notebook serves this same app inside the Colab runtime.

## Edit the frontend

Use a current Node installation, then run these commands in frontend.

```sh
npm ci
npm run build
```

Refresh the browser. Commit both frontend source changes and the production files under src/cursive_htr/web. The Python wheel, Dockerfile and Colab runtime use those prebuilt assets without Node. The build includes React, Lucide, locally hosted typefaces and the three sample images. The source of the English sample is images/kat1.jpeg. Hindi and Kannada samples are from [IIIT Hyderabad](../examples/iiit/README.md). Their labels in line review are reference text only.

The editor stores changes in browser memory. Downloads contain your corrections. JSON preserves both the raw result and edits. No persistent account, document history or public deployment is configured.
