# Note detector for "Note lines (several notes)"

`worker.js` and `tap.js` are part of this project. The rest is third-party, used unmodified under the Apache License 2.0 (`LICENSE-Apache-2.0.txt`):

- `model/`: the Basic Pitch model from Spotify, `@spotify/basic-pitch` 1.0.1, https://github.com/spotify/basic-pitch-ts
- `tf.min.js`, `tf-backend-wasm.min.js`, `*.wasm`: TensorFlow.js 4.22.0 from Google, https://github.com/tensorflow/tfjs

All audio is processed on the device. Nothing is uploaded.
