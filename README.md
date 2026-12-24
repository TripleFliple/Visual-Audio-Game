# Sound painter

A browser page that listens to your voice or music and paints it.

Inputs: microphone, a song file, shared tab audio (desktop Chrome or Edge), and built-in synth tunes.

The page is `index.html`; there is no build step. The microphone needs https or localhost.

`notes/` holds the detector for the several-notes mode, built on Spotify's open source Basic Pitch model. See `notes/README.md` for what is included and its license.

`pong.html` is Sing pong, a game where the pitch of your voice moves the paddle.
