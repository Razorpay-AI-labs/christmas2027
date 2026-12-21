# Razorpay AI Labs: Christmas tree in code

A rotating Christmas tree drawn as coloured ASCII characters, next to the code that draws it.
The tree is a cloud of about 50,000 points that is lit, projected and turned into characters
on every frame. The code panel on the right shows the real source of the page: it reads the
scene section out of its own `<script id="scene">` tag.

## Live page (GitHub Pages)

`index.html` is the whole thing: one file, no build step, no libraries. The music is
`jazz-christmas.mp3` next to it.

To publish it:
1. Create a GitHub repository and upload everything in this folder.
2. Open the repository's **Settings > Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, pick the `main` branch and the
   `/ (root)` folder, then save.
4. After a minute the page is live at `https://<your-username>.github.io/<repository-name>/`.

To try it on your own computer, just double-click `index.html`.

Notes:
- Browsers do not allow sound until someone clicks, so the music starts when a visitor presses
  the **sound** button. The pause button freezes the animation.
- Add `?t=6` to the address to freeze the animation at second 6 (any value from 0 to 12).
- It runs at 30 frames per second. A phone in landscape works best.

## Python version

`python/` holds the original script that renders the same tree as a 1920x1080 MP4 video.
See `python/README.md`. GitHub shows the code and the finished video, but it does not run
Python, which is why the live page is written in JavaScript.

## Music

`jazz-christmas.mp3` is the track you supplied. Check its licence and add credit if it asks
for any before you publish.
