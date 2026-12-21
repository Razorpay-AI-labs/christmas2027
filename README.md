# Razorpay AI Labs: Christmas tree in code

A Christmas tree drawn as coloured ASCII characters. The tree is a cloud of about 50,000 points
that is lit, projected and turned into characters on every frame, right in the browser.

## Live page (GitHub Pages)

`index.html` is the whole page: one file, no build step, no libraries. The music is
`jazz-christmas.mp3` next to it.

- The page opens on the finished tree with a **Play** button.
- Press **Play** to watch it build, once, with the music. It stops on the finished tree and
  shows **Replay**. It does not loop.
- While it plays, the top bar has a pause button and a sound on/off button.

To publish it: **Settings > Pages > Deploy from a branch > main > / (root) > Save**.
The page is then at `https://<your-username>.github.io/<repository-name>/`.

## Python version

`python/` holds the original script that renders the same tree as a 1920x1080 MP4 video.
See `python/README.md`.

## Music

`jazz-christmas.mp3` is a free background track. Check its licence and add credit if it asks for any.
