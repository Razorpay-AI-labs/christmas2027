# Python version (renders the MP4)

A 12-second, 1920x1080 landscape video of a rotating Christmas tree drawn as coloured ASCII
characters, next to a code panel. Everything is drawn in Python: the tree is a cloud of about
50,000 points, lit and projected by hand, then turned into characters.

The code panel on the right shows this script's own source. It reads the section between the
`# >>> scene` and `# <<< scene` markers, so the code in the video is the code that draws the tree.

## Run it

Needs Python 3.9+, ffmpeg on your PATH, and the free DejaVu Sans Mono font.

    pip install -r requirements.txt

    # one frame, to preview (seconds into the video)
    python razorpay_ai_labs_tree.py still 5.5 preview.png

    # the full video, silent
    python razorpay_ai_labs_tree.py render tree.mp4

    # the full video with a music track (trimmed to 12s, fades in and out)
    python razorpay_ai_labs_tree.py render tree.mp4 music.mp3

On two CPU cores the full render takes about half a minute.

## Change it

- Greeting text: `MSG` in the scene section. Typing starts at `t0` in `typed()`.
- Ornament colours: `BALLS`. Tree colours: `GREENS`. Gifts: the list under `# --- 4.`.
- Length: `DUR` at the top. Rotation is 360 degrees over the video.

## Licence

Add the licence you want before publishing. The music file is not included.
