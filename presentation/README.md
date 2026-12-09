# Final presentation

The recorded talk for CSCI 4220 (about 14 minutes, four speakers).

| File | What it is |
|---|---|
| `index.html` | The slide deck. Open it in Chrome; arrow keys move between slides. |
| `Formula-Fly-slides.pdf` | The same deck as a PDF. |
| `script.md` | The spoken script, slide by slide, with who says what. |
| `teleprompter.html` | The script as a paced teleprompter (rebuild with `python3 build/teleprompter.py`). |
| `studio.html`, `build/studio.py` | The recording studio: the deck, the teleprompter and a voice recorder on one page. Run `python3 build/studio.py`. |
| `build/render.py` | Renders the deck plus the recorded voice takes into the final MP4 (needs Chrome, ffmpeg and Pillow). |
| `build/charts.py` | Draws the deck's charts from the training logs. |
| `media/` | Clips, stills, charts and fonts the deck uses. |

The recorded voice takes (`takes/`) and the rendered video are not in git; the video is over
GitHub's 100 MB file limit and was submitted separately.
