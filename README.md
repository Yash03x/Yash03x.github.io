# Yash Mailapalli

[Portfolio](https://yash03x.github.io/) · [Diffusion demo](https://yash03x.github.io/#diffusion) · [Technical notes](https://yash03x.github.io/#notes) · [Résumé](https://yash03x.github.io/resume/) · [GitHub profile](https://github.com/Yash03x)

I’m a data scientist. This site collects my machine learning projects at IIT Bombay and the tools I build in my spare time. The black hole illustration was inspired by [Cosmic Simulation](https://github.com/Yash03x/cosmic-simulation).

## Local preview

Run `python3 -m http.server 3000 --bind 127.0.0.1` from the repository root, then open [localhost:3000](http://127.0.0.1:3000/). The site needs no build step.

The introduction and projects are in `index.html`. The images, typeface, and recorded samples live in `assets/`. With JavaScript disabled, the page shows still images of the black hole and the final helix.

## Two questions from my BTech

I came back to these questions with two new experiments. The code, measurements and demos are from the revisits.

- [Options in RL](https://yash03x.github.io/options/) lets two actors tackle the same maze. Move the goal from a doorway to a corner and watch what happens to the actor that can only walk to doors. The [options in reinforcement learning project](https://github.com/Yash03x/Yash03x.github.io/tree/research/options-in-rl) includes trained policies and tests of which skills to keep. [Replay a Pinball episode](https://yash03x.github.io/options/#pinball) or [compare seven arcade games](https://yash03x.github.io/options/#games) across individual training seeds. [Decision 49 in H.E.R.O.](https://yash03x.github.io/options/?game=Hero&actor=2&decision=49#games) opens a trace of an exploratory switch. The lookup covers all 255 nonempty sets for each actor.
- [Hand X-rays](https://yash03x.github.io/hand-xray/) lets you compare a brightness cutoff with a trained U-Net on a simulated hand. The chart shows aggregate scores on 59 held-out X-rays. The [segmentation repository](https://github.com/Yash03x/hand-xray-segmentation) includes the pairing checks, training code and evaluation.

Each project’s `demo/` directory is served here under `options/` or `hand-xray/`. For local previews, start the server at the site root so both paths work. I captured the project thumbnails from the maze and the simulated hand in the demos.

## Diffusion demo

The [CS726 project](https://github.com/Yash03x/3d-point-cloud-diffusion) was a team effort. The viewer replays one sampling run from each of our saved checkpoints. Both runs start with the same Gaussian noise. The helix uses a quadratic noise schedule and the sine surface uses a linear schedule. See our [experiment report](https://github.com/Yash03x/3d-point-cloud-diffusion/blob/main/report.pdf) for the comparison of all five schedules.

Each full recording stores 101 frames of 2,048 points in XYZ order. Frame zero contains the starting noise and frame 100 contains the final model output. Each coordinate is a signed little-endian 16-bit integer divided by 4,096. The maximum rounding error is 1/8,192 in standardized coordinates.

### Follow a dot

Click a point or choose **Follow a dot**. The viewer matches the same row in both recordings and draws its earlier positions in gold. Enter any number from 1 to 2,048 to follow a particular dot. Try 1,618 and 101 at step 100. The distance below the slider uses all three coordinates, so rotating the camera leaves it unchanged. This measurement describes one pair of samples and says nothing about the quality of the models.

A link such as [dot 1,618](https://yash03x.github.io/?view=compare&dot=1618#diffusion) opens a specific comparison at step 100. Tracing loads both full recordings, about 2.4 MiB in total, and holds the camera scale fixed for the entire path. With reduced motion enabled, choosing a dot shows its path without starting playback. The slider and Play button work either way.

### Check the recordings

Run `python3 tools/check_samples.py` with Python 3.8 or later. The script uses only the standard library. It checks the frame counts, compares the starting points byte for byte, verifies each lightweight preview against the final recording and verifies the three distances quoted in the dot example. It prints the camera radii at steps 0, 50 and 100. See [the camera calculation](https://github.com/Yash03x/3d-point-cloud-diffusion/blob/main/docs/replay.md) for the expected values.

### Recreate the samples

The site already includes the samples. To recreate them, use Python 3.12 with NumPy, CPU PyTorch 2.8.0 and PyTorch Lightning 2.5.5. From the site root, run the following in a fresh virtual environment.

```sh
git clone https://github.com/Yash03x/3d-point-cloud-diffusion.git ../3d-point-cloud-diffusion
git -C ../3d-point-cloud-diffusion checkout --detach f52a4c87f39c9156233be5ee44a4d934be24e007
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pytorch-lightning==2.5.5
python tools/export_samples.py ../3d-point-cloud-diffusion
```

The exporter calls the original model’s sampling method on CPU using seed 1618. It loads only the model weights and hyperparameters needed for inference. Small numerical differences are possible across platforms.

### Rendering

One canvas draws all 2,048 points with an orthographic projection. It groups marks by height into 32 paths and caps pixel density at 2×. At 500 × 250 CSS pixels, the canvas uses about 2 MB for the backing store. It redraws on playback, resize, and interaction. The camera adjusts its scale gently to keep every point visible, so screen distance varies across steps.

Use **Compare** or [open both recordings directly](https://yash03x.github.io/?view=compare#diffusion) to view them at the same step. The panels share the same rotation and camera scale, using the larger radius of the two point clouds at each step. The two runs use different trained models and noise schedules, so the replay illustrates the shapes they generate. See the report for the controlled schedule comparison.

The homepage loads only the last helix frame (12 KiB). The comparison link without a selected dot loads the last frame of each model (24 KiB total). The exporter writes each final frame to a separate `-end.bin` file so visitors can rotate the shapes before downloading a full recording. Selecting Play or moving the slider requests the active trajectory or both trajectories for Compare. Each recording is about 1.2 MiB. Browsers with data saver enabled wait for a click before requesting sample data.

Drag horizontally to spin a cloud. Rotate cycles through four fixed viewpoints. Use the arrow keys, Home and End on the slider. Playback starts on request and pauses when the viewer leaves the screen.

## Résumé

Edit [resume/index.html](resume/index.html) and open [the local résumé](http://127.0.0.1:3000/resume/) in Chromium. Print to PDF on A4 at 100% with headers and footers off. Save the single page as `resume/Yash-Mailapalli-Resume.pdf` and check its links. Both the profile and portfolio use that file.

## Course archive

My former IIT Bombay course pages are preserved on the [archive/course-site-2022 branch](https://github.com/Yash03x/Yash03x.github.io/tree/archive/course-site-2022).

## Credits

[DM Sans](assets/dm-sans-LICENSE.txt) is distributed under the SIL Open Font License. The GitHub and LinkedIn icons come from [Simple Icons](https://simpleicons.org/).
