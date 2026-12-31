# Yash Mailapalli

[Portfolio](https://yash03x.github.io/) · [Diffusion demo](https://yash03x.github.io/#diffusion) · [Technical notes](https://yash03x.github.io/#notes) · [Résumé](https://yash03x.github.io/resume/) · [GitHub profile](https://github.com/Yash03x)

I’m a data scientist. This site collects my machine learning projects at IIT Bombay and the tools I build in my spare time. The black hole illustration was inspired by [Cosmic Simulation](https://github.com/Yash03x/cosmic-simulation).

## Local preview

Run `python3 -m http.server 3000 --bind 127.0.0.1` from the repository root, then open [localhost:3000](http://127.0.0.1:3000/). The site needs no build step.

The introduction and projects are in `index.html`. The images, typeface, and recorded samples live in `assets/`. With JavaScript disabled, the page shows still images of the black hole and the final helix.

## Diffusion demo

The [CS726 project](https://github.com/Yash03x/3d-point-cloud-diffusion) was a team effort. The viewer replays one sampling run from each of our saved checkpoints. Both runs start with the same Gaussian noise. The helix uses a quadratic noise schedule and the sine surface uses a linear schedule. See our [experiment report](https://github.com/Yash03x/3d-point-cloud-diffusion/blob/main/report.pdf) for the comparison of all five schedules.

Each file stores 101 frames of 2,048 points in XYZ order. Frame zero contains the starting noise and frame 100 contains the final model output. Each coordinate is a signed little-endian 16-bit integer divided by 4,096. The maximum rounding error is 1/8,192 in standardized coordinates.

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

By default the first file loads when the viewer enters the viewport and the second loads on request. The comparison link requests both when the viewer enters the viewport. Each file is about 1.2 MiB. Browsers that advertise data saver mode wait for a click. Native buttons and a range slider handle touch and keyboard input. Playback starts on request and pauses offscreen.

## Résumé

Edit [resume/index.html](resume/index.html) and open [the local résumé](http://127.0.0.1:3000/resume/) in Chromium. Print to PDF on A4 at 100% with headers and footers off. Save the single page as `resume/Yash-Mailapalli-Resume.pdf` and check its links. Both the profile and portfolio use that file.

## Course archive

My former IIT Bombay course pages are preserved on the [archive/course-site-2022 branch](https://github.com/Yash03x/Yash03x.github.io/tree/archive/course-site-2022).

## Credits

[DM Sans](assets/dm-sans-LICENSE.txt) is distributed under the SIL Open Font License. The GitHub and LinkedIn icons come from [Simple Icons](https://simpleicons.org/).
