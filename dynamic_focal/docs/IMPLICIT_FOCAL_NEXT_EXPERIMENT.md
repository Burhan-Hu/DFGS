# Implicit focal: next discriminating experiment

## Current decision

The fair SIFT/LightGlue audit rejected the current epipolar pipeline. Do not spend
more time tuning matcher thresholds, spline knots, PF weights, or reanchoring.
The next experiment must test whether **static-scene structure provides enough
absolute focal information** before any 7DGS training.

## Why a static subset is the right next test

The current scenes mix static and dynamic content. A single dynamic object can
produce many high-confidence but geometrically inconsistent matches, which then
dominate the robust epipolar objective. A static-scene subset removes that
confound without changing the focal parameterization or adding a learned prior.

This is a recoverability test, not a claim that static scenes solve the original
dynamic-scene problem. If it fails, static structure alone is insufficient and an
independent absolute cue is required. If it succeeds, the next question is whether
static regions can be selected reliably inside dynamic scenes.

## Experiment E1: static-subset epipolar recovery

### Data

Use the existing local InFlux++ Synth scenes. Do not download new data.

Candidate partitions/scenes should be chosen from the existing 24-scene manifest
and inspected visually. The current `070`/`523` pair is not a static subset: both
are `hi_zoom/hi_focus` indoor scenes with dynamic content.

Selection rules:

1. Prefer scenes with large static structures and limited moving objects.
2. Require non-trivial camera translation and rotation across training frames.
3. Require focal variation large enough to test temporal shape, not only a
   constant focal.
4. Keep at least two independent scenes; do not select only the easiest sample.
5. Use training frames only for fitting. GT focal remains evaluation-only.

If no clearly static scene is available locally, construct a static subset by
masking dynamic regions with an independently validated segmentation/tracking
mask. Do not use GT epipolar residuals to create the mask.

### Method

For each selected scene:

1. Extract SIFT or LightGlue matches on the same deterministic frame pairs used
   in the rejected audit.
2. Fit one shared scene focal per pair with the existing robust Sampson-bound
   objective.
3. Report pair focal error, R@10%, lower-bound collapse rate, and GT epipolar
   residual.
4. Repeat across frame gaps 1/4/12/24.
5. Only if pair recovery is reliable, fit a low-dimensional temporal focal
   trajectory and evaluate held-out training frames.

No GT-based match filtering is allowed. The earlier pilot's median-GT inlier
selection must not be used as a static mask.

### Controls

- **Positive control:** synthetic static correspondences generated from known 3D
  points and the scene poses. This checks the optimizer and coordinate convention.
- **Matcher control:** fair SIFT versus LightGlue on identical pairs.
- **Dynamic control:** the existing `070`/`523` results, to measure whether static
  selection actually removes the failure mode.
- **Parallax control:** report results separately by camera baseline and rotation,
  not only by frame-index gap.

### Acceptance gate

Proceed to temporal focal fitting only if:

- both selected scenes show a material improvement over the rejected dynamic
  controls;
- pair R@10% is substantially above the current 2--9%;
- lower-bound collapse is rare rather than systematic;
- estimates are stable across frame gaps;
- the temporal trajectory generalizes to held-out training frames;
- no GT focal or GT epipolar information enters matching, masking, or fitting.

If static-subset recovery still fails, stop the epipolar route. The next required
change is an independent absolute cue, not another matcher or robust-loss tweak.

## Experiment E2: independent absolute cue (only if E1 fails)

Potential cues must be evaluated for actual availability and independence:

- known metric object size or calibrated depth in the scene;
- camera metadata containing a physical focal length and sensor size;
- a separate static calibration object observed across frames;
- an external monocular depth estimator with explicit scale uncertainty.

PF is not an independent absolute cue: its synthetic absolute focal error is
already about 50--60%. A learned depth prior without metric scale is also not
sufficient by itself.

## Immediate implementation status

E1 is designed but not yet run. No static subset has been selected, no new focal
trajectory has been fitted, and no 7DGS training has been started from the rejected
epipolar estimates.
