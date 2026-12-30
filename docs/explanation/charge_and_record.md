---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# From light to a record

Between a star and a number in a file the light changes its form three times: photons at the
mirror, electrons in a pixel, and a number that the electronics write down. Each form has a
function, and it matters which one you ask for.

| Step | Function | What it returns | Unit |
|---|---|---|---|
| Light arrives | `sources`, `background` of skyscapes | flux of each source, brightness of the sky | photons/s/m$^2$/nm, and per sr |
| Pixels fill | {func}`~coronagraphoto.collect` | the mean **charge**, one image for each kind of light | electrons of the whole exposure |
| Pixels are read | {func}`~coronagraphoto.expected` | the mean **record**, and the charge | electrons, or counts of a counting detector |
| One read happens | {func}`~coronagraphoto.simulate` | a **frame**, with noise | as the record |

There are no rates in this table. An exposure has a length, so everything after the mirror
is a number of electrons in that time.

The examples use the system of the [first tutorial](../tutorials/first_image.md).

```{code-cell} ipython3
import equinox as eqx
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from example_system import cmap, color, look, observatory, scene, sky
from hwoutils.status import status_names

from coronagraphoto import COMPONENTS, expected

record, collected = expected(sky, observatory, look)
```

## Charge: who sent the electrons

`collected.charge` keeps the kinds of light apart, in the order of `COMPONENTS`. This is the
last place where that is possible. An electron does not know where it came from.

```{code-cell} ipython3
charge = np.asarray(collected.charge.data)
for name, image in zip(COMPONENTS, charge):
    print(f"{name:10s} {image.sum():9.1f} electrons")
print(f"{'all light':10s} {charge.sum():9.1f} electrons")
print(f"{'record':10s} {float(record.data.sum()):9.1f} electrons")
```

The record holds a little more than the light. The rest is charge that no light made: the
dark current of each pixel for an hour, and the electrons that each read of a frame adds.

```{code-cell} ipython3
dark = 4096 * (3e-5 * 3600.0 + 1e-3 * 36)
print(f"by hand: 4096 pixels x (3e-5 per second x 3600 s + 1e-3 per frame x 36 frames) = {dark:.1f}")
print(f"record less light: {float(record.data.sum()) - charge.sum():.1f}")
```

## Record: what the electronics make of it

For a normal detector the record is the charge plus the dark charge and the offset, so it
grows in step with the charge. The record of two sources together holds the sum of their
charges, and the dark charge and the offset once. A detector that *counts photons* is
different. It multiplies the electrons of a pixel in each frame and asks only whether there
were any. Two electrons in one frame are one count. The more light, the more is missed:

```{code-cell} ipython3
multiplying = DetectorHardware(pixel_scale_arcsec=0.007, shape=(64, 64), qe=0.9, read_noise_e_rms=60.0)
counter = CountingDetector(multiplying, em_gain=1000.0, threshold_e=300.0)

per_frame = np.linspace(0.0, 3.0, 40)
frames = look.plan.n_frames
blank = jnp.zeros(counter.charge_grid.shape)
counts = [float(counter.read_out(blank + n * frames, look.plan)[0, 0]) / frames for n in per_frame]

fig, ax = plt.subplots(figsize=(4.4, 3.2), layout="constrained")
ax.plot(per_frame, per_frame, "--", color="0.6", label="every electron counts")
ax.plot(per_frame, counts, color="0.15", label="photon counting")
ax.set_xlabel("Electrons of light in a pixel and frame")
ax.set_ylabel("Counts in a frame")
ax.legend(frameon=False)
plt.show()
```

So the record must be made from all of the charge at once. That is why `expected` gives the
charge by source and only one record. A counting detector takes the place of the other one
in an {class}`~coronagraphoto.Observatory`. It refuses `time_bins` above one, because the
count of a mean is not the mean of the counts: take one exposure for each part of the time,
and add their records. {func}`~coronagraphoto.near.law_near` refuses it.

What a planet adds to the counts depends on the light that is there already. A law and
{func}`~coronagraphoto.source_response`, from which a spectrum is measured, take the slope of
the solid curve at all the light of the sky that you give them. A planet that is bright enough
to move along the curve has to be in that sky.

## Status: what a number leaves out

Every image has a second array of whole numbers, its *status*. Zero means that there is
nothing to say. Each other reason is one bit, so reasons can be combined, and
`status_names` spells them out. There are two kinds:

- **Something is left out.** The number is right for all that it includes. Some light is not
  in it, or only as an estimate.
- **The value is unknown.** Nothing should be read from the pixel, and a law or a fit does
  not use it.

Move the planet to 15 AU. At 10 pc that is about 1.5 arcsec from the star, far beyond the
last image in the coronagraph's package:

```{code-cell} ipython3
far = eqx.tree_at(lambda s: s.dynamics.orbits.a_AU, scene, jnp.array([15.0]))
far_record, far_light = expected({"Sun twin": far}, observatory, look)

planet = COMPONENTS.index("planets")
print("electrons from the planet:", float(far_light.charge.data[planet].sum()))
print("status of its image:", status_names(int(far_light.charge.status[planet][32, 32])))
print("electrons it would give if all of its light passed:", round(float(far_light.missing_e[planet]), 2))
print("status of the record in the middle:", status_names(int(far_record.status[32, 32])))
```

The image of the planet is empty and says that it is. `missing_e` is the light that has no
place. The record stays usable, because a planet 95 $\lambda/D$ away hardly matters here,
and it carries the mark so that nobody has to remember. `is_unknown` of `hwoutils.status`
tells the two kinds apart:

```{code-cell} ipython3
from hwoutils.status import is_unknown

print("pixels that may not be read:", int(is_unknown(far_record.status).sum()))
```

### Dust beyond the reach of the optics

The dust does not end where the detector does. What lies beyond still shines into the
pixels, through the faint wings of its images. The camera draws dust point by point up to
8 $\lambda/D$ past the detector, or as far as the optics know. For the rest it takes an even
sky that is as bright as the dust out there. That light is in the image, as an estimate.

This package knows the light of dust up to 18.6 $\lambda/D$ to each side of the star. The
detector of 64 pixels ends at 14.2 $\lambda/D$, and there the estimate is good. One of 80
pixels ends at 17.8 $\lambda/D$, so its outer pixels look right past the last point:

```{code-cell} ipython3
from dataclasses import replace

from chargedup.integration import IntegratingDetector

wide_chip = DetectorHardware(pixel_scale_arcsec=0.007, shape=(80, 80), qe=0.9)
wide = replace(observatory, detectors={"visible": IntegratingDetector(wide_chip)})
wide_record, wide_light = expected(sky, wide, look)

disk = COMPONENTS.index("disk")
for pixels, light in ((64, collected), (80, wide_light)):
    marked = np.asarray(light.charge.status[disk]) != 0
    print(f"{pixels} by {pixels} pixels: {marked.sum()} marked")

fig, ax = plt.subplots(figsize=(4.2, 3.4), layout="constrained")
shown = ax.imshow(np.log10(wide_light.charge.data[disk]), origin="lower", cmap=cmap)
ax.contour(marked, levels=[0.5], colors=[color["planet"]])
ax.set_xlabel("Column")
ax.set_ylabel("Row")
fig.colorbar(shown, label="Dust, log$_{10}$ of electrons per pixel")
plt.show()
print("what they say:", status_names(int(wide_record.status[0, 0])))
```

Outside the line the last point is so close that the estimate can be wrong by more than half
a percent of the light of the dust in the pixel. The mark starts there because a delivered
package is itself no better than that for real dust. Such a pixel can be used. Near the
star, where one looks for planets, nothing changes.

A bright belt far out is the other case, because an even sky says little about it. If your
optics can draw it, tell the instrument how far to go, with
`Instrument(..., sky_reach_arcsec=...)`.

### The reasons by name

These are the reasons that a camera image meets most often:

| Name | Kind | What happened |
|---|---|---|
| `SOURCE_LEFT_OUT` | left out | the optics cannot place a source, or the light of dust beyond their reach is a rough estimate in this pixel |
| `SOURCE_UNKNOWN` | unknown | such a source may be bright in this pixel |
| `PIXEL_UNKNOWN` | unknown | the data of the optics end here, or the wavelengths are too few for a pixel this far out |
| `BLUR_LEFT_OUT` | left out | light moved by more than the shortest wavelength over $D$ within one time bin, counted as the path on the sky plus the arc of the roll, or the pixel is so far from a star behind the target that the rings of the star are not smeared as the band smears them |
| `HEAD_ACCURACY` | unknown | a counting detector is too full for its formula |
| `SATURATED` | unknown | a pixel, or one that is coupled to it, gets more electrons in a frame than it holds |

The last one needs a number from you: `full_well_e` of the hardware. Without it no pixel ever
fills up. That does no harm in a dark hole, and all the harm where a star stands beside the
mask, as in a target acquisition or an unocculted calibration. A star of fifth magnitude puts
2e9 electrons into one pixel of a 7 m telescope in 100 s and 50 nm, and a pixel holds 1e5 or less:

```{code-cell} ipython3
shallow = DetectorHardware(pixel_scale_arcsec=0.007, shape=(64, 64), qe=0.9, full_well_e=6e4)
bright = blank.at[32, 32].set(2e9 * frames)
print("status of the full pixel:", status_names(int(IntegratingDetector(shallow).status(bright, look.plan)[32, 32])))
```

## An exposure is a window of time

Everything is a mean over the time from start to stop. A planet moves in that time, and a
telescope may turn. The camera draws a moving source at two places that have the mean and
the spread of its path. Behind a vortex the peak is then off by 0.1 percent along a path of
0.9 $\lambda/D$, and beside the dark line of a mask by 3 percent along 0.4 $\lambda/D$. Light
whose path is longer than the shortest wavelength over $D$ is marked `BLUR_LEFT_OUT`. For a
longer path, or a smaller error, ask for `expected(..., time_bins=4)`, or split the exposure.
A counting detector takes only the second.

## Frames from a file

{class}`~coronagraphoto.Frame` holds what one exposure recorded: its name, the data and a
status for each pixel. `simulate` returns it, and a file of a real telescope is put into the
same form:

```{code-cell} ipython3
from hwoutils.status import REJECTED

from coronagraphoto import Frame

counts = np.array([[12.0, 15.0], [np.nan, 14.0]])  # what a file holds
quality = np.array([[0, 1], [0, 0]])  # its own flags, where 1 means a bad pixel
frame = Frame("roll 1", counts, np.where(quality == 1, REJECTED, 0))
print([[status_names(int(word)) for word in row] for row in frame.status])
```

A law, a fit or a spectrum then does not ask whether its frames were drawn or observed.

A reduced frame often comes with an error for each pixel. State it with the exposure, and a
law takes it as it is, whatever light the model puts there. `before` is noise that arises
before neighboring pixels couple, and `after` is all that is added later. An offset that the
pixels of a row share goes into `offsets`.

```{code-cell} ipython3
from optixstuff import FramePlan, Pointing
from priorities import GridNoise, ReadOffsets

from coronagraphoto import Exposure

error_e = np.array([[3.0, 3.5], [9.0, 3.2]])  # what the file calls ERR, in electrons
rows = ReadOffsets(row=[2.0], column=[0.0], alternating=[0.0])
known = GridNoise(np.zeros((1, 2, 2)), error_e[None] ** 2, offsets=rows)
exposure = Exposure(
    "roll 1",
    start_s=0.0,
    target="star",
    instrument="camera",
    pointing=Pointing(0.0),
    plan=FramePlan(600.0, 1),
    noise=known,
)
```
