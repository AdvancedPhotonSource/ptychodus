# Near-Field Ptychography

Near-field ptychography records Fresnel holograms rather than far-field diffraction patterns. The sample sits close enough to the detector that the beam footprint, not the diffraction envelope, sets what each frame covers, and a single frame already spans the full field of view.

Ptychodus treats how the exit wave reaches the detector as a property of the product, not a choice on the reconstructor. Declaring it is sufficient: the sampling, the propagation distance and the initial probe all follow from the declaration, and a reconstruction library is handed a product that is already correct for it.

## The Exit-Wave Propagation Is A Product Property

`exit_wave_propagation` lives on the product metadata, stored as `[Products] ExitWavePropagation` and editable in the **Exit Wave Propagation** column of the Products table or the row of the same name in the product editor. It takes one of three values:

| Value | Regime | Object pixel | Propagation distance | Probe |
| --- | --- | --- | --- | --- |
| `fraunhofer` | far field | `lambda z_d / (N dx_det)` | infinite | keeps the curvature of its optic |
| `fresnel_transform` | Fresnel | `lambda z_d / (N dx_det)`, the same | `z_d` | keeps the curvature of its optic |
| `angular_spectrum` | near field | `dx_det / M`, the detector pitch projected back | `z_d / M` | in the equivalent parallel-beam frame |

The Fresnel transform is Fraunhofer with the quadratic phase `exp(i pi x**2 / (lambda z_d))` kept rather than dropped. The two share an object pitch, a frame and a probe, so the full-aperture **Fresnel Number** of the object window decides between them: Fraunhofer needs it much less than one, and the Fresnel transform is exact at any value. Near field means the angular spectrum here, whose object grid is the detector grid.

Declaring the angular spectrum changes three things about the product itself:

- the object is sampled at the detector pitch back-projected through the beam, not through the Fourier relation;
- the propagation distance becomes the finite `z_d / M` rather than infinity;
- `average_pattern` back-propagates with the angular spectrum, which preserves pitch.

```{warning}
Only one library acts on the declaration today. A product declaring the Fresnel transform or the angular spectrum, handed to any other reconstructor, is reconstructed with a Fraunhofer forward model or refused. See [Reconstructing With pty-chi](#reconstructing-with-pty-chi).
```

## Two Inputs And One Derived Distance

Everything below is in the beamline frame: **+z downstream, origin at the object**. The geometry needs two numbers from you; the third is computed.

| Symbol | Field | What it is |
| --- | --- | --- |
| `z_d` | `detector_distance_m`, `[Products] DetectorDistanceInMeters` | Object to detector. Positive downstream. An input. |
| `z_f` | `focus_object_distance_m`, `[Products] FocusObjectDistanceInMeters` | **Signed position of the beam focus.** An input. |
| `z` | `object_plane_propagation_distance_m` | `z_d / M`. Derived, never entered. The distance an angular-spectrum reconstruction propagates. |

### The Sign Is The Geometry

`focus_object_distance_m` reads like an unsigned "distance from the focus to the object", but it is a *signed coordinate*. The ordinary magnifying setup — focus upstream of the sample, diverging cone — is **negative**.

This matters because a sign error produces a plausible number rather than an error. Writing `+0.001` for a focus 1 mm upstream describes a *converging* beam instead, giving `M = 999` where the truth is `1001`: no warning, and a reconstruction on a sampling that is wrong by 0.2%.

The cases are:

- `z_f < 0` — focus upstream, object in a diverging beam: `M = (|z_f| + z_d) / |z_f|`, magnifying.
- `z_f > 0` — focus downstream, object in a converging beam that crosses over before the detector: `M = (z_d - z_f) / z_f`.
- `z_f = 0` — no focusing optic, `M = 1` exactly. The sentinel cannot collide with a real value, since a focus in the object plane leaves the magnification undefined.

Both signed cases reduce to `M = abs((z_d - z_f) / z_f)`.

The **Magnification** and **Object-Plane Propagation Distance** rows of the product editor sit directly below **Focus-Object Distance**, so a wrong sign is visible as a magnification you did not expect rather than only as a pixel size three orders of magnitude from anything familiar.

### The Focus And The Defocus

A probe sampled past its focus states the same displacement in the opposite frame, its defocus:

```text
defocus_distance_m == -focus_object_distance_m
```

Every probe generator reads the defocus from the product's focus, and the product editor shows the one value both ways, as **Focus-Object Distance** and **Defocus Distance**; editing either row sets it.

Under the angular spectrum a probe generator works in the equivalent parallel-beam frame described [below](#why-z-is-not-z_d), the one the reconstruction runs in. The cone beam's spherical wave is what the magnification accounts for, so it is not left on the probe as well:

- `fresnel_zone_plate` and `kb_mirror` simulate the optic at the defocus, which sets the footprint, then divide out the spherical wave of the focus with {py:func}`ptychodus.api.simulate.probe.remove_defocus_phase`, centred on the beam axis, pixel `N // 2`, where the Fresnel transform puts the focus. A KB pair's astigmatism stays in the probe.
- `disk`, `rectangular` and `super_gaussian` stay flat-phased.
- `average_pattern` back-propagates the hologram over `z_d / M`, which already lands it in the equivalent object plane.

Under the Fresnel transform every generator forms the probe as it does for Fraunhofer, curvature and all, since the two share a frame.

`propagation_distance_m`, offered by the aperture generators and `average_pattern`, propagates the formed field by that distance with the angular-spectrum propagator, after any defocus curvature, and leaves the product's focus and the object pixel size as they are.

The angular spectrum needs the focus stated, because nothing in the data measures it there: the parallax estimate reads Fourier-plane patterns only. A driver given angular-spectrum data and no focus, on the command line or in the file, stops with an error; state 0 for a parallel beam.

```{note}
Attach a negative value with `=`. `--focus-object-distance-m=-1e-3` works and so does `--focus-object-distance-m -0.001`, but argparse reads a bare `-1e-3` as an option name rather than a number.
```

### Why `z` Is Not `z_d`

A cone beam magnifying by `M` images exactly like a parallel beam propagating `z_d / M` onto pixels `dx_det / M`. That is the Fresnel scaling theorem. An angular-spectrum reconstruction runs in that equivalent parallel-beam geometry, which is why the propagation distance a library is given is `z_d / M` rather than the lab-frame distance.

The figures below are illustrative, rounded from a detector of 512 pixels at 75 µm sitting 2 m from the sample at 10 keV — the rough scale of a zone-plate instrument, not a configuration to copy. Yours will differ; the identities will not.

| Case | `z_f` | `M` | `z = z_d / M` | Object pixel |
| --- | --- | --- | --- | --- |
| Parallel beam, no optic | `0` | `1` | 2 m, the detector distance | 75 µm, the detector pitch |
| Focus 1 mm **upstream**, diverging | **−1 mm** | ≈ 2000 | ≈ 1 mm | ≈ 37 nm |
| Focus 1 mm downstream, converging | +1 mm | ≈ 2000 | ≈ 1 mm | ≈ 37 nm |

The two signed cases land within a part in a thousand of each other, which is the point of the warning above: at this scale a sign error is a 0.1% error in the sampling, not an obvious one. The exact magnifications are 2001 and 1999.

Fraunhofer and the Fresnel transform only care about `z_d`. The magnification cancels there — the equivalent geometry scales pixel and distance by the same factor in `lambda z / (N dx)` — so both are passed the lab-frame distance, and the probe carries the focus curvature instead. The Fresnel number is *not* made invariant, and should not be: a focusing optic really does move the geometry toward near field.

`exit_wave_propagation` and `magnification` are independent. An optic says where the waist sits, not how the detector samples the exit wave; Fraunhofer with an optic and the angular spectrum without one both occur.

## Which Propagator Runs

The declaration names the propagator, and ptychodus builds the one it names rather than selecting by the geometry: probe simulation, the diffraction simulator and the spectral initial guess all follow it, and the propagation-analysis panel always uses the angular spectrum.

Whether the geometry samples the declared propagator is a separate question, answered by the **sampling number**

```text
S = N p**2 / (lambda |z|)
```

per axis: the extent `N` times the Fresnel number of one detector pixel `p` at the declared distance, in the declared frame. For the angular spectrum that is the equivalent pitch `dx_det / M` over `z_d / M`, so `S = N dx_det**2 / (lambda z_d M)`; for the Fresnel transform it is the lab-frame pitch over `z_d`, `M` times larger. It is not the full-aperture Fresnel number, which is `N S` under the angular spectrum.

Both propagators are sampled over the whole grid when `S >= 1` on every axis:

- the angular spectrum keeps the pitch, and its transfer function is undersampled below one, so `S >= 1` is necessary for it;
- the Fresnel transform needs its quadratic phase sampled only where the illumination is nonzero, which holds whenever the illumination fits within the detector width; `S >= 1` guarantees it for the whole window.

The angular spectrum suits wide-field, holographic illumination at the detector pitch. The Fresnel transform suits a compact probe in a geometry whose Fresnel number is too large for Fraunhofer.

## Setting It Up In The GUI

You supply the quantities the instrument measures — detector distance, photon energy, the focus position, and the detector pixel size the file usually already carries. Ptychodus derives the rest: the magnification, the object pixel size and the propagation distance are computed from those and displayed, never entered.

In navigation-bar order:

Diffraction
: Load the dataset. The detector pixel size comes from the file as it does for a far-field scan, and the wizard's *Detector Pixel Size* group is there for a layout that records none. A reader that knows the propagation also fills the **Exit Wave Propagation** and **Focus-Object Distance** rows of the metadata page; check them to apply what the file declared.

: The angular spectrum raises the stakes on that pixel rather than changing who provides it. It *is* the reconstruction resolution there, so a file that records a raw sensor pitch where the beam actually saw an effective one — a scintillator and visible-light objective being the usual reason the two differ — puts every derived quantity out by that ratio. It shows up immediately in the Products rows below, which is the point of reading them.

Products
: Enter **Detector-Object Distance** and **Photon Energy**, and set the propagation in the **Exit Wave Propagation** column. Double-click the product for the editor, where **Focus-Object Distance [mm]** lives; leave it at `0` for a parallel beam, or give the signed focus position for a cone beam.

: Then read the accounting back off the derived rows. For the angular spectrum, **Magnification** should be `1` for a parallel beam and should match the optic for a cone beam; **Object Plane Pixel Width** should equal the detector pixel divided by that magnification; **Object-Plane Propagation Distance [mm]** should be the detector distance divided by it; and **Fresnel Number** should be large. Four numbers you did not type, each one a check on one you did.

: Changing the propagation of a product whose probe and object are already built leaves their arrays on the old pitch. Rebuild them, or the reconstruction refuses the product.

Probe
: `average_pattern` is the propagation-aware generator and the right cold start for flat bright-field illumination. A focusing-optic generator is not wrong in itself — a defocused zone plate is exactly what a cone-beam instrument needs — so choose by the illumination, not by the propagation. `rectangular` and `disk` work as a flat cold start.

Object
: `random` is fine. Near field needs little padding, because one frame already covers the full field of view.

Processing
: Choose a library that implements the declared propagation, and an algorithm it offers. See [Reconstructing With pty-chi](#reconstructing-with-pty-chi) for the one that does so today.

## From The Command Line

Every beamline driver takes the propagation as an option:

```sh
ptychodus-reconstruct-lamni --exit-wave-propagation angular_spectrum \
  --focus-object-distance-m=-1e-3 \
  --diffraction-file scan.h5 --position-file scan.dat --output-directory out/
```

`--focus-object-distance-m` is required for the angular spectrum unless the diffraction file records the focus. The batch drivers take the same two values in a settings file:

```yaml
metadata_overrides:
  exit_wave_propagation: angular_spectrum
  focus_object_distance_m: -0.001  # required for the angular spectrum unless the file records it
```

## Reconstructing With pty-chi

pty-chi has a Fresnel-transform and an angular-spectrum forward model, and ptychodus-torch's spectral refinement acts on the declaration as the `spectral` generator does; they are the libraries that do. cdtools refuses anything but Fraunhofer; the others reconstruct with a Fraunhofer forward model, which fails as a poor image rather than as an error.

Nothing below is configured by hand. The product resolves it all on the way into the library, and a value you set that contradicts the product is reported rather than silently honoured.

| Option | Fraunhofer | Fresnel transform | Angular spectrum | Why |
| --- | --- | --- | --- | --- |
| `free_space_propagation_distance_m` | infinite | `z_d` | `z_d / M` | The plain FFT, the lab-frame distance, or the equivalent parallel-beam distance. |
| `fft_shift` | set | cleared | cleared | Only the plain FFT puts the DC component at a corner; the other two are centred in and out. |
| `forward_model_options.pad_for_shift` | — | — | raised from `0` to `50` | A bright-field probe wants a margin to shift into. Only the default is replaced, never a value you chose. Full-object sampling ignores it — see [Object Sampling](#object-sampling). |

### Before The Run

pty-chi records no detector pitch and picks its finite-distance propagator itself, from the object pixel's Fresnel number, so before it runs ptychodus checks that its pick is the declared one:

- given the detector pitch of the patterns, the pitch the declaration implies for the probe grid must match it — a mismatch means the probe and object were built for another propagation, and is refused, or only reported for Fraunhofer;
- every sampling number must reach one. Below it the angular spectrum is undersampled, and pty-chi would run the angular spectrum in place of a declared Fresnel transform.

At or above one the pick is the declared propagator, so nothing more is needed. A refusal names the sampling numbers and what to change: bin the patterns by at least `1 / S`, which multiplies `S` by the binning factor at the cost of resolution; crop them to at least `N / S` pixels, if the detector has them; or, for a cone beam whose illumination fits within the detector, declare the Fresnel transform, whose sampling number is `M` times larger.

### Object Sampling

**Shift Operator:** decides how the object is sampled under the probe, and its default `AUTO` resolves differently at a finite distance than in far field. At a finite propagation distance, when the probe exceeds 80% of the object in *both* dimensions on the probe pixel grid, it resolves to `FULL_OBJECT`: the whole slice is shifted periodically rather than a patch being cut from it. Far field never resolves that way, whatever the probe size.

Two consequences worth knowing before reading a near-field reconstruction. Periodic shifting wraps — a feature crossing one edge of the object reappears at the opposite edge — and full-object sampling **ignores Pad For Shift:**, so the margin the table above raises to `50` stops applying. `DM` and `RAAR` keep normalized-adjoint object updates under it, which are approximate for fractional shifts, so their convergence can differ from patch sampling under cropped or non-uniform illumination.

Set **Shift Operator:** to `PATCH` to cut a patch from the object under each probe position whatever the geometry, which keeps **Pad For Shift:** in effect and does not wrap.

### Algorithm

Pick **BH**, which reconstructs a hologram better than stock LSQML. The GUI default is **LSQML**, so selecting BH is a manual step. The beamline drivers reconstruct with pty-chi and fall back to BH on their own for an angular-spectrum run given no `--options` document, and to LSQML otherwise.

Near-field scans often have few enough patterns to run as a single batch, where **BH Method:** `CG` converges faster than the default `GD`.

A high-count hologram suits the Gaussian noise model, which is pty-chi's default. Poisson buys nothing here and costs conditioning.

### Propagator

Inside the reconstruction pty-chi picks `FourierPropagator` at infinite distance, and otherwise asks, per axis, whether `N dx**2 / (lambda |z|)` — the object pixel's Fresnel number times the extent — falls below one, taking the Fresnel transform when either axis says yes and the angular spectrum when neither does. For an angular-spectrum product that quantity is the sampling number `S`; for a Fresnel-transform product it is `1 / S`. That duality is why a sampled declaration is always the propagator pty-chi runs. For the illustrative instrument above, declared angular spectrum:

| Geometry | `S` | Selected |
| --- | --- | --- |
| Parallel beam, 75 µm over 2 m | ≈ 1.2e4 | angular spectrum |
| Cone beam, 37 nm over 1 mm | ≈ 5.6 | angular spectrum |

Hard X-ray geometries clear the threshold comfortably, but not every geometry does. `S` falls as `1 / M`, so this instrument reaches it near an `M` of `1.2e4`, and soft X-rays reach it at modest distances: 512 pixels of 1 µm at a wavelength of 1 nm and 0.8 m give `S = 0.64`. There an angular-spectrum product is refused rather than run with the Fresnel transform, which would simulate a detector pitch `1 / S` times too coarse.

```{warning}
The **Forward Model:** combo in the Autodiff panel is not a propagator selector. It maps to pty-chi's `ForwardModels` enum, whose members are `base` and `planar_ptychography`, and it appears on that one algorithm's page only.
```

### Supplying Your Own Options

`--print-options` names, in the comment above `task`, the fields ptychodus always derives from the data, which an options document must leave alone. `fft_shift` is among them: it states where the detector plane keeps its DC component, which the declared propagation settles. `pad_for_shift` is not, because it is derived only for an angular-spectrum product; set it for any other run as you like.

## Known Limitations

Multi-distance holo-ptychography is not supported
: `detector_distance_m` is a scalar on the product, and the libraries carry a single propagation distance to match. One distance per reconstruction; combining several detector planes would need a forward model that accepts more than one.

The wave grid is the detector extent
: The probe and object are sampled on a grid the size of the patterns, so a geometry whose sampling number is below one is refused rather than reconstructed on a larger grid.

Affine position correction rejects the angular spectrum
: `transform_product` raises for an angular-spectrum product, whose object pixel carries no detector distance for a position scale to calibrate. A Fraunhofer or Fresnel-transform product is calibrated alike, focused or not, since the magnification cancels from its pixel.

Angular-spectrum *simulation* is exact only at `M == 1`
: The forward model does not normalize amplitudes by `1 / M**2`, so simulated counts scale with the magnified area, and `layer_spacing_m` is taken in the object frame rather than rescaled into the equivalent parallel-beam geometry.

Only one library implements the Fresnel transform and the angular spectrum
: Any other reconstructor given such a product refuses it or reconstructs it with a Fraunhofer forward model, because the product it receives is well-formed either way.

A near-field dataset left declared Fraunhofer is not detected
: The regime warning cannot catch it. Fraunhofer derives a self-consistent object grid, so the Fresnel number it computes comes back small rather than large. The visible check is the **Object Plane Pixel Width** row: a value orders of magnitude below the detector pitch means the declaration is wrong.
