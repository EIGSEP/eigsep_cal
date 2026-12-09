# eigsep_cal

EIGSEP instrument model and staged Bayesian calibration.

The package is being rebuilt. It will hold:

- an instrument forward model from antenna temperature to measured power
  per switch state (noise waves coupled through the reflection
  coefficients, noise source, gain drift, switch-path S-parameters,
  additive post-switch terms);
- stage solvers that return posteriors, not point estimates, so later
  stages can carry the uncertainty forward;
- nothing that models the sky. Sky, beam and horizon simulation lives in
  `eigsep_mock_analysis` (eigsim), which imports this package to generate
  synthetic data.

Today it contains the v0 forward model and data objects of
`docs/api.md`:

- `SParams`, `embed`: two-port cascade and available gain (§ 4.3);
- `ReceiverModel`, `noise_wave_map`: receiver noise parameters (§ 4.2);
- `Source`, `power`, `radiometer_noise`: power per switch state (§ 4.1,
  § 4.4), checked against a direct wave-equation solution to 1e-11 K;
- `SkyTemperature`, `Reflection`, `Observation`, with npz save/load for
  the last two (§ 5).

It also contains the minimal three-state Y-factor calibration in
`dicke`: `calc_Tant_star` (Monsalve et al. 2017, eq. 1), `mismatch`,
and the same equations as straight lines in the measured power,
`tstar_coefficients` and `receiver_s11_coefficients`
(T = scale · P + offset). The line form lets a calibration built from
nearby noise-source, load and S11 measurements be applied to any
integration afterwards; `eigsep_data`'s `tcal` product uses it. It
assumes equal gain on every switch path and no receiver noise waves,
and the result sits at reference plane P (§ 3 of `docs/api.md`).

`noise_source` gets the noise source's temperature from a bench run that
switches a hot load, a reference load and the noise source through the
switch: with the noise-source path's reflection at P measured, the slope of
`M_hot T_hot - (1 - Q) M_ref T_ref` against `Q M_NS` is `T_NON`, the
noise-source path's temperature at P, which does not depend on the
receiver (`source_temperature_terms`, `fit_source_temperature`).
`tns_as_received` turns an excess at P into the `T_NS` a given receiver
takes above its load, the quantity `dicke.tstar_coefficients` uses;
`rescale_tns` redoes a calibration for a different `T_NS`; and
`excess_from_enr`, `enr_from_excess` and `switched_ratio_noise` go with
them. Same minimal model as `dicke` (no noise waves, no switch-path loss).

It also contains `calkit`, the OSL calibration math of Monsalve et al.
2016, moved here from `cmt_vna` so that package only drives the
instrument; and `S11`, below.

## S11

`S11` reads the raw S11 HDF5 files written by the observing VNA loop
(`eigsep_base.io.write_s11_file`) and calibrates them in process. It
replaces `data-analysis/scripts/calibrate_field_s11.py` and the
per-DUT `*_calibrated.h5` files it used to write; nothing is written
to disk now.

```python
from eigsep_cal import S11

s11 = S11(datadir)                     # a directory or a single file
s11.calibrate()                        # 2026 packaged characterizations
```

`calibrate()` defaults to the characterization files shipped in
`src/eigsep_cal/data/` for the object's season; see that directory's
README for their format and naming. 2026 is shipped; until 2025 is
added, that season needs its files passed explicitly:

```python
s11 = S11(datadir, year=2025)
s11.calibrate(switchpaths, osldata)
```

`year=None` has no switch S-parameters, so only the `raw` and `vna`
planes are produced, against an ideal OSL model. No characterization
files are needed and timestamps come from whichever source the file
has, making it the quickest look at a directory whose season you have
not established:

```python
S11(datadir, year=None).calibrate()
```

Loading and calibrating are separate: the constructor only reads
files, so the object is cheap to build and can be inspected (`duts`,
`timestamps`, `freqs`, `skipped`) before committing to a pair of
characterization files.

### Calibration chain

```
raw --[de-embed the VNA's own internal OSL]--> vna
    --[de-embed the VNA-leg switch path]-----> dut
    --[embed the RF/LNA-leg switch path]-----> lna
```

How far a DUT gets is a property of the season's switch topology, held
in the hard-coded `DEEMBED_DICTS` / `EMBED_DICTS` and picked by `year`
(`None` has no switch S-parameters, so everything stops at `vna`).
A DUT with an empty list already sits at that plane and stops one
shallower: in 2026 `load` and `noise` stop at `vna`, and `rec` stops at
`dut`, while 2026 `ant`/`amb` and 2025 `load`/`noise` run the whole
chain. Every capture also carries a `"default"` alias pointing at the
deepest plane it actually reached.

`year` also selects where capture timestamps come from. 2026 headers
carry `metadata_snapshot_unix`; 2025 files have no such key, so the
time is parsed from the filename (`ants11_20250719_102527.h5`) as
Mountain Standard Time, a fixed UTC-7.

Passing `None` for both arguments, or building with `year=None`, uses
an ideal (+1, -1, 0) OSL model and reaches `vna` only -- the
quick-look path, needing no characterization files. This replaces the
old `RawS11`.

### Reading the result

The result is indexed by DUT, capture time and plane. Fix two, sweep
the third:

```python
times, s11s  = s11.get_all_s11s(dut, plane)        # sweep time
times, s11s  = s11.get_all_duts(timestamp, plane)  # sweep DUT
time,  planes = s11.get_all_planes(dut, timestamp) # sweep plane
```

Each returns the matched capture time(s) alongside the data, because a
requested timestamp snaps to the nearest capture and the DUTs are not
measured in lockstep -- the receiver sits in its own files, so
`get_all_duts` matches each DUT separately and returns a `{dut: time}`
dict. A DUT or capture that never reached the requested plane is left
out rather than raising. `get_s11(dut, timestamp)` additionally pairs
the DUT with the receiver, and `get_dly` / `get_all_dlys` give the
Blackman-Harris-windowed delay spectrum on `dlys`.

### R60 corrections

Two errors of the Copper Mountain R60 VNA survive the internal OSL: a
conjugate (IQ-image) term, `z = y + beta conj(y)`, and a complex step
across 46.875 MHz. `eigsep_cal.vna_corrections` has functions to measure
and remove them (`estimate_beta` from a long open or shorted cable,
`remove_conjugate`, `fit_step`, `remove_step`); `calibrate` applies
whatever its `correct` hook returns to every raw reading, DUTs and
internal standards (`"VNAO"`, `"VNAS"`, `"VNAL"`), before the internal
OSL:

```python
from eigsep_cal.vna_corrections import estimate_beta, remove_conjugate

beta = estimate_beta([p["raw"] for p in s11.sp1_open.values()], s11.freqs_mhz)
s11.calibrate(correct=lambda z, name, t: remove_conjugate(z, beta))
```

Which reading gets which correction, and the step's windows, are the
caller's: they belong to one VNA unit and frequency grid. With no hook
the chain is unchanged.

### Frequency axes

Nothing here interpolates in frequency. A directory can mix sweep
spans -- a run out to 500 MHz beside the usual 250 MHz ones -- so the
axis shared by most files wins and the rest are excluded, each listed
in `skipped` with a reason.

### eigsep_base

Reading raw files needs `eigsep_base`, which is not on PyPI. It is
imported lazily, inside the reader, so the rest of the package stays
installable and importable from PyPI dependencies alone. Install it
from a sibling checkout:

```bash
pip install -e ../eigsep_base
```

The 2024 Vivaldi gain calibration (`vivaldi_cal/`) and the `eigsep_corr`
dependency were removed; they are preserved at tag `legacy-2024`.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Recent changes

- 2026-12-09: `vna_corrections` and `S11.calibrate(correct=...)`: the R60's
  conjugate term and 46.875 MHz step, opt-in.
- 2026-10-20: `noise_source` added: the noise source's temperature at P from a
  hot/reference-load bench run, independent of the receiver, and the `T_NS` a
  given receiver takes of it, for a `tcal` built on a measured noise source.
- 2026-10-01: `dicke` gained `mismatch`, `tstar_coefficients` and
  `receiver_s11_coefficients`, the D5 minimal calibration as
  T = scale · P + offset, for the `tcal` data product.
- 2026-09-19: `s11.S11` and `calkit` added (field S11 calibration to
  plane P, moved from `data-analysis` and `cmt_vna`).
