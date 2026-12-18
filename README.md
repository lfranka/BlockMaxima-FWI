# BlockMaxima-FWI

Code and run configurations for the manuscript "Training-Free Multiscale Feature Misfit for Cycle-Skipping Mitigation
in Full-Waveform Inversion" (Queiroz, Silveira, Macedo and de Figueiredo).

The proposed misfit passes the observed and simulated records through a fixed operator: 32 random 3 x 3 filters that
are never trained, a leaky rectifier and block maxima of 16 x 16 samples, which shrink to 8 x 8 and 4 x 4 each time
the step of the inversion is halved. The two outputs are compared with the distance of SiameseFit. The repository
compares it with L2, multiscale L2, the envelope misfit, W2, AWI, MPBAEP (MPBAE with shot patching) and SiameseFit
on the Marmousi2 and Overthrust models from linear initial models, and on a line of the Volve ocean-bottom cable field
data from six starting models.

## Project structure

| Folder or file | Content |
|---|---|
| `data/` | true and initial models of the Marmousi2 and Overthrust models and source wavelets, from the [SiameseFWI](https://github.com/DeepWave-KAUST/Siamese_FWI-pub) and [SiameseFit](https://github.com/DeepWave-KAUST/SiameseFit-pub) repositories; the Volve files go in `data/volve/` (not distributed, see [Volve data](#volve-data)) |
| `Models/` | network of SiameseFit (`Module22xP_official.py`), whose random initialization supplies the filters of the proposed misfit |
| `utils/protocol.py` | synthetic geometry, source, observed data, noise and removal of the low frequencies |
| `utils/misfits.py` | every misfit of the article and the ablations |
| `utils/fwi.py` | synthetic inversions |
| `utils/volve.py` | check, extraction and preparation of the Volve line, starting models, first-arrival delays |
| `utils/field.py` | field inversions and their evaluation: fit to the validation and held-out shots, two-way time error at the well, first-arrival traveltime residuals |
| `utils/volve_pz.py`, `utils/volve_decon.py` | up-going pressure of the Volve line by the PZ sum, and its predictive deconvolution, for the migrations |
| `utils/volve_rtm.py`, `utils/volve_rtm_illum.py`, `utils/volve_rtm_eval.py` | reverse-time migration of the Volve line in the starting and inverted models, its source and receiver illuminations, and the residual moveout of its common-image gathers |
| `utils/volve_psdm.py` | depth migration of Equinor along the line |
| `utils/analysis.py` | analyses of the block size, the data domain, the Method figures and the check of W2 and AWI |
| `utils/figures.py` | every figure and table of the article and its supplementary material |
| `utils/quick.py`, `utils/quick_reference.json` | comparison of the quick check of `run_all.sh` with the runs of the article |
| `utils/plots.py`, `utils/utils.py` | plots of single runs; utilities of the official SiameseFWI repository |
| `deepwave-old/` | Deepwave 0.0.8, the wave-equation solver of the official repositories |
| `FWI.ipynb`, `Field.ipynb` | one synthetic or one field inversion, with its plots |
| `run_all.sh` | every run, evaluation and analysis, then the figures and tables |
| `results/` | created by the scripts (not versioned) |

## Running one inversion

`FWI.ipynb` runs one synthetic inversion. Its keys are `model` (`'marm'`, `'over'`), `init` (`'linear'`,
`'smooth'`), `method` (a name of `utils.misfits.METHODS`, e.g. `'proposed'`, `'siamesefit'`, `'l2'`), `multiscale`,
`seed` and `test` (`None`, `'noise10'`, `'noise20'`, `'bandnoise10'`, `'bandnoise20'`, `'lowcut3'`, `'lowcut5'`).
`Field.ipynb` prepares the Volve line once, then runs one field inversion (`method`, `start`, `protocol`), its fit to
the held-out shots and its two-way time error at the well. The same steps from the command line, at the root of the
repository:

```
python -m utils.fwi --model marm --init linear --method proposed --seed 0
python -m utils.volve all
python -m utils.field --method proposed --start vh2008
python -m utils.field heldout main
python -m utils.analysis time_shift
python -m utils.figures --only tab_cycle fig_cycle_models
```

The default step and Adam epsilon of each misfit are those of the article (`utils.fwi.step_of`,
`utils.field.STEPS`). Outputs are written to

```
results/<model>_<init>[_<test>]/<method>[_lr<step>]/seed<k>/          synthetic runs
results/volve/<protocol>/<start>/<method>_lr<step>[_seed<k>]/        field runs
results/volve/<protocol>/*_summary.json, results/volve/starts/        evaluations of the field models
results/volve/rtm/                                                    reverse-time migrations and their residual moveout
results/analysis/                                                     analyses
results/paper/figures/, results/paper/tables/                         figures and tables of the article
```

The step appears in the folder name of a synthetic run only when it differs from the default (step grids). Each run
stores its configuration, metrics per epoch, final model, checkpoints and `summary.json` (time of the inversion and
peak GPU memory).

## Reproducing the article

There are three ways, from the cheapest to the most complete. Times are for one NVIDIA RTX A4000 (16 GB).

The outputs of the runs of the article are archived on Zenodo, at
[doi:10.5281/zenodo.25253681](https://doi.org/10.5281/zenodo.25253681) (`BlockMaxima-FWI_results.tar.gz`, version 2.1).
Extract the archive at the root of the repository and run `python -m utils.figures`:
in about 1 min the tables come out byte for byte as in the article and the figures match it, except Figs. 5 to 8
and S4 to S8 and Tables S12 and S13. For the Volve line the archive holds only the configurations, metrics and
evaluation summaries of the runs, no data, no velocity models, no picks and no migrated images, so Figs. 5, 7 and S4
need the field runs (`./run_all.sh field`, with the Volve files), Fig. 6 also the prepared records of the held-out
shots, Figs. S5 and S6 the picks of `python -m utils.field arrivals starts` and `arrivals main`, and Figs. 8, S7 and
S8 and Tables S12 and S13 the reverse-time migrations at the end of `./run_all.sh field`, the depth migration of
Equinor and their evaluation (`./run_all.sh evaluation`).

`./run_all.sh quick` checks the code in about 4 h. It runs seed 0 of every misfit of Table I on both models and the
three field inversions of protocol main from the horizontal velocity of the 2008 Volve model, writes them to
`results_quick/`, and prints them next to the values of the article (`utils/quick.py`).

`./run_all.sh` runs everything in order, about 102 h, and `./run_all.sh <part>` one part. Runs already finished are
skipped, so the script can be stopped and started again. `DRY=1 ./run_all.sh` prints the commands.

| Part | Content | Time |
|---|---|---|
| `synthetic` | 294 runs: cycle skipping, step grids, ablations, low-frequency removal, noise, the control from the smooth model, and MPBAEP repeated alone for its time in Table I | 82 h |
| `field` | preparation of the Volve line, 158 runs: step grids from the linear model, and six starting models with protocols main, above4hz, epochs10 and offsets; then L2, SiameseFit and the proposed misfit of protocol main from the horizontal model once more for their time in Table IV, and the reverse-time migrations of Figs. 6 and S7 | 19.5 h |
| `evaluation` | fit to the validation and held-out shots, two-way time errors at the well, first-arrival traveltime residuals, residual moveout of the migrated gathers and similarity of the migrated images to the Equinor migration | 30 min |
| `analysis` | analyses of `utils.analysis`, on the GPU | 30 min |
| `figures` | figures and tables in `results/paper` | 1 min |
| `quick` | seed 0 of Table I and three field runs, compared with the article (not part of `all`) | 4 h |

The field times were measured with two runs sharing the GPU; alone, the runs are faster, and Table IV gives the time
of three runs made alone.

The figures and tables come from `utils.figures`, one item per file of `results/paper`:

| Article | File | Supplementary material | File |
|---|---|---|---|
| Fig. 1 | `fig_method` | Fig. S1 | `fig_fwi_loop` |
| Fig. 2 | `fig_cycle_models` | Fig. S2 | `fig_supp_datadomain` |
| Fig. 3 | `fig_cycle_curves` | Fig. S3 | `fig_supp_multiscale` |
| Fig. 4 | `fig_analysis` | Fig. S4 | `fig_supp_field_starts` |
| Fig. 5 | `fig_field` | Fig. S5 | `fig_supp_arrivals` |
| Fig. 6 | `fig_field_gathers` | Fig. S6 | `fig_supp_arrival_picks` |
| Fig. 7 | `fig_field_well` | Fig. S7 | `fig_supp_field_rtm_linear` |
| Fig. 8 | `fig_field_rtm` | Fig. S8 | `fig_supp_rtm_gathers` |
| Table I | `tab_cycle` | Fig. S9 | `fig_supp_noise_curves` |
| Table II | `tab_lowcut` | Fig. S10 | `fig_lowcut_curves` |
| Table III | `tab_ablation` | Fig. S11 | `fig_schedule_curves` |
| Table IV | `tab_field` | Fig. S12 | `fig_supp_siamesefit` |
| | | Tables S1 to S9 | `tab_supp_seeds`, `tab_supp_masked`, `tab_supp_settings`, `tab_supp_classical`, `tab_supp_smooth_control`, `tab_supp_classical_check`, `tab_supp_multiscale`, `tab_supp_field_starts`, `tab_supp_field_steps` |
| | | Tables S10 to S18 | `tab_supp_field_protocols`, `tab_supp_field_well`, `tab_supp_field_rtm`, `tab_supp_field_psdm`, `tab_supp_noise`, `tab_supp_operators`, `tab_supp_maxima`, `tab_supp_siamesefit`, `tab_supp_draws` |

An item whose runs are missing is skipped with a message, so the synthetic figures can be made without the field
runs.

Runs with the same settings are not always identical. On the GPU, the backward passes of the cuDNN convolutions and
max-pooling are not deterministic, so the inversions with the proposed misfit, its variants, SiameseFit, MPBAE and
MPBAEP differ slightly from one run to the next. Even L2 is not always bit for bit: in our tests a repeated field
inversion with L2 departed from the first in the seventh significant digit after 12 epochs, and its final model
differed by less than 0.05 m/s. A new run therefore reproduces the tables within this variation, not digit for digit. The analyses of the block size
were run on the CPU for the article
(`python -m utils.analysis time_shift gradients siamese --device cpu --threads 14`, about 5 h), where they are
deterministic, and the archive holds these outputs. On the GPU they take 10 min and agree with the article to five
or six significant digits, except the low-frequency content of the adjoint sources of the block maxima (Figs. 4 and
S12), whose curves move by up to 0.3 percentage points. The same analyses with the filters of the other seeds and on
the Overthrust model (Table S18) were run on the GPU.

## Installation

The environment has the packages of the `FWIGAN` environment of the SiameseFWI and SiameseFit repositories (Python
3.8, PyTorch 1.7.1 with CUDA 11.0, Deepwave 0.0.8). With conda installed, run

```
./install_env.sh
```

which creates the `blockmaxima-fwi` environment, compiles Deepwave 0.0.8 from `./deepwave-old` with a CUDA 11.x
toolkit (default `/usr/local/cuda-11.8`, set `CUDA_HOME` to change it) and tests PyTorch and Deepwave on the GPU.
Then activate it with `conda activate blockmaxima-fwi`.

## Data

The synthetic models and source wavelets come from the repositories of DeepWave-KAUST under the MIT licence.

### Volve data

The field data are a line of the Volve ocean-bottom cable survey ST0202, released by Equinor and the former Volve
license partners under the Equinor Open Data Licence
([Volve data sharing](https://www.equinor.com/energy/volve-data-sharing)). They are not distributed with this
repository or with its results archive. Copy the five files below from the Volve Data Village into `data/volve/`,
keeping their names; `python -m utils.volve check` verifies their SHA-256 (also the first step of
`python -m utils.volve all`).

| File (folder of the Volve Data Village) | Size | Content |
|---|---|---|
| `ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161.00005051.sgy` (`Seismic/ST0202/Raw_data/ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161/`) | 3.5 GB | raw hydrophone and geophone records of source line 5051 |
| `ST0202R08_P_WAVE_PSDM_FIELD_DEPTH.MIG_VEL.VELOCITY.3D.JS-017527.segy` (`Seismic/ST0202/Velocities/VTI_model_2008/`) | 69 MB | vertical P velocity of the 2008 anisotropic model |
| `ST0202R08_PSDM_EPSILON_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (same folder) | 69 MB | Thomsen epsilon of the 2008 model |
| `ST0202R08_PSDM_DELTA_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (same folder) | 69 MB | Thomsen delta of the 2008 model |
| `checkshot_15_9_19_SR.txt` (`Seismic/VSP/Checkshots/`) | 17 kB | check-shot of well 15/9-19 SR |

The depth migration of Equinor in Fig. 8 needs a sixth file,
`ST0202R08_PZ_PSDM_FULL_OFFSET_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (`Seismic/ST0202/Stacks/`, 0.9 GB), in
`data/volve/stacks/`; `python -m utils.volve_psdm` verifies its SHA-256 and extracts the image along the line
(`data/volve/stacks/psdm_line.npz`).

With the Volve data installed as a Databricks catalog (`<catalog>` below), the Databricks command-line interface
copies each file, for example

```
databricks fs cp dbfs:/Volumes/<catalog>/public/volve/Seismic/VSP/Checkshots/checkshot_15_9_19_SR.txt data/volve/
```

`python -m utils.volve all` then extracts the hydrophone traces of receiver line 5049 (`data/volve/line5049_sl5051.npz`,
0.9 GB), prepares the inverted, validation and held-out shots (`data/volve/prepared/`), builds the starting models
(`data/volve/models/`) and computes their first-arrival delays (`results/volve/first_arrival_delays.json`).
For the migrations, `python -m utils.volve_pz all` extracts the geophone traces of the same line, calibrates them to
the hydrophone, writes the up-going pressure and prepares its eight sets of shots (`data/volve/pz/`), together with the
five hydrophone sets that `utils.volve` leaves out, whose records give the source wavelet.

## Licence

The code of this study is distributed under the MIT licence (`LICENSE`). The synthetic models and wavelets of
`data/`, the network module, `utils/utils.py` and `deepwave-old` come from the repositories of DeepWave-KAUST and Alan
Richardson and keep their MIT licences (`LICENSE_DeepWave-KAUST`, `deepwave-old/LICENSE`). The results archive on
Zenodo ([doi:10.5281/zenodo.25253681](https://doi.org/10.5281/zenodo.25253681)) is distributed under the Creative Commons Attribution 4.0 licence.
The Volve data are under the Equinor Open Data Licence and are not part of the repository or of the archive.

## Citation

```
L. K. F. Queiroz, J. R. B. Silveira, D. L. Macedo and J. J. S. de Figueiredo, "Training-Free Multiscale Feature
Misfit for Cycle-Skipping Mitigation in Full-Waveform Inversion," manuscript, 2026.
```

The reference will be completed after publication.
