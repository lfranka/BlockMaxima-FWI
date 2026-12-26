# BlockMaxima-FWI

Code and run configurations for the manuscript "Training-Free Multiscale Feature Misfit for Cycle-Skipping Mitigation
in Full-Waveform Inversion" (Queiroz, Silveira, Macedo and de Figueiredo).

The proposed misfit passes the observed and simulated records through a fixed operator: 32 random 3 x 3 filters that
are never trained, a leaky rectifier and block maxima of 16 x 16 samples, which shrink to 8 x 8 and 4 x 4 each time
the step of the inversion is halved. The two outputs are compared with the distance of SiameseFit. The repository
compares it with L2, multiscale L2, the envelope misfit, W2, AWI, MPBAEP (MPBAE with shot patching) and SiameseFit
on the Marmousi2 and Overthrust models from linear initial models, and with L2 and SiameseFit on a line of the Volve
ocean-bottom cable survey. The field inversions start from a model without lateral variation and fit the early
arrivals and the reflections. Their models are compared with the velocity model of 2008 of the field, and their
migrated images with the image migrated in that model.

## Project structure

| Folder or file | Content |
|---|---|
| `data/` | true and initial models of the Marmousi2 and Overthrust models and source wavelets, from the [SiameseFWI](https://github.com/DeepWave-KAUST/Siamese_FWI-pub) and [SiameseFit](https://github.com/DeepWave-KAUST/SiameseFit-pub) repositories; the Volve files go in `data/volve/` (not distributed, see [Volve data](#volve-data)) |
| `Models/` | network of SiameseFit (`Module22xP_official.py`), whose random initialization supplies the filters of the proposed misfit |
| `utils/protocol.py` | synthetic geometry, source, observed data, noise and removal of the low frequencies |
| `utils/misfits.py` | every misfit of the article and the ablations |
| `utils/fwi.py` | synthetic inversions |
| `utils/volve.py` | check, extraction and preparation of the Volve line, model of 2008 along the line, windows and weights of the records |
| `utils/volve_start.py` | starting model of the line, from its first arrivals and the check-shot of a well |
| `utils/volve_twins.py` | records of the line simulated in the model of 2008, without and with its anisotropy |
| `utils/field.py` | field inversions and their evaluation: fit to the validation and held-out shots, measures against the model of 2008, checks of the starting model and of the deep reflection |
| `utils/volve_migration.py`, `utils/kirchhoff.py`, `utils/kirchhoff.c` | up-going records of the 482 shots, Kirchhoff depth migration of the line in each model and similarity of the images |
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
`Field.ipynb` prepares the Volve line once, then runs one field inversion (`method`, `seed`, `data`), its fit to the
held-out shots and its comparison with the model of 2008. The same steps from the command line, at the root of the
repository:

```
python -m utils.fwi --model marm --init linear --method proposed --seed 0
python -m utils.volve all
python -m utils.field --method proposed
python -m utils.field heldout measures
python -m utils.volve_migration records
python -m utils.volve_migration images --only reference proposed_lr2
python -m utils.volve_migration similarity
python -m utils.analysis time_shift
python -m utils.figures --only tab_cycle fig_cycle_models
```

The default step and Adam epsilon of each misfit are those of the article (`utils.fwi.step_of`,
`utils.field.STEPS`). Outputs are written to

```
results/<model>_<init>[_<test>]/<method>[_lr<step>]/seed<k>/          synthetic runs
results/volve/field/<method>_lr<step>[_seed<k>]/                      inversions of the field records
results/volve/twin_iso/, results/volve/twin_vti/                      inversions of the simulated records
results/volve/field/*_summary.json, results/volve/*.json              evaluations of the field models and images
results/volve/images/                                                 migrated images
results/analysis/                                                     analyses
results/paper/figures/, results/paper/tables/                         figures and tables of the article
```

The step appears in the folder name of a synthetic run only when it differs from the default (step grids). Each run
stores its configuration, metrics per epoch, final model, checkpoints and `summary.json` (time of the inversion and
peak GPU memory).

## Reproducing the article

There are three ways, from the cheapest to the most complete. Times are for one NVIDIA RTX A4000 (16 GB).

The outputs of the runs of the article are archived on Zenodo, at
[doi:10.5281/zenodo.25103888](https://doi.org/10.5281/zenodo.25103888) (`BlockMaxima-FWI_results.tar.gz`, version 3.0;
this DOI always opens the latest version). Extract the archive at the root of the repository and run
`python -m utils.figures`: in about 1 min the tables come out byte for byte as in the article and the figures match
it, except Figs. 5 to 8 and S4 and Table S9. For the Volve line the archive holds only the configurations, metrics and
evaluation summaries of the runs, without data, velocity models or images. Those six items need the Volve files and
the field runs (`./run_all.sh field`), and Figs. 6 and 7 also the evaluation (`./run_all.sh evaluation`).

`./run_all.sh quick` checks the code in about 4 h. It runs seed 0 of every misfit of Table I on both models and of the
three misfits on the Volve line, with their migrated images, writes them to `results_quick/`, and prints them next to
the values of the article (`utils/quick.py`).

`./run_all.sh` runs everything in order, about 84 h, and `./run_all.sh <part>` one part. Runs already finished are
skipped, so the script can be stopped and started again. `DRY=1 ./run_all.sh` prints the commands.

| Part | Content | Time |
|---|---|---|
| `synthetic` | 294 runs: cycle skipping, step grids, ablations, low-frequency removal, noise, the control from the smooth model, and MPBAEP repeated alone for its time in Table I | 82 h |
| `field` | preparation of the Volve line and 18 inversions: step grids, seeds of SiameseFit and of the proposed misfit, the two sets of simulated records, and seed 0 of each misfit once more, alone on the GPU, for its time in Table IV | 1.2 h |
| `evaluation` | fit to the validation and held-out shots, checks of the starting model and of the deep reflection, measures of the models, 17 migrations of the line and similarity of the images; the migrations run on the CPU (14 threads) | 30 min |
| `analysis` | analyses of `utils.analysis`, on the GPU | 30 min |
| `figures` | figures and tables in `results/paper` | 1 min |
| `quick` | seed 0 of Tables I and IV, compared with the article (not part of `all`) | 4 h |

The archive also holds the times of the other 15 field runs, which are longer than those of Table IV because these
runs shared the GPU two at a time.

The figures and tables come from `utils.figures`, one item per file of `results/paper`:

| Article | File | Supplementary material | File |
|---|---|---|---|
| Fig. 1 | `fig_method` | Fig. S1 | `fig_fwi_loop` |
| Fig. 2 | `fig_cycle_models` | Fig. S2 | `fig_supp_datadomain` |
| Fig. 3 | `fig_cycle_curves` | Fig. S3 | `fig_supp_multiscale` |
| Fig. 4 | `fig_analysis` | Fig. S4 | `fig_supp_field_twins` |
| Fig. 5 | `fig_field` | Fig. S5 | `fig_supp_noise_curves` |
| Fig. 6 | `fig_field_gathers` | Fig. S6 | `fig_lowcut_curves` |
| Fig. 7 | `fig_field_images` | Fig. S7 | `fig_schedule_curves` |
| Fig. 8 | `fig_field_well` | Fig. S8 | `fig_supp_siamesefit` |
| Table I | `tab_cycle` | Tables S1 to S5 | `tab_supp_seeds`, `tab_supp_masked`, `tab_supp_settings`, `tab_supp_classical`, `tab_supp_smooth_control` |
| Table II | `tab_lowcut` | Tables S6 to S10 | `tab_supp_classical_check`, `tab_supp_multiscale`, `tab_supp_field_steps`, `tab_supp_field_well`, `tab_supp_field_image` |
| Table III | `tab_ablation` | Tables S11 to S15 | `tab_supp_noise`, `tab_supp_operators`, `tab_supp_maxima`, `tab_supp_siamesefit`, `tab_supp_draws` |
| Table IV | `tab_field` | | |

An item whose runs are missing is skipped with a message, so the synthetic figures can be made without the field
runs.

Runs with the same settings are not always identical. On the GPU, the backward passes of the cuDNN convolutions and
max-pooling are not deterministic, so the inversions with the proposed misfit, its variants, SiameseFit, MPBAE and
MPBAEP differ slightly from one run to the next. Even L2 is not always bit for bit. On the Volve line, a repeated
inversion ended 0.002 m/s from the first with L2, 3 m/s with the proposed misfit and 30 m/s with SiameseFit (root mean
square over the model), against 37 and 122 m/s between seeds 0 and 1 of the last two. A new run therefore reproduces
the tables within this variation, not digit for digit.

The analyses of the block size were run on the CPU for the article
(`python -m utils.analysis time_shift gradients siamese --device cpu --threads 14`, about 5 h), where they are
deterministic, and the archive holds these outputs. On the GPU they take 10 min and agree with the article to five
or six significant digits, except the low-frequency content of the adjoint sources of the block maxima (Figs. 4 and
S8), whose curves move by up to 0.3 percentage points. The same analyses with the filters of the other seeds and on
the Overthrust model (Table S15) were run on the GPU.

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
repository or with its results archive. Copy the files below from the Volve Data Village into `data/volve/`,
keeping their names; `python -m utils.volve check` verifies their SHA-256 (also the first step of
`python -m utils.volve all`).

| File (folder of the Volve Data Village) | Size | Content |
|---|---|---|
| `ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161.00005051.sgy` (`Seismic/ST0202/Raw_data/ST0202_PZDETECTED_NAVMERGE_SHOT-SEQ-101-161/`) | 3.5 GB | raw hydrophone and geophone records of source line 5051 |
| `ST0202R08_P_WAVE_PSDM_FIELD_DEPTH.MIG_VEL.VELOCITY.3D.JS-017527.segy` (`Seismic/ST0202/Velocities/VTI_model_2008/`) | 69 MB | vertical P velocity of the 2008 anisotropic model |
| `ST0202R08_PSDM_EPSILON_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (same folder) | 69 MB | Thomsen epsilon of the 2008 model |
| `ST0202R08_PSDM_DELTA_FIELD_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (same folder) | 69 MB | Thomsen delta of the 2008 model |
| `checkshot_15_9_19_SR.txt` (`Seismic/VSP/Checkshots/`) | 17 kB | check-shot of well 15/9-19 SR |
| `ST0202R08_PZ_PSDM_FULL_OFFSET_DEPTH.MIG_FIN.POST_STACK.3D.JS-017534.segy` (`Seismic/ST0202/Stacks/`) | 0.9 GB | depth migration of Equinor (optional: only its similarity to our images uses it) |

With the Volve data installed as a Databricks catalog (`<catalog>` below), the Databricks command-line interface
copies each file, for example

```
databricks fs cp dbfs:/Volumes/<catalog>/public/volve/Seismic/VSP/Checkshots/checkshot_15_9_19_SR.txt data/volve/
```

`python -m utils.volve all` then extracts the hydrophone and vertical geophone traces of receiver line 5049
(`data/volve/line5049_sl5051.npz`, 1.7 GB), prepares the inverted, validation and held-out shots
(`data/volve/prepared/`), takes the model of 2008 along the line and builds the starting model (`data/volve/models/`).
The migrations need no GPU. `python -m utils.volve_migration records` prepares their input, the up-going records of the
482 shots, from the sum of the two components, and the operator of `utils/kirchhoff.c` is compiled at its first use
with `gcc` or the compiler in `CC`. It uses all but two of the threads of the machine unless `KIRCHHOFF_THREADS` is
set.

## Licence

The code of this study is distributed under the MIT licence (`LICENSE`). The synthetic models and wavelets of
`data/`, the network module, `utils/utils.py` and `deepwave-old` come from the repositories of DeepWave-KAUST and Alan
Richardson and keep their MIT licences (`LICENSE_DeepWave-KAUST`, `deepwave-old/LICENSE`). The results archive on
Zenodo ([doi:10.5281/zenodo.25103888](https://doi.org/10.5281/zenodo.25103888)) is distributed under the Creative
Commons Attribution 4.0 licence.
The Volve data are under the Equinor Open Data Licence and are not part of the repository or of the archive.

## Citation

```
L. K. F. Queiroz, J. R. B. Silveira, D. L. Macedo and J. J. S. de Figueiredo, "Training-Free Multiscale Feature
Misfit for Cycle-Skipping Mitigation in Full-Waveform Inversion," manuscript, 2026.
```

The reference will be completed after publication.
