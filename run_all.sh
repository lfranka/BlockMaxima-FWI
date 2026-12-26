#!/bin/bash
#
# Every run, evaluation and analysis behind the figures and tables of the article and its supplementary material,
# followed by the figures and tables themselves (results/paper).
#
# Run (repository root, environment blockmaxima-fwi active):
#   ./run_all.sh                 # everything, in the order below
#   ./run_all.sh synthetic       # one part: synthetic | field | evaluation | analysis | figures
#   ./run_all.sh quick           # quick check: seed 0 of Tables I and IV, in results_quick/
#   DRY=1 ./run_all.sh           # print the commands without running them
#
# Runs whose folder already has model_final.npy are skipped, so the script can be stopped and started again. The runs
# go one at a time on one GPU with 16 GB (time of each part in the README). The comments name the tables and figures
# of results/paper that use each group of runs. The field part and its evaluation need the Volve files in data/volve
# (see the README); without them they stop with the list of the missing files.
#
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
PART=${1:-all}

run() {
  if [ -n "$DRY" ]; then echo "$*"; else "$@"; fi
}
fwi() {
  run $PY -W ignore -m utils.fwi --skip-existing "$@"
}
fld() {
  run $PY -W ignore -m utils.field --skip-existing "$@"
}
want() {
  [ "$PART" = all ] || [ "$PART" = "$1" ]
}

# ----------------------------------------------------------------------------- quick check (not part of all)
# seed 0 of the cycle-skipping test on both models and of the three inversions of the Volve line, with their migrated
# images, written to results_quick/ (or BMFWI_RESULTS), then compared with the runs of the article
# (utils/quick_reference.json)
if [ "$PART" = quick ]; then
  export BMFWI_RESULTS=${BMFWI_RESULTS:-$PWD/results_quick}
  for model in marm over; do
    for method in l2 envelope w2 awi mpbaep siamesefit proposed; do fwi --model $model --method $method; done
    fwi --model $model --method l2 --multiscale
  done
  run $PY -W ignore -m utils.volve all
  for method in l2 siamesefit proposed; do fld --method $method; done
  run $PY -W ignore -m utils.field heldout measures
  run $PY -W ignore -m utils.volve_migration records
  run $PY -W ignore -m utils.volve_migration images --only reference l2_lr2 siamesefit_lr5 proposed_lr2
  run $PY -W ignore -m utils.volve_migration similarity
  run $PY -W ignore -m utils.quick
  exit 0
fi

# ----------------------------------------------------------------------------- synthetic tests
if want synthetic; then
  # cycle skipping from the linear initial models (tab_cycle, fig_cycle_models, fig_cycle_curves, tab_supp_seeds,
  # tab_supp_masked, fig_supp_datadomain): L2 is deterministic (one run), the misfits with random filters or a trained
  # network five seeds
  for model in marm over; do
    fwi --model $model --method l2
    for method in mpbae mpbaep siamesefit proposed; do
      for seed in 0 1 2 3 4; do fwi --model $model --method $method --seed $seed; done
    done
    # step grids of the classical misfits and multiscale L2 (tab_supp_classical, tab_supp_multiscale; one run each,
    # the default step of utils.fwi is the best final SNR)
    for lr in 2.5 5 10 20 40 80; do fwi --model $model --method envelope --lr $lr; done
    for lr in 5 10 20 40; do fwi --model $model --method w2 --lr $lr; done
    for lr in 5 10 20 40; do fwi --model $model --method awi --lr $lr; done
    for lr in 10 20 40; do fwi --model $model --method l2 --multiscale --lr $lr; done
    # ablations (tab_ablation, fig_schedule_curves, tab_supp_operators, tab_supp_siamesefit, tab_supp_maxima):
    # operators and blocks, the SiameseFit network without training, the block maxima compared by other distances;
    # MPBAEP with the number of max-poolings halved with the step, five seeds as MPBAEP
    methods="filters32_b16 filters32_b8 filters32_b4 averages_b16 maxima_b16 maxima_prog filters128_b16"
    methods="$methods siamesefit_untrained proposed_l2 proposed_w2 proposed_awi"
    for method in $methods; do
      for seed in 0 1 2; do fwi --model $model --method $method --seed $seed; done
    done
    for seed in 0 1 2 3 4; do fwi --model $model --method mpbaep_prog --seed $seed; done
    # data without the frequencies below 3 and 5 Hz (tab_lowcut, fig_lowcut_curves, fig_supp_multiscale)
    for cut in 3 5; do
      fwi --model $model --method l2 --lowcut $cut
      fwi --model $model --method l2 --multiscale --lowcut $cut
      for method in mpbaep siamesefit proposed; do
        for seed in 0 1 2; do fwi --model $model --method $method --lowcut $cut --seed $seed; done
      done
    done
  done
  for cut in 3 5; do
    for lr in 20 40; do fwi --model marm --method l2 --multiscale --lowcut $cut --lr $lr; done
  done
  # noisy data, Marmousi2 model (tab_supp_noise, fig_supp_noise_curves): white or 2-20 Hz noise at 20 and 10 dB
  noise() {  # noise test: <args> -> noise-free and the four kinds of noise
    fwi "$@"
    for snr in 20 10; do
      fwi "$@" --noise-snr $snr
      fwi "$@" --noise-snr $snr --noise-band 2 20
    done
  }
  for method in l2 huber; do noise --model marm --init smooth --method $method; done
  for method in siamesefit proposed proposed_corrected; do
    for seed in 0 1 2; do noise --model marm --init smooth --method $method --seed $seed; done
  done
  for seed in 0 1 2; do
    noise --model marm --method siamesefit --seed $seed
    for method in proposed proposed_corrected; do
      fwi --model marm --method $method --seed $seed
      fwi --model marm --method $method --seed $seed --noise-snr 10
      fwi --model marm --method $method --seed $seed --noise-snr 10 --noise-band 2 20
    done
  done
  fwi --model marm --method l2 --noise-snr 10
  # control from the smooth initial model (tab_supp_smooth_control, tab_supp_classical_check)
  for seed in 0 1 2; do fwi --model marm --init smooth --method proposed --lr 50 --seed $seed; done
  fwi --model marm --init smooth --method envelope --lr 2.5
  fwi --model marm --init smooth --method envelope
  for method in w2 awi; do
    fwi --model marm --init smooth --method $method --lr 5
    fwi --model marm --init smooth --method $method
  done
  # time and memory of MPBAEP in tab_cycle: seed 0 repeated alone on the GPU (the seed-0 runs of the article ran next
  # to other runs)
  for model in marm over; do
    fwi --model $model --method mpbaep --out "${BMFWI_RESULTS:-results}/timing/${model}_mpbaep/seed0"
  done
fi

# ----------------------------------------------------------------------------- field data (Volve line 5049)
if want field; then
  run $PY -W ignore -m utils.volve all     # input check, extraction, prepared shots, model of 2008, starting model
  run $PY -W ignore -m utils.volve_twins   # records simulated in the model of 2008, without and with its anisotropy
  # step grids (tab_supp_field_steps; the default step of utils.field is the best fit to the validation shots), then
  # the other seeds of the default step (tab_field, tab_supp_field_well, fig_field); L2 is deterministic (one run)
  for lr in 1 2 5; do fld --method l2 --lr $lr; done
  for lr in 2 5 10; do fld --method siamesefit --lr $lr; done
  for lr in 1 2 5; do fld --method proposed --lr $lr; done
  for method in siamesefit proposed; do
    for seed in 1 2; do fld --method $method --seed $seed; done
  done
  # inversions of the simulated records (fig_supp_field_twins)
  for data in twin_iso twin_vti; do fld --method proposed --data $data; done
  # seed 0 of each misfit once more, alone on the GPU, for the time and peak memory of tab_field
  T="${BMFWI_RESULTS:-results}/volve/timing"
  fld --method l2 --out "$T/l2_lr2"
  fld --method siamesefit --out "$T/siamesefit_lr5"
  fld --method proposed --out "$T/proposed_lr2"
fi

# fit to the validation and held-out shots, checks of the starting model and of the deep reflection and measures of the
# models (tab_field, tab_supp_field_steps, fig_field_gathers); then the Kirchhoff migrations of the 482 shots in the
# starting, reference and inverted models and their similarity (fig_field_images, tab_supp_field_image)
if want evaluation; then
  run $PY -W ignore -m utils.field validation heldout gathers start reflections measures
  run $PY -W ignore -m utils.volve_migration records
  run $PY -W ignore -m utils.volve_migration images
  run $PY -W ignore -m utils.volve_migration similarity
fi

# ----------------------------------------------------------------------------- analyses, figures and tables
if want analysis; then
  run $PY -W ignore -m utils.analysis all
  run $PY -W ignore -m utils.analysis time_shift gradients siamese --model marm --seeds 1 2    # tab_supp_draws
  run $PY -W ignore -m utils.analysis time_shift gradients siamese --model over --seeds 0 1 2
fi
if want figures; then
  run $PY -W ignore -m utils.figures
fi
