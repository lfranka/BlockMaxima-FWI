#!/bin/bash
#
# Every run, evaluation and analysis behind the figures and tables of the article and its supplementary material,
# followed by the figures and tables themselves (results/paper).
#
# Run (repository root, environment blockmaxima-fwi active):
#   ./run_all.sh                 # everything, in the order below
#   ./run_all.sh synthetic       # one part: synthetic | field | evaluation | analysis | figures
#   ./run_all.sh quick           # quick check: seed 0 of Table I and three field runs, in results_quick/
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
# seed 0 of the cycle-skipping test on both models and the three field inversions of protocol main from the
# horizontal velocity of the 2008 Volve model, written to results_quick/ (or BMFWI_RESULTS), then compared with the
# runs of the article (utils/quick_reference.json)
if [ "$PART" = quick ]; then
  export BMFWI_RESULTS=${BMFWI_RESULTS:-$PWD/results_quick}
  for model in marm over; do
    for method in l2 envelope w2 awi mpbaep siamesefit proposed; do fwi --model $model --method $method; done
    fwi --model $model --method l2 --multiscale
  done
  run $PY -W ignore -m utils.volve all
  for method in l2 siamesefit proposed; do fld --method $method --start vh2008; done
  run $PY -W ignore -m utils.field heldout main
  run $PY -W ignore -m utils.field well main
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
STARTS="vh2008 vp2008 scale95 scale90 scale85 lin3500"
if want field; then
  run $PY -W ignore -m utils.volve all     # input check, extraction of the line, prepared shots, starting models, delays
  # step grids from the linear starting model with 10 epochs per band (tab_supp_field_steps; the default step of
  # utils.field is the best fit to the validation shots)
  for lr in 0.5 1 2 5 10 20; do fld --protocol epochs10 --method l2 --start lin3500 --lr $lr; done
  for lr in 0.2 0.5 1 2 5 10 20; do fld --protocol epochs10 --method siamesefit --start lin3500 --lr $lr; done
  for lr in 1 2 5 10 20; do fld --protocol epochs10 --method proposed --start lin3500 --lr $lr; done
  for lr in 0.5 1 2 5 10 20; do fld --protocol epochs10 --method proposed_corrected --start lin3500 --lr $lr; done
  # six starting models: protocol main and the data above 4 Hz (tab_field, fig_field, tab_supp_field_well), 10 epochs
  # per band with the corrected misfit and the continuation in offset (tab_supp_field_protocols); L2 and the corrected
  # misfit are deterministic (one run), SiameseFit and the proposed misfit three seeds
  for start in $STARTS; do
    for protocol in main above4hz epochs10; do
      fld --protocol $protocol --method l2 --start $start
      for method in siamesefit proposed; do
        for seed in 0 1 2; do fld --protocol $protocol --method $method --start $start --seed $seed; done
      done
    done
    fld --protocol epochs10 --method proposed_corrected --start $start
    fld --protocol offsets --method proposed --start $start
  done
  # L2, SiameseFit and the proposed misfit of protocol main from the horizontal model once more, each alone on the
  # GPU, for the time and peak memory of tab_field
  T="${BMFWI_RESULTS:-results}/volve/timing/vh2008"
  fld --protocol main --method l2 --start vh2008 --out "$T/l2_lr5"
  fld --protocol main --method siamesefit --start vh2008 --out "$T/siamesefit_lr2"
  fld --protocol main --method proposed --start vh2008 --out "$T/proposed_lr2"
  # reverse-time migration in the starting models and in the models of protocol main from the horizontal and the linear
  # models, of the up-going pressure of the PZ sum (utils.volve_pz) of the 482 shots of the line, deconvolved (gap
  # 0.08 s, length 0.32 s): the stack of all offsets (seed 0, fig_field_rtm), then ten offset classes of 500 m up to
  # 5 km (three seeds, fig_supp_rtm_gathers and tab_supp_field_rtm), and the source and receiver illuminations of the
  # models (utils.volve_rtm_illum) that compensate the images; the depth migration of Equinor along the line
  # (utils.volve_psdm) is panel (a) of fig_field_rtm. The images are derived from the Volve data and are not archived
  run $PY -W ignore -m utils.volve_pz all
  run $PY -W ignore -m utils.volve_psdm
  R="${BMFWI_RESULTS:-results}/volve/rtm"
  ALL=inverted,validation,heldout,offset1,offset3,offset5,offset6,offset7
  OPT="--sets $ALL --data-dir data/volve/pz/prepared --decon 0.08,0.32"
  seed0="vp2008=start:vp2008"
  seeds=""
  for start in vh2008 lin3500; do
    seed0="$seed0 $start=start:$start"
    for method in l2 siamesefit proposed; do seed0="$seed0 ${method}_$start=run:$method:$start"; done
    for method in siamesefit proposed; do
      for seed in 1 2; do seeds="$seeds ${method}_${start}_s$seed=run:$method:$start:$seed"; done
    done
  done
  run $PY -W ignore -m utils.volve_rtm --skip-existing $OPT --out "$R/stack" --models $seed0
  run $PY -W ignore -m utils.volve_rtm --skip-existing $OPT --out "$R/gathers" --models $seed0 $seeds \
    --classes 0-500,500-1000,1000-1500,1500-2000,2000-2500,2500-3000,3000-3500,3500-4000,4000-4500,4500-5000
  for side in source receiver; do
    run $PY -W ignore -m utils.volve_rtm_illum --skip-existing --sets $ALL --side $side --rtm "$R/gathers" --out "$R/illum"
  done
fi

# fit to the validation shots (step grids) and to the held-out shots, two-way time errors at the well,
# first-arrival traveltime residuals of the held-out shots (fig_supp_arrivals, fig_supp_arrival_picks), residual moveout
# of the migrated gathers (tab_supp_field_rtm) and similarity of the migrated images to the Equinor migration
# (tab_supp_field_psdm)
if want evaluation; then
  run $PY -W ignore -m utils.field validation
  for target in starts main above4hz epochs10 offsets; do run $PY -W ignore -m utils.field heldout $target; done
  for target in starts main epochs10 offsets; do run $PY -W ignore -m utils.field well $target; done
  for target in starts main; do run $PY -W ignore -m utils.field arrivals $target; done
  R="${BMFWI_RESULTS:-results}/volve/rtm"
  run $PY -W ignore -m utils.volve_rtm_eval --root "$R/gathers" --out "$R/moveout.json"
  run $PY -W ignore -m utils.volve_psdm similarity --rtm "$R/stack" --illum "$R/illum" --out "$R/psdm_similarity.json"
fi

# ----------------------------------------------------------------------------- analyses, figures and tables
if want analysis; then
  run $PY -W ignore -m utils.analysis all
  run $PY -W ignore -m utils.analysis time_shift gradients siamese --model marm --seeds 1 2    # Table S18
  run $PY -W ignore -m utils.analysis time_shift gradients siamese --model over --seeds 0 1 2
fi
if want figures; then
  run $PY -W ignore -m utils.figures
fi
