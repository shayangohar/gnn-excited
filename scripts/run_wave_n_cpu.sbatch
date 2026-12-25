#!/bin/bash
#SBATCH --job-name=wave_n_cpu
#SBATCH --output=runs/wave_n/%x.%j.%N.out
#SBATCH --error=runs/wave_n/%x.%j.%N.err
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=bhzu-delta-cpu
#SBATCH --constraint="projects&work"

# Wave N (TASK-392), CPU parts. Data, outputs and the trainer are the main checkout's; the new builders and
# reports are read from $CODE (the roadmap-v5 worktree until that branch is merged).
#   prep         tests; label files and configs (scripts/build_wave_n.py); the freeze check; CPU smoke runs of a
#                source model, a fine-tune from it, an OE62H fine-tune and an OE62H raw control
#   tests        the unit tests of the builder and of the report rules
#   supervision  N1 report, QM8 development half
#   qm8_dev      N2 Delta-learning arms and the wave J arms, QM8 development half (rehearsal of qm8_test)
#   qm8_test     N3 (i): the one pass over the QM8 test half             (CONFIRM=1 required)
#   external     N3 (ii) rehearsal on the development halves of PC9, OE62L, OE62H
#   external_test  N3 (ii): the one pass over their test halves            (CONFIRM=1 required)
#   oe62h_dev    N3 (iii) rehearsal on development molecules that are not shots
#   oe62h_test   N3 (iii): the one pass over the OE62H test half           (CONFIRM=1 required)
#   method       N4 label-disagreement tables
#   selection    N6 label-selection study
#   visnet_prep, visnet_report   N5 second backbone (scripts/build_wave_n_visnet.py, visnet_supervision_report.py)
#   visnet_controls_prep, visnet_controls_report   N5b: converged raw ViSNet and matched 17k sources
#                (scripts/build_visnet_controls.py, visnet_controls_report.py)
#   rawlong_prep, rawlong_dev, rawlong_test   TASK-404: longer raw UMA-S controls on OE62H and BS1500
#                (scripts/build_raw_long.py, raw_long_report.py). rawlong_dev is the gate; rawlong_test is the one
#                pass over both locked halves (CONFIRM=1 required)
set -euo pipefail
MAIN=/projects/bhzu/gnn-excited
CODE=${CODE:-$MAIN}
cd $MAIN
source /etc/profile.d/modules.sh
ORIG_LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}
use_venv() { module purge; source envs/gnn-excited-delta/bin/activate; }
use_uma() {
  module load miniforge3-python
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate $MAIN/envs/uma-fairchem
  export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${ORIG_LD_LIBRARY_PATH:+:$ORIG_LD_LIBRARY_PATH}
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 MPLBACKEND=Agg
}
R=runs/wave_n
S=$R/smoke
mkdir -p $R/configs $S checkpoints/wave_n
echo "code $CODE at $(git -C $CODE rev-parse --short HEAD), main at $(git rev-parse --short HEAD)"
confirmed() { [ "${CONFIRM:-}" = 1 ] || { echo "PART=$PART reads a locked half: submit it with CONFIRM=1"; exit 1; }; }
smoke() {  # smoke NAME [INIT_CHECKPOINT]
  local name=$1 init=${2:-}
  rm -rf $S/$name
  python scripts/make_inference_config.py --config $R/configs/$name.yaml --smoke $S/$name --out-config $S/$name.yaml \
    --molecules 8 --pool-molecules 8 ${init:+--init-checkpoint $init}
  python scripts/train_uma_qm9gwbse.py --config $S/$name.yaml
  test -s $S/$name/pool_0.csv
  echo "SMOKE_OK $name"
}
case "${PART:?set PART}" in
  prep)
    use_venv
    (cd $CODE && python -m pytest tests/test_wave_n.py -q -p no:cacheprovider)
    python $CODE/scripts/build_wave_n.py
    python scripts/freeze_recipe.py verify   # the main checkout is still the frozen recipe
    deactivate
    use_uma
    smoke src_gw2
    smoke ft_gw2_d0_k25 $S/src_gw2/smoke.pt
    smoke oe62h_d0_k25
    smoke oe62h_raw_d0_k25
    rm -f $S/*/smoke.pt ;;
  tests)         use_venv; (cd $CODE && python -m pytest tests/test_wave_n.py tests/test_wave_n_reports.py -q -p no:cacheprovider) ;;
  supervision)   use_venv; python $CODE/scripts/supervision_report.py ;;
  qm8_dev)       use_venv; python $CODE/scripts/qm8_wave_n_report.py --half dev ;;
  qm8_test)      confirmed; use_venv; python $CODE/scripts/qm8_wave_n_report.py --half test --confirm-final ;;
  external)      use_venv; python $CODE/scripts/external_locked_report.py --half dev ;;
  external_test) confirmed; use_venv; python $CODE/scripts/external_locked_report.py --half test --confirm-final ;;
  oe62h_dev)     use_venv; python $CODE/scripts/oe62h_locked_report.py --half dev ;;
  oe62h_test)    confirmed; use_venv; python $CODE/scripts/oe62h_locked_report.py --half test --confirm-final ;;
  method)        use_venv; python $CODE/scripts/method_disagreement_report.py ;;
  selection)
    F=data/processed/uma_features/pool_uma_s   # raw UMA-S features of the external pool, for the fps_raw rule on OE62H
    if [ ! -s $F.meta.npz ]; then
      use_uma
      python scripts/extract_uma_features.py --device cpu --num-workers 4 --batch-size 32 --pretrained --readout-layers 1 \
        --packed data/processed/external_testsets/pool.npz --checkpoint checkpoints/uma/checkpoints/uma-s-1p2p1.pt --out $F
      conda deactivate
      export LD_LIBRARY_PATH=$ORIG_LD_LIBRARY_PATH
    fi
    use_venv
    python $CODE/scripts/selection_study.py ;;
  visnet_prep)   # N5: manifests, splits and configs of the ViSNet runs, and a CPU smoke run of each encoder source
    use_venv
    python $CODE/scripts/build_wave_n_visnet.py --smoke
    for cfg in $(cat $R/visnet/smoke/smoke.txt); do
      python scripts/train_dimenet.py --config $cfg
      d=$(dirname $cfg)
      grep -q '"status": "completed"' $d/smoke.summary.json
      test -s $d/dev_predictions.csv
      head -1 $d/dev_predictions.csv
      rm -f $d/smoke.pt
      echo "SMOKE_OK $cfg"
    done ;;
  visnet_report) use_venv; python $CODE/scripts/visnet_supervision_report.py ;;
  visnet_controls_prep)   # N5b: tests, manifests, configs, and a CPU chain: a source, a fine-tune from it, a long control
    use_venv
    (cd $CODE && python -m pytest tests/test_wave_n.py tests/test_wave_n_reports.py -q -p no:cacheprovider)
    python $CODE/scripts/build_visnet_controls.py --smoke
    for cfg in $(cat $R/visnet/smoke_controls/smoke.txt); do
      python scripts/train_dimenet.py --config $cfg
      d=$(dirname $cfg)
      grep -q '"status": "completed"' $d/smoke.summary.json
      test -s $d/dev_predictions.csv
      echo "SMOKE_OK $cfg"
    done
    rm -f $R/visnet/smoke_controls/*/smoke.pt ;;
  visnet_controls_report) use_venv; python $CODE/scripts/visnet_controls_report.py ;;
  rawlong_prep)
    use_venv
    (cd $CODE && python -m pytest tests/test_raw_long.py tests/test_wave_n.py tests/test_wave_n_reports.py -q -p no:cacheprovider)
    python $CODE/scripts/build_raw_long.py
    deactivate
    use_uma
    smoke oe62h_rawlong_d0_k25
    smoke bs1500_rawlong_d0_k25
    rm -f $S/*rawlong*/smoke.pt ;;
  rawlong_dev)   use_venv; python $CODE/scripts/raw_long_report.py --half dev ;;
  rawlong_test)  confirmed; use_venv; python $CODE/scripts/raw_long_report.py --half test --confirm-final ;;
  *) echo "unknown PART $PART"; exit 1 ;;
esac
echo WAVE_N_${PART}_DONE
