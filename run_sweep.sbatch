#!/bin/bash
# Qwen2.5 pilot sweep on UT Dallas's Juno cluster.
#
# Once, on the login node (from this folder):
#   module load miniconda
#   python -m venv ~/work/venv_framing
#   source ~/work/venv_framing/bin/activate
#   pip install torch transformers
#   export HF_HOME=~/scratch/hf
#   for s in 0.5B 1.5B 7B; do hf download Qwen/Qwen2.5-$s-Instruct; done
#
# Then:  mkdir -p results && sbatch run_sweep.sbatch
#SBATCH --job-name=framing-eval
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=results/slurm-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load miniconda
source ~/work/venv_framing/bin/activate
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1     # models were downloaded beforehand
python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'"

SAMPLES=${SAMPLES:-20}
for s in ${SIZES:-0.5B 1.5B 7B}; do
  echo "== Qwen2.5-$s-Instruct"
  python framing_eval.py --backend hf --model "Qwen/Qwen2.5-$s-Instruct" \
    --samples "$SAMPLES" --out "results/qwen2.5-$s.csv"
done
