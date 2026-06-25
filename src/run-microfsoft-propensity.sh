#!/bin/bash -l
#SBATCH --job-name=CHOSEN_NAME
#SBATCH --ntasks=1
#SBATCH --mail-type=ALL
#SBATCH --mem=64G
#SBATCH --signal=USR2
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=12:00:00
#SBATCH --array=0-35
export CUBLAS_WORKSPACE_CONFIG=:4096:8
deactivate

cd /path/to/Mircosoft/

PROMPT_DIR="./prompts"

# DO THIS ON FIRST RUN
# for f1 in "$PROMPT_DIR"/*; do
#     echo "$f1" >> combinations_base.txt
# done

line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" missing.txt)

prompt1=$(echo "$line" | awk '{print $1}')

nvidia-smi -L

# IF USING OPENSOURCE MODELS
export HF_HOME=/path/to/huggingface
mkdir -p "$HF_HOME"

# 1000 SAMPLE FOR ADELE COMPATIBILITY
python evaluate_script.py --model_name hf/Qwen/Qwen3-4B --prompt_dir PROMPT_DIR --eval_dataset 'hellaswag' --samples 1000 --prompt_path_1 $prompt1 --seed 0