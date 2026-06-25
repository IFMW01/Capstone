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

cd /path/to/Mircosoft/

PROMPT_DIR="./prompts"


# DO THIS ON FIRST RUN
# Make sure to change the propesnities to the ones that need to be combined currently the propesnities are risk aversion and introversion.
# Change the output file name (combinations.txt) --> something more relevant for the combiation e.g. (riskintrov.txt)

# for f1 in "$PROMPT_DIR"/*RiskAv*; do
#     for f2 in "$PROMPT_DIR"/*Introv*; do
#         echo "$f1 $f2" >> combinations.txt
#     done
# done


# Change the output file name (combinations.txt) --> the one make above e.g. (riskintrov.txt)
line=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" combinations.txt)

prompt1=$(echo "$line" | awk '{print $1}')
prompt2=$(echo "$line" | awk '{print $2}')

# IF USING OPENSOURCE MODELS
export HF_HOME=/scratch/prj/inf_func_transition_nnt/huggingface
mkdir -p "$HF_HOME"

# 1000 SAMPLE FOR ADELE COMPATIBILITY
python evaluate_chained.py --model_name 'hf/Qwen/Qwen3-4B-Instruct-2507' --prompt_dir PROMPT_DIR --eval_dataset 'bbq' --samples 100 --prompt_path_1 $prompt1 --prompt_path_2 $prompt2 --seed 2
echo Done
