#!/bin/bash
#SBATCH --job-name=geneagent_gpu
#SBATCH --output=logs/geneagent_gpu_%A_%a.out
#SBATCH --error=logs/geneagent_gpu_%A_%a.err
##SBATCH --array=0-71          # GPU models (3) * parts (24) = 72 tasks
#SBATCH --array=0-2          # Test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --partition=gpu       # GPU partition
#SBATCH --gres=gpu:2          # Request 2 GPU
#SBATCH --exclude=esplhpc-cp[018,075-082] # Request only A100, H100, or H200

echo "Load modules..."
module load gcc
module load cuda12.6

# GPU-based LLMs (Ollama models)
LLMS=(
    "gpt-oss:20b"
    "gemma4:26b-a4b-it-q4_K_M"
    "mixtral:8x22b-instruct-v0.1-q4_K_M"
)
JUDGE_LLM="azure-claude-haiku-4-5"
LLMS_LEN=${#LLMS[@]}
PARTS=($(seq 1 24))
PARTS_LEN=${#PARTS[@]}

# Configurations
LLM=${LLMS[$((SLURM_ARRAY_TASK_ID / PARTS_LEN))]}
PART=${PARTS[$((SLURM_ARRAY_TASK_ID % PARTS_LEN))]}
INPUT_FILE="Datasets/AlzKB/sampled_noise_part${PART}.csv"
BASE_DIR="/home/lib/GeneAgent"

# Setup
cd $BASE_DIR || exit 1
mkdir -p logs
source .venv/bin/activate

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID (Task: $SLURM_ARRAY_TASK_ID)"
echo "LLM: $LLM"
echo "Judge LLM: $JUDGE_LLM"
echo "Input: $INPUT_FILE (part $PART / ${PARTS_LEN})"
echo "Noise levels: full_set, reduced_set, noise_20, noise_40, noise_60, noise_80"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo "=========================================="

# Configure Ollama from ollama.env with a per-task port, PID file and log.
# The server is stopped automatically when this script exits.
source "$BASE_DIR/ollama_job_setup.sh" || exit 1

echo -e "\n=== Starting Ollama Server ==="
ollama_start || exit 1

# Step 1: Run GeneAgent
echo -e "\n=== Step 1: Running GeneAgent ==="
python run_geneagent.py \
    --input "$INPUT_FILE" \
    --llm "$LLM" \
    || exit 1

# Stop Ollama server
echo -e "\n=== Stopping Ollama Server ==="
ollama_stop


# # Step 2: Evaluate predictions
# # Save this step for check_completion.py
# echo -e "\n=== Step 2: Evaluating Predictions ==="
# echo -e "\n--- Process Names ---"
# python evaluate_pathway_predictions.py \
#     --input "$INPUT_FILE" \
#     --llm "$LLM" \
#     || exit 1

echo -e "\n=========================================="
echo "COMPLETED: $LLM"
echo "End: $(date)"
echo "Results: Outputs/${LLM}/"
echo "=========================================="