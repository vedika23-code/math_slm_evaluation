# MATH-500 Small Language Model Evaluation

## Supported Models

This project evaluates only the following three models:

1. Qwen 3 8B
   Ollama tag: qwen3:8b
   Evaluator: op/evaluate_math500_qwen.py

2. Gemma 3 4B
   Ollama tag: gemma3:4b
   Evaluator: op/evaluate_gemma3_math500.py

3. Phi-3 Mini 3.8B
   Ollama tag: phi3:latest
   Evaluator: op/evaluate_phi3_math500.py

No other models are supported by the evaluation scripts.

## Dataset

MATH-500 dataset:

input/datasets/MATH-500/math500_questions.json

## Running Evaluations

### 1. Qwen 3 8B

python3 op/evaluate_math500_qwen.py \
  --model qwen3:8b \
  --dataset input/datasets/MATH-500/math500_questions.json \
  --limit 500 \
  --run-id qwen3_8b_math500

### 2. Gemma 3 4B

python3 op/evaluate_gemma3_math500.py \
  --model gemma3:4b \
  --dataset input/datasets/MATH-500/math500_questions.json

### 3. Phi-3 Mini 3.8B

python3 op/evaluate_phi3_math500.py \
  --model phi3:latest \
  --dataset input/datasets/MATH-500/math500_questions.json

## Requirements

- Python 3
- Ollama installed and running
- Required Python packages installed
- The three supported Ollama models downloaded
- MATH-500 dataset available at the path above

## Model Configuration

The model choices are restricted in the evaluator scripts.
Do not add other model names to the project configuration.
