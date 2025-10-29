#!/bin/bash
#SBATCH --job-name=TransformerImage_job
#SBATCH --output=cocoImageTransformer_out.txt
#SBATCH --error=cocoImageTransformer_err.txt
#SBATCH --time=21:00:00
#SBATCH --partition=gpupart_48hour  # choose appropriate GPU partition
#SBATCH --gres=gpu:1               # request 1 GPU
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

source ~/ak_env/bin/activate
python ~/BTP-1/MSCOCO/cocoImageTransformer.py

