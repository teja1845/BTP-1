#!/bin/bash
#SBATCH --job-name=cifarImgTransformer_job
#SBATCH --output=cifarImageTransformer_out.txt
#SBATCH --error=cifarImageTransformer_err.txt
#SBATCH --time=21:00:00
#SBATCH --partition=gpupart_q4000  # choose appropriate GPU partition
#SBATCH --gres=gpu:1               # request 1 GPU
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

source ~/ak_env/bin/activate
python ~/BTP-1/CIFAR-5/cifar-5ImageTransformer.py

