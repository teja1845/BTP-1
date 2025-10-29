#!/bin/bash
#SBATCH --job-name=TxtCifarTransformer_job
#SBATCH --output=cifarTextTransformer_out.txt
#SBATCH --error=cifarTextTransformer_err.txt
#SBATCH --time=21:00:00
#SBATCH --partition=gpupart_q4000  # choose appropriate GPU partition
#SBATCH --gres=gpu:1               # request 1 GPU
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

source ~/ak_env/bin/activate
python ~/BTP-1/CIFAR-5/cifar-5TextTransformer.py

