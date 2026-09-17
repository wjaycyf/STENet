# Spatio-Temporal Enhancement with Degradation Awareness for Blurry Video Super-Resolution (STENet)

The code of the paper "Spatio-Temporal Enhancement with Degradation Awareness for Blurry Video Super-Resolution".
This paper is currently under review.
![Demo](./figures/network.png)
<!-- ![Demo](./figures/demo.png) -->

## 📚 Installation

### Dependencies

The recommended environment is:

- Python 3.10
- PyTorch 2.0
- CUDA 11.8
- [Mamba](https://github.com/state-spaces/mamba)
- NumPy, OpenCV, einops, Pillow, SciPy, and tqdm

The following commands create a Conda environment and install the required packages. If you use a different CUDA version, select the corresponding PyTorch build from the [official installation guide](https://pytorch.org/get-started/locally/).

```bash
conda create -n stenet python=3.10 -y
conda activate stenet

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy opencv-python einops pillow scipy tqdm packaging ninja

# Model requires mamba-ssm's CUDA selective-scan extension.
MAMBA_KEEP_CUDA_BUILD=TRUE pip install "mamba-ssm[causal-conv1d]" --no-build-isolation
```

If no compatible pre-built Mamba wheel is available, the last command compiles the CUDA extension locally and therefore requires a C++ compiler and a CUDA toolkit containing `nvcc`.

## 🚀 Usage

### Preparing Dataset

- Training Datasets: [REDS](https://seungjunnah.github.io/Datasets/reds.html)

- Testing Synthetic Datasets: [REDS4](https://seungjunnah.github.io/Datasets/reds.html), [GoPro](https://seungjunnah.github.io/Datasets/gopro.html)

- Testing Real-World Datasets: [NCER](https://sites.google.com/view/neid2023)

The training data should be organized as follows. Here, `<sequence>` denotes one of the 266 training video sequence directories.

```text
REDS4/
├── train_blur/                                # HR blurry frames
│   └── train/train_blur/<sequence>/
│       ├── 00000000.png
│       ├── 00000001.png
│       └── ...
├── train_blur_bicubic/                        # x4 LR blurry input frames
│   └── train/train_blur_bicubic/X4/<sequence>/
│       ├── 00000000.png
│       ├── 00000001.png
│       └── ...
├── train_flow_bicubic/                        # RAFT pseudo-GT optical flow
│   └── train/train_flow_bicubic/X4/<sequence>/
│       ├── 00000001_00000000.npy
│       ├── 00000001_00000002.npy
│       └── ...
├── train_sharp/                               # HR sharp ground truth
│   └── train/train_sharp/<sequence>/
│       ├── 00000000.png
│       └── ...
└── train_sharp_bicubic/                       # x4 LR sharp frames
    └── train/train_sharp_bicubic/X4/<sequence>/
        ├── 00000000.png
        └── ...
```

### Testing

For evaluation on REDS4, configure `stage = 2` and `dataset_path` in `experiment.cfg`, then run:

```bash
python main.py --test --config_path experiment.cfg
```

The restored frames are saved to `<save_dir>/test/<sequence>/`. The code also evaluates PSNR, SSIM, and temporal optical-flow error (tOF) against `val_sharp`.

To test a custom blurry video sequence, place its LR frames directly in one directory with lexicographically ordered `.png` filenames, set `custom_path` in `experiment.cfg`, and run:

```ini
[test]
custom_path = /path/to/custom/sequence
```

```bash
python main.py --test_custom --config_path experiment.cfg
```

Custom inference processes one sequence directory at a time and saves its restored frames to `<save_dir>/test/<sequence>/`.

## 💡 Results

Detailed performance results of STENet can be found in the paper.

<details>
<summary><b>Quantitative Comparisons</b> (click to expand)</summary>

- Comparison of model complexity, runtime, PSNR, SSIM, and tOF on REDS4.

![Quantitative comparisons on REDS4](./figures/quantitative_results_reds4.png)

</details>

<details>
<summary><b>Visual Comparisons</b> (click to expand)</summary>

- Visual comparisons on the REDS4 dataset.

![Visual comparisons on the REDS4 dataset](./figures/Fig_6.png)

- Visual comparisons on the GoPro dataset.

![Visual comparisons on the GoPro dataset](./figures/Fig_7.png)

- Visual comparisons on the NCER dataset.

![Visual comparisons on the NCER dataset](./figures/Fig_8.png)

</details>

## 📕 Acknowledgement
Our code is built upon the video super-resolution method [FMA-Net](https://github.com/KAIST-VICLab/FMA-Net). Thanks to the code reference from:
- [RAFT](https://github.com/princeton-vl/RAFT)
- [VMamba](https://github.com/MzeroMiko/VMamba)
- [MambaIR](https://github.com/csguoh/MambaIR)
