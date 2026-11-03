# Product image editing with open-source diffusion models

Can open-source models do what Canva Magic Studio does for retail ad creative (swap backgrounds, add props, extend a packshot into a banner) **without changing the product itself**?

I tested three editing approaches on ten real product photos on a 6 GB laptop GPU, scored 167 edits on prompt match, product colour change, perceptual change, speed and memory, and found the one thing that actually protects the product: pasting the original pixels back after generation.

Built as the hands-on part of a generative AI case study (Macquarie University, COMP8410, 2026) on adopting AI image editing for supermarket retail media.

![One product through every task and method](assets/fig_compare_05_canned_food.jpg)

## What I compared

| Method | Approach | Uses a mask? | Reads a prompt? |
|---|---|---|---|
| [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | Latent diffusion, mask + masked image as extra U-Net channels | Yes | Yes |
| [LaMa](https://github.com/advimman/lama) | GAN inpainting with Fourier convolutions, one forward pass | Yes | No |
| [InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix) | Instruction-based editing of the whole image | No | Yes |

Each of the ten images went through three tasks:

- **background replacement**, using a U²-Net product mask;
- **adding an object** (basil) in a box beside the product;
- **outpainting** to a 3:2 banner.

On top of the main runs I did a 27-run guidance × steps sweep and a 3-seed consistency test.

## Results (9 images, cereal box excluded as an edge case)

| Task | Method | CLIP ↑ | ΔE product (raw) | ΔE after paste-back | s / edit | VRAM (GB) |
|---|---|---|---|---|---|---|
| Background | SD inpainting | 28.4 | 9.8 | 0.0 | 5.6 | 3.3 |
| | LaMa | 25.3 | 0.0 | 0.0 | 0.35 | 0.4 |
| | InstructPix2Pix | 29.6 | 29.6 | n/a | 5.3 | 3.3 |
| Add object | SD inpainting | 22.6 | 3.9 | 0.0 | 5.7 | 3.3 |
| | LaMa | 22.4 | 0.0 | 0.0 | 0.10 | 0.4 |
| | InstructPix2Pix | 32.2 | 35.2 | n/a | 5.3 | 3.3 |
| Outpaint | SD inpainting | 25.9 | 4.2 | 0.0 | 9.4 | 3.6 |
| | LaMa | 24.3 | 0.0 | 0.0 | 0.36 | 0.5 |

ΔE is the mean CIELAB colour difference on the product pixels. About 2.3 is the smallest difference people notice.

### Findings

- **The highest prompt score was the worst for a real ad.** InstructPix2Pix changed the product by ΔE ≈ 30–35. It turned an apple into marble, the soup can into a cup, and garbled the shampoo label.
- **A mask isn't enough on its own.** SD inpainting still shifted product colours by ΔE ≈ 10, because the whole image goes through the VAE. Pasting the original product back fixed this completely.
- **LaMa is 16–57× faster and never touches the product**, but it can't follow a prompt. The "marble bench" came out as a grey smear and the basil box stayed empty.
- **Diffusion hallucinates products.** Asked for basil, SD often invented a jar or a second bottle instead. In a real ad, that's a misleading image.
- **CLIP misses brand inconsistency.** Three seeds gave three completely different scenes, but CLIP moved by only about 1 point.

![Worst product changes](assets/fig_failures.jpg)

## Iterating on my own setup

My first run (v1) had three flaws, which I only caught by looking at the galleries:

- a 4 px safety margin left a halo that SD "explained" as a yellow cup;
- a fixed corner box landed on white padding and produced fake logos;
- padded outpaints left white bands.

To choose the margin, I tested +4, 0 and −4 px with a ring metric:

| Margin | Old background left at the edge | Product change |
|---|---|---|
| +4 px | 92% (visible halo) | none |
| 0 px | 22% | none |
| −4 px | 13% | ΔE 2.5 (above the visibility threshold) |

I picked 0 px and rebuilt the masks for v2.

![v1 vs v2](assets/fig_v1_vs_v2.jpg)

## Guidance, steps and seeds

<p>
<img src="assets/fig_sweep.jpg" width="49%">
<img src="assets/fig_seeds_05_canned_food.jpg" width="49%">
</p>

Higher classifier-free guidance raised CLIP from 27.8 to 29.3. Time grows linearly with steps, and there's little gain past 30.

## Repo layout

```
01_exploration.ipynb      first run (v1), kept as a record of what went wrong
02_experiment_v2.ipynb    final experiment: masks, models, metrics, run loop, all results
data/SOURCES.md           photographer credits for the ten Unsplash inputs
results/*.csv, *.json     metrics for every edit (tables are built from these)
assets/                   figures used in this README
```

The input photos and the generated images aren't committed: the packaging carries third-party brands, and there are hundreds of large images. `data/SOURCES.md` links every photo so the runs can be reproduced.

## Running it

Tested on Windows, Python 3.13, an RTX 3060 Laptop GPU (6 GB) and PyTorch 2.11 with CUDA 12.8.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
jupyter notebook 02_experiment_v2.ipynb
```

1. Download the photos listed in `data/SOURCES.md` into `data/inputs/`, named as in the table.
2. Run the notebook top to bottom. Models download on first use (several GB in total).
3. The full run takes about 15 minutes on a 6 GB card.

Notes:

- The masks use rembg with `u2net` set explicitly, because the rembg default (BRIA RMBG-2.0) is a non-commercial licence and is much heavier.
- The CLIP score is computed directly with `transformers`, because torchmetrics' `CLIPScore` breaks on transformers 5.

## Credits

- Input photos: ten Unsplash photographers, credited in [`data/SOURCES.md`](data/SOURCES.md).
- Brand names and packaging belong to their owners and appear only for non-commercial analysis.
- Models: Stable Diffusion inpainting (Runway / Stability AI), LaMa (Suvorov et al., 2022), InstructPix2Pix (Brooks et al., 2023), U²-Net (Qin et al., 2020), CLIP (Radford et al., 2021), LPIPS (Zhang et al., 2018).

AI assistance: I used Claude (Anthropic) to help write and debug the notebook code. I ran all the experiments myself, on my own laptop.

## License

Code: MIT. Model weights keep their own licences.
