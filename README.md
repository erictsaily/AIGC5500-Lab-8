
# Two Ways to Generate

A GAN and a diffusion model written from scratch on 8 by 8 digits, checked against exact quantities, compared with each other and with a VAE.

## Setup
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt

## Run
Open lab08.ipynb, select the python environment, ensure you have installed all the librearies, and run all the cells from top to bottom. Sections are organized under the headers.

## Hardware
GPU: Tesla T4

Total: Time:

## Prediction (written before running piece 2)
I expect WGAN-GP to have higher recall and more evenly distributed digit counts. The standard GAN may generate fewer types of digits due to mode collapse. This is because WGAN-GP provides more stable gradients, helping the generator learn a wider variety of digits.

## Results

**Losses:** All three losses matched their mathematical definitions.

**Discriminator:** The maximum difference was 0.01618, showing that the trained discriminator closely matched the theoretical formula.

**Generator gradients:**

| Measurement | Result |
|---|---:|
| Mean D(G(z)) | 3.95e-10 |
| Original gradient norm | 2.45e-09 |
| Non-saturating gradient norm | 6.1530 |

The original loss produced an almost zero gradient, while the non-saturating loss maintained a strong gradient.


Standard GAN against WGAN-GP:

| Model | Seed | Frechet | Precision | Recall | Digits Present | Digit Counts |
|---|---|---|---|---|---|---|
| Standard GAN | 0 | 271.5991 | 0.1783 | 0.0000 | 3 | [0, 0, 0, 310, 0, 0, 0, 45, 4, 0] |
| Standard GAN | 1 | 56.0387 | 0.6936 | 0.0334 | 10 | [25, 88, 11, 46, 21, 29, 31, 75, 8, 25] |
| Standard GAN | 2 | 182.3992 | 0.2284 | 0.0000 | 4 | [131, 160, 0, 0, 0, 56, 0, 12, 0, 0] |
| WGAN-GP | 0 | 3.3517 | 0.8134 | 0.8858 | 10 | [48, 33, 31, 34, 33, 41, 27, 42, 35, 35] |
| WGAN-GP | 1 | 4.8725 | 0.7577 | 0.9276 | 10 | [44, 30, 34, 44, 45, 23, 36, 33, 41, 29] |
| WGAN-GP | 2 | 2.7642 | 0.7437 | 0.8858 | 10 | [38, 34, 36, 36, 37, 38, 37, 33, 39, 31] |

WGAN-GP had lower Fréchet distances and higher precision and recall across all seeds. The standard GAN showed mode collapse in seeds 0 and 2, generating only 3 and 4 different digits. WGAN-GP generated all 10 digits across every seed with more balanced digit counts. This can be seen in the actual images generated:

![Standard GAN samples](results/Standard_GAN_0.png)
![WGAN-GP samples](results/WGAN-GP_0.png)

Diffusion: ring, digits, every seed.

Steps against sampler: every seed, and how the two causes were separated. Three families: the full table, every seed.

## Conclusion
Which family for which job, from my own figures, with the measurements that argue against each choice, and what these measurements do and do not establish.

## Known limitations
Anything you are aware of that does not work, or that you would improve with more time.