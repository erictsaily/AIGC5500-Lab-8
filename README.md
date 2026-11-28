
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

Total: Time: 457.54 seconds

## Prediction (written before running piece 2)
I expect WGAN-GP to have higher recall and more evenly distributed digit counts. The standard GAN may generate fewer types of digits due to mode collapse. This is because WGAN-GP provides more stable gradients, helping the generator learn a wider variety of digits.

## Results

**Checks:**

Losses: All three losses matched their mathematical definitions.

Discriminator: The maximum difference was 0.01618, showing that the trained discriminator closely matched the theoretical formula.

Generator gradients:

| Measurement | Result |
|---|---:|
| Mean D(G(z)) | 3.95e-10 |
| Original gradient norm | 2.45e-09 |
| Non-saturating gradient norm | 6.1530 |

The original loss produced an almost zero gradient, while the non-saturating loss maintained a strong gradient.


**Standard GAN against WGAN-GP:**

| Model | Seed | Frechet | Precision | Recall | Digits Present | Digit Counts |
|---|---|---|---|---|---|---|
| Standard GAN | 0 | 271.5991 | 0.1783 | 0.0000 | 3 | [0, 0, 0, 310, 0, 0, 0, 45, 4, 0] |
| Standard GAN | 1 | 56.0387 | 0.6936 | 0.0334 | 10 | [25, 88, 11, 46, 21, 29, 31, 75, 8, 25] |
| Standard GAN | 2 | 182.3992 | 0.2284 | 0.0000 | 4 | [131, 160, 0, 0, 0, 56, 0, 12, 0, 0] |
| WGAN-GP | 0 | 3.3517 | 0.8134 | 0.8858 | 10 | [48, 33, 31, 34, 33, 41, 27, 42, 35, 35] |
| WGAN-GP | 1 | 4.8725 | 0.7577 | 0.9276 | 10 | [44, 30, 34, 44, 45, 23, 36, 33, 41, 29] |
| WGAN-GP | 2 | 2.7642 | 0.7437 | 0.8858 | 10 | [38, 34, 36, 36, 37, 38, 37, 33, 39, 31] |

WGAN-GP had lower Fréchet distances and higher precision and recall across all seeds. The standard GAN showed mode collapse in seeds 0 and 2, generating only 3 and 4 different digits. WGAN-GP generated all 10 digits across every seed with more balanced digit counts. This can be seen in the samples below:

![Standard GAN samples](results/Standard_GAN_0.png)
![WGAN-GP samples](results/WGAN-GP_0.png)

**Diffusion:**

| Seed | Frechet | Precision | Recall | Nearest Train | Loss First 100 | Loss Last 200 |
|---|---|---|---|---|---|---|
| 0 | 13.1102 | 0.7354 | 0.7883 | 1.4472 | 0.6275 | 0.1850 |
| 1 | 10.1494 | 0.8162 | 0.8440 | 1.4517 | 0.6323 | 0.1846 |
| 2 | 12.2462 | 0.8050 | 0.7632 | 1.4601 | 0.6292 | 0.1857 |

The diffusion model had relatively high recall across all seeds, with seed 1 performing the best. However, all the seeds were still worse than WGAN-GP. This can be seen in seed 1 below"

![Diffusion samples](results/diffusion_1.png)

**Steps against sampler:** every seed, and how the two causes were separated. Three families: the full table, every seed.

| Seed | Sampler | Steps | Frechet | Precision | Recall | Nearest Train |
|---|---|---|---|---|---|---|
| 0 | Deterministic | 5 | 9.1028 | 0.7660 | 0.8886 | 1.5330 |
| 0 | Deterministic | 10 | 9.0699 | 0.7577 | 0.8830 | 1.5166 |
| 0 | Deterministic | 25 | 10.0369 | 0.7493 | 0.8496 | 1.5459 |
| 0 | Deterministic | 50 | 10.2987 | 0.7382 | 0.8412 | 1.5557 |
| 0 | Deterministic | 100 | 10.4348 | 0.7409 | 0.8412 | 1.5606 |
| 0 | Ancestral | 100 | 13.1102 | 0.7354 | 0.7883 | 1.4472 |
| 1 | Deterministic | 5 | 10.5663 | 0.7270 | 0.9304 | 1.5455 |
| 1 | Deterministic | 10 | 9.8118 | 0.7382 | 0.9220 | 1.5211 |
| 1 | Deterministic | 25 | 10.4909 | 0.7242 | 0.9248 | 1.5498 |
| 1 | Deterministic | 50 | 10.7805 | 0.7298 | 0.9304 | 1.5595 |
| 1 | Deterministic | 100 | 10.9331 | 0.7326 | 0.9276 | 1.5645 |
| 1 | Ancestral | 100 | 10.1494 | 0.8162 | 0.8440 | 1.4517 |
| 2 | Deterministic | 5 | 9.8130 | 0.7131 | 0.8886 | 1.5431 |
| 2 | Deterministic | 10 | 9.0585 | 0.7270 | 0.8747 | 1.5206 |
| 2 | Deterministic | 25 | 9.1428 | 0.7242 | 0.8830 | 1.5473 |
| 2 | Deterministic | 50 | 9.2380 | 0.7242 | 0.8774 | 1.5572 |
| 2 | Deterministic | 100 | 9.2916 | 0.7187 | 0.8802 | 1.5622 |
| 2 | Ancestral | 100 | 12.2462 | 0.8050 | 0.7632 | 1.4601 |

| Seed | Steps | Sampler Effect | Step Effect | Total Gap |
|---|---|---|---|---|
| 0 | 5 | -0.0529 | -0.0474 | -0.1003 |
| 0 | 10 | -0.0529 | -0.0418 | -0.0947 |
| 0 | 25 | -0.0529 | -0.0084 | -0.0613 |
| 0 | 50 | -0.0529 | 0.0000 | -0.0529 |
| 1 | 5 | -0.0836 | -0.0028 | -0.0864 |
| 1 | 10 | -0.0836 | 0.0056 | -0.0780 |
| 1 | 25 | -0.0836 | 0.0028 | -0.0808 |
| 1 | 50 | -0.0836 | -0.0028 | -0.0864 |
| 2 | 5 | -0.1170 | -0.0084 | -0.1253 |
| 2 | 10 | -0.1170 | 0.0056 | -0.1114 |
| 2 | 25 | -0.1170 | -0.0028 | -0.1198 |
| 2 | 50 | -0.1170 | 0.0028 | -0.1142 |

The deterministic sampler had higher recall across all seeds, even with fewer steps.
Changing the sampler improved recall by 5.29 to 11.70 percentage points, while changing the number of steps generally had a smaller effect.

## Conclusion
| Model | Seed | Frechet | Precision | Recall | Nearest Mean | Nearest Min | Total Variation | Training Seconds | Network Evaluations | Sampling Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| WGAN-GP | 0 | 3.3517 | 0.8134 | 0.8858 | 1.3057 | 0.6568 | 0.0919 | 39.9873 | 1 | 0.0011 |
| WGAN-GP | 1 | 4.8725 | 0.7577 | 0.9276 | 1.3120 | 0.7491 | 0.1393 | 40.2892 | 1 | 0.0004 |
| WGAN-GP | 2 | 2.7642 | 0.7437 | 0.8858 | 1.3146 | 0.5817 | 0.0724 | 39.4394 | 1 | 0.0004 |
| Diffusion | 0 | 13.1102 | 0.7354 | 0.7883 | 1.4472 | 0.9064 | 0.1253 | 14.7542 | 100 | 0.2063 |
| Diffusion | 1 | 10.1494 | 0.8162 | 0.8440 | 1.4517 | 0.9028 | 0.1031 | 12.4969 | 100 | 0.2980 |
| Diffusion | 2 | 12.2462 | 0.8050 | 0.7632 | 1.4601 | 0.8129 | 0.0808 | 12.5952 | 100 | 0.3620 |
| VAE | 0 | 14.0053 | 0.8830 | 0.5181 | 1.1478 | 0.5880 | 0.1532 | 6.1198 | 1 | 0.0002 |
| VAE | 1 | 13.3894 | 0.9025 | 0.5376 | 1.1458 | 0.5781 | 0.1281 | 6.3966 | 1 | 0.0002 |
| VAE | 2 | 13.5171 | 0.9220 | 0.4067 | 1.1346 | 0.6261 | 0.1198 | 6.0789 | 1 | 0.0002 |

Based on my results and figures, I would choose WGAN-GP for generating high-quality and diverse samples because it had the lowest Frechet distance and highest recall. However, it took the longest to train.
On the other hand, I would choose diffusion when generating samples that are less similar to the training data. It had the highest nearest training image distances and good recall. However, it had the slowest sampling time.
Finally, I would choose the VAE when speed and precision are important. It had the highest precision and was the fastest to train and sample. However, its low recall shows that it generated less diverse samples.
These results show the strengths and weaknesses of each model on the digits dataset. However, they do not prove that one model is always better than the others. The metrics also do not fully capture visual quality or prove that a model has not memorized training data.

## Known limitations
Sone known limiations were that the models were only tested on small datasets using three seeds. The results also depend on the feature network used to evaluate the samples. With more time, I would test larger datasets, tune the hyperparameters, and experiment with more training steps.