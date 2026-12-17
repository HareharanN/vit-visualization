# Which image regions drive a Vision Transformer's prediction?

This project explains predictions of a pretrained ViT-B/16 image classifier with two methods, both written from scratch in PyTorch:

- **Attention rollout** (Abnar & Zuidema, 2020), a baseline that gives the same map for every class.
- **Gradient-weighted relevance** (Chefer et al., 2021), the main method, which explains a chosen class.

![Relevance for the cat and dog classes of the same image](results/classes_cat_dog_3.png)

The model sees only the dashed square. The same image gives a different map for each class.

## Quick start

Tested on Windows 11 with Python 3.12 (CPU) and Python 3.13 (CUDA). Python 3.11 or 3.12 is the safest choice.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Install PyTorch for your platform:

| Platform | Command |
|---|---|
| macOS, Windows without a GPU, Linux with an NVIDIA GPU | `pip install torch torchvision` |
| Windows with an NVIDIA GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
| Linux without a GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |

Then install the rest and run:

```bash
pip install -r requirements.txt

python main.py --image samples/cat_dog.jpg                  # explain the top prediction
python main.py --image samples/cat_dog.jpg --class-idx 281  # explain "tabby" instead
python validation.py                                        # run every check below
```

The first run downloads about 350 MB of weights. If the download stalls, set the environment variable `HF_HUB_DISABLE_XET=1` and try again.

| `main.py` option | Meaning |
|---|---|
| `--image` | input image (required) |
| `--class-idx` | ImageNet class 0–999; default is the top prediction |
| `--method` | `rollout`, `relevance` or `both` (default) |
| `--device` | `auto` (default: cuda, then mps, then cpu), `cuda`, `mps` or `cpu` |
| `--output` | output file; default is `output/<image>_<class>_<method>.png` |

`validation.py` takes about 20 seconds on a laptop RTX 4060 and 3 minutes on CPU.

| File | Role |
|---|---|
| `main.py` | command line |
| `vit_model.py` | device choice, model loading, preprocessing, attention hooks |
| `methods.py` | the two methods |
| `visualize.py` | overlays on the original image |
| `validation.py` | the four checks |

## Approach

Each of the model's 12 blocks produces an attention matrix `A` saying how much every token reads from every other token. Both methods combine these matrices across blocks to trace the output back to the image patches. Below, `I` is the identity matrix and `mean` averages the 12 attention heads.

**Rollout** adds the identity for the residual connection, normalizes rows (`norm`), and multiplies the blocks together:

```
R = Â_12 · … · Â_2 · Â_1        where Â = norm(mean(A) + I)
```

It shows where information could flow, but not whether that information helped a particular class.

**Gradient-weighted relevance** weights each attention entry by its gradient, that is, by how much it affects the logit of the chosen class:

```
R ← R + mean((∇A ⊙ A)⁺) · R     starting from R = I, for blocks 1 to 12
```

`⁺` keeps positive values only. This is the self-attention rule from Chefer et al.'s ICCV 2021 paper. Their CVPR 2021 method also needs layer-wise relevance propagation through every layer, which requires a modified model.

## Important implementation decisions

- **Exposing attention.** timm uses PyTorch's fused attention, which never returns the attention weights. During recording I set `fused_attn = False`, which selects timm's equivalent manual path, and hook the `attn_drop` module. Its output is the exact matrix that multiplies the values. The original setting is restored afterwards.
- **Capturing gradients.** Each forward hook adds a tensor hook that stores the gradient during `backward()`. Model weights are frozen, so no parameter gradients are computed.
- **Raw logit, not probability.** Softmax would mix in gradients from all the other classes.
- **Clamp before averaging heads.** Otherwise a head that opposes the class could cancel one that supports it.
- **Pinned versions.** The hook relies on timm internals, so `timm` is pinned to 1.0.32 and the exact weights are named in the code.
- **Colour scale.** Each map is scaled separately and the top 2% of patches are saturated. Colours show where relevance is, but cannot be compared between maps. This affects display only, not the validation.

## Assumptions

- The model classifies from its CLS token. Loading fails with a clear message otherwise.
- Input is resized and centre-cropped as the checkpoint expects (224×224, mean and standard deviation 0.5). Regions outside the crop cannot affect the prediction, so they get no colour.
- Attention is a reasonable route for tracing information. The MLP layers mix channels within a token, not between tokens, so neither method models them.
- Hiding a patch with mid-grey is a reasonable stand-in for removing it.

## Adapting the method to the Vision Transformer

Grad-CAM for CNNs weights the spatial feature maps of a late convolution layer. A ViT has no such layer, so several things change:

1. **Attention replaces feature maps.** Gradients weight the 197×197 attention matrices (1 CLS token + 196 patches).
2. **All blocks count, not only the last.** By the last block, each token already contains information from many patches, so the maps are traced back through every block.
3. **Residual connections** carry each token forward unchanged. The identity matrix in both formulas represents this.
4. **The CLS token gives the answer.** The classifier reads only the final CLS token, so the explanation is the CLS row of `R`. CLS stays in every matrix product, because information passes through it, and its own column is dropped at the end because it has no image location.
5. **Patches become an image again.** The remaining 196 values form a 14×14 grid, which is enlarged and placed over the region of the original image that the model saw.

## Validation

The tables below come from `python validation.py`. The full output is in [results/validation.txt](results/validation.txt). Scores may differ slightly across PyTorch versions: the tables use 2.7.1, and with 2.11.0 the mean relevance AUC was 0.690 instead of 0.689.

### 1. Is the recording correct?

All five checks pass, on both CPU and CUDA:

- Recording leaves the logits unchanged (difference about 1e-5).
- Every attention row sums to 1, and so does every rollout row.
- In the last block, the gradient is exactly zero outside the CLS row. This must hold because only CLS reaches the classifier, and a misplaced hook or swapped axis would break it.
- Cutting the computed crop box out of the original image reproduces the model's input, so the overlay is in the right place.

### 2. Do the highlighted patches matter?

Patches are hidden in order of importance while the target logit is measured. A better explanation makes the logit fall faster, giving a smaller area under the curve (AUC). The 8 images were fixed before this test was run.

![Deletion curve](results/deletion_curve.png)

| Mean of 8 images | Relevance | Rollout | Random (10 orders) |
|---|---|---|---|
| AUC, lower is better | **0.689** | 0.819 | 0.906 |

Relevance beats random on all 8 images and rollout on 6. Rollout is slightly better on `balloon` and `elephant`. On `elephant` and `zebra` all three scores are close to 1, so the test says little there: the model still gives "zebra" 85% with 80% of the patches hidden (checked separately).

### 3. Is the map specific to the class?

Three photos contain both a cat and a dog. The script picks the best-scoring cat and dog classes, makes a map for each, hides the top 20% of patches from one map, and measures both logits.

| Photo | Hidden patches from | Drop in cat logit | Drop in dog logit |
|---|---|---|---|
| `cat_dog` | cat map | **4.13** | −0.94 |
| | dog map | 1.25 | **0.42** |
| `cat_dog_2` | cat map | **5.41** | −1.92 |
| | dog map | 1.78 | **−0.45** |
| `cat_dog_3` | cat map | **6.11** | −1.07 |
| | dog map | −0.99 | **4.15** |

Negative means the logit went up. Reading down each column, a class's own map always hurts its logit more than the other map does (6 of 6). Reading across each row is a stricter test and passes 4 of 6 times: for the dog in the first two photos, hiding its patches lowered the cat logit more. In `cat_dog_2` it did not lower the dog logit at all. So the maps are clearly class-specific, but the dog evidence is weaker in those two photos.

The two rollout maps are always identical (correlation 1.00), while the relevance maps differ (0.46 to 0.76).

### 4. Does the map depend on what the model learned?

An explanation should change when the model's weights are destroyed (Adebayo et al., 2018). After shuffling the weights of the last 6 of 12 blocks, the rank correlation with the original map falls to 0.32 for relevance, but only to 0.92 for rollout.

## Limitations

- **Hot spots in the background.** Some maps show isolated bright patches on empty areas, such as the wall in `cat_dog_2`. In the three cat and dog photos, the patches that ranked in the top 8 for both classes were also the ones with the largest token norms, about 3 to 7 times the median (also checked separately). This matches the artifact described by Darcet et al. (2024), where ViTs use a few background patches to store global information. I left them in, because they are part of how the model works.
- **Resolution** is one value per 16×16-pixel patch.
- **Grey patches** do not look like training images, so part of any logit drop may come from the masking itself.
- **Small sample.** Eight images show a consistent pattern but are not a benchmark.
- **Apple MPS** is supported in the code but was not tested, because development was on Windows.

## References

- Abnar & Zuidema, *Quantifying Attention Flow in Transformers*, ACL 2020
- Chefer, Gur & Wolf, *Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers*, ICCV 2021
- Adebayo et al., *Sanity Checks for Saliency Maps*, NeurIPS 2018
- Darcet et al., *Vision Transformers Need Registers*, ICLR 2024

**Images**, all from Wikimedia Commons, downsized:

| File | Source | Author | Licence |
|---|---|---|---|
| `balloon.jpg` | [Colorful hot air balloon in flight](https://commons.wikimedia.org/wiki/File:Colorful_hot_air_balloon_in_flight_(Unsplash).jpg) | Aaron Burden | CC0 |
| `car.jpg` | [Chevrolet Corvette C5](https://commons.wikimedia.org/wiki/File:Sports_car,_Chevrolet_Corvette_C5,_Rostov-on-Don,_Russia.jpg) | Vyacheslav Argenberg | CC BY 4.0 |
| `cat_dog.jpg` | [Real life best friends](https://commons.wikimedia.org/wiki/File:Real_life_best_friends_(Unsplash).jpg) | Krista Mangulsone | CC0 |
| `cat_dog_2.jpg` | [Paro Farmhouse Dog and Cat](https://commons.wikimedia.org/wiki/File:Paro_Farmhouse_Dog_and_Cat_(23452000759).jpg) | Chuck Moravec | CC BY 2.0 |
| `cat_dog_3.jpg` | [Friends](https://commons.wikimedia.org/wiki/File:Friends_(42295336811).jpg) | Mike McBey | CC BY 2.0 |
| `elephant.jpg` | [Loxodonta africana walking on a road](https://commons.wikimedia.org/wiki/File:Loxodonta_africana_-walking_on_a_road-8.jpg) | Kristel Jeuring | CC BY 2.0 |
| `golden.jpg` | [Golden Retriever Dukedestiny01](https://commons.wikimedia.org/wiki/File:Golden_Retriever_Dukedestiny01_drvd.jpg) | Janneke Vreugdenhil, Anka Friedrich | Public domain |
| `lighthouse.jpg` | [Jarvis Island October 2003](https://commons.wikimedia.org/wiki/File:Jarvis_Island_October_2003.jpg) | Joann94024 | Public domain |
| `macaw.jpg` | [Ara Macao, Samara](https://commons.wikimedia.org/wiki/File:Ara_Macao_-_Samara,_Costa_Rica_-_2025-07-13.jpg) | Letartean | CC BY 4.0 |
| `zebra.jpg` | [Zebra Botswana](https://commons.wikimedia.org/wiki/File:Zebra_Botswana_edit02.jpg) | Paul Maritz, Pharaoh Hound, Fir0002 | CC BY 2.5 |
