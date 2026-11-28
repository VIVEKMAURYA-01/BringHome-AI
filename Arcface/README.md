# BringHome AI — Buffalo_L Fine-tuning

Fine-tunes InsightFace `buffalo_l` recognition on your mixed dataset
(real photos + GFPGAN enhanced + SAM aged + Pix2Pix generated).

---

## Files

| File | Purpose |
|------|---------|
| `buffalo_l_finetune_nb.py` | Kaggle training notebook — copy cells into a Kaggle notebook and run |

---

## Dataset Structure

Upload your dataset to Kaggle with this exact structure:

```
dataset/
  face1/
    original.jpg
    age_10.jpg
    age_20.jpg
    age_30.jpg
    age_40.jpg
    age_50.jpg
    enhanced.jpg
    generated.jpg
  face2/
    original.jpg
    age_10.jpg
    ...
  face3/
    ...
```

- Each subfolder (`face1`, `face2` ...) = **one person identity**
- Put ALL image types for that person inside the same folder
- Mix real photos, SAM aged variants, GFPGAN enhanced, Pix2Pix generated
- The model learns all variants in one folder = same identity

**Minimum:** 20 people, 2+ images each
**Recommended:** 50+ people, 5+ images each (mix of all types)

---

## Step-by-Step

### Step 1 — Upload dataset to Kaggle

1. Create a folder named `dataset/` on your machine
2. Inside it, create subfolders `face1/`, `face2/` etc.
3. Put all images for each person in their folder
4. Go to [kaggle.com/datasets](https://kaggle.com/datasets) → **New Dataset**
5. Upload the `dataset/` folder
6. Note the dataset slug (e.g. `yourusername/bringhome-faces`)

### Step 2 — Run training on Kaggle

1. Create a new Kaggle Notebook
2. Copy the contents of `buffalo_l_finetune_nb.py` into cells
   (each `# %% Cell N` block = one notebook cell)
3. Attach your dataset: **Notebook → Add Data → your dataset**
4. Enable GPU: **Notebook → Settings → Accelerator → GPU T4 x2**
5. In **Cell 1**, update:
   ```python
   DATASET_PATH = "/kaggle/input/bringhome-faces/dataset"
   ```
6. **Run All** — takes ~30–60 min

### Step 3 — Use the fine-tuned model

1. Download **both** files from Kaggle output:
   - `model_buffalo_finetuned.pth` — PyTorch weights (backup)
   - `w600k_r50_finetuned.onnx` — **this is what the server uses**

2. Upload `w600k_r50_finetuned.onnx` as a new Kaggle Dataset

3. In `combined_server_nb.py` **Cell 1**, update:
   ```python
   ARCFACE_MODEL_PATH = "/kaggle/input/your-onnx-slug/w600k_r50_finetuned.onnx"
   ```

4. Re-run the combined server notebook — it will swap the ONNX into buffalo_l automatically

5. **Important**: After swapping, call `POST /backfill_embeddings` once to recompute all existing embeddings with the new model. Old embeddings (from pretrained buffalo_l) are in a different embedding space and must be recomputed.

---

## Why ONNX, not .pth?

InsightFace only loads ONNX models internally. The server uses `face.normed_embedding` from buffalo_l's native pipeline — this is the only way to guarantee embeddings are compatible between report time (stored) and search time (query). Cell 8 of the training notebook exports your trained PyTorch backbone to ONNX with the exact input/output names buffalo_l expects (`input.1` → `683`).

---

## Why this structure works

All image variants of the same person go in one folder. `torchvision.ImageFolder`
treats each folder as one class label. So the model is trained to produce
similar embeddings for `face1/original.jpg`, `face1/age_40.jpg`,
`face1/generated.jpg` — exactly what you need for cross-type matching.

---

## Expected quality metrics (Cell 7 output)

| Metric | Target |
|--------|--------|
| Same-person cosine similarity | > 0.4 |
| Diff-person cosine similarity | < 0.2 |
| Separation gap | > 0.3 |
