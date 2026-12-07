# BringHome AI

BringHome AI helps citizens report a missing person and lets authorized reviewers compare found-person photos with reported cases. AI results are candidates for human review.

Built at Deen Dayal Upadhyaya College, University of Delhi, by [Vivek Kumar Maurya](https://github.com/VIVEKMAURYA-01) and [Ajit Singh](https://github.com/iamtheajitsingh) (developers), and [Avinash Kumar](https://github.com/conveytoav) (frontend developer).

## Run the frontend

Use Node.js 22, run `npm ci`, and copy `.env.example` to `.env.local`. Fill in the Supabase project URL, browser publishable or anon key, and the HTTPS URL of the combined model server. Run `npm run dev`. Run `npm run typecheck`, `npm run lint`, and `npm run build` before submitting changes.

## Deploy to Vercel

Import this repository using the Vite preset, repository root, build command `npm run build`, and output directory `dist`. Set the three variables from `.env.example` in Vercel and redeploy after changing them. The frontend needs a separately running Supabase project and model server. When the model tunnel changes, update its URL and rebuild.

Use synthetic images for a public demo. Before using real reports, verify the deployed database and storage access policies. Disable the old test-account provisioning function and rotate or disable any previously published demo logins in the live Supabase project.

## Architecture

The frontend uses React, TypeScript and Vite. Supabase provides PostgreSQL, authentication and image storage. A separate Flask service runs the image processing and matching models.

## Table of Contents

1. [Project Folder Structure & Core Files](#1-project-folder-structure--core-files)
2. [High-Level Workflow & System Architecture](#2-high-level-workflow--system-architecture)
3. [Object Interconnection & Component Relationships](#3-object-interconnection--component-relationships)
4. [Deep Dive: Model Training & Data Lifecycle](#4-deep-dive-model-training--data-lifecycle)
5. [Glossary of Key Terms & Frameworks](#5-glossary-of-key-terms--frameworks)
6. [Formulas & Mathematics](#6-formulas--mathematics)

---

## 1. Project Folder Structure & Core Files


```
BringHome Project/
│
├── ── FRONTEND (React + TypeScript + Vite) ──────────────────────────────────
│
├── src/
│   ├── main.tsx                  Entry point — mounts <App/> into #root, wraps with <AuthProvider>
│   ├── App.tsx                   Root router — defines all client-side routes via react-router-dom
│   ├── index.css                 Tailwind CSS base directives + global resets
│   ├── vite-env.d.ts             TypeScript declarations for Vite's import.meta.env
│   │
│   ├── contexts/
│   │   └── AuthContext.tsx       Global auth state (user, profile, session, loading, signOut)
│   │                             Subscribes to Supabase onAuthStateChange — single source of truth
│   │
│   ├── components/
│   │   ├── Layout.tsx            Shell wrapper — Header + <Outlet/> + Footer
│   │   ├── Header.tsx            Navigation bar, role-aware links, sign-out button
│   │   ├── Footer.tsx            Site footer with branding
│   │   ├── ProtectedRoute.tsx    HOC — redirects unauthenticated users; role-guards admin routes
│   │   └── ImageTypeSelector.tsx Reusable image-type picker (blurry / younger / sketch) with
│   │                             conditional "Age in image" field for SAM pipeline
│   │
│   ├── pages/
│   │   ├── Home.tsx              Public landing page — case statistics, call-to-action
│   │   ├── UserLogin.tsx         Citizen auth — email/password sign-in via Supabase Auth
│   │   ├── AdminLogin.tsx        Admin auth — same mechanism, role checked post-login
│   │   ├── ReportMissing.tsx     Citizen form — collects person details, uploads image,
│   │   │                         dispatches to correct AI model, saves to Supabase
│   │   ├── AdminDashboard.tsx    Admin view — active cases list with status badges
│   │   ├── UploadFoundPerson.tsx Admin upload form — multi-image support, triggers
│   │   │                         AI processing then ArcFace /search_compare
│   │   └── MatchingResults.tsx   Displays top-5 ArcFace matches side-by-side (original vs
│   │                             fine-tuned model), confidence scores, confirm-match action
│   │
│   └── lib/
│       ├── supabase.ts           Supabase client singleton + all TypeScript type definitions
│       │                         (Profile, MissingPerson, ProcessedImage, FoundPerson,
│       │                          ProcessedFoundImage, MatchResult)
│       └── aiService.ts          AI API dispatcher — runGFPGAN(), runSAM(), runPix2Pix(),
│                                 runArcFace(), runArcFaceCompare(), processImage()
│
├── index.html                    Vite HTML shell — <div id="root"> mount point
├── vite.config.ts                Vite config — React plugin
├── tailwind.config.js            Tailwind config — content paths, theme extensions
├── tsconfig.app.json             TypeScript config for src/
├── eslint.config.js              ESLint flat config — React hooks + refresh rules
│
├── ── AI MODEL SERVER (Python Flask — runs on Kaggle GPU) ───────────────────
│
├── KAGGLE_services/
│   ├── combined_server_nb.py     PRIMARY SERVER — single Flask app exposing all 4 models:
│   │                             GFPGAN, SAM, Pix2Pix, ArcFace via one ngrok URL.
│   │                             Loads models into GPU memory at startup.
│   │                             Endpoints: /health, /model_info, /gfp_restore,
│   │                             /sam_transform, /pix_generate, /search, /search_compare,
│   │                             /store_embedding, /backfill_embeddings
│   │
│   ├── client_api.py             Python SDK — BringHomeClient class, CLI tool for
│   │                             testing model endpoints from local machine
│   │
│   ├── bulk_process.py           Batch processing script — feeds entire image folders
│   │                             through GFPGAN/SAM/Pix2Pix for dataset preparation
│   │
│   ├── backfill_embeddings.py    One-time utility — computes ArcFace embeddings for all
│   │                             existing processed_images rows that lack embeddings
│   │
│   └── bringhome-server.ipynb    Kaggle Notebook wrapping combined_server_nb.py
│
├── ── MODEL TRAINING (PyTorch + TensorFlow — Kaggle GPU) ────────────────────
│
├── Arcface/
│   ├── buffalo_l_finetune_v2_nb.py   PRIMARY TRAINING SCRIPT — fine-tunes ResNet50-IR-SE
│   │                                  (ArcFace loss) on 6-domain face dataset (318 × 6 types).
│   │                                  Produces arcface_v2_best.pth + ONNX export.
│   ├── buffalo_l_finetune_nb.py       Earlier training version (v1)
│   ├── CUFS_Pix2Pix.ipynb             Pix2Pix sketch→portrait training notebook (TensorFlow)
│   ├── report.md                      Training run analysis with all 15 chart explanations
│   └── README.md                      ArcFace module overview
│
├── kaggle_services_IO/
│   └── ArcDataset/
│       ├── GFPGAN_input/          blurry face images (input to GFPGAN)
│       ├── GFPGAN_output/         GFPGAN-enhanced images
│       ├── Pix2Pix_input/         face sketches
│       ├── Pix2Pix_output/        sketch-to-portrait outputs
│       ├── SAM_input/             normal face photos
│       └── SAM_output/            SAM age-progressed photos
│
├── ── DATABASE & INFRASTRUCTURE ─────────────────────────────────────────────
│
├── docs/
│   ├── supabase-structure.md      Full schema documentation (all 6 tables + RLS policies)
│   ├── project-workflow.md        End-to-end workflow for citizen and admin flows
│   ├── migration_add_dual_embeddings.sql  DB migration — adds face_embedding_original
│   │                                       and face_embedding_finetuned columns
│   ├── seed_data.sql              15 realistic missing person records + match results
│   └── ARCHITECTURE.md            This document
│
└── ── CONFIGURATION ─────────────────────────────────────────────────────────

    .env                           Frontend secrets (never committed):
                                     VITE_SUPABASE_URL
                                     VITE_SUPABASE_ANON_KEY
                                     VITE_KAGGLE_SERVER_URL   ← ngrok URL, update per session
    .gitignore                     Excludes .env, node_modules, dist
    ngrok_urls.py                  Python-side ngrok URL config for client_api.py / bulk_process.py
    package.json                   npm dependencies and build scripts
```


---

## 2. High-Level Workflow & System Architecture

The system has two completely separate user flows that converge at the ArcFace matching step. All AI inference is **asynchronous from the user's perspective** — the React frontend fires HTTP requests to the Kaggle model server and awaits a response before proceeding, but the Supabase writes happen in sequence so the report is persisted even if AI processing fails.

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          CLIENT BROWSER                                      │
│                                                                              │
│   React + TypeScript + Vite (SPA)                                            │
│   ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────┐  │
│   │  ReportMissing   │  │ UploadFoundPerson │  │    MatchingResults       │  │
│   │  (Citizen)       │  │ (Admin)           │  │    (Admin)               │  │
│   └────────┬─────────┘  └────────┬──────────┘  └────────────┬─────────────┘  │
│            │                     │                           │               │
└────────────┼─────────────────────┼───────────────────────────┼───────────────┘
             │                     │                           │
             │  @supabase/supabase-js (REST + Realtime)        │
             ▼                     ▼                           │
┌────────────────────────────────────────────────────────────────────────────┐
│                         SUPABASE (BaaS)                                     │
│                                                                              │
│  Auth (JWT)  │  PostgreSQL (6 tables + RLS)  │  Storage (4 buckets)         │
│  ─────────── │  ────────────────────────     │  ─────────────────────       │
│  - profiles  │  - missing_persons            │  - missing-persons-images    │
│              │  - processed_images           │  - processed-missing-images  │
│              │  - found_persons              │  - found-persons-images      │
│              │  - processed_found_images     │  - processed-found-images    │
│              │  - match_results              │                              │
└────────────────────────────────────────────────────────────────────────────┘
             │                     │                           ▲
             │  fetch() via aiService.ts (ngrok HTTP)          │
             ▼                     ▼                           │
┌────────────────────────────────────────────────────────────────────────────┐
│               KAGGLE GPU SERVER  (Flask + ngrok)                            │
│                                                                              │
│   combined_server_nb.py                                                      │
│   ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────────┐  │
│   │   GFPGAN     │ │     SAM      │ │   Pix2Pix    │ │     ArcFace       │  │
│   │  /gfp_restore│ │/sam_transform│ │/pix_generate │ │ /search           │  │
│   │  GFPGANv1.4  │ │ sam_ffhq_    │ │ TF Keras     │ │ /search_compare   │  │
│   │  PyTorch     │ │ aging.pt     │ │ Generator    │ │ InsightFace       │  │
│   └──────────────┘ └──────────────┘ └──────────────┘ │ buffalo_l + FT    │  │
│                                                        └───────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
             │
             │  Reads/writes face embeddings
             ▼
        Supabase processed_images.face_embedding_original
                               .face_embedding_finetuned
```

### Citizen Flow — Report a Missing Person

```
Step 1  Citizen opens /report — fills form:
        name, address, age, aadhaar, phone, image, image_type, image_year, missing_from

Step 2  ReportMissing.tsx:
        a. supabase.storage.upload(image)  → missing-persons-images/{userId}/{ts}.jpg
        b. supabase.from('missing_persons').insert({...fields, image_url})
           → returns missing_person.id (UUID)

Step 3  aiService.processImage(imageFile, imageType, currentAge, ageInImage)
        Routes to the correct model endpoint:
          blurry  → POST {SERVER_URL}/gfp_restore   (multipart file)
          younger → POST {SERVER_URL}/sam_transform  (JSON: image_b64, target_age)
          sketch  → POST {SERVER_URL}/pix_generate   (multipart file)
        Server returns base64-encoded processed image in JSON response.

Step 4  Decode base64 → File object → upload to processed-missing-images/{mp_id}/processed.jpg

Step 5  supabase.from('processed_images').insert({
          missing_person_id, original_image_url, processed_image_url,
          model_used, processing_status: 'completed'
        })
        → 1:1 link between the report and its processed image

Step 6  POST {SERVER_URL}/store_embedding
        Server fetches processed image → InsightFace extracts 512-d embedding
        → writes face_embedding_original + face_embedding_finetuned to Supabase row
        → in-memory embedding matrix updated for future /search calls
```

### Admin Flow — Match a Found Person

```
Step 1  Admin opens /upload-found — selects image(s) + types → "Find Matches"

Step 2  UploadFoundPerson.tsx:
        a. supabase.storage.upload() → found-persons-images/{adminId}/{ts}.jpg
        b. supabase.from('found_persons').insert({admin_id, image_url, images:[...]})
           → returns found_person.id

Step 3  For each uploaded image: aiService.processImage(file, type, ...)
        → Same AI routing as citizen side
        → Processed image uploaded to processed-found-images bucket
        → supabase.from('processed_found_images').insert({...})

Step 4  aiService.runArcFaceCompare(processedFile)
        → POST {SERVER_URL}/search_compare  (multipart: photo)
        Server response:
          {
            original:  [{id, missing_person_id, distance, accuracy, photo_url}, × 5],
            finetuned: [{id, missing_person_id, distance, accuracy, photo_url}, × 5],
            candidates_searched: N
          }
        distance is L2² (lower = better match)
        accuracy = Math.max(0, (1 - distance/2)) * 100  → 0-100 confidence

Step 5  Results stored in match_results table (JSONB matches column)
        → cached so admin can navigate away and return

Step 6  MatchingResults.tsx displays:
        - Side-by-side original vs fine-tuned top-5
        - Person details (name, age, gender, location, Aadhaar)
        - Original + processed image pairs
        - Confirm Match button

Step 7  Admin confirms match:
        supabase.from('missing_persons').update({status: 'found'})
        supabase.from('found_persons').update({matched_person_id, match_confidence})
        Case marked resolved.
```

---

## 3. Object Interconnection & Component Relationships

### Data Model Relationships

```
auth.users  ──────────────────────────────────────────────────────────┐
     │                                                                 │
     └──[1:1]── profiles                                              │
                    │ (reporter_id FK)            (admin_id FK)        │
                    │                                                  │
                    ├──[1:N]── missing_persons ◄──────────────────────┘
                    │                │
                    │                └──[1:1]── processed_images
                    │                                │
                    │                  face_embedding_original  (float[])
                    │                  face_embedding_finetuned (float[])
                    │                                │
                    │                                ▲  ArcFace compares against
                    │                                │
                    └──[1:N]── found_persons ─────────────────────────────┐
                                    │                                     │
                                    ├──[1:N]── processed_found_images     │
                                    │                  │                  │
                                    │                  └──[1:N]── match_results
                                    │                                  │
                                    │                  matches JSONB: [{missing_person_id,
                                    │                                   confidence}, ...]
                                    │
                                    └── matched_person_id ──► missing_persons
                                        match_confidence
```

### Frontend Component Data Flow

```
AuthContext (global state)
    │
    ├── user: Supabase User object (JWT identity)
    ├── profile: Profile row from profiles table (includes role)
    ├── session: JWT session tokens
    └── loading: boolean (prevents render until auth resolves)
         │
         ▼
    ProtectedRoute.tsx
         │ checks profile.role === 'admin' for admin-only routes
         ▼
    Page Components
         │
         ├── ReportMissing.tsx
         │       │
         │       ├── ImageTypeSelector → sets imageType + ageInImage state
         │       ├── File input → File object in React state
         │       │
         │       └── onSubmit():
         │               │ 1. supabase.storage.upload()
         │               │ 2. supabase.from('missing_persons').insert()
         │               │ 3. aiService.processImage(File, imageType, age, ageInImage)
         │               │        └── returns { processedFile: File, modelUsed: string }
         │               │ 4. supabase.storage.upload(processedFile)
         │               │ 5. supabase.from('processed_images').insert()
         │               │ 6. fetch('/store_embedding') → embeddings indexed server-side
         │
         └── UploadFoundPerson.tsx
                 │
                 └── onFindMatches():
                         │ 1-5. Same as citizen flow (processed_found_images)
                         │ 6. aiService.runArcFaceCompare(processedFile)
                         │        └── returns ArcFaceCompareResponse
                         │ 7. Navigate to /matching-results with response in router state
```

### AI Service Layer (`aiService.ts`)

```typescript
// Type-safe dispatch — single entry point for all image processing
processImage(file, imageType, currentAge?, ageInImage?)
    │
    ├── 'blurry'  → runGFPGAN(file)
    │                   POST /gfp_restore (multipart)
    │                   Response: { status, image: base64 }
    │
    ├── 'sketch'  → runPix2Pix(file)
    │                   POST /pix_generate (multipart)
    │                   Response: { status, image: base64 }
    │
    └── 'younger' → ageDiff > 5 ? runSAM(file, currentAge) : return original
                        POST /sam_transform (JSON: image_b64, target_age)
                        Response: { result_b64: base64 }

// For matching
runArcFaceCompare(processedFile)
    POST /search_compare (multipart: photo)
    Response: { original: Match[], finetuned: Match[], candidates_searched: N }
    // Both models run in parallel server-side — single HTTP round trip
```

### Server-Side Component Map (`combined_server_nb.py`)

```python
# On startup:
gfpgan_restorer = GFPGANer(model_path=..., upscale=2)           # PyTorch
sam_model       = SAMInterface(checkpoint=...)                    # PyTorch (StyleGAN2 encoder)
pix2pix_gen     = tf.keras.models.load_model(...)                # TensorFlow
face_app        = FaceAnalysis('buffalo_l_finetuned', ...)       # InsightFace (fine-tuned ONNX)
face_app_orig   = FaceAnalysis('buffalo_l_original', ...)        # InsightFace (pretrained)

# In-memory embedding matrices (loaded from Supabase at startup):
embedding_matrix      # np.ndarray (N, 512) — fine-tuned embeddings
embedding_matrix_orig # np.ndarray (N, 512) — original embeddings
candidate_metadata    # list of {id, missing_person_id, photo_url}

# /search_compare endpoint:
# 1. Decode multipart photo → BGR numpy array
# 2. extract_face_embedding(bgr, face_app)      → 512-d vector (fine-tuned)
# 3. extract_face_embedding(bgr, face_app_orig) → 512-d vector (original)
# 4. L2 distance against embedding matrices (vectorized numpy)
# 5. argsort → top 5 indices → lookup metadata → return JSON
```

---

## 4. Deep Dive: Model Training & Data Lifecycle

### 4.1 ArcFace Fine-Tuning (`buffalo_l_finetune_v2_nb.py`)

#### Dataset Ingestion

```
ArcDataset/ (318 identities × 6 image types = 1908 images total)
    │
    ├── Identity-level discovery:
    │   regex r'face\s*\((\d+)\)' extracts face_id from filenames
    │   shared_face_ids = intersection across all 6 folders (318 IDs)
    │
    ├── Identity-level train/val split (random.seed(42), VAL_SPLIT=0.15):
    │   271 identities → train (1626 images)
    │    47 identities → val   (282 images)
    │   ALL 6 variants of face(N) move together → no data leakage
    │
    └── ImageFolder layout (symlinks):
        split_v2/train/face_N/GFPGAN_input_face (N).png
                             /GFPGAN_output_face (N).jpg
                             /...all 6 types...
        split_v2/val/face_M/...
```

#### Preprocessing & Augmentation

```python
# Training transform (applied per batch):
transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1, 1] range
])

# WeightedRandomSampler — equal identity frequency regardless of class imbalance
class_weights = 1.0 / np.maximum(class_counts, 1)
```

#### Training Loop

```
Backbone: ResNet50-IR-SE (loaded from buffalo_l w600k_r50.onnx weights via shape-matching)
Loss:     ArcFaceLoss(emb_size=512, num_classes=271, s=64.0, m=0.5)
          Adds angular margin m=0.5 to the target class logit → forces tighter clusters
Optimizer: SGD(lr=0.01, momentum=0.9, weight_decay=5e-4)
Scheduler: MultiStepLR(milestones=[50,90,125], gamma=0.1)  → LR: 0.01→0.001→0.0001→0.00001
AMP:       torch.amp.GradScaler (mixed precision on CUDA)
Grad clip: max_norm=5.0

Per epoch:
    for imgs, labels in train_loader:            # batch=32
        emb = backbone(imgs)                     # (32, 512) L2-normalised
        loss = arcface_loss(emb, labels)         # angular softmax
        scaler.scale(loss).backward()
        clip_grad_norm_(backbone.parameters(), 5.0)
        scaler.step(optimizer)

Validation (every epoch):
    Build val_emb_cache: {face_id: {folder: 512-d tensor}} for all 47 val IDs
    Same-person pairs: all C(6,2)=15 cross-type pairs per identity (fixed in v2)
    Diff-person pairs: shuffled within-folder pairs
    Metric: (TP + TN) / total at threshold=0.3  → verif_acc %
    Per-pipeline accuracy: GFPGAN(input↔output), Pix2Pix, SAM (FIX 3 addition)

Best checkpoint saved when avg_loss improves:
    torch.save(backbone.state_dict(), 'arcface_v2_best.pth')
```

#### Model Export & Versioning

```python
# ONNX export (epoch 114, loss=0.0006):
torch.onnx.export(
    backbone_export, dummy_input, ONNX_OUTPUT_PATH,
    input_names=[original_input_name],   # matches InsightFace expected name
    output_names=[embedding_output_name],
    opset_version=11,
    dynamic_axes={...batch_size...}
)
# Output node renamed to match buffalo_l's original output name
# → Drop-in replacement in ~/.insightface/models/buffalo_l_finetuned/w600k_r50.onnx
```

### 4.2 How the Backend Loads and Serves the Trained Model

```
Kaggle notebook startup sequence:

1. Install deps: flask, flask-cors, pyngrok, insightface, torch, tensorflow, supabase

2. Load models into GPU VRAM:
   - GFPGANer(model_path=GFPGANv1.4.pth, upscale=2)          ~340MB
   - SAMInterface(checkpoint=sam_ffhq_aging.pt)                ~580MB
   - tf.keras.models.load_model(pix2pix_generator.keras)       ~50MB
   - FaceAnalysis('buffalo_l_original')  — pretrained buffalo_l
   - FaceAnalysis('buffalo_l_finetuned') — w600k_r50 replaced with arcface_v2_best.onnx

3. Load precomputed embeddings from Supabase (no GPU work at startup):
   SELECT id, missing_person_id, processed_image_url,
          face_embedding_original, face_embedding_finetuned
   FROM processed_images
   WHERE processing_status = 'completed'
   → embedding_matrix      shape (N, 512) float32 — fine-tuned
   → embedding_matrix_orig shape (N, 512) float32 — original
   → candidate_metadata    list of {id, missing_person_id, photo_url}

4. Start ngrok tunnel → write URL to output cell
   User copies URL → pastes into .env as VITE_KAGGLE_SERVER_URL

Per /search_compare request:
   1. Read multipart "photo" field → PIL → BGR numpy
   2. With inference_lock (thread-safe):
         emb_ft   = face_app.get(bgr)[0].normed_embedding       # (512,)
         emb_orig = face_app_orig.get(bgr)[0].normed_embedding  # (512,)
   3. L2 distance: distances = np.sum((matrix - emb)**2, axis=1)  # vectorized
   4. top5_idx = np.argsort(distances)[:5]
   5. Return JSON {original: [...], finetuned: [...], candidates_searched: N}

Per /store_embedding request (called after each new report):
   1. Fetch processed image URL → download → BGR numpy
   2. Extract embeddings from both models
   3. UPDATE processed_images SET face_embedding_original = [...],
                                   face_embedding_finetuned = [...]
      WHERE id = processed_image_id
   4. Append to in-memory matrices → immediate search availability
```

### 4.3 Pix2Pix Training (`CUFS_Pix2Pix.ipynb`)

```
Architecture: U-Net Generator + PatchGAN Discriminator (Conditional GAN)
Input:  256×256 grayscale face sketch
Output: 256×256 RGB photorealistic face portrait
Loss:   GAN adversarial loss + L1 pixel loss (lambda=100)
Dataset: CUFS + custom sketch-portrait pairs from ArcDataset/Pix2Pix_input→output
Output: pix2pix_generator_finetuned_best.keras (saved generator only)
```

### 4.4 SAM Training

```
Architecture: pSp (pixel2style2pixel) encoder → pre-trained FFHQ StyleGAN2 decoder
Pre-training: SAM authors trained on FFHQ aging progression pairs
Fine-tuning:  ArcDataset SAM_input→SAM_output pairs (318 identities, normal→aged)
Input:  256×256 FFHQ-aligned face (dlib 68-point landmark alignment)
Output: 1024×1024 age-progressed face
Checkpoint: sam_ffhq_aging.pt
```

---

## 5. Glossary of Key Terms & Frameworks


| Term | Definition |
|------|------------|
| **ArcFace** | Angular margin loss for face recognition. Adds a margin `m` to the angle between a sample's embedding and its class centre in hyperspherical space, producing tighter intra-class clusters and larger inter-class gaps than standard softmax. |
| **ArcFace Loss (s=64, m=0.5)** | `s` = feature scale (radius of hypersphere), `m` = angular penalty in radians. Higher `s` and `m` → harder training, better discrimination. |
| **buffalo_l** | InsightFace's pre-trained model bundle: SCRFD-10GF face detector + w600k_r50.onnx recognition backbone (ResNet50-IR-SE trained on WebFace600K). |
| **ResNet50-IR-SE** | Residual Network 50 layers with Improved Residuals (IR) and Squeeze-and-Excitation (SE) attention blocks. The `SE` module re-weights channel features adaptively — standard backbone for ArcFace. |
| **L2-normalised embedding** | 512-dimensional float32 vector constrained to unit sphere. Dot product of two L2-normalised vectors equals their cosine similarity. L2 distance² = 2(1 - cosine_sim). |
| **InsightFace** | Python library providing end-to-end face analysis: detection (SCRFD), alignment (5-point), and recognition (ArcFace). Used via `FaceAnalysis` class. |
| **SCRFD** | Sample and Computation Redistribution Face Detector — InsightFace's fast face detector. `det_size=(640,640)` sets input resolution. |
| **GFPGAN** | Generative Facial Prior GAN by Tencent ARC. Uses pre-trained StyleGAN2 as a facial prior to restore blurry/degraded face images. Version 1.4 used here. |
| **SAM (Style-based Age Manipulation)** | pSp encoder + StyleGAN2 decoder architecture from Alaluf et al. (2021). Encodes a face into StyleGAN2's W+ latent space, then shifts aging-related style codes to produce age-progressed output. |
| **pSp (pixel2style2pixel)** | Encoder architecture that maps images to StyleGAN2's W+ latent space using feature-pyramid networks. Backbone of SAM. |
| **Pix2Pix** | Conditional GAN (cGAN) from Isola et al. (2017). U-Net generator with PatchGAN discriminator. Trained on paired sketch→photo examples to learn the translation. |
| **ONNX** | Open Neural Network Exchange — hardware-agnostic model serialisation format. ArcFace's fine-tuned weights exported as `.onnx` and served by InsightFace's ONNX Runtime session. |
| **ngrok** | Reverse tunnel service. The Kaggle notebook (behind Kaggle's firewall) exposes its Flask server to the internet via a public HTTPS URL that changes each session. The frontend reads this URL from `VITE_KAGGLE_SERVER_URL`. |
| **Supabase** | Open-source Firebase alternative. Provides: PostgreSQL database, Auth (JWT), Row Level Security (RLS), and file Storage. Used as the primary backend-as-a-service. |
| **RLS (Row Level Security)** | PostgreSQL feature enforced by Supabase. Policies restrict table access per authenticated user role — e.g. only admins can read `found_persons`. |
| **Supabase Auth** | JWT-based authentication layer. On sign-in, returns a `session` containing `access_token` and `refresh_token`. The `@supabase/supabase-js` client auto-attaches the JWT as `Authorization: Bearer` on all table/storage requests. |
| **AuthContext** | React Context providing `{user, profile, session, loading, signOut}` globally. Populated by `supabase.auth.onAuthStateChange()` subscriber. |
| **ProtectedRoute** | Higher-Order Component wrapping private routes. Checks `loading`, `user`, and `profile.role` before rendering children. Redirects unauthenticated users to the login page. |
| **processImage()** | Central dispatcher in `aiService.ts`. Takes `(file, imageType, currentAge?, ageInImage?)` and routes to the correct model endpoint. Returns `{processedFile, modelUsed}`. |
| **ImageFolder** | PyTorch `torchvision.datasets.ImageFolder` — reads a directory where each subdirectory is a class. Used here with symlinks so all 6 image types of `face_N` share the class label `face_N`. |
| **WeightedRandomSampler** | PyTorch sampler that draws samples with per-sample weights. Used to ensure all 271 identities appear equally frequently in each batch regardless of class size. |
| **AMP (Automatic Mixed Precision)** | PyTorch's `torch.amp.GradScaler` + `autocast`. Runs forward pass in float16 (faster, less VRAM) and backward pass in float32. Enabled on CUDA. |
| **Verification Accuracy** | Training metric: `(TP + TN) / (same_pairs + diff_pairs)` at cosine threshold 0.3. Measures cross-domain identity matching — not classification accuracy. |
| **Separation Gap** | `avg(same_person_cosine) − avg(diff_person_cosine)`. Target > 0.3. Measures how well the embedding space separates identities. |
| **Cosine Similarity** | `dot(a, b)` for L2-normalised vectors. Range [-1, 1]. 1.0 = identical direction, 0 = orthogonal, -1 = opposite. |
| **L2 Distance²** | `sum((a - b)²)` = `2(1 - cosine_sim)` for unit vectors. Range [0, 4]. ArcFace server returns this; frontend converts to 0-100 confidence: `max(0, (1 - dist/2)) × 100`. |
| **JSONB** | PostgreSQL binary JSON column. Used in `match_results.matches` to store the top-5 ArcFace result array — allows flexible querying without a separate join table. |
| **Embedding Matrix** | In-memory `np.ndarray` of shape `(N, 512)` loaded from Supabase at server startup. Enables vectorised L2 distance computation against all N candidates in one `np.sum()` call — O(N) with NumPy broadcasting. |
| **inference_lock** | `threading.Lock()` protecting `FaceAnalysis.get()` calls. Flask serves requests concurrently via threads; InsightFace's ONNX Runtime session is not thread-safe without this guard. |
| **FFHQ Alignment** | FFHQ (Flickr-Faces-HQ) canonical face alignment: dlib 68-point landmarks → affine transform to centre eyes horizontally, normalise to 1024×1024. Required by SAM's pSp encoder. |
| **Kaggle Secrets** | Kaggle's `UserSecretsClient` — injects `SUPABASE_URL`, `SUPABASE_KEY`, `NGROK_TOKEN` into the server environment without hardcoding. |
| **Service Role Key** | Supabase key that bypasses RLS entirely. Used server-side (`SUPABASE_SERVICE_KEY`) so the Kaggle server can read/write `processed_images` regardless of auth policies. |
| **Vite** | Fast ES-module-native build tool. In dev mode serves modules individually (no bundle); `vite build` produces optimised chunks. `import.meta.env.VITE_*` exposes `.env` variables to the browser. |
| **React Router v7** | Client-side routing library. All navigation is handled in-browser — the server always returns `index.html` and React renders the matched route. |
| **Tailwind CSS** | Utility-first CSS framework. Classes compose directly in JSX (`className="flex items-center gap-4"`), no separate stylesheet files needed. |
| **TailwindCSS `content` paths** | `tailwind.config.js` must include all files containing Tailwind classes or unused utilities will be purged in production builds. |
| **TypeScript Strict Mode** | All types in `supabase.ts` are explicitly defined. This surfaces mismatches between the DB schema and frontend code at compile time rather than runtime. |

---

*Document generated from live codebase inspection of `buffalo_l_finetune_v2_nb.py`, `combined_server_nb.py`, `client_api.py`, `aiService.ts`, `supabase.ts`, `AuthContext.tsx`, `supabase-structure.md`, and `project-workflow.md`.*


---

## 6. Formulas & Mathematics

All formulas below are extracted directly from the production codebase.
Source files are cited for each formula.

---

### 6.1 ArcFace Loss — Angular Margin Penalty

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → `ArcFaceLoss.forward()`

This is the core formula that drives the entire face recognition fine-tuning.

**Standard softmax** scores the target class as:

```
logit_y = s · cos(θ_y)
```

**ArcFace adds an angular margin `m` directly to the angle before computing cosine:**

```
φ(θ_y) = cos(θ_y + m)
        = cos(θ_y) · cos(m)  −  sin(θ_y) · sin(m)
```

**Numerical stability guard** — when `cos(θ_y) ≤ cos(π − m)`, i.e. the angle is so large
that adding `m` would push past π and flip the gradient, the linear approximation is used:

```
φ(θ_y) = cos(θ_y) − mm        where mm = sin(π − m) · m
```

**Final loss logits:**

```
output[i] = s · φ(θ_y)       for the target class  (one_hot = 1)
output[i] = s · cos(θ_i)     for all other classes (one_hot = 0)
```

Which compresses to:

```
output = s · [ one_hot · φ  +  (1 − one_hot) · cos ]
loss   = CrossEntropyLoss(output, labels)
```

**Exact code:**

```python
# ArcFaceLoss.__init__  (s=64.0, m=0.5)
self.cos_m = math.cos(m)              # cos(0.5) ≈  0.8776
self.sin_m = math.sin(m)              # sin(0.5) ≈  0.4794
self.th    = math.cos(math.pi - m)   # cos(π−0.5) ≈ −0.8776  ← stability threshold
self.mm    = math.sin(math.pi - m) * m               # ≈ 0.2397  ← linear fallback slope

# ArcFaceLoss.forward
cos  = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1+1e-7, 1-1e-7)
sin  = torch.sqrt(1.0 - cos**2)
phi  = torch.where(cos > self.th,
                   cos * self.cos_m - sin * self.sin_m,   # cos(θ + m)
                   cos - self.mm)                          # linear fallback
oh   = torch.zeros_like(cos).scatter_(1, labels.view(-1,1).long(), 1)
loss = nn.CrossEntropyLoss()((oh * phi + (1 - oh) * cos) * self.s, labels)
```

**Hyperparameters used:** `s = 64.0` (feature scale / hypersphere radius), `m = 0.5` radians ≈ 28.6°

**Why it matters:** The margin forces a minimum angular separation of 0.5 rad between any
identity and the nearest incorrect class boundary. This produces significantly tighter
intra-class clusters and larger inter-class gaps than vanilla softmax — essential for
cross-domain identity matching (blur ↔ sketch ↔ aged faces).

---

### 6.2 L2 Normalisation

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → `l2_norm()`, `Backbone.forward()`

Every embedding vector output by the backbone is L2-normalised before being used anywhere:

```
l2_norm(x) = x / ‖x‖₂   =   x / √(Σᵢ xᵢ²)
```

**Exact code:**

```python
def l2_norm(x, axis=1):
    return torch.div(x, torch.norm(x, 2, axis, True))

class Backbone(nn.Module):
    def forward(self, x):
        return l2_norm(self.output_layer(self.body(self.input_layer(x))))
```

Also applied to original model embeddings in evaluation:

```python
# get_embedding_orig():
out = _orig_sess.run(None, {_orig_in: img})[0][0]
return torch.from_numpy(out / (np.linalg.norm(out) + 1e-8))
```

**Why it matters:** Projects all 512-d embeddings onto a unit hypersphere (‖e‖₂ = 1).
This guarantees that the dot product of two embeddings equals their cosine similarity,
and L2 distance² is bounded to the range [0, 4].

---

### 6.3 L2 Distance² → Cosine Similarity Conversion

> Source: `KAGGLE_services/combined_server_nb.py` → `/search_compare` endpoint

The ArcFace server computes L2 squared distances for speed (vectorised NumPy), then
converts to cosine similarity using the exact mathematical identity for unit vectors:

```
‖a − b‖² = ‖a‖² + ‖b‖² − 2·aᵀb
          = 1 + 1 − 2·cos(a, b)       [since ‖a‖ = ‖b‖ = 1]
          = 2 − 2·cos(a, b)

Therefore:
    cos(a, b) = 1 − L2²(a, b) / 2
```

**Range:** L2² ∈ [0, 4] maps to cosine ∈ [1, −1].

**Exact code:**

```python
# Vectorised distance against entire embedding matrix (N candidates in one call):
distances = np.sum((matrix - query_emb) ** 2, axis=1)   # shape (N,)

# Per result:
cosine_sim = 1 - dist / 2    # range [-1, 1]
```

---

### 6.4 Confidence / Accuracy Score Formulas

Two different formulas are used in two different places. They are **not interchangeable**
and produce different values for the same underlying distance.

---

#### Formula A — Server-side accuracy (used in UI display)

> Source: `KAGGLE_services/combined_server_nb.py` → `/search_compare` endpoint

Maps cosine similarity from its natural range [-1, 1] linearly to [0, 100]:

```
accuracy = clamp(0, 100,  (cosine_sim + 1) / 2  × 100)

Substituting cosine_sim = 1 − dist/2:
accuracy = clamp(0, 100,  (2 − dist/2) / 2  × 100)
         = clamp(0, 100,  (1 − dist/4)  × 100)
```

**Behaviour:**

| L2² dist | cosine_sim | accuracy |
|----------|-----------|---------|
| 0.0      | 1.0       | 100%    |
| 0.5      | 0.75      | 87.5%   |
| 1.0      | 0.5       | 75%     |
| 2.0      | 0.0       | 50%     |
| 4.0      | −1.0      | 0%      |

**Exact code:**

```python
cosine_sim = 1 - dist / 2
accuracy   = round(max(0.0, min(100.0, (cosine_sim + 1) / 2 * 100)), 1)
```

This is the value displayed in `MatchingResults.tsx` as the match percentage.

---

#### Formula B — Frontend confidence (legacy `runArcFace()` path)

> Source: `src/lib/aiService.ts` → `runArcFace()`

Maps L2 distance directly, treating distance 2.0 as zero confidence:

```
confidence = max(0,  (1 − dist / 2))  × 100
```

**Behaviour:**

| L2² dist | confidence |
|----------|-----------|
| 0.0      | 100%      |
| 1.0      | 50%       |
| 2.0      | 0%        |
| > 2.0    | 0% (clamped) |

**Exact code:**

```typescript
const dist = r.distance ?? 2;
const confidence = Math.round(Math.max(0, (1 - dist / 2)) * 100);
```

**Key difference:** Formula A gives 50% for orthogonal vectors (cosine = 0), while
Formula B gives 0% for the same case. Formula A is used in the current production UI
via `/search_compare`. Formula B is the older single-model `/search` path.

---

### 6.5 Verification Accuracy (Training Metric)

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → training loop, every epoch

Threshold-based binary classification accuracy computed at a fixed cosine threshold of 0.3:

```
verif_acc = (TP + TN) / (|same_pairs| + |diff_pairs|)  × 100

where:
    TP = count of same-person pairs  with cosine similarity ≥ 0.3
    TN = count of diff-person pairs  with cosine similarity  < 0.3
```

**Exact code:**

```python
VERIF_THRESHOLD = 0.3

tp = sum(1 for s in same_sims_val if s >= VERIF_THRESHOLD)
tn = sum(1 for s in diff_sims_val if s <  VERIF_THRESHOLD)
val_acc = (tp + tn) / (len(same_sims_val) + len(diff_sims_val)) * 100
```

Same-person pairs are all C(6,2) = 15 cross-type combinations per identity.
Diff-person pairs are within-folder comparisons of different shuffled identities.

This metric is **not** standard classification accuracy — it is a threshold-based
verification metric that directly measures cross-domain identity matching ability.

---

### 6.6 Optimal Threshold F1 Search

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → `best_metrics()`

For post-training evaluation charts, the threshold is not fixed at 0.3 — it is swept
across the range [0.05, 0.94] in 0.01 steps to find the value that maximises F1:

```
for t in {0.05, 0.06, ..., 0.94}:
    y_pred = [1 if cosine ≥ t else 0   for each pair]
    F1(t)  = 2·TP(t) / (2·TP(t) + FP(t) + FN(t))

best_t = argmax F1(t)
```

At `best_t`, the full evaluation metrics are computed:

```
F1         = 2·TP / (2·TP + FP + FN)          harmonic mean of precision + recall

Precision  = TP / (TP + FP)                    of all predicted same-person pairs,
                                                what fraction actually are same-person

Recall     = TP / (TP + FN)                    of all true same-person pairs,
                                                what fraction were correctly identified

Accuracy   = (TP + TN) / (TP + TN + FP + FN)  overall correct predictions
```

**Exact code:**

```python
def best_metrics(same, diff):
    y_true = [1]*len(same) + [0]*len(diff)
    scores = same + diff
    if not scores:
        return 0.3, 0.0, 0.0, 0.0, 0.0, np.zeros((2,2), int)

    best_t, best_f1 = 0.3, 0.0
    for t in [i/100 for i in range(5, 95)]:
        preds = [1 if s >= t else 0 for s in scores]
        f = f1_score(y_true, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t

    y_pred = [1 if s >= best_t else 0 for s in scores]
    return (best_t,
            f1_score(y_true, y_pred, zero_division=0),
            precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred, zero_division=0),
            accuracy_score(y_true, y_pred),
            confusion_matrix(y_true, y_pred))
```

**Why F1 = 0 for SketchToPortrait and Aged (before fix):**
When `same = []` (empty list due to the pair-collection bug), `y_true` contains only
zeros. No threshold can produce TP > 0, so F1 = 0 / (0 + 0 + FN) = 0 at every `t`.

---

### 6.7 Embedding Separation Gap

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → training loop + Chart 10

Measures the margin between the average same-person similarity and the average
different-person similarity in embedding space:

```
Gap = μ(same-person cosine similarities) − μ(diff-person cosine similarities)

where μ denotes the arithmetic mean.
```

**Target:** Gap > 0.3

**Exact code (training log):**

```python
avg_same = sum(same_sims_val) / len(same_sims_val)
avg_diff = sum(diff_sims_val) / len(diff_sims_val)
gap      = avg_same - avg_diff    # logged each epoch
```

**Interpretation:**

| Gap value | Meaning |
|-----------|---------|
| > 0.5     | Excellent — strong identity separation |
| 0.3–0.5   | Good — meets production threshold |
| 0.0–0.3   | Weak — marginal discrimination |
| < 0.0     | Negative — same-person scores lower than diff-person (model fails for this type) |

Negative gaps were observed for SketchToPortrait (−0.033) and Aged (−0.068) types
before the symmetric pair-collection fix, confirming the metric was capturing a real
embedding space problem, not just an evaluation bug.

---

### 6.8 Cosine Similarity Matrix (Full N×N)

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → Chart 11

Computes pairwise cosine similarity for all val embeddings in a single matrix operation:

```
E_norm[i] = E[i] / ‖E[i]‖₂           row-wise L2 normalisation

C = E_norm · E_normᵀ                  (N×N matrix)
C[i,j] = E_norm[i] · E_norm[j]       = cosine_sim(embedding_i, embedding_j)
```

**Exact code:**

```python
E      = np.stack(all_embs)                                      # shape (N, 512)
E_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)  # unit vectors
cos_matrix = E_norm @ E_norm.T                                   # (N, N) cosine sims
```

The `1e-8` epsilon prevents division-by-zero if any embedding is the zero vector.

**Expected pattern in a well-trained model:** Diagonal blocks (all 6 types of the same
identity) appear bright green (cosine ≈ 0.6–0.99). Off-diagonal blocks (different
identities) appear cold/grey (cosine ≈ 0.0–0.1).

---

### 6.9 ArcFace Search — Vectorised L2 Distance

> Source: `KAGGLE_services/combined_server_nb.py` → `top5()` inner function

The most computationally critical formula in the production system — compares one
query embedding against all N stored embeddings in a single NumPy call:

```
distances[i] = ‖query − candidate[i]‖²
             = Σⱼ (query[j] − candidate[i][j])²     for j in 0..511
```

**Exact code:**

```python
# matrix shape: (N, 512) — all stored embeddings
# query_emb shape: (512,)  — single query
distances   = np.sum((matrix - query_emb) ** 2, axis=1)   # broadcasting → shape (N,)
top_indices = np.argsort(distances)[:5]                    # top-5 closest
```

NumPy broadcasts `query_emb` across all N rows of `matrix`, computes element-wise
squared differences, and sums along axis=1 in a single vectorised operation.
This runs in O(N) with near-zero overhead regardless of N.

---

### 6.10 Cosine Similarity (Evaluation Helper)

> Source: `Arcface/buffalo_l_finetune_v2_nb.py` → `cosine_sim()`, `cosine_sim_np()`

Two helper functions used during post-training evaluation:

**PyTorch version (fine-tuned model evaluation):**

```python
def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    # F.cosine_similarity computes: dot(a, b) / (‖a‖ · ‖b‖)
    # For L2-normalised vectors this reduces to: dot(a, b)
```

**NumPy version (original buffalo_l evaluation):**

```python
def cosine_sim_np(a, b):
    return float(np.dot(a, b))
    # Both a, b are already L2-normalised → dot product = cosine similarity
```

---

### 6.11 Summary Table

| # | Formula | Expression | Source File | Used For |
|---|---------|-----------|------------|---------|
| 1 | ArcFace angular margin | `φ = cos(θ)·cos_m − sin(θ)·sin_m` | `buffalo_l_finetune_v2_nb.py` | Training loss |
| 2 | L2 normalisation | `x / ‖x‖₂` | `buffalo_l_finetune_v2_nb.py` | Backbone output |
| 3 | L2² → cosine | `cos = 1 − L2²/2` | `combined_server_nb.py` | Distance conversion |
| 4A | Server accuracy | `(cos + 1) / 2 × 100` | `combined_server_nb.py` | UI match % display |
| 4B | Frontend confidence | `max(0, 1 − dist/2) × 100` | `aiService.ts` | Legacy match % |
| 5 | Verification accuracy | `(TP + TN) / total × 100` | `buffalo_l_finetune_v2_nb.py` | Per-epoch metric |
| 6 | Optimal threshold F1 | `argmax_t F1(t), t ∈ [0.05, 0.94]` | `buffalo_l_finetune_v2_nb.py` | Evaluation charts |
| 7 | Separation gap | `μ(same cosine) − μ(diff cosine)` | `buffalo_l_finetune_v2_nb.py` | Embedding quality |
| 8 | Cosine matrix | `C = E_norm · E_normᵀ` | `buffalo_l_finetune_v2_nb.py` | Chart 11 heatmap |
| 9 | Vectorised L2 search | `Σ(query − candidate)²` per row | `combined_server_nb.py` | Production matching |
| 10 | F1 score | `2·TP / (2·TP + FP + FN)` | `buffalo_l_finetune_v2_nb.py` | Per-type evaluation |
| 11 | Precision | `TP / (TP + FP)` | `buffalo_l_finetune_v2_nb.py` | Per-type evaluation |
| 12 | Recall | `TP / (TP + FN)` | `buffalo_l_finetune_v2_nb.py` | Per-type evaluation |

---

*Document generated from live codebase inspection of `buffalo_l_finetune_v2_nb.py`, `combined_server_nb.py`, `client_api.py`, `aiService.ts`, `supabase.ts`, `AuthContext.tsx`, `supabase-structure.md`, and `project-workflow.md`.*
