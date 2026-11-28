/**
 * aiService.ts
 * Central service for calling the three AI model APIs and ArcFace.
 * All model servers run on Kaggle via ngrok URLs configured in .env
 */

// ── Single ngrok URL for the combined Kaggle server ──────────────────────────
// Update VITE_KAGGLE_SERVER_URL in .env each time you restart the Kaggle notebook
const SERVER_URL  = (import.meta.env.VITE_KAGGLE_SERVER_URL || '').replace(/\/$/, '');

// Keep individual vars pointing to same server for backward compat
const GFPGAN_URL  = SERVER_URL;
const SAM_URL     = SERVER_URL;
const PIX2PIX_URL = SERVER_URL;
const ARCFACE_URL = SERVER_URL;

// ── Types ─────────────────────────────────────────────────────────────────────

export type ImageType = 'blurry' | 'younger' | 'sketch';

export interface ArcFaceMatch {
  missing_person_id: string;
  processed_image_id: string;
  confidence: number;
}

export interface ArcFaceCompareResult {
  id: string;
  missing_person_id: string;
  distance: number | null;
  accuracy: number;   // 0-100, already computed server-side
  photo_url: string;
}

export interface ArcFaceCompareResponse {
  original:  ArcFaceCompareResult[];
  finetuned: ArcFaceCompareResult[];
  candidates_searched: number;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/**
 * Fetch an image URL and convert it to a File object.
 */
async function urlToFile(url: string, filename = 'image.jpg'): Promise<File> {
  const response = await fetch(url);
  const blob = await response.blob();
  return new File([blob], filename, { type: blob.type || 'image/jpeg' });
}

/**
 * Convert a File or Blob to base64 string.
 */
function fileToBase64(file: File | Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = reader.result as string;
      // Strip the data URL prefix (e.g. "data:image/jpeg;base64,")
      resolve(result.split(',')[1]);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

/**
 * Convert base64 string back to a File.
 */
function base64ToFile(b64: string, filename = 'processed.jpg'): File {
  const byteString = atob(b64);
  const ab = new ArrayBuffer(byteString.length);
  const ia = new Uint8Array(ab);
  for (let i = 0; i < byteString.length; i++) ia[i] = byteString.charCodeAt(i);
  return new File([ab], filename, { type: 'image/jpeg' });
}

// ── GFPGAN ────────────────────────────────────────────────────────────────────

/**
 * Enhance a blurry/CCTV image using GFPGAN.
 * POST {file: multipart} → {status: "ok", image: base64}
 */
export async function runGFPGAN(imageFile: File, weight = 0.0): Promise<File> {
  if (!GFPGAN_URL) throw new Error('GFPGAN API URL not configured (VITE_GFPGAN_API_URL)');

  const formData = new FormData();
  formData.append('file', imageFile, imageFile.name);
  formData.append('weight', String(weight));

  const response = await fetch(`${GFPGAN_URL.replace(/\/$/, '')}/gfp_restore`, {
    method: 'POST',
    headers: { 'ngrok-skip-browser-warning': '1' },
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`GFPGAN error ${response.status}: ${text}`);
  }

  const data = await response.json();
  if (data.status !== 'ok') throw new Error(`GFPGAN API error: ${data.error || 'unknown'}`);

  return base64ToFile(data.image, 'gfpgan_processed.jpg');
}

// ── SAM ───────────────────────────────────────────────────────────────────────

/**
 * Age-progress a face image using SAM.
 * POST {image_b64, target_age, resize} → {result_b64}
 */
export async function runSAM(imageFile: File, targetAge: number): Promise<File> {
  if (!SAM_URL) throw new Error('SAM API URL not configured (VITE_SAM_API_URL)');

  const image_b64 = await fileToBase64(imageFile);

  const response = await fetch(`${SAM_URL.replace(/\/$/, '')}/sam_transform`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'ngrok-skip-browser-warning': '1' },
    body: JSON.stringify({ image_b64, target_age: targetAge, resize: false }),
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`SAM error ${response.status}: ${text}`);
  }

  const data = await response.json();
  if (data.error) throw new Error(`SAM API error: ${data.error}`);

  return base64ToFile(data.result_b64, 'sam_processed.jpg');
}

// ── Pix2Pix ───────────────────────────────────────────────────────────────────

/**
 * Convert a sketch to a realistic face using Pix2Pix.
 * POST {file: multipart} → {status: "ok", image: base64}
 */
export async function runPix2Pix(imageFile: File): Promise<File> {
  if (!PIX2PIX_URL) throw new Error('Pix2Pix API URL not configured (VITE_PIX2PIX_API_URL)');

  const formData = new FormData();
  formData.append('file', imageFile, imageFile.name);

  const response = await fetch(`${PIX2PIX_URL.replace(/\/$/, '')}/pix_generate`, {
    method: 'POST',
    headers: { 'ngrok-skip-browser-warning': '1' },
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Pix2Pix error ${response.status}: ${text}`);
  }

  const data = await response.json();
  if (data.status !== 'ok') throw new Error(`Pix2Pix API error: ${data.error || 'unknown'}`);

  return base64ToFile(data.image, 'pix2pix_processed.jpg');
}

// ── ArcFace ───────────────────────────────────────────────────────────────────

/**
 * Match a found person's processed image against the pre-indexed missing persons DB.
 *
 * Uses WanderingAI + HRNetV2 via POST /search with multipart "photo" field.
 * The server pre-indexes all processed_images from Supabase on startup,
 * so we only send the query image — no candidate list needed.
 *
 * Response: { results: [{id, missing_person_id, distance, photo_url}] }
 * Distance is L2 squared — lower = better match.
 * Converted to 0-100 confidence for display (distance 0 → 100%, distance 4+ → 0%).
 */
export async function runArcFace(
  queryImageFile: File,
  candidates: { missing_person_id: string; processed_image_id: string; image_url: string }[]
): Promise<ArcFaceMatch[]> {
  if (!ARCFACE_URL) throw new Error('ArcFace API URL not configured (VITE_KAGGLE_SERVER_URL)');

  const formData = new FormData();
  formData.append('photo', queryImageFile, queryImageFile.name);

  const response = await fetch(`${ARCFACE_URL.replace(/\/$/, '')}/search`, {
    method: 'POST',
    headers: { 'ngrok-skip-browser-warning': '1' },
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`ArcFace error ${response.status}: ${text}`);
  }

  const data = await response.json();
  if (data.error) throw new Error(`ArcFace API error: ${data.error}`);

  // Convert L2 distance → 0-100 confidence score
  // distance 0.0 = perfect match (100%), distance 4.0+ = no match (0%)
  return (data.results || []).map((r: {
    id: string;
    missing_person_id: string;
    distance: number | null;
    photo_url: string;
  }) => {
    const dist = r.distance ?? 2;
    const confidence = Math.round(Math.max(0, (1 - dist / 2)) * 100);
    const candidate = candidates.find(c => c.missing_person_id === r.missing_person_id);
    return {
      missing_person_id:  r.missing_person_id,
      processed_image_id: candidate?.processed_image_id ?? r.id,
      confidence,
    } as ArcFaceMatch;
  });
}

/**
 * Run both original buffalo_l and fine-tuned ArcFace models against the DB
 * and return top-5 results for each, with accuracy % already computed server-side.
 */
export async function runArcFaceCompare(
  queryImageFile: File
): Promise<ArcFaceCompareResponse> {
  if (!ARCFACE_URL) throw new Error('ArcFace API URL not configured (VITE_KAGGLE_SERVER_URL)');

  const formData = new FormData();
  formData.append('photo', queryImageFile, queryImageFile.name);

  let response: Response;
  try {
    response = await fetch(`${ARCFACE_URL.replace(/\/$/, '')}/search_compare`, {
      method: 'POST',
      headers: { 'ngrok-skip-browser-warning': '1' },
      body: formData,
    });
  } catch (networkErr) {
    throw new Error(
      `Network error reaching Kaggle server at ${ARCFACE_URL} — is the notebook running? (${networkErr})`
    );
  }

  if (!response.ok) {
    const text = await response.text().catch(() => '(no body)');
    throw new Error(`/search_compare HTTP ${response.status}: ${text}`);
  }

  const data = await response.json();
  if (data.error) throw new Error(`/search_compare server error: ${data.error}`);

  return data as ArcFaceCompareResponse;
}

// ── Main dispatcher ───────────────────────────────────────────────────────────

/**
 * Process an image through the correct AI model based on image type.
 *
 * For 'younger': only runs SAM if ageDiff > 5 years, otherwise returns original.
 * For 'blurry':  runs GFPGAN.
 * For 'sketch':  runs Pix2Pix.
 *
 * @param imageFile     The original image file
 * @param imageType     'blurry' | 'younger' | 'sketch'
 * @param currentAge    Current age of the person (used for SAM)
 * @param ageInImage    Age of person in the photo (used for SAM)
 * @returns             Processed image File (or original if no processing needed)
 */
export async function processImage(
  imageFile: File,
  imageType: ImageType,
  currentAge?: number,
  ageInImage?: number
): Promise<{ processedFile: File; modelUsed: 'gfpgan' | 'sam' | 'pix2pix' | 'none' }> {
  switch (imageType) {
    case 'blurry':
      return { processedFile: await runGFPGAN(imageFile), modelUsed: 'gfpgan' };

    case 'sketch':
      return { processedFile: await runPix2Pix(imageFile), modelUsed: 'pix2pix' };

    case 'younger': {
      const ageDiff = (currentAge ?? 0) - (ageInImage ?? 0);
      if (ageDiff > 5 && currentAge) {
        return { processedFile: await runSAM(imageFile, currentAge), modelUsed: 'sam' };
      }
      // Age difference ≤ 5 years — use original image directly
      return { processedFile: imageFile, modelUsed: 'none' };
    }

    default:
      return { processedFile: imageFile, modelUsed: 'none' };
  }
}
