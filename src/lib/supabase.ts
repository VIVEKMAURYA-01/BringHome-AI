import { createClient } from '@supabase/supabase-js';

const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
const supabaseAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

if (!supabaseUrl || !supabaseAnonKey) {
  throw new Error('Missing Supabase environment variables');
}

export const supabase = createClient(supabaseUrl, supabaseAnonKey);

// ── profiles ──────────────────────────────────────────────────────────────────
export type Profile = {
  id: string;
  email: string;
  full_name: string | null;
  role: 'user' | 'admin';
  created_at: string;
  updated_at: string;
};

// ── missing_persons ───────────────────────────────────────────────────────────
export type MissingPerson = {
  id: string;
  reporter_id: string;
  full_name: string;
  address: string;
  aadhaar_number: string;
  phone_no: string | null;
  gender: 'male' | 'female' | 'other';
  age: number;
  image_url: string;
  image_type: 'sketch' | 'younger' | 'blurry';
  age_in_image: number | null;   // only set when image_type === 'younger'
  image_year: number;
  missing_from: string;
  status: 'active' | 'found' | 'closed';
  created_at: string;
  updated_at: string;
};

// ── processed_images ──────────────────────────────────────────────────────────
// One processed image per missing person report (1:1)
export type ProcessedImage = {
  id: string;
  missing_person_id: string;
  original_image_url: string;
  processed_image_url: string | null;   // null while pending/processing
  model_used: 'gfpgan' | 'sam' | 'pix2pix';
  processing_status: 'pending' | 'processing' | 'completed' | 'failed';
  error_message: string | null;
  created_at: string;
};

// ── found_persons ─────────────────────────────────────────────────────────────
export type FoundPerson = {
  id: string;
  admin_id: string;
  image_url: string;
  image_type: 'sketch' | 'younger' | 'blurry' | null;
  images: { url: string; type: string }[];
  matched_person_id: string | null;
  match_confidence: number | null;
  created_at: string;
};

// ── processed_found_images ────────────────────────────────────────────────────
// Multiple processed images per found person (1:many)
export type ProcessedFoundImage = {
  id: string;
  found_person_id: string;
  original_image_url: string;
  processed_image_url: string | null;   // null while pending/processing
  model_used: 'gfpgan' | 'sam' | 'pix2pix';
  processing_status: 'pending' | 'processing' | 'completed' | 'failed';
  error_message: string | null;
  created_at: string;
};

// ── match_results ─────────────────────────────────────────────────────────────
// ArcFace matching results — top 5 matches per found person image
export type MatchResult = {
  id: string;
  found_person_id: string;
  processed_found_image_id: string;
  matches: {
    missing_person_id: string;
    processed_image_id: string;
    confidence: number;
  }[];
  created_at: string;
};
