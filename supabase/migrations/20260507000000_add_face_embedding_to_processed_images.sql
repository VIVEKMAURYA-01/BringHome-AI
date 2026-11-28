-- Migration: Add face_embedding column to processed_images
-- This stores the precomputed 512-d ArcFace embedding so /search
-- reads from DB instead of recomputing at server startup.
-- Server restart / downtime has zero impact on matching.

-- Add face_embedding as a float array (512 values for IR-SE50 / buffalo_l)
ALTER TABLE processed_images
  ADD COLUMN IF NOT EXISTS face_embedding float[] DEFAULT NULL;

-- Index for quickly finding rows that have embeddings computed
CREATE INDEX IF NOT EXISTS idx_processed_images_has_embedding
  ON processed_images (id)
  WHERE face_embedding IS NOT NULL;

-- Comment for clarity
COMMENT ON COLUMN processed_images.face_embedding IS
  '512-d L2-normalised ArcFace embedding. NULL until compute_embedding is called after processing.';
