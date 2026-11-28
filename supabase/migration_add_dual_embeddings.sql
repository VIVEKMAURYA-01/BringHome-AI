-- Migration: replace single face_embedding column with two separate columns
-- Run this in Supabase SQL Editor before restarting the Kaggle notebook.

-- Add the two new embedding columns
ALTER TABLE processed_images
  ADD COLUMN IF NOT EXISTS face_embedding_original  float[] DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS face_embedding_finetuned float[] DEFAULT NULL;

-- If you had data in the old face_embedding column, copy it to finetuned
-- (it was computed by the finetuned model previously)
UPDATE processed_images
SET face_embedding_finetuned = face_embedding
WHERE face_embedding IS NOT NULL
  AND face_embedding_finetuned IS NULL;

-- Optional: drop the old column once you've verified the migration
-- ALTER TABLE processed_images DROP COLUMN IF EXISTS face_embedding;
