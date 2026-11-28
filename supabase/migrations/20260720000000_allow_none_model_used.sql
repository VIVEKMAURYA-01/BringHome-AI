-- Migration: allow 'none' as a valid model_used value
-- Needed for the "Do Nothing" option on the admin upload page,
-- where the original image is used directly without any AI processing.

ALTER TABLE processed_images
  DROP CONSTRAINT IF EXISTS processed_images_model_used_check;

ALTER TABLE processed_images
  ADD CONSTRAINT processed_images_model_used_check
  CHECK (model_used IN ('gfpgan', 'sam', 'pix2pix', 'none'));

ALTER TABLE processed_found_images
  DROP CONSTRAINT IF EXISTS processed_found_images_model_used_check;

ALTER TABLE processed_found_images
  ADD CONSTRAINT processed_found_images_model_used_check
  CHECK (model_used IN ('gfpgan', 'sam', 'pix2pix', 'none'));
