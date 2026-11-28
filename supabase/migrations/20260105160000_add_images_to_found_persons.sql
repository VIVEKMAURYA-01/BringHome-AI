-- Add image_type and images columns to found_persons
ALTER TABLE found_persons
  ADD COLUMN IF NOT EXISTS image_type text;

ALTER TABLE found_persons
  ADD COLUMN IF NOT EXISTS images jsonb DEFAULT '[]'::jsonb;