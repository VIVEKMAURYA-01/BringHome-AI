/*
  # BringHome AI — Full Schema Rebuild
  
  This migration:
  1. Drops ALL existing data and tables (clean slate)
  2. Recreates all tables per the final spec in supabase-structure.md
  3. Creates new tables: processed_images, processed_found_images, match_results
  4. Adds phone_no and image_type to missing_persons
  5. Sets up all RLS policies, indexes, and triggers
*/

-- ============================================================
-- STEP 1: DROP EVERYTHING (clean slate)
-- ============================================================

-- Drop triggers first
DROP TRIGGER IF EXISTS update_profiles_updated_at ON profiles;
DROP TRIGGER IF EXISTS update_missing_persons_updated_at ON missing_persons;

-- Drop tables in reverse dependency order
DROP TABLE IF EXISTS match_results CASCADE;
DROP TABLE IF EXISTS processed_found_images CASCADE;
DROP TABLE IF EXISTS processed_images CASCADE;
DROP TABLE IF EXISTS found_persons CASCADE;
DROP TABLE IF EXISTS missing_persons CASCADE;
DROP TABLE IF EXISTS profiles CASCADE;

-- Drop function
DROP FUNCTION IF EXISTS update_updated_at_column();

-- ============================================================
-- STEP 2: RECREATE ALL TABLES
-- ============================================================

-- ── profiles ─────────────────────────────────────────────────
CREATE TABLE profiles (
  id         uuid        PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  email      text        NOT NULL,
  full_name  text,
  role       text        NOT NULL CHECK (role IN ('user', 'admin')),
  created_at timestamptz DEFAULT now(),
  updated_at timestamptz DEFAULT now()
);

-- ── missing_persons ───────────────────────────────────────────
CREATE TABLE missing_persons (
  id             uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
  reporter_id    uuid        REFERENCES profiles(id) ON DELETE SET NULL,
  full_name      text        NOT NULL,
  address        text        NOT NULL,
  aadhaar_number text        NOT NULL,
  phone_no       text,
  gender         text        NOT NULL CHECK (gender IN ('male', 'female', 'other')),
  age            integer     NOT NULL CHECK (age > 0 AND age < 150),
  image_url      text        NOT NULL,
  image_type     text        NOT NULL CHECK (image_type IN ('sketch', 'younger', 'blurry')),
  age_in_image   integer     CHECK (age_in_image > 0 AND age_in_image < 150),
  image_year     integer     NOT NULL CHECK (image_year >= 1900 AND image_year <= 2100),
  missing_from   text        NOT NULL,
  status         text        DEFAULT 'active' CHECK (status IN ('active', 'found', 'closed')),
  created_at     timestamptz DEFAULT now(),
  updated_at     timestamptz DEFAULT now()
);

-- ── processed_images ─────────────────────────────────────────
-- One processed image per missing person report (1:1)
CREATE TABLE processed_images (
  id                   uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
  missing_person_id    uuid        NOT NULL UNIQUE REFERENCES missing_persons(id) ON DELETE CASCADE,
  original_image_url   text        NOT NULL,
  processed_image_url  text,
  model_used           text        NOT NULL CHECK (model_used IN ('gfpgan', 'sam', 'pix2pix')),
  processing_status    text        NOT NULL DEFAULT 'pending'
                                   CHECK (processing_status IN ('pending', 'processing', 'completed', 'failed')),
  error_message        text,
  created_at           timestamptz DEFAULT now()
);

-- ── found_persons ─────────────────────────────────────────────
CREATE TABLE found_persons (
  id                uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
  admin_id          uuid        REFERENCES profiles(id) ON DELETE SET NULL,
  image_url         text        NOT NULL,
  image_type        text        CHECK (image_type IN ('sketch', 'younger', 'blurry')),
  images            jsonb       DEFAULT '[]'::jsonb,
  matched_person_id uuid        REFERENCES missing_persons(id) ON DELETE SET NULL,
  match_confidence  numeric     CHECK (match_confidence >= 0 AND match_confidence <= 100),
  created_at        timestamptz DEFAULT now()
);

-- ── processed_found_images ────────────────────────────────────
-- Multiple processed images per found person (1:many)
CREATE TABLE processed_found_images (
  id                   uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
  found_person_id      uuid        NOT NULL REFERENCES found_persons(id) ON DELETE CASCADE,
  original_image_url   text        NOT NULL,
  processed_image_url  text,
  model_used           text        NOT NULL CHECK (model_used IN ('gfpgan', 'sam', 'pix2pix')),
  processing_status    text        NOT NULL DEFAULT 'pending'
                                   CHECK (processing_status IN ('pending', 'processing', 'completed', 'failed')),
  error_message        text,
  created_at           timestamptz DEFAULT now()
);

-- ── match_results ─────────────────────────────────────────────
-- ArcFace matching results audit log
CREATE TABLE match_results (
  id                       uuid        PRIMARY KEY DEFAULT gen_random_uuid(),
  found_person_id          uuid        NOT NULL REFERENCES found_persons(id) ON DELETE CASCADE,
  processed_found_image_id uuid        NOT NULL REFERENCES processed_found_images(id) ON DELETE CASCADE,
  matches                  jsonb       NOT NULL DEFAULT '[]'::jsonb,
  created_at               timestamptz DEFAULT now()
);

-- ============================================================
-- STEP 3: ENABLE ROW LEVEL SECURITY
-- ============================================================

ALTER TABLE profiles              ENABLE ROW LEVEL SECURITY;
ALTER TABLE missing_persons       ENABLE ROW LEVEL SECURITY;
ALTER TABLE processed_images      ENABLE ROW LEVEL SECURITY;
ALTER TABLE found_persons         ENABLE ROW LEVEL SECURITY;
ALTER TABLE processed_found_images ENABLE ROW LEVEL SECURITY;
ALTER TABLE match_results         ENABLE ROW LEVEL SECURITY;

-- ============================================================
-- STEP 4: RLS POLICIES
-- ============================================================

-- ── profiles ─────────────────────────────────────────────────
CREATE POLICY "profiles_select_own"
  ON profiles FOR SELECT TO authenticated
  USING (auth.uid() = id);

CREATE POLICY "profiles_insert_own"
  ON profiles FOR INSERT TO authenticated
  WITH CHECK (auth.uid() = id);

CREATE POLICY "profiles_update_own"
  ON profiles FOR UPDATE TO authenticated
  USING (auth.uid() = id)
  WITH CHECK (auth.uid() = id);

-- ── missing_persons ───────────────────────────────────────────
CREATE POLICY "missing_persons_select_all"
  ON missing_persons FOR SELECT TO authenticated
  USING (true);

CREATE POLICY "missing_persons_insert_own"
  ON missing_persons FOR INSERT TO authenticated
  WITH CHECK (auth.uid() = reporter_id);

CREATE POLICY "missing_persons_update_own"
  ON missing_persons FOR UPDATE TO authenticated
  USING (auth.uid() = reporter_id)
  WITH CHECK (auth.uid() = reporter_id);

CREATE POLICY "missing_persons_update_admin"
  ON missing_persons FOR UPDATE TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

-- ── processed_images ─────────────────────────────────────────
CREATE POLICY "processed_images_select_all"
  ON processed_images FOR SELECT TO authenticated
  USING (true);

CREATE POLICY "processed_images_insert_service"
  ON processed_images FOR INSERT TO authenticated
  WITH CHECK (true);

CREATE POLICY "processed_images_update_service"
  ON processed_images FOR UPDATE TO authenticated
  USING (true)
  WITH CHECK (true);

-- ── found_persons ─────────────────────────────────────────────
CREATE POLICY "found_persons_select_admin"
  ON found_persons FOR SELECT TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

CREATE POLICY "found_persons_insert_admin"
  ON found_persons FOR INSERT TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

CREATE POLICY "found_persons_update_admin"
  ON found_persons FOR UPDATE TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

-- ── processed_found_images ────────────────────────────────────
CREATE POLICY "processed_found_images_select_admin"
  ON processed_found_images FOR SELECT TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

CREATE POLICY "processed_found_images_insert_admin"
  ON processed_found_images FOR INSERT TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

CREATE POLICY "processed_found_images_update_admin"
  ON processed_found_images FOR UPDATE TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

-- ── match_results ─────────────────────────────────────────────
CREATE POLICY "match_results_select_admin"
  ON match_results FOR SELECT TO authenticated
  USING (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

CREATE POLICY "match_results_insert_admin"
  ON match_results FOR INSERT TO authenticated
  WITH CHECK (
    EXISTS (
      SELECT 1 FROM profiles
      WHERE profiles.id = auth.uid() AND profiles.role = 'admin'
    )
  );

-- ============================================================
-- STEP 5: INDEXES
-- ============================================================

CREATE INDEX idx_profiles_email                      ON profiles(email);
CREATE INDEX idx_profiles_role                       ON profiles(role);

CREATE INDEX idx_missing_persons_status              ON missing_persons(status);
CREATE INDEX idx_missing_persons_reporter            ON missing_persons(reporter_id);
CREATE INDEX idx_missing_persons_image_type          ON missing_persons(image_type);

CREATE INDEX idx_processed_images_missing_person     ON processed_images(missing_person_id);
CREATE INDEX idx_processed_images_status             ON processed_images(processing_status);
CREATE INDEX idx_processed_images_model              ON processed_images(model_used);

CREATE INDEX idx_found_persons_admin                 ON found_persons(admin_id);
CREATE INDEX idx_found_persons_matched               ON found_persons(matched_person_id);

CREATE INDEX idx_processed_found_images_found_person ON processed_found_images(found_person_id);
CREATE INDEX idx_processed_found_images_status       ON processed_found_images(processing_status);

CREATE INDEX idx_match_results_found_person          ON match_results(found_person_id);
CREATE INDEX idx_match_results_processed_found_image ON match_results(processed_found_image_id);

-- ============================================================
-- STEP 6: updated_at TRIGGER
-- ============================================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER update_profiles_updated_at
  BEFORE UPDATE ON profiles
  FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_missing_persons_updated_at
  BEFORE UPDATE ON missing_persons
  FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();
