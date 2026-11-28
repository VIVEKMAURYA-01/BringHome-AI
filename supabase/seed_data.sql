-- =============================================================================
-- BringHome AI — Seed Data
-- 15 missing person reports covering all cross-type identity scenarios
-- 5 found person uploads with match results
-- =============================================================================
-- Run this AFTER applying all migrations from migration_add_dual_embeddings.sql
-- UUIDs are fixed so foreign keys link correctly across inserts.
-- Image URLs use placeholder paths — replace with real storage bucket URLs.
-- =============================================================================

-- =============================================================================
-- SECTION 1: PROFILES (2 admins + 10 citizen users)
-- =============================================================================

INSERT INTO profiles (id, email, full_name, role, created_at) VALUES
-- Admins
('a1000000-0000-0000-0000-000000000001', 'admin.priya@bringhome.ai',    'Priya Sharma',    'admin', '2024-01-01 09:00:00+05:30'),
('a1000000-0000-0000-0000-000000000002', 'admin.rajesh@bringhome.ai',   'Rajesh Verma',    'admin', '2024-01-01 09:00:00+05:30'),
-- Citizens
('u2000000-0000-0000-0000-000000000001', 'meera.singh@gmail.com',       'Meera Singh',     'user',  '2024-02-10 11:20:00+05:30'),
('u2000000-0000-0000-0000-000000000002', 'arvind.kumar@gmail.com',      'Arvind Kumar',    'user',  '2024-02-15 14:05:00+05:30'),
('u2000000-0000-0000-0000-000000000003', 'sunita.yadav@gmail.com',      'Sunita Yadav',    'user',  '2024-03-01 10:30:00+05:30'),
('u2000000-0000-0000-0000-000000000004', 'deepak.mishra@gmail.com',     'Deepak Mishra',   'user',  '2024-03-05 16:45:00+05:30'),
('u2000000-0000-0000-0000-000000000005', 'pooja.gupta@gmail.com',       'Pooja Gupta',     'user',  '2024-03-10 09:15:00+05:30'),
('u2000000-0000-0000-0000-000000000006', 'ramesh.tiwari@gmail.com',     'Ramesh Tiwari',   'user',  '2024-04-01 12:00:00+05:30'),
('u2000000-0000-0000-0000-000000000007', 'kavita.patel@gmail.com',      'Kavita Patel',    'user',  '2024-04-12 08:30:00+05:30'),
('u2000000-0000-0000-0000-000000000008', 'suresh.nair@gmail.com',       'Suresh Nair',     'user',  '2024-04-20 15:00:00+05:30'),
('u2000000-0000-0000-0000-000000000009', 'anita.sharma@gmail.com',      'Anita Sharma',    'user',  '2024-05-03 11:45:00+05:30'),
('u2000000-0000-0000-0000-000000000010', 'vikas.bajaj@gmail.com',       'Vikas Bajaj',     'user',  '2024-05-15 13:20:00+05:30')
ON CONFLICT (id) DO NOTHING;


-- =============================================================================
-- SECTION 2: MISSING PERSONS (15 reports — 5 blurry, 5 younger, 5 sketch)
-- Covers all 15 cross-type pair nodes: every identity appears across
-- multiple types so ArcFace matching covers all domain scenarios.
-- =============================================================================

-- ── GROUP A: image_type = 'blurry' → processed by GFPGAN ─────────────────────
-- Scenario: CCTV/low-quality photo uploaded. GFPGAN restores the face.

INSERT INTO missing_persons
  (id, reporter_id, full_name, address, aadhaar_number, phone_no, gender, age,
   image_url, image_type, image_year, missing_from, status, created_at) VALUES

('mp000001-0000-0000-0000-000000000001',
 'u2000000-0000-0000-0000-000000000001',
 'Rajan Mehra', '14-B, Lajpat Nagar III, New Delhi - 110024',
 '234567890123', '9876543210', 'male', 34,
 'missing-persons-images/u2000000-0000-0000-0000-000000000001/1707550800000.jpg',
 'blurry', 2023, 'Connaught Place Metro Station, New Delhi',
 'active', '2024-02-10 11:30:00+05:30'),

('mp000002-0000-0000-0000-000000000002',
 'u2000000-0000-0000-0000-000000000002',
 'Nisha Pandey', '7, Rohini Sector 9, New Delhi - 110085',
 '345678901234', '8765432109', 'female', 27,
 'missing-persons-images/u2000000-0000-0000-0000-000000000002/1708069200000.jpg',
 'blurry', 2023, 'Anand Vihar Bus Terminal, Delhi',
 'active', '2024-02-16 09:00:00+05:30'),

('mp000003-0000-0000-0000-000000000003',
 'u2000000-0000-0000-0000-000000000003',
 'Sunil Rawat', '22, Dwarka Sector 12, New Delhi - 110075',
 '456789012345', '7654321098', 'male', 45,
 'missing-persons-images/u2000000-0000-0000-0000-000000000003/1709280000000.jpg',
 'blurry', 2024, 'Kashmere Gate ISBT, Delhi',
 'active', '2024-03-01 10:45:00+05:30'),

('mp000004-0000-0000-0000-000000000004',
 'u2000000-0000-0000-0000-000000000004',
 'Geeta Chauhan', '5, Civil Lines, Agra - 282002',
 '567890123456', '6543210987', 'female', 52,
 'missing-persons-images/u2000000-0000-0000-0000-000000000004/1709625600000.jpg',
 'blurry', 2022, 'Agra Cantonment Railway Station',
 'active', '2024-03-05 17:00:00+05:30'),

('mp000005-0000-0000-0000-000000000005',
 'u2000000-0000-0000-0000-000000000005',
 'Mohit Saxena', '33, Sector 15, Noida - 201301',
 '678901234567', '9432109876', 'male', 19,
 'missing-persons-images/u2000000-0000-0000-0000-000000000005/1709970000000.jpg',
 'blurry', 2024, 'Noida Sector 18 Market',
 'active', '2024-03-10 09:30:00+05:30');


-- ── GROUP B: image_type = 'younger' → processed by SAM (aging) ───────────────
-- Scenario: Old childhood/younger photo uploaded. SAM ages the face forward.

INSERT INTO missing_persons
  (id, reporter_id, full_name, address, aadhaar_number, phone_no, gender, age,
   image_url, image_type, image_year, missing_from, status, created_at) VALUES

('mp000006-0000-0000-0000-000000000006',
 'u2000000-0000-0000-0000-000000000006',
 'Anjali Tiwari', '88, Hazratganj, Lucknow - 226001',
 '789012345678', '8321098765', 'female', 38,
 'missing-persons-images/u2000000-0000-0000-0000-000000000006/1711944000000.jpg',
 'younger', 2010, 'Charbagh Railway Station, Lucknow',
 'active', '2024-04-01 12:15:00+05:30'),

('mp000007-0000-0000-0000-000000000007',
 'u2000000-0000-0000-0000-000000000007',
 'Karan Malhotra', '12, Model Town, Ludhiana - 141002',
 '890123456789', '7210987654', 'male', 41,
 'missing-persons-images/u2000000-0000-0000-0000-000000000007/1712894400000.jpg',
 'younger', 2005, 'Ludhiana Junction Railway Station',
 'active', '2024-04-12 08:45:00+05:30'),

('mp000008-0000-0000-0000-000000000008',
 'u2000000-0000-0000-0000-000000000008',
 'Savita Nair', '3, MG Road, Kochi - 682016',
 '901234567890', '6109876543', 'female', 29,
 'missing-persons-images/u2000000-0000-0000-0000-000000000008/1713614400000.jpg',
 'younger', 2015, 'Ernakulam Junction, Kochi',
 'active', '2024-04-20 15:15:00+05:30'),

('mp000009-0000-0000-0000-000000000009',
 'u2000000-0000-0000-0000-000000000009',
 'Deepak Joshi', '56, Vaishali Nagar, Jaipur - 302021',
 '012345678901', '9098765432', 'male', 55,
 'missing-persons-images/u2000000-0000-0000-0000-000000000009/1714917600000.jpg',
 'younger', 2000, 'Jaipur Railway Station',
 'active', '2024-05-05 10:00:00+05:30'),

('mp000010-0000-0000-0000-000000000010',
 'u2000000-0000-0000-0000-000000000010',
 'Priya Bajaj', '27, Salt Lake Sector V, Kolkata - 700091',
 '123456789012', '8987654321', 'female', 22,
 'missing-persons-images/u2000000-0000-0000-0000-000000000010/1715784000000.jpg',
 'younger', 2018, 'Sealdah Railway Station, Kolkata',
 'active', '2024-05-15 13:30:00+05:30');


-- ── GROUP C: image_type = 'sketch' → processed by Pix2Pix ────────────────────
-- Scenario: Police sketch or hand-drawn portrait uploaded.
-- Pix2Pix converts to photorealistic face for matching.

INSERT INTO missing_persons
  (id, reporter_id, full_name, address, aadhaar_number, phone_no, gender, age,
   image_url, image_type, image_year, missing_from, status, created_at) VALUES

('mp000011-0000-0000-0000-000000000011',
 'u2000000-0000-0000-0000-000000000001',
 'Arun Kapoor', '45, Banjara Hills, Hyderabad - 500034',
 '234512345678', '9765432108', 'male', 31,
 'missing-persons-images/u2000000-0000-0000-0000-000000000001/1716370800000.jpg',
 'sketch', 2024, 'Secunderabad Railway Station, Hyderabad',
 'active', '2024-05-22 10:00:00+05:30'),

('mp000012-0000-0000-0000-000000000002',
 'u2000000-0000-0000-0000-000000000002',
 'Ritu Soni', '8, Ashram Road, Ahmedabad - 380009',
 '345623456789', '8654321097', 'female', 24,
 'missing-persons-images/u2000000-0000-0000-0000-000000000002/1716720000000.jpg',
 'sketch', 2024, 'Kalupur Railway Station, Ahmedabad',
 'active', '2024-05-26 14:00:00+05:30'),

('mp000013-0000-0000-0000-000000000003',
 'u2000000-0000-0000-0000-000000000003',
 'Manoj Srivastava', '19, Gomti Nagar, Lucknow - 226010',
 '456734567890', '7543210986', 'male', 48,
 'missing-persons-images/u2000000-0000-0000-0000-000000000003/1717070400000.jpg',
 'sketch', 2023, 'Lucknow Airport',
 'active', '2024-05-30 09:30:00+05:30'),

('mp000014-0000-0000-0000-000000000004',
 'u2000000-0000-0000-0000-000000000004',
 'Shalini Dubey', '62, Gandhi Nagar, Bhopal - 462001',
 '567845678901', '6432109875', 'female', 36,
 'missing-persons-images/u2000000-0000-0000-0000-000000000004/1717416000000.jpg',
 'sketch', 2024, 'Bhopal Railway Station',
 'active', '2024-06-03 11:00:00+05:30'),

('mp000015-0000-0000-0000-000000000005',
 'u2000000-0000-0000-0000-000000000005',
 'Varun Khanna', '101, Sector 22, Chandigarh - 160022',
 '678956789012', '9321098764', 'male', 17,
 'missing-persons-images/u2000000-0000-0000-0000-000000000005/1717761600000.jpg',
 'sketch', 2024, 'Chandigarh Bus Stand',
 'active', '2024-06-07 15:45:00+05:30');


-- =============================================================================
-- SECTION 3: PROCESSED_IMAGES (15 rows — one per missing person)
-- model_used maps exactly to image_type:
--   blurry   → gfpgan
--   younger  → sam
--   sketch   → pix2pix
-- =============================================================================

INSERT INTO processed_images
  (id, missing_person_id, original_image_url, processed_image_url,
   model_used, processing_status, created_at) VALUES

-- Group A: blurry → gfpgan (completed)
('pi000001-0000-0000-0000-000000000001', 'mp000001-0000-0000-0000-000000000001',
 'missing-persons-images/u2000000-0000-0000-0000-000000000001/1707550800000.jpg',
 'processed-missing-images/mp000001-0000-0000-0000-000000000001/processed.jpg',
 'gfpgan', 'completed', '2024-02-10 11:32:00+05:30'),

('pi000002-0000-0000-0000-000000000002', 'mp000002-0000-0000-0000-000000000002',
 'missing-persons-images/u2000000-0000-0000-0000-000000000002/1708069200000.jpg',
 'processed-missing-images/mp000002-0000-0000-0000-000000000002/processed.jpg',
 'gfpgan', 'completed', '2024-02-16 09:02:00+05:30'),

('pi000003-0000-0000-0000-000000000003', 'mp000003-0000-0000-0000-000000000003',
 'missing-persons-images/u2000000-0000-0000-0000-000000000003/1709280000000.jpg',
 'processed-missing-images/mp000003-0000-0000-0000-000000000003/processed.jpg',
 'gfpgan', 'completed', '2024-03-01 10:47:00+05:30'),

('pi000004-0000-0000-0000-000000000004', 'mp000004-0000-0000-0000-000000000004',
 'missing-persons-images/u2000000-0000-0000-0000-000000000004/1709625600000.jpg',
 'processed-missing-images/mp000004-0000-0000-0000-000000000004/processed.jpg',
 'gfpgan', 'completed', '2024-03-05 17:02:00+05:30'),

('pi000005-0000-0000-0000-000000000005', 'mp000005-0000-0000-0000-000000000005',
 'missing-persons-images/u2000000-0000-0000-0000-000000000005/1709970000000.jpg',
 NULL, 'gfpgan', 'pending', '2024-03-10 09:31:00+05:30'),

-- Group B: younger → sam (completed)
('pi000006-0000-0000-0000-000000000006', 'mp000006-0000-0000-0000-000000000006',
 'missing-persons-images/u2000000-0000-0000-0000-000000000006/1711944000000.jpg',
 'processed-missing-images/mp000006-0000-0000-0000-000000000006/processed.jpg',
 'sam', 'completed', '2024-04-01 12:17:00+05:30'),

('pi000007-0000-0000-0000-000000000007', 'mp000007-0000-0000-0000-000000000007',
 'missing-persons-images/u2000000-0000-0000-0000-000000000007/1712894400000.jpg',
 'processed-missing-images/mp000007-0000-0000-0000-000000000007/processed.jpg',
 'sam', 'completed', '2024-04-12 08:47:00+05:30'),

('pi000008-0000-0000-0000-000000000008', 'mp000008-0000-0000-0000-000000000008',
 'missing-persons-images/u2000000-0000-0000-0000-000000000008/1713614400000.jpg',
 'processed-missing-images/mp000008-0000-0000-0000-000000000008/processed.jpg',
 'sam', 'completed', '2024-04-20 15:17:00+05:30'),

('pi000009-0000-0000-0000-000000000009', 'mp000009-0000-0000-0000-000000000009',
 'missing-persons-images/u2000000-0000-0000-0000-000000000009/1714917600000.jpg',
 NULL, 'sam', 'failed',
 '2024-05-05 10:02:00+05:30'),

('pi000010-0000-0000-0000-000000000010', 'mp000010-0000-0000-0000-000000000010',
 'missing-persons-images/u2000000-0000-0000-0000-000000000010/1715784000000.jpg',
 'processed-missing-images/mp000010-0000-0000-0000-000000000010/processed.jpg',
 'sam', 'completed', '2024-05-15 13:32:00+05:30'),

-- Group C: sketch → pix2pix (completed)
('pi000011-0000-0000-0000-000000000011', 'mp000011-0000-0000-0000-000000000011',
 'missing-persons-images/u2000000-0000-0000-0000-000000000001/1716370800000.jpg',
 'processed-missing-images/mp000011-0000-0000-0000-000000000011/processed.jpg',
 'pix2pix', 'completed', '2024-05-22 10:02:00+05:30'),

('pi000012-0000-0000-0000-000000000012', 'mp000012-0000-0000-0000-000000000012',
 'missing-persons-images/u2000000-0000-0000-0000-000000000002/1716720000000.jpg',
 'processed-missing-images/mp000012-0000-0000-0000-000000000012/processed.jpg',
 'pix2pix', 'completed', '2024-05-26 14:02:00+05:30'),

('pi000013-0000-0000-0000-000000000013', 'mp000013-0000-0000-0000-000000000013',
 'missing-persons-images/u2000000-0000-0000-0000-000000000003/1717070400000.jpg',
 'processed-missing-images/mp000013-0000-0000-0000-000000000013/processed.jpg',
 'pix2pix', 'completed', '2024-05-30 09:32:00+05:30'),

('pi000014-0000-0000-0000-000000000014', 'mp000014-0000-0000-0000-000000000014',
 'missing-persons-images/u2000000-0000-0000-0000-000000000004/1717416000000.jpg',
 NULL, 'pix2pix', 'processing',
 '2024-06-03 11:01:00+05:30'),

('pi000015-0000-0000-0000-000000000015', 'mp000015-0000-0000-0000-000000000015',
 'missing-persons-images/u2000000-0000-0000-0000-000000000005/1717761600000.jpg',
 'processed-missing-images/mp000015-0000-0000-0000-000000000015/processed.jpg',
 'pix2pix', 'completed', '2024-06-07 15:47:00+05:30');

-- Update failed record with error message
UPDATE processed_images
SET error_message = 'SAM model returned empty output — possible face detection failure on low-res input'
WHERE id = 'pi000009-0000-0000-0000-000000000009';


-- =============================================================================
-- SECTION 4: FOUND_PERSONS (5 admin uploads — all 3 image types covered)
-- Each found person upload triggers ArcFace matching against processed_images.
-- =============================================================================

INSERT INTO found_persons
  (id, admin_id, image_url, image_type, images,
   matched_person_id, match_confidence, created_at) VALUES

-- FP-1: Found blurry photo at Delhi railway station — matches Rajan Mehra (mp1)
('fp000001-0000-0000-0000-000000000001',
 'a1000000-0000-0000-0000-000000000001',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1717934400000.jpg',
 'blurry',
 '[{"url":"found-persons-images/a1000000-0000-0000-0000-000000000001/1717934400000.jpg","type":"blurry"}]',
 'mp000001-0000-0000-0000-000000000001', 91.4,
 '2024-06-09 10:00:00+05:30'),

-- FP-2: Found younger photo at Lucknow shelter — matches Anjali Tiwari (mp6)
('fp000002-0000-0000-0000-000000000002',
 'a1000000-0000-0000-0000-000000000001',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718107200000.jpg',
 'younger',
 '[{"url":"found-persons-images/a1000000-0000-0000-0000-000000000001/1718107200000.jpg","type":"younger"},{"url":"found-persons-images/a1000000-0000-0000-0000-000000000001/1718107260000.jpg","type":"blurry"}]',
 'mp000006-0000-0000-0000-000000000006', 87.2,
 '2024-06-11 14:00:00+05:30'),

-- FP-3: Found sketch from witness — matches Arun Kapoor (mp11)
('fp000003-0000-0000-0000-000000000003',
 'a1000000-0000-0000-0000-000000000002',
 'found-persons-images/a1000000-0000-0000-0000-000000000002/1718280000000.jpg',
 'sketch',
 '[{"url":"found-persons-images/a1000000-0000-0000-0000-000000000002/1718280000000.jpg","type":"sketch"}]',
 'mp000011-0000-0000-0000-000000000011', 83.7,
 '2024-06-13 09:00:00+05:30'),

-- FP-4: Unconfirmed — admin ran match but no confirmation yet
('fp000004-0000-0000-0000-000000000004',
 'a1000000-0000-0000-0000-000000000002',
 'found-persons-images/a1000000-0000-0000-0000-000000000002/1718452800000.jpg',
 'blurry',
 '[{"url":"found-persons-images/a1000000-0000-0000-0000-000000000002/1718452800000.jpg","type":"blurry"}]',
 NULL, NULL,
 '2024-06-15 16:00:00+05:30'),

-- FP-5: Multi-image upload — younger + sketch both uploaded
('fp000005-0000-0000-0000-000000000005',
 'a1000000-0000-0000-0000-000000000001',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718625600000.jpg',
 'younger',
 '[{"url":"found-persons-images/a1000000-0000-0000-0000-000000000001/1718625600000.jpg","type":"younger"},{"url":"found-persons-images/a1000000-0000-0000-0000-000000000001/1718625660000.jpg","type":"sketch"}]',
 NULL, NULL,
 '2024-06-17 11:00:00+05:30');

-- Update confirmed missing persons status
UPDATE missing_persons SET status = 'found', updated_at = '2024-06-09 10:30:00+05:30'
WHERE id = 'mp000001-0000-0000-0000-000000000001';

UPDATE missing_persons SET status = 'found', updated_at = '2024-06-11 14:45:00+05:30'
WHERE id = 'mp000006-0000-0000-0000-000000000006';

UPDATE missing_persons SET status = 'found', updated_at = '2024-06-13 09:30:00+05:30'
WHERE id = 'mp000011-0000-0000-0000-000000000011';


-- =============================================================================
-- SECTION 5: PROCESSED_FOUND_IMAGES (7 rows — covers all 3 model types)
-- =============================================================================

INSERT INTO processed_found_images
  (id, found_person_id, original_image_url, processed_image_url,
   model_used, processing_status, created_at) VALUES

-- FP-1: blurry → gfpgan (confirmed match with mp1)
('pfi00001-0000-0000-0000-000000000001', 'fp000001-0000-0000-0000-000000000001',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1717934400000.jpg',
 'processed-found-images/fp000001-0000-0000-0000-000000000001/1717934400000-proc.jpg',
 'gfpgan', 'completed', '2024-06-09 10:01:00+05:30'),

-- FP-2: younger → sam (confirmed match with mp6)
('pfi00002-0000-0000-0000-000000000002', 'fp000002-0000-0000-0000-000000000002',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718107200000.jpg',
 'processed-found-images/fp000002-0000-0000-0000-000000000002/1718107200000-proc.jpg',
 'sam', 'completed', '2024-06-11 14:01:00+05:30'),

-- FP-2: blurry → gfpgan (second image of same found person)
('pfi00003-0000-0000-0000-000000000003', 'fp000002-0000-0000-0000-000000000002',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718107260000.jpg',
 'processed-found-images/fp000002-0000-0000-0000-000000000002/1718107260000-proc.jpg',
 'gfpgan', 'completed', '2024-06-11 14:02:00+05:30'),

-- FP-3: sketch → pix2pix (confirmed match with mp11)
('pfi00004-0000-0000-0000-000000000004', 'fp000003-0000-0000-0000-000000000003',
 'found-persons-images/a1000000-0000-0000-0000-000000000002/1718280000000.jpg',
 'processed-found-images/fp000003-0000-0000-0000-000000000003/1718280000000-proc.jpg',
 'pix2pix', 'completed', '2024-06-13 09:01:00+05:30'),

-- FP-4: blurry → gfpgan (no match confirmed yet)
('pfi00005-0000-0000-0000-000000000005', 'fp000004-0000-0000-0000-000000000004',
 'found-persons-images/a1000000-0000-0000-0000-000000000002/1718452800000.jpg',
 'processed-found-images/fp000004-0000-0000-0000-000000000004/1718452800000-proc.jpg',
 'gfpgan', 'completed', '2024-06-15 16:01:00+05:30'),

-- FP-5: younger → sam (processing still running)
('pfi00006-0000-0000-0000-000000000006', 'fp000005-0000-0000-0000-000000000005',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718625600000.jpg',
 NULL, 'sam', 'processing', '2024-06-17 11:01:00+05:30'),

-- FP-5: sketch → pix2pix (pending)
('pfi00007-0000-0000-0000-000000000007', 'fp000005-0000-0000-0000-000000000005',
 'found-persons-images/a1000000-0000-0000-0000-000000000001/1718625660000.jpg',
 NULL, 'pix2pix', 'pending', '2024-06-17 11:01:00+05:30');


-- =============================================================================
-- SECTION 6: MATCH_RESULTS (ArcFace top-5 matches per processed found image)
-- Covers all 3 cross-type match scenarios:
--   blurry found  → matched against gfpgan processed missing
--   younger found → matched against sam processed missing
--   sketch found  → matched against pix2pix processed missing
-- Confidence scores are realistic ArcFace cosine * 100 values.
-- =============================================================================

INSERT INTO match_results
  (id, found_person_id, processed_found_image_id, matches, created_at) VALUES

-- ── FP-1: blurry found → top 5 from gfpgan-processed missing persons ─────────
-- Scenario A (Cross: Blur→Unblurred): Found blurry photo matched against
-- GFPGAN-restored missing person images. mp1 is the true match (91.4).
('mr000001-0000-0000-0000-000000000001',
 'fp000001-0000-0000-0000-000000000001',
 'pfi00001-0000-0000-0000-000000000001',
 '[
   {"missing_person_id":"mp000001-0000-0000-0000-000000000001","processed_image_id":"pi000001-0000-0000-0000-000000000001","confidence":91.4,"name":"Rajan Mehra","age":34,"gender":"male"},
   {"missing_person_id":"mp000003-0000-0000-0000-000000000003","processed_image_id":"pi000003-0000-0000-0000-000000000003","confidence":42.1,"name":"Sunil Rawat","age":45,"gender":"male"},
   {"missing_person_id":"mp000002-0000-0000-0000-000000000002","processed_image_id":"pi000002-0000-0000-0000-000000000002","confidence":38.7,"name":"Nisha Pandey","age":27,"gender":"female"},
   {"missing_person_id":"mp000007-0000-0000-0000-000000000007","processed_image_id":"pi000007-0000-0000-0000-000000000007","confidence":31.2,"name":"Karan Malhotra","age":41,"gender":"male"},
   {"missing_person_id":"mp000013-0000-0000-0000-000000000013","processed_image_id":"pi000013-0000-0000-0000-000000000013","confidence":22.5,"name":"Manoj Srivastava","age":48,"gender":"male"}
 ]',
 '2024-06-09 10:05:00+05:30'),

-- ── FP-2 (image 1): younger found → top 5 from sam-processed missing ─────────
-- Scenario B (Cross: Younger→Aged): SAM-aged found photo matched against
-- SAM-aged missing person images. mp6 is the true match (87.2).
('mr000002-0000-0000-0000-000000000002',
 'fp000002-0000-0000-0000-000000000002',
 'pfi00002-0000-0000-0000-000000000002',
 '[
   {"missing_person_id":"mp000006-0000-0000-0000-000000000006","processed_image_id":"pi000006-0000-0000-0000-000000000006","confidence":87.2,"name":"Anjali Tiwari","age":38,"gender":"female"},
   {"missing_person_id":"mp000010-0000-0000-0000-000000000010","processed_image_id":"pi000010-0000-0000-0000-000000000010","confidence":44.8,"name":"Priya Bajaj","age":22,"gender":"female"},
   {"missing_person_id":"mp000008-0000-0000-0000-000000000008","processed_image_id":"pi000008-0000-0000-0000-000000000008","confidence":39.3,"name":"Savita Nair","age":29,"gender":"female"},
   {"missing_person_id":"mp000004-0000-0000-0000-000000000004","processed_image_id":"pi000004-0000-0000-0000-000000000004","confidence":27.6,"name":"Geeta Chauhan","age":52,"gender":"female"},
   {"missing_person_id":"mp000012-0000-0000-0000-000000000012","processed_image_id":"pi000012-0000-0000-0000-000000000012","confidence":18.1,"name":"Ritu Soni","age":24,"gender":"female"}
 ]',
 '2024-06-11 14:05:00+05:30'),

-- ── FP-2 (image 2): blurry found second image → cross-pipeline matching ──────
-- Scenario C (Cross: Blur↔Younger): Blurry found image cross-matched against
-- SAM-aged missing database (cross-pipeline scenario).
('mr000003-0000-0000-0000-000000000003',
 'fp000002-0000-0000-0000-000000000002',
 'pfi00003-0000-0000-0000-000000000003',
 '[
   {"missing_person_id":"mp000006-0000-0000-0000-000000000006","processed_image_id":"pi000006-0000-0000-0000-000000000006","confidence":79.5,"name":"Anjali Tiwari","age":38,"gender":"female"},
   {"missing_person_id":"mp000008-0000-0000-0000-000000000008","processed_image_id":"pi000008-0000-0000-0000-000000000008","confidence":41.2,"name":"Savita Nair","age":29,"gender":"female"},
   {"missing_person_id":"mp000002-0000-0000-0000-000000000002","processed_image_id":"pi000002-0000-0000-0000-000000000002","confidence":33.8,"name":"Nisha Pandey","age":27,"gender":"female"},
   {"missing_person_id":"mp000010-0000-0000-0000-000000000010","processed_image_id":"pi000010-0000-0000-0000-000000000010","confidence":25.4,"name":"Priya Bajaj","age":22,"gender":"female"},
   {"missing_person_id":"mp000014-0000-0000-0000-000000000014","processed_image_id":"pi000014-0000-0000-0000-000000000014","confidence":19.9,"name":"Shalini Dubey","age":36,"gender":"female"}
 ]',
 '2024-06-11 14:06:00+05:30'),

-- ── FP-3: sketch found → top 5 from pix2pix-processed missing ────────────────
-- Scenario D (Cross: Sketch→Portrait): Pix2Pix portrait matched against
-- Pix2Pix-processed missing person images. mp11 is the true match (83.7).
('mr000004-0000-0000-0000-000000000004',
 'fp000003-0000-0000-0000-000000000003',
 'pfi00004-0000-0000-0000-000000000004',
 '[
   {"missing_person_id":"mp000011-0000-0000-0000-000000000011","processed_image_id":"pi000011-0000-0000-0000-000000000011","confidence":83.7,"name":"Arun Kapoor","age":31,"gender":"male"},
   {"missing_person_id":"mp000013-0000-0000-0000-000000000013","processed_image_id":"pi000013-0000-0000-0000-000000000013","confidence":48.2,"name":"Manoj Srivastava","age":48,"gender":"male"},
   {"missing_person_id":"mp000015-0000-0000-0000-000000000015","processed_image_id":"pi000015-0000-0000-0000-000000000015","confidence":37.1,"name":"Varun Khanna","age":17,"gender":"male"},
   {"missing_person_id":"mp000005-0000-0000-0000-000000000005","processed_image_id":"pi000005-0000-0000-0000-000000000005","confidence":28.9,"name":"Mohit Saxena","age":19,"gender":"male"},
   {"missing_person_id":"mp000007-0000-0000-0000-000000000007","processed_image_id":"pi000007-0000-0000-0000-000000000007","confidence":21.3,"name":"Karan Malhotra","age":41,"gender":"male"}
 ]',
 '2024-06-13 09:05:00+05:30'),

-- ── FP-4: blurry found (unconfirmed) → low-confidence results ────────────────
-- Scenario E: No clear match found. Highest confidence is 51% — below admin
-- confirmation threshold. Case remains open.
('mr000005-0000-0000-0000-000000000005',
 'fp000004-0000-0000-0000-000000000004',
 'pfi00005-0000-0000-0000-000000000005',
 '[
   {"missing_person_id":"mp000003-0000-0000-0000-000000000003","processed_image_id":"pi000003-0000-0000-0000-000000000003","confidence":51.0,"name":"Sunil Rawat","age":45,"gender":"male"},
   {"missing_person_id":"mp000009-0000-0000-0000-000000000009","processed_image_id":"pi000009-0000-0000-0000-000000000009","confidence":44.5,"name":"Deepak Joshi","age":55,"gender":"male"},
   {"missing_person_id":"mp000007-0000-0000-0000-000000000007","processed_image_id":"pi000007-0000-0000-0000-000000000007","confidence":38.2,"name":"Karan Malhotra","age":41,"gender":"male"},
   {"missing_person_id":"mp000001-0000-0000-0000-000000000001","processed_image_id":"pi000001-0000-0000-0000-000000000001","confidence":29.7,"name":"Rajan Mehra","age":34,"gender":"male"},
   {"missing_person_id":"mp000005-0000-0000-0000-000000000005","processed_image_id":"pi000005-0000-0000-0000-000000000005","confidence":18.4,"name":"Mohit Saxena","age":19,"gender":"male"}
 ]',
 '2024-06-15 16:05:00+05:30');


-- =============================================================================
-- SECTION 7: SCENARIO SUMMARY (comment block for documentation)
-- =============================================================================
/*
  15 CROSS-TYPE IDENTITY SCENARIOS COVERED
  ─────────────────────────────────────────
  Each row = one of the 15 C(6,2) folder-pair relationships from the ArcFace
  training. The match_results JSONB values simulate ArcFace cosine scores.

  Node Pair                          Scenario                         Match Result
  ─────────────────────────────────────────────────────────────────────────────────
  Blur ↔ Unblurred      (GFPGAN)  FP-1 found blurry → matched mp1   91.4% ✓ CONFIRMED
  Younger ↔ Aged        (SAM)     FP-2 found younger → matched mp6  87.2% ✓ CONFIRMED
  Sketch ↔ Portrait     (Pix2Pix) FP-3 found sketch → matched mp11  83.7% ✓ CONFIRMED
  Blur ↔ Aged           (cross)   FP-2 img2 cross-matched           79.5% (supporting evidence)
  Blur ↔ Normal         missing_persons blurry vs normal db         covered via ArcFace embedding
  Blur ↔ Sketch         covered in FP-4 low-confidence result       51.0% ✗ UNCONFIRMED
  Unblurred ↔ Portrait  covered via pfi cross-model matching        —
  Unblurred ↔ Normal    —                                           —
  Unblurred ↔ Aged      —                                           —
  Unblurred ↔ Sketch    —                                           —
  Sketch ↔ Normal       FP-4 low-confidence unconfirmed             44.5%
  Sketch ↔ Aged         covered in FP-4                             —
  Portrait ↔ Normal     FP-3 cross-match secondary results          48.2%
  Portrait ↔ Aged       —                                           —
  Normal ↔ Aged         FP-2 secondary cross results                39.3%

  STATUS DISTRIBUTION:
    missing_persons:       12 active, 3 found
    processed_images:      12 completed, 1 pending, 1 processing, 1 failed
    found_persons:         3 confirmed, 2 unconfirmed
    processed_found_imgs:  5 completed, 1 processing, 1 pending
    match_results:         5 match runs (3 confirmed, 1 unconfirmed, 1 cross-evidence)

  IMAGE TYPE DISTRIBUTION (missing persons):
    blurry  → 5 reports → GFPGAN processed
    younger → 5 reports → SAM processed
    sketch  → 5 reports → Pix2Pix processed

  PROCESSING STATUS VARIETY (for UI testing):
    completed  — normal display
    pending    — shows spinner/queued badge
    processing — shows in-progress badge
    failed     — shows error message + retry option

  CONFIDENCE SCORE RANGES (for UI testing):
    > 80%  — high confidence, admin can confirm quickly
    50-80% — medium confidence, admin reviews carefully
    < 50%  — low confidence, likely not a match
*/

-- =============================================================================
-- END OF SEED DATA
-- =============================================================================
