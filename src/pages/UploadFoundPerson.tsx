import { useState, FormEvent, ChangeEvent, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { Layout } from '../components/Layout';
import { useAuth } from '../contexts/AuthContext';
import { supabase } from '../lib/supabase';
import { processImage } from '../lib/aiService';
import {
  Upload,
  AlertCircle,
  Image as ImageIcon,
  Loader,
  Search,
  Cpu,
} from 'lucide-react';
import ImageTypeSelector from '../components/ImageTypeSelector';

type ImageEntry = {
  file: File;
  preview: string;
  type: string;
};

export function UploadFoundPerson() {
  const { user } = useAuth();
  const navigate = useNavigate();

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [images, setImages] = useState<ImageEntry[]>([]);
  const [showImageTypeErrors, setShowImageTypeErrors] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [processingStep, setProcessingStep] = useState('');

  const handleAddImage = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.size > 5242880) { setError('Image must be less than 5MB'); return; }

    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    if (!validTypes.includes(file.type)) { setError('Only JPEG, PNG, and WebP images are allowed'); return; }

    const reader = new FileReader();
    reader.onloadend = () => {
      setImages((prev) => [...prev, { file, preview: reader.result as string, type: '' }]);
    };
    reader.readAsDataURL(file);
    setError('');
    if (e.target) e.target.value = '';
  };

  const uploadSingleImage = async (file: File, bucket: string, path: string): Promise<string> => {
    const { data, error } = await supabase.storage
      .from(bucket)
      .upload(path, file, { cacheControl: '3600', upsert: true });
    if (error) throw new Error(`Failed to upload to ${bucket}: ${error.message}`);
    const { data: { publicUrl } } = supabase.storage.from(bucket).getPublicUrl(data.path);
    return publicUrl;
  };

  const removeImage = (index: number) => setImages((prev) => prev.filter((_, i) => i !== index));

  const updateImageType = (index: number, type: string) => {
    setImages((prev) => prev.map((img, i) => (i === index ? { ...img, type } : img)));
    setShowImageTypeErrors(false);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError('');
    setShowImageTypeErrors(false);
    setProcessingStep('');

    if (images.length === 0) { setError('Please add at least one image to upload'); return; }
    if (images.some((img) => !img.type)) {
      setShowImageTypeErrors(true);
      setError('Please select image type for all photos');
      return;
    }
    if (!user) { setError('You must be logged in to upload'); return; }

    setLoading(true);

    try {
      // Step 1: Upload all original images to storage
      setProcessingStep('Uploading original images...');
      const originalUrls: string[] = await Promise.all(
        images.map((img, i) => {
          const ext = img.file.name.split('.').pop() || 'jpg';
          const path = `${user.id}/${Date.now()}-${i}.${ext}`;
          return uploadSingleImage(img.file, 'found-persons-images', path);
        })
      );

      const imagesPayload = images.map((img, i) => ({ url: originalUrls[i], type: img.type }));

      // Step 2: Save found_person record
      setProcessingStep('Saving record...');
      const { data: foundPerson, error: insertError } = await supabase
        .from('found_persons')
        .insert({
          admin_id: user.id,
          image_url: imagesPayload[0].url,
          // 'none' is not a DB enum value — store null for "do nothing" images
          image_type: imagesPayload[0].type === 'none' ? null : imagesPayload[0].type,
          images: imagesPayload,
        })
        .select()
        .single();

      if (insertError) throw insertError;

      // Step 3: Process each image through AI model + save to processed_found_images
      const processedRecordIds: string[] = [];

      for (let i = 0; i < images.length; i++) {
        const img = images[i];
        const originalUrl = originalUrls[i];
        const modelMap: Record<string, 'gfpgan' | 'sam' | 'pix2pix'> = {
          blurry: 'gfpgan', sketch: 'pix2pix', younger: 'sam',
        };
        // 'none' → skip AI, use original directly; expectedModel only used as fallback label
        const expectedModel = img.type === 'none' ? 'gfpgan' : (modelMap[img.type] || 'gfpgan');

        setProcessingStep(
          img.type === 'none'
            ? `Saving image ${i + 1} of ${images.length} (no processing)...`
            : `Processing image ${i + 1} of ${images.length} with AI...`
        );

        // Insert pending record — use null for model_used when skipping AI
        const { data: procRecord, error: procInsertErr } = await supabase
          .from('processed_found_images')
          .insert({
            found_person_id: foundPerson.id,
            original_image_url: originalUrl,
            model_used: img.type === 'none' ? 'none' : expectedModel,
            processing_status: 'processing',
          })
          .select()
          .single();

        if (procInsertErr) throw procInsertErr;
        processedRecordIds.push(procRecord.id);

        let processedUrl = originalUrl;

        try {
          // 'none' → skip AI entirely, use original image as-is
          if (img.type === 'none') {
            await supabase
              .from('processed_found_images')
              .update({
                processed_image_url: originalUrl,
                model_used: 'none',
                processing_status: 'completed',
              })
              .eq('id', procRecord.id);
          } else {
            const { processedFile, modelUsed } = await processImage(
              img.file,
              img.type as 'blurry' | 'younger' | 'sketch'
            );

            if (modelUsed !== 'none') {
              setProcessingStep(`Uploading processed image ${i + 1}...`);
              const ext = processedFile.name.split('.').pop() || 'jpg';
              const path = `${foundPerson.id}/${Date.now()}-${i}.${ext}`;
              processedUrl = await uploadSingleImage(processedFile, 'processed-found-images', path);
            }

            await supabase
              .from('processed_found_images')
              .update({
                processed_image_url: processedUrl,
                model_used: modelUsed === 'none' ? expectedModel : modelUsed,
                processing_status: 'completed',
              })
              .eq('id', procRecord.id);
          }

        } catch (aiErr) {
          console.error(`AI processing failed for image ${i + 1}:`, aiErr);
          // Fall back to original image so matching can still run
          await supabase
            .from('processed_found_images')
            .update({
              processed_image_url: originalUrl,
              model_used: expectedModel,
              processing_status: 'completed',
              error_message: aiErr instanceof Error ? aiErr.message : 'AI processing failed',
            })
            .eq('id', procRecord.id);
        }
      }

      setProcessingStep('');
      // Navigate to matching results — pass processed record IDs
      navigate(`/matching-results/${foundPerson.id}`, {
        state: { processedRecordIds },
      });

    } catch (err) {
      console.error('Submission error:', err);
      const msg = err instanceof Error ? err.message : JSON.stringify(err);
      setError(`Upload failed: ${msg}`);
    } finally {
      setLoading(false);
      setProcessingStep('');
    }
  };

  return (
    <Layout>
      <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="bg-white rounded-lg shadow-md overflow-hidden">
          <div className="bg-gradient-to-r from-slate-700 to-slate-800 px-6 py-8 text-white">
            <div className="flex justify-center mb-4">
              <div className="w-20 h-20 bg-white bg-opacity-20 rounded-full flex items-center justify-center backdrop-blur-sm">
                <Upload className="w-10 h-10 text-white" />
              </div>
            </div>
            <h1 className="text-3xl font-bold text-center">Upload Found Person</h1>
            <p className="text-center text-slate-200 mt-2">
              Upload a photo to identify and match with missing persons database
            </p>
          </div>

          <div className="p-6">
            {error && (
              <div className="mb-6 bg-red-50 border border-red-200 rounded-lg p-4 flex items-start space-x-3">
                <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
                <p className="text-sm text-red-800">{error}</p>
              </div>
            )}

            {loading && processingStep && (
              <div className="mb-6 bg-blue-50 border border-blue-200 rounded-lg p-4 flex items-center space-x-3">
                <Cpu className="w-5 h-5 text-blue-600 flex-shrink-0 animate-pulse" />
                <p className="text-sm text-blue-800 font-medium">{processingStep}</p>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-6">
              <div>
                <label className="block text-sm font-medium text-slate-700 mb-2">
                  Upload Photo of Found Person <span className="text-red-500">*</span>
                </label>
                <div className="border-2 border-dashed border-slate-300 rounded-lg p-6 hover:border-slate-400 transition-colors">
                  <div className="flex items-center justify-between mb-4">
                    <p className="text-sm text-slate-700">Add one or more photos. For each photo, select its type.</p>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="px-4 py-2 bg-slate-700 hover:bg-slate-800 text-white font-medium rounded-lg transition-colors"
                    >
                      Add Photo
                    </button>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/jpeg,image/jpg,image/png,image/webp"
                      onChange={handleAddImage}
                      className="hidden"
                    />
                  </div>

                  {images.length > 0 ? (
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                      {images.map((img, idx) => (
                        <div key={idx} className="border rounded-lg p-3">
                          <img
                            src={img.preview}
                            alt={`photo-${idx}`}
                            className="w-full h-56 object-contain rounded"
                          />
                          <div className="mt-3">
                            <ImageTypeSelector
                              value={img.type}
                              onChange={(v) => updateImageType(idx, v)}
                              error={showImageTypeErrors && !img.type ? 'Image type is required' : ''}
                              showNone
                            />
                            <button
                              type="button"
                              onClick={() => removeImage(idx)}
                              className="mt-2 text-sm text-red-600 hover:text-red-700"
                            >
                              Remove
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-center py-8">
                      <ImageIcon className="w-16 h-16 text-slate-400 mx-auto mb-4" />
                      <p className="text-sm text-slate-500">
                        No photos yet. Click{' '}
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="text-blue-600 underline"
                        >
                          Add Photo
                        </button>{' '}
                        to upload.
                      </p>
                    </div>
                  )}
                </div>
              </div>

              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <div className="flex items-start space-x-3">
                  <Search className="w-5 h-5 text-blue-600 flex-shrink-0 mt-0.5" />
                  <div className="text-sm text-blue-800">
                    <p className="font-semibold mb-1">How it works:</p>
                    <ol className="list-decimal list-inside space-y-1 text-blue-700">
                      <li>Upload a photo of the found person</li>
                      <li>AI model enhances / converts the image based on type</li>
                      <li>ArcFace compares against all processed missing person images</li>
                      <li>View top 5 matches with confidence scores</li>
                    </ol>
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-end space-x-4 pt-4 border-t border-slate-200">
                <button
                  type="button"
                  onClick={() => navigate('/admin-dashboard')}
                  className="px-6 py-2.5 text-slate-700 font-medium hover:bg-slate-100 rounded-lg transition-colors"
                  disabled={loading}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={loading || images.length === 0 || images.some((img) => !img.type)}
                  className="px-6 py-2.5 bg-slate-700 hover:bg-slate-800 text-white font-semibold rounded-lg transition-colors disabled:bg-slate-400 disabled:cursor-not-allowed flex items-center space-x-2"
                >
                  {loading ? (
                    <>
                      <Loader className="w-5 h-5 animate-spin" />
                      <span>{processingStep || 'Processing...'}</span>
                    </>
                  ) : (
                    <>
                      <Search className="w-5 h-5" />
                      <span>Find Matches</span>
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </Layout>
  );
}
