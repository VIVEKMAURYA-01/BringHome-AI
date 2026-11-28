import { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Layout } from '../components/Layout';
import { supabase, MissingPerson } from '../lib/supabase';
import { runArcFaceCompare, ArcFaceCompareResult } from '../lib/aiService';
import {
  CheckCircle,
  XCircle,
  AlertCircle,
  Loader,
  User,
  MapPin,
  Calendar,
  Phone,
  ArrowLeft,
  TrendingUp,
  Image as ImageIcon,
  Cpu,
} from 'lucide-react';

interface MatchResult {
  person: MissingPerson;
  processedImageUrl: string | null;
  accuracy: number;
}

interface FoundPersonData {
  id: string;
  image_url: string;
  images: { url: string; type: string }[];
  admin_id: string;
  created_at: string;
}

interface ProcessedFoundImageData {
  id: string;
  found_person_id: string;
  original_image_url: string;
  processed_image_url: string | null;
  processing_status: string;
}

interface ProcessedImage {
  id: string;
  missing_person_id: string;
  processed_image_url: string | null;
  processing_status: string;
  missing_persons: MissingPerson | null;
}

function buildMatchResults(
  serverResults: ArcFaceCompareResult[],
  processedMissingImgs: ProcessedImage[]
): MatchResult[] {
  const out: MatchResult[] = [];
  for (const r of serverResults) {
    const procImg = processedMissingImgs.find(
      (p) => p.missing_person_id === r.missing_person_id
    );
    if (procImg?.missing_persons) {
      out.push({
        person: procImg.missing_persons,
        processedImageUrl: procImg.processed_image_url ?? null,
        accuracy: r.accuracy,
      });
    }
  }
  return out;
}

export function MatchingResults() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [foundPerson, setFoundPerson] = useState<FoundPersonData | null>(null);
  const [processedFoundImages, setProcessedFoundImages] = useState<ProcessedFoundImageData[]>([]);
  const [originalMatches, setOriginalMatches] = useState<MatchResult[]>([]);
  const [finetunedMatches, setFinetunedMatches] = useState<MatchResult[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [processing, setProcessing] = useState(true);
  const [processingStep, setProcessingStep] = useState('Loading...');
  const [confirmingMatch, setConfirmingMatch] = useState<string | null>(null);

  useEffect(() => {
    if (id) fetchAndMatch();
  }, [id]);

  const fetchAndMatch = async () => {
    try {
      setLoading(true);
      setProcessing(true);

      setProcessingStep('Loading found person data...');
      const { data: foundPersonData, error: foundError } = await supabase
        .from('found_persons')
        .select('*')
        .eq('id', id)
        .single();
      if (foundError) throw foundError;
      setFoundPerson(foundPersonData);

      setProcessingStep('Loading processed images...');
      const { data: procFoundImgs, error: procFoundErr } = await supabase
        .from('processed_found_images')
        .select('*')
        .eq('found_person_id', id)
        .in('processing_status', ['completed', 'failed']);
      if (procFoundErr) throw procFoundErr;
      setProcessedFoundImages(procFoundImgs || []);

      // Use any record that has a usable image URL (processed or original)
      const usableImgs = (procFoundImgs || []).filter(
        (r) => r.processed_image_url || r.original_image_url
      );

      if (!usableImgs || usableImgs.length === 0) {
        setError('No processed images available for matching. AI processing may have failed.');
        setProcessing(false);
        setLoading(false);
        return;
      }

      setProcessingStep('Loading missing persons database...');
      const { data: processedMissingImgs, error: procMissingErr } = await supabase
        .from('processed_images')
        .select('*, missing_persons(*)')
        .eq('processing_status', 'completed');
      if (procMissingErr) throw procMissingErr;

      if (!processedMissingImgs || processedMissingImgs.length === 0) {
        setProcessing(false);
        setLoading(false);
        return;
      }

      setProcessingStep('Running ArcFace comparison (original vs finetuned)...');
      const queryImage = usableImgs[0];
      const queryImageUrl = queryImage.processed_image_url || queryImage.original_image_url;
      const queryBlob = await (await fetch(queryImageUrl)).blob();
      const queryFile = new File([queryBlob], 'query.jpg', { type: queryBlob.type || 'image/jpeg' });

      let compareData: { original: ArcFaceCompareResult[]; finetuned: ArcFaceCompareResult[] } = {
        original: [],
        finetuned: [],
      };

      try {
        compareData = await runArcFaceCompare(queryFile);
      } catch (arcErr) {
        console.error('ArcFace compare error:', arcErr);
        setError(`ArcFace error: ${arcErr instanceof Error ? arcErr.message : String(arcErr)}`);
      }

      const typedImgs = processedMissingImgs as ProcessedImage[];
      setOriginalMatches(buildMatchResults(compareData.original, typedImgs));
      setFinetunedMatches(buildMatchResults(compareData.finetuned, typedImgs));

      if (compareData.finetuned.length > 0) {
        await supabase.from('match_results').insert({
          found_person_id: id,
          processed_found_image_id: queryImage.id,
          matches: compareData.finetuned.map((r) => ({
            missing_person_id: r.missing_person_id,
            processed_image_id: r.id,
            confidence: r.accuracy,
          })),
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load matching results');
    } finally {
      setLoading(false);
      setProcessing(false);
      setProcessingStep('');
    }
  };

  const confirmMatch = async (missingPersonId: string, accuracy: number) => {
    if (!foundPerson) return;
    setConfirmingMatch(missingPersonId);
    try {
      const { error: e1 } = await supabase
        .from('found_persons')
        .update({ matched_person_id: missingPersonId, match_confidence: accuracy })
        .eq('id', foundPerson.id);
      if (e1) throw e1;

      const { error: e2 } = await supabase
        .from('missing_persons')
        .update({ status: 'found' })
        .eq('id', missingPersonId);
      if (e2) throw e2;

      navigate('/admin-dashboard', { state: { message: 'Match confirmed successfully!' } });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to confirm match');
    } finally {
      setConfirmingMatch(null);
    }
  };

  const accuracyColor = (acc: number) => {
    if (acc >= 80) return 'text-green-600 bg-green-50 border-green-200';
    if (acc >= 60) return 'text-yellow-600 bg-yellow-50 border-yellow-200';
    if (acc >= 40) return 'text-orange-600 bg-orange-50 border-orange-200';
    return 'text-red-600 bg-red-50 border-red-200';
  };

  const accuracyLabel = (acc: number) => {
    if (acc >= 80) return 'Strong Match';
    if (acc >= 60) return 'Likely Match';
    if (acc >= 40) return 'Possible Match';
    return 'Weak Match';
  };

  if (loading) {
    return (
      <Layout>
        <div className="flex items-center justify-center min-h-screen">
          <div className="text-center">
            <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-slate-900 mx-auto" />
            <p className="mt-4 text-slate-600">Loading...</p>
          </div>
        </div>
      </Layout>
    );
  }

  return (
    <Layout>
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <button
          onClick={() => navigate('/admin-dashboard')}
          className="flex items-center space-x-2 text-slate-600 hover:text-slate-900 mb-6 transition-colors"
        >
          <ArrowLeft className="w-5 h-5" />
          <span className="font-medium">Back to Dashboard</span>
        </button>

        {error && (
          <div className="mb-6 bg-red-50 border border-red-200 rounded-lg p-4 flex items-start space-x-3">
            <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0 mt-0.5" />
            <p className="text-sm text-red-800">{error}</p>
          </div>
        )}

        {/* Top row: uploaded + processed images + header */}
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6 mb-6">
          {foundPerson && (
            <div className="bg-white rounded-lg shadow-md overflow-hidden">
              <div className="bg-slate-700 px-4 py-3 text-white">
                <h2 className="font-semibold text-center text-sm">Found Person — Uploaded</h2>
              </div>
              <div className="p-3 space-y-2">
                {(foundPerson.images?.length > 0
                  ? foundPerson.images
                  : [{ url: foundPerson.image_url, type: '' }]
                ).map((img, i) => (
                  <div key={i}>
                    <img src={img.url} alt={`uploaded-${i}`} className="w-full rounded-lg shadow-sm" />
                    {img.type && (
                      <p className="text-xs text-slate-500 mt-1 text-center capitalize">Type: {img.type}</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {processedFoundImages.length > 0 && (
            <div className="bg-white rounded-lg shadow-md overflow-hidden">
              <div className="bg-blue-600 px-4 py-3 text-white">
                <h2 className="font-semibold text-center text-sm">Found Person — AI Processed</h2>
              </div>
              <div className="p-3 space-y-2">
                {processedFoundImages.map((pfi, i) => (
                  <div key={i}>
                    {pfi.processed_image_url ? (
                      <img
                        src={pfi.processed_image_url}
                        alt={`processed-${i}`}
                        className="w-full rounded-lg shadow-sm"
                      />
                    ) : (
                      <div className="w-full h-32 bg-slate-100 rounded-lg flex items-center justify-center">
                        <ImageIcon className="w-8 h-8 text-slate-400" />
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="lg:col-span-2 bg-gradient-to-r from-slate-700 to-slate-800 rounded-lg p-6 text-white flex flex-col justify-center">
            <div className="flex items-center space-x-3 mb-3">
              <Cpu className="w-8 h-8 text-blue-300" />
              <h1 className="text-2xl font-bold">Model Comparison</h1>
            </div>
            <p className="text-slate-300 text-sm">
              Side-by-side top-5 results from the original ArcFace buffalo_l model vs the
              fine-tuned model. Scores show relative similarity — #1 is always the closest match.
            </p>
            {processing && (
              <div className="mt-4 flex items-center space-x-2 text-blue-300">
                <Loader className="w-5 h-5 animate-spin" />
                <span className="text-sm">{processingStep}</span>
              </div>
            )}
          </div>
        </div>

        {/* Two-column comparison */}
        {processing ? (
          <div className="text-center py-16">
            <div className="animate-spin rounded-full h-16 w-16 border-b-2 border-slate-700 mx-auto mb-4" />
            <p className="text-slate-700 font-medium">{processingStep}</p>
            <p className="text-sm text-slate-500 mt-2">Comparing against missing persons database</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <ModelColumn
              title="Original ArcFace (buffalo_l)"
              subtitle="Pretrained — w600k_r50.onnx"
              headerClass="bg-slate-600"
              matches={originalMatches}
              accuracyColor={accuracyColor}
              accuracyLabel={accuracyLabel}
              confirmingMatch={confirmingMatch}
              onConfirm={confirmMatch}
            />
            <ModelColumn
              title="Fine-tuned ArcFace"
              subtitle="Custom trained — w600k_r50_finetuned.onnx"
              headerClass="bg-blue-700"
              matches={finetunedMatches}
              accuracyColor={accuracyColor}
              accuracyLabel={accuracyLabel}
              confirmingMatch={confirmingMatch}
              onConfirm={confirmMatch}
            />
          </div>
        )}
      </div>
    </Layout>
  );
}

interface ModelColumnProps {
  title: string;
  subtitle: string;
  headerClass: string;
  matches: MatchResult[];
  accuracyColor: (n: number) => string;
  accuracyLabel: (n: number) => string;
  confirmingMatch: string | null;
  onConfirm: (id: string, accuracy: number) => void;
}

function ModelColumn({
  title,
  subtitle,
  headerClass,
  matches,
  accuracyColor,
  accuracyLabel,
  confirmingMatch,
  onConfirm,
}: ModelColumnProps) {
  return (
    <div className="bg-white rounded-lg shadow-md overflow-hidden">
      <div className={`${headerClass} px-5 py-4 text-white`}>
        <h2 className="font-bold text-lg">{title}</h2>
        <p className="text-xs opacity-75 mt-0.5">{subtitle}</p>
      </div>

      <div className="p-4 space-y-4">
        {matches.length === 0 ? (
          <div className="text-center py-10">
            <XCircle className="w-10 h-10 text-slate-300 mx-auto mb-3" />
            <p className="text-slate-500 text-sm">No matches found</p>
          </div>
        ) : (
          matches.map((match, index) => (
            <div
              key={match.person.id}
              className="border border-slate-200 rounded-lg overflow-hidden hover:shadow-md transition-shadow"
            >
              <div className="bg-slate-50 px-4 py-2 border-b border-slate-200 flex items-center justify-between">
                <span className="text-sm font-medium text-slate-600">#{index + 1}</span>
                <div className={`flex items-center space-x-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold ${accuracyColor(match.accuracy)}`}>
                  <TrendingUp className="w-3.5 h-3.5" />
                  <span>{match.accuracy}% — {accuracyLabel(match.accuracy)}</span>
                </div>
              </div>

              <div className="p-3 flex gap-3">
                <div className="w-24 flex-shrink-0 space-y-1.5">
                  <div>
                    <img
                      src={match.person.image_url}
                      alt={match.person.full_name}
                      className="w-full rounded shadow-sm"
                    />
                    <p className="text-xs text-slate-400 mt-0.5 text-center">
                      Original ({match.person.image_year})
                    </p>
                  </div>
                  {match.processedImageUrl && match.processedImageUrl !== match.person.image_url && (
                    <div>
                      <img
                        src={match.processedImageUrl}
                        alt="Processed"
                        className="w-full rounded shadow-sm border-2 border-blue-200"
                      />
                      <p className="text-xs text-blue-500 mt-0.5 text-center">AI Processed</p>
                    </div>
                  )}
                </div>

                <div className="flex-1 space-y-2 text-sm min-w-0">
                  <p className="font-bold text-slate-900 truncate">{match.person.full_name}</p>

                  <div className="grid grid-cols-1 gap-1.5 text-xs">
                    <div className="flex items-center space-x-1.5 text-slate-600">
                      <User className="w-3.5 h-3.5 flex-shrink-0" />
                      <span>{match.person.age} yrs / {match.person.gender}</span>
                    </div>
                    <div className="flex items-center space-x-1.5 text-slate-600">
                      <MapPin className="w-3.5 h-3.5 flex-shrink-0" />
                      <span className="truncate">{match.person.missing_from}</span>
                    </div>
                    <div className="flex items-center space-x-1.5 text-slate-600">
                      <Calendar className="w-3.5 h-3.5 flex-shrink-0" />
                      <span>{new Date(match.person.created_at).toLocaleDateString()}</span>
                    </div>
                    {match.person.phone_no && (
                      <div className="flex items-center space-x-1.5 text-slate-600">
                        <Phone className="w-3.5 h-3.5 flex-shrink-0" />
                        <span>{match.person.phone_no}</span>
                      </div>
                    )}
                  </div>

                  <div className="bg-slate-50 rounded p-2 text-xs">
                    <p className="text-slate-400 mb-0.5">Aadhaar</p>
                    <p className="font-mono text-slate-800">{match.person.aadhaar_number}</p>
                  </div>

                  <button
                    onClick={() => onConfirm(match.person.id, match.accuracy)}
                    disabled={confirmingMatch !== null}
                    className="w-full bg-green-600 hover:bg-green-700 text-white text-xs font-semibold py-2 px-3 rounded transition-colors disabled:bg-green-400 disabled:cursor-not-allowed flex items-center justify-center space-x-1.5"
                  >
                    {confirmingMatch === match.person.id ? (
                      <>
                        <Loader className="w-3.5 h-3.5 animate-spin" />
                        <span>Confirming...</span>
                      </>
                    ) : (
                      <>
                        <CheckCircle className="w-3.5 h-3.5" />
                        <span>Confirm Match</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
