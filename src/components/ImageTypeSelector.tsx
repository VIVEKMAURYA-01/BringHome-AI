interface Props {

  name?: string;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  disabled?: boolean;
  showNone?: boolean;   // show "Do Nothing" option — admin side only
}

const BASE_OPTIONS = [
  { value: 'sketch',  label: 'Forensic Sketch' },
  { value: 'younger', label: 'Outdated Photograph' },
  { value: 'blurry',  label: 'Low Resolution' },
];

const NONE_OPTION = { value: 'none', label: 'Do Nothing' };

export default function ImageTypeSelector({ name = 'image_type', value, onChange, error, disabled, showNone = false }: Props) {
  const options = showNone ? [...BASE_OPTIONS, NONE_OPTION] : BASE_OPTIONS;
  return (
    <div className="mt-4">
      <label className="block text-sm font-medium text-slate-700">
        What is the type of the uploaded image? <span className="text-red-500">*</span>
      </label>

      <div className="mt-3 grid grid-cols-1 sm:grid-cols-4 gap-3">
        {options.map((opt) => {
          const selected = value === opt.value;
          return (
            <label
              key={opt.value}
              className={`relative cursor-pointer rounded-lg border p-3 flex items-center justify-center text-center transition-shadow ${
                selected
                  ? opt.value === 'none'
                    ? 'border-slate-500 bg-slate-50 shadow-sm'
                    : 'border-blue-600 bg-blue-50 shadow-sm'
                  : 'border-slate-200 bg-white hover:shadow-sm'
              } ${disabled ? 'opacity-50 cursor-not-allowed' : ''}`}
            >
              <input
                type="radio"
                name={name}
                value={opt.value}
                checked={selected}
                onChange={() => onChange(opt.value)}
                className="sr-only"
                disabled={disabled}
              />
              <div className="text-sm font-medium text-slate-800">{opt.label}</div>
              {selected && (
                <div className={`absolute top-2 right-2 font-semibold ${opt.value === 'none' ? 'text-slate-600' : 'text-blue-600'}`}>✓</div>
              )}
            </label>
          );
        })}
      </div>

      <p className="mt-2 text-xs text-slate-500">
        {showNone
          ? 'Select "Do Nothing" to skip AI processing and use the original image directly.'
          : 'This helps us choose the right matching algorithm and prioritize processing for the uploaded photo.'}
      </p>

      {error && <p className="mt-1 text-sm text-red-600">{error}</p>}
    </div>
  );
}
