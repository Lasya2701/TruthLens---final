import type {PageView} from '../types/analysis';

interface FooterProps {
  onNavigate: (view: PageView) => void;
}

export function Footer({onNavigate}: FooterProps) {
  return (
    <footer className="border-t border-slate-200 bg-white">
      <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-5 text-xs text-slate-500 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
        <p>TruthLens · NLP &amp; Machine Learning Fake News Detection System</p>
        <div className="flex items-center gap-5">
          <button
            type="button"
            onClick={() => onNavigate('analyze')}
            className="hover:text-[#0F1E3D] transition-colors"
          >
            Analyze
          </button>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="hover:text-[#0F1E3D] transition-colors"
          >
            History
          </button>
          <button
            type="button"
            onClick={() => onNavigate('about')}
            className="hover:text-[#0F1E3D] transition-colors"
          >
            About Project
          </button>
        </div>
      </div>
    </footer>
  );
}
