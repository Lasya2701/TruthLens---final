import type {PageView} from '../types/analysis';

interface HeaderProps {
  activeView: PageView;
  historyCount: number;
  onNavigate: (view: PageView) => void;
  onNewAnalysis: () => void;
}

export function Header({activeView, historyCount, onNavigate, onNewAnalysis}: HeaderProps) {
  const navItems: {id: PageView; label: string}[] = [
    {id: 'analyze', label: 'Analyze'},
    {id: 'history', label: historyCount > 0 ? `History (${historyCount})` : 'History'},
    {id: 'about', label: 'About Project'},
  ];

  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-8 px-4 py-3.5 sm:px-6 lg:px-8">
        {/* Zone 1: Brand wordmark */}
        <button
          type="button"
          onClick={() => onNavigate('analyze')}
          className="flex items-center gap-2.5 text-left whitespace-nowrap shrink-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] rounded-md"
        >
          <svg
            width="28"
            height="28"
            viewBox="0 0 28 28"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect width="28" height="28" rx="6" fill="#0F1E3D" />
            <circle cx="13" cy="13" r="5.5" stroke="#2DD4BF" strokeWidth="1.8" />
            <circle cx="13" cy="13" r="2" fill="#FFFFFF" />
            <path d="M17.2 17.2L21.5 21.5" stroke="#2DD4BF" strokeWidth="2" strokeLinecap="round" />
          </svg>
          <span className="font-display text-lg font-bold tracking-tight text-[#0F1E3D]">
            TruthLens
          </span>
        </button>

        {/* Zone 2: Navigation links */}
        <nav aria-label="Primary navigation" className="hidden md:flex items-center gap-7">
          {navItems.map((item) => {
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`relative py-1.5 text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] rounded-sm ${
                  isActive
                    ? 'text-[#0F1E3D]'
                    : 'text-slate-600 hover:text-[#0F1E3D]'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 -bottom-[15px] h-0.5 bg-[#0D9488]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Single primary action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onNewAnalysis}
            className="inline-flex items-center justify-center rounded-lg bg-[#0F1E3D] px-4 py-2 text-sm font-medium text-white transition-colors duration-150 hover:bg-[#172B54] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0D9488] focus-visible:ring-offset-2 whitespace-nowrap shrink-0"
          >
            New Analysis
          </button>
        </div>
      </div>

      {/* Responsive mobile nav bar */}
      <nav
        aria-label="Mobile navigation"
        className="flex md:hidden items-center justify-around border-t border-slate-100 px-2 py-2"
      >
        {navItems.map((item) => {
          const isActive = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                isActive
                  ? 'bg-[#0F1E3D]/5 text-[#0F1E3D] font-semibold'
                  : 'text-slate-600 hover:text-[#0F1E3D]'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
