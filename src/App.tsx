import {useEffect, useState} from 'react';
import {AboutView} from './components/AboutView';
import {AnalyzeView} from './components/AnalyzeView';
import {Footer} from './components/Footer';
import {Header} from './components/Header';
import {HistoryView} from './components/HistoryView';
import type {AnalysisResult, HistoryItem, PageView} from './types/analysis';
import {createHistoryEntry, loadHistory, saveHistory} from './utils/storage';

export default function App() {
  const [activeView, setActiveView] = useState<PageView>('analyze');
  const [inputText, setInputText] = useState('');
  const [activeResult, setActiveResult] = useState<AnalysisResult | null>(null);
  const [analyzedText, setAnalyzedText] = useState('');
  const [history, setHistory] = useState<HistoryItem[]>(() => loadHistory());

  useEffect(() => {
    saveHistory(history);
  }, [history]);

  function handleAnalysisComplete(submittedText: string, result: AnalysisResult) {
    setAnalyzedText(submittedText);
    setActiveResult(result);
    const entry = createHistoryEntry(submittedText, result);
    setHistory((prev) => [entry, ...prev]);
  }

  function handleNewAnalysis() {
    setInputText('');
    setActiveResult(null);
    setAnalyzedText('');
    setActiveView('analyze');
  }

  function handleDeleteHistoryItem(id: string) {
    setHistory((prev) => prev.filter((item) => item.id !== id));
  }

  function handleClearHistory() {
    setHistory([]);
  }

  return (
    <div className="flex min-h-screen flex-col bg-[#F8FAFC] text-[#0F172A]">
      <Header
        activeView={activeView}
        historyCount={history.length}
        onNavigate={(view) => setActiveView(view)}
        onNewAnalysis={handleNewAnalysis}
      />

      <main className="flex-1 px-4 py-8 sm:px-6 sm:py-10 lg:px-8">
        {activeView === 'analyze' && (
          <AnalyzeView
            text={inputText}
            onTextChange={setInputText}
            activeResult={activeResult}
            analyzedText={analyzedText}
            history={history}
            onAnalysisComplete={handleAnalysisComplete}
            onResetResult={() => setActiveResult(null)}
            onViewHistory={() => setActiveView('history')}
          />
        )}

        {activeView === 'history' && (
          <HistoryView
            items={history}
            onDeleteItem={handleDeleteHistoryItem}
            onClearAll={handleClearHistory}
            onGoToAnalyze={() => setActiveView('analyze')}
          />
        )}

        {activeView === 'about' && <AboutView />}
      </main>

      <Footer onNavigate={(view) => setActiveView(view)} />
    </div>
  );
}
