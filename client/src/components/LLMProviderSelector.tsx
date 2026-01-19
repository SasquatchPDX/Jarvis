import { useState } from 'react';
import { useLLMProvider, LLMProvider } from '../contexts/LLMProviderContext';

interface ModelOption {
  id: string;
  name: string;
  default: boolean;
}

interface ProviderModels {
  [key: string]: ModelOption[];
}

interface LLMProviderSelectorProps {
  className?: string;
}

export function LLMProviderSelector({ className = '' }: LLMProviderSelectorProps) {
  const { provider, setProvider } = useLLMProvider();
  const [isOpen, setIsOpen] = useState(false);

  // Hardcoded models (disconnected from API server for demo)
  const availableModels: ProviderModels = {
    ollama: [
      { id: "gpt-oss:20b", name: "GPT-OSS 20B", default: true },
      { id: "gpt-oss:120b", name: "GPT-OSS 120B", default: false },
      { id: "nemotron-3-nano:latest", name: "Nemotron 3 Nano", default: false }
    ]
  };

  const [currentModel, setCurrentModel] = useState<string>('gpt-oss:20b');

  const providers: { value: LLMProvider; label: string; description: string }[] = [
    { value: 'ollama', label: 'Ollama Model', description: getModelDisplayName(currentModel) }
  ];

  function getModelDisplayName(modelId: string): string {
    if (!modelId) return 'gpt-oss:20b';

    for (const providerModels of Object.values(availableModels)) {
      const model = providerModels.find(m => m.id === modelId);
      if (model) return model.name;
    }
    return modelId;
  }

  const currentProvider = providers.find(p => p.value === provider);

  const handleProviderChange = (newProvider: LLMProvider, modelId?: string) => {
    setProvider(newProvider);
    if (modelId) {
      setCurrentModel(modelId);
    }
    setIsOpen(false);

    // API calls disconnected for demo - model selection is UI-only
    console.log('Model selection (demo only):', newProvider, modelId);
  };

  return (
    <div className={`relative ${className}`}>
      {/* Dropdown button */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center justify-between w-full px-3 py-2 text-xs terminal-text font-mono
                   border border-blue-400/50 bg-black/80 hover:border-blue-400 hover:bg-blue-400/10
                   transition-colors duration-200 min-w-[200px]"
      >
        <div className="flex flex-col items-start">
          <span className="text-blue-300 font-bold">{currentProvider?.label}</span>
          <span className="text-blue-400/70 text-[10px]">{currentProvider?.description}</span>
        </div>
        <span className={`text-blue-400 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`}>
          ▼
        </span>
      </button>

      {/* Dropdown menu */}
      {isOpen && (
        <>
          {/* Backdrop */}
          <div
            className="fixed inset-0 z-10 bg-transparent"
            style={{ background: 'transparent' }}
            onClick={() => setIsOpen(false)}
          />

          {/* Menu */}
          <div className="absolute right-0 bottom-full mb-1 w-full min-w-[250px] border border-blue-400 bg-black z-20 shadow-lg max-h-80 overflow-y-auto">
            {/* Ollama Models */}
            {availableModels.ollama?.map((model) => (
              <button
                key={model.id}
                onClick={() => handleProviderChange('ollama', model.id)}
                className={`w-full px-3 py-2 text-left text-xs terminal-text font-mono
                           hover:bg-blue-400/20 transition-colors duration-200 flex flex-col items-start
                           ${provider === 'ollama' && currentModel === model.id ? 'bg-blue-400/10 border-l-2 border-l-blue-400' : ''}`}
              >
                <span className="text-blue-300 font-bold">{model.name}</span>
                <span className="text-blue-400/70 text-[10px]">
                  {model.id} {model.default ? '(default)' : ''}
                </span>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}