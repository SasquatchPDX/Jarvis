import { createContext, useContext, useState, ReactNode } from 'react';

export type LLMProvider = 'ollama';

interface LLMProviderContextType {
  provider: LLMProvider;
  setProvider: (provider: LLMProvider) => void;
}

const LLMProviderContext = createContext<LLMProviderContextType | undefined>(undefined);

export function LLMProviderProvider({ children }: { children: ReactNode }) {
  const [provider, setProvider] = useState<LLMProvider>('ollama');

  return (
    <LLMProviderContext.Provider value={{ provider, setProvider }}>
      {children}
    </LLMProviderContext.Provider>
  );
}

export function useLLMProvider() {
  const context = useContext(LLMProviderContext);
  if (context === undefined) {
    throw new Error('useLLMProvider must be used within a LLMProviderProvider');
  }
  return context;
}