/**
 * Session management context for handling multiple simultaneous conversations.
 */

import React, { createContext, useContext, useState, useCallback, ReactNode } from 'react';

export interface SessionInfo {
  id: string;
  name?: string;
  createdAt: Date;
  isActive: boolean;
}

interface SessionContextValue {
  currentSessionId: string;
  sessions: SessionInfo[];
  createSession: (name?: string) => string;
  switchToSession: (sessionId: string) => void;
  deleteSession: (sessionId: string) => void;
  updateSessionName: (sessionId: string, name: string) => void;
  getSessionInfo: (sessionId: string) => SessionInfo | undefined;
}

const SessionContext = createContext<SessionContextValue | undefined>(undefined);

export const useSession = () => {
  const context = useContext(SessionContext);
  if (context === undefined) {
    throw new Error('useSession must be used within a SessionProvider');
  }
  return context;
};

interface SessionProviderProps {
  children: ReactNode;
}

export const SessionProvider: React.FC<SessionProviderProps> = ({ children }) => {
  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState<string>('');

  // Generate a unique session ID
  const generateSessionId = useCallback((): string => {
    return `session_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
  }, []);

  // Create a new session
  const createSession = useCallback((name?: string): string => {
    const newSessionId = generateSessionId();
    const newSession: SessionInfo = {
      id: newSessionId,
      name: name || `Session ${sessions.length + 1}`,
      createdAt: new Date(),
      isActive: false,
    };

    setSessions(prev => {
      // Deactivate all other sessions
      const updatedSessions = prev.map(session => ({ ...session, isActive: false }));
      return [...updatedSessions, { ...newSession, isActive: true }];
    });

    setCurrentSessionId(newSessionId);
    return newSessionId;
  }, [generateSessionId, sessions.length]);

  // Switch to an existing session
  const switchToSession = useCallback((sessionId: string) => {
    setSessions(prev =>
      prev.map(session => ({
        ...session,
        isActive: session.id === sessionId,
      }))
    );
    setCurrentSessionId(sessionId);
  }, []);

  // Delete a session
  const deleteSession = useCallback((sessionId: string) => {
    setSessions(prev => {
      const filteredSessions = prev.filter(session => session.id !== sessionId);

      // If we deleted the current session, switch to the first available session
      if (sessionId === currentSessionId && filteredSessions.length > 0) {
        const newCurrentSession = filteredSessions[0];
        newCurrentSession.isActive = true;
        setCurrentSessionId(newCurrentSession.id);
      } else if (filteredSessions.length === 0) {
        setCurrentSessionId('');
      }

      return filteredSessions;
    });
  }, [currentSessionId]);

  // Update session name
  const updateSessionName = useCallback((sessionId: string, name: string) => {
    setSessions(prev =>
      prev.map(session =>
        session.id === sessionId ? { ...session, name } : session
      )
    );
  }, []);

  // Get session info
  const getSessionInfo = useCallback((sessionId: string): SessionInfo | undefined => {
    return sessions.find(session => session.id === sessionId);
  }, [sessions]);

  // Initialize with a default session if none exist
  React.useEffect(() => {
    if (sessions.length === 0) {
      createSession('Main Session');
    }
  }, [sessions.length, createSession]);

  const value: SessionContextValue = {
    currentSessionId,
    sessions,
    createSession,
    switchToSession,
    deleteSession,
    updateSessionName,
    getSessionInfo,
  };

  return (
    <SessionContext.Provider value={value}>
      {children}
    </SessionContext.Provider>
  );
};