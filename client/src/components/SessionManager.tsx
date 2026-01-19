/**
 * Session management UI component for creating, switching, and managing conversation sessions.
 */

import React, { useState } from 'react';
import { useSession } from '../contexts/SessionContext';

interface SessionManagerProps {
  className?: string;
  isConnected?: boolean;
}

export const SessionManager: React.FC<SessionManagerProps> = ({ className = '', isConnected = false }) => {
  const {
    sessions,
    currentSessionId,
    createSession,
    switchToSession,
    deleteSession,
    updateSessionName,
  } = useSession();

  const [isCreatingSession, setIsCreatingSession] = useState(false);
  const [newSessionName, setNewSessionName] = useState('');
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingName, setEditingName] = useState('');

  const handleCreateSession = () => {
    if (isCreatingSession) {
      const sessionName = newSessionName.trim() || `Session ${sessions.length + 1}`;
      createSession(sessionName);
      setNewSessionName('');
      setIsCreatingSession(false);
    } else {
      setIsCreatingSession(true);
    }
  };

  const handleCancelCreate = () => {
    setIsCreatingSession(false);
    setNewSessionName('');
  };

  const handleStartEdit = (sessionId: string, currentName: string) => {
    setEditingSessionId(sessionId);
    setEditingName(currentName);
  };

  const handleSaveEdit = () => {
    if (editingSessionId && editingName.trim()) {
      updateSessionName(editingSessionId, editingName.trim());
    }
    setEditingSessionId(null);
    setEditingName('');
  };

  const handleCancelEdit = () => {
    setEditingSessionId(null);
    setEditingName('');
  };

  const handleDeleteSession = (sessionId: string) => {
    if (sessions.length > 1) {
      deleteSession(sessionId);
    }
  };

  const formatDate = (date: Date) => {
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }).format(date);
  };

  return (
    <div className={`session-manager ${className}`}>
      <div className="terminal-box bg-black/50 p-3">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-blue-400 text-sm font-mono uppercase tracking-wider">
            Active Sessions ({sessions.length})
          </h3>
          <button
            onClick={handleCreateSession}
            disabled={isConnected}
            className="text-xs bg-blue-400/20 text-blue-400 px-2 py-1 border border-blue-400/30
                     hover:bg-blue-400/30 disabled:opacity-50 disabled:cursor-not-allowed
                     transition-colors duration-200 font-mono"
            title={isConnected ? "Disconnect current session before creating a new one" : "Create new session"}
          >
            {isCreatingSession ? 'CONFIRM' : '+ NEW'}
          </button>
        </div>

        {/* Create new session input */}
        {isCreatingSession && (
          <div className="mb-3 p-2 border border-yellow-400/50 bg-yellow-400/10">
            <input
              type="text"
              value={newSessionName}
              onChange={(e) => setNewSessionName(e.target.value)}
              placeholder="Session name..."
              className="w-full bg-transparent text-yellow-400 text-xs font-mono
                       border-none outline-none placeholder-yellow-400/50"
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleCreateSession();
                if (e.key === 'Escape') handleCancelCreate();
              }}
              autoFocus
            />
            <div className="flex gap-2 mt-2">
              <button
                onClick={handleCreateSession}
                className="text-xs text-yellow-400 hover:text-yellow-300"
              >
                CREATE
              </button>
              <button
                onClick={handleCancelCreate}
                className="text-xs text-gray-400 hover:text-gray-300"
              >
                CANCEL
              </button>
            </div>
          </div>
        )}

        {/* Session list */}
        <div className="space-y-2 max-h-40 overflow-y-auto">
          {sessions.map((session) => (
            <div
              key={session.id}
              className={`flex items-center justify-between p-2 border transition-colors duration-200 ${
                session.isActive
                  ? 'border-blue-400/50 bg-blue-400/10'
                  : 'border-gray-600/50 bg-gray-800/20 hover:bg-gray-700/20'
              }`}
            >
              <div className="flex-1 min-w-0">
                {editingSessionId === session.id ? (
                  <input
                    type="text"
                    value={editingName}
                    onChange={(e) => setEditingName(e.target.value)}
                    className="w-full bg-transparent text-white text-xs font-mono
                             border-none outline-none"
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleSaveEdit();
                      if (e.key === 'Escape') handleCancelEdit();
                    }}
                    autoFocus
                  />
                ) : (
                  <div className="space-y-1">
                    <div
                      className={`text-xs font-mono truncate cursor-pointer ${
                        session.isActive ? 'text-blue-400' : 'text-gray-300'
                      }`}
                      onClick={() => !session.isActive && !isConnected && switchToSession(session.id)}
                      title={session.isActive ? 'Current session' : 'Click to switch to this session'}
                    >
                      {session.name}
                      {session.isActive && <span className="ml-2 text-blue-400">●</span>}
                    </div>
                    <div className="text-xs text-gray-500 font-mono">
                      {formatDate(session.createdAt)}
                    </div>
                  </div>
                )}
              </div>

              <div className="flex gap-1 ml-2">
                {editingSessionId === session.id ? (
                  <>
                    <button
                      onClick={handleSaveEdit}
                      className="text-xs text-blue-400 hover:text-blue-300 px-1"
                      title="Save"
                    >
                      ✓
                    </button>
                    <button
                      onClick={handleCancelEdit}
                      className="text-xs text-gray-400 hover:text-gray-300 px-1"
                      title="Cancel"
                    >
                      ✕
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      onClick={() => handleStartEdit(session.id, session.name || '')}
                      disabled={isConnected}
                      className="text-xs text-blue-400 hover:text-blue-300 px-1
                               disabled:opacity-50 disabled:cursor-not-allowed"
                      title="Edit name"
                    >
                      ✎
                    </button>
                    {sessions.length > 1 && (
                      <button
                        onClick={() => handleDeleteSession(session.id)}
                        disabled={isConnected || session.isActive}
                        className="text-xs text-red-400 hover:text-red-300 px-1
                                 disabled:opacity-50 disabled:cursor-not-allowed"
                        title="Delete session"
                      >
                        ✕
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Connection status */}
        <div className="mt-3 pt-2 border-t border-gray-600/50">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-gray-400">STATUS:</span>
            <span className={`${isConnected ? 'text-blue-400' : 'text-gray-500'}`}>
              {isConnected ? 'CONNECTED' : 'DISCONNECTED'}
            </span>
          </div>
          {currentSessionId && (
            <div className="flex items-center justify-between text-xs font-mono mt-1">
              <span className="text-gray-400">SESSION:</span>
              <span className="text-blue-400 truncate max-w-32">
                {currentSessionId.split('_')[2] || currentSessionId.slice(-8)}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};