import { useState, useCallback, useEffect, useRef } from "react";
import { RTVIEvent } from "@pipecat-ai/client-js";
import { usePipecatClientTransportState, useRTVIClientEvent, usePipecatClientMicControl } from "@pipecat-ai/client-react";

interface HeaderProps {
  title?: string;
  error?: boolean;
  isFullscreen?: boolean;
  onToggleFullscreen?: () => void;
}

function MuteButton() {
  const transportState = usePipecatClientTransportState();
  const { enableMic, isMicEnabled } = usePipecatClientMicControl();
  const isConnected = transportState === "ready";

  const handleToggleMute = () => {
    enableMic(!isMicEnabled);
  };

  return (
    <button
      onClick={handleToggleMute}
      disabled={!isConnected}
      className={`px-3 py-1 text-xs font-bold terminal-text border rounded transition-colors ${
        !isConnected
          ? "border-gray-600 text-gray-600 cursor-not-allowed"
          : isMicEnabled
          ? "border-blue-400 text-blue-400 bg-blue-400/20 hover:bg-blue-400 hover:text-black"
          : "border-red-400 text-red-400 bg-red-400/20 hover:bg-red-400 hover:text-black"
      }`}
    >
      {isMicEnabled ? "🎤 MIC ON" : "🔇 MIC OFF"}
    </button>
  );
}

function FullscreenButton({ isFullscreen, onToggle }: { isFullscreen?: boolean; onToggle?: () => void }) {
  return (
    <button
      onClick={onToggle}
      className="px-3 py-1 text-xs font-bold terminal-text border border-blue-400 text-blue-400 bg-blue-400/20 rounded transition-colors hover:bg-blue-400 hover:text-black"
      title={isFullscreen ? "Exit Fullscreen" : "Enter Fullscreen"}
    >
      {isFullscreen ? "📤 EXIT" : "📱 FULL"}
    </button>
  );
}

export function Header({ title = "//JARVIS//", error, isFullscreen, onToggleFullscreen }: HeaderProps) {
  const transportState = usePipecatClientTransportState();
  const [elapsedTime, setElapsedTime] = useState(0);
  const [isBotSpeaking, setIsBotSpeaking] = useState(false);
  const [isUserSpeaking, setIsUserSpeaking] = useState(false);
  const startTimeRef = useRef<number | null>(null);
  const intervalRef = useRef<NodeJS.Timeout | null>(null);
  useRTVIClientEvent(
    RTVIEvent.BotStartedSpeaking,
    useCallback(() => {
      setIsBotSpeaking(true);
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.BotStoppedSpeaking,
    useCallback(() => {
      setIsBotSpeaking(false);
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.UserStartedSpeaking,
    useCallback(() => {
      setIsUserSpeaking(true);
    }, [])
  );

  useRTVIClientEvent(
    RTVIEvent.UserStoppedSpeaking,
    useCallback(() => {
      setIsUserSpeaking(false);
    }, [])
  );

  const getAudioIndicator = () => {
    if (isUserSpeaking) {
      return (
        <div className="flex items-center gap-2 text-cyan">
          <span className="status-indicator active" style={{ background: '#00ffff' }}></span>
          <span className="terminal-text">USER TRANSMITTING</span>
        </div>
      );
    } else if (isBotSpeaking) {
      return (
        <div className="flex items-center gap-2 text-blue-400">
          <span className="status-indicator active"></span>
          <span className="terminal-text">BOT RESPONDING</span>
        </div>
      );
    } else {
      return (
        <div className="flex items-center gap-2">
          <span className="status-indicator" style={{ background: '#00ff4133' }}></span>
          <span className="terminal-text opacity-50">AUDIO IDLE</span>
        </div>
      );
    }
  };

  const getConnectionStatus = () => {
    const isConnected = transportState === "ready";
    const isConnecting = transportState === "connecting" || transportState === "initializing";
    
    let statusText = "";
    let statusClass = "";
    
    if (isConnected) {
      statusText = "LINK ESTABLISHED";
      statusClass = "text-blue-400";
    } else if (isConnecting) {
      statusText = "CONNECTING...";
      statusClass = "text-amber-400";
    } else if (error) {
      statusText = "CONNECTION FAILED";
      statusClass = "text-red-400";
    } else {
      statusText = "OFFLINE";
      statusClass = "text-gray-500";
    }
    
    return { statusText, statusClass };
  };

  // Start/stop timer based on connection state
  useEffect(() => {
    const isConnected = transportState === "ready";
    
    if (isConnected && !startTimeRef.current) {
      // Start the timer
      startTimeRef.current = Date.now();
      setElapsedTime(0);
      
      intervalRef.current = setInterval(() => {
        if (startTimeRef.current) {
          const elapsed = Math.floor((Date.now() - startTimeRef.current) / 1000);
          setElapsedTime(elapsed);
        }
      }, 1000);
    } else if (!isConnected && startTimeRef.current) {
      // Stop the timer
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
      startTimeRef.current = null;
    }
    
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
      }
    };
  }, [transportState]);

  const formatElapsedTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const connectionStatus = getConnectionStatus();

  return (
    <header className="border-b-2 border-blue-400 bg-black relative overflow-hidden">
      {/* Grid background */}
      <div className="absolute inset-0 grid-pattern"></div>
      
      {/* Main header content */}
      <div className="relative z-10 p-3">
        <div className="max-w-7xl mx-auto">
          {/* Top row */}
          <div className="flex items-center justify-between mb-1">
            <div className="flex items-center gap-6">
              <h1 className="text-2xl font-bold terminal-text tracking-wider">
                {title} <span className="text-blue-300 opacity-70"></span>
              </h1>
              <div className="text-xs opacity-70 terminal-text">
                SYS:AUDIO/COMM MODULE
              </div>
            </div>
            <div className="text-xs terminal-text font-mono">
              <span className="opacity-50">TIME:</span> <span className="text-blue-300">{formatElapsedTime(elapsedTime)}</span>
            </div>
          </div>

          {/* Status row */}
          <div className="flex items-center justify-between text-sm">
            <div className="flex items-center gap-8">
              {/* Connection Status */}
              <div className="flex items-center gap-2">
                <span className="terminal-text opacity-50">STATUS:</span>
                <span className={`terminal-text font-bold ${connectionStatus.statusClass}`}>
                  [{connectionStatus.statusText}]
                </span>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <MuteButton />
              <FullscreenButton isFullscreen={isFullscreen} onToggle={onToggleFullscreen} />
            </div>
          </div>
        </div>
      </div>
      
    </header>
  );
}