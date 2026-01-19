import { useState, useEffect, useCallback } from "react";
import { RTVIEvent } from "@pipecat-ai/client-js";
import { usePipecatClient, usePipecatClientTransportState, usePipecatClientMicControl, useRTVIClientEvent } from "@pipecat-ai/client-react";
import { TerminalDropdown } from "./TerminalDropdown";
import { useLanguage } from "../contexts/LanguageContext";
import { SpectrumAnalyzer } from "./SpectrumAnalyzer";

interface ControlsAreaProps {
  onConnect?: () => void;
  onDisconnect?: () => void;
}

export function ControlsArea({ onConnect, onDisconnect }: ControlsAreaProps) {
  const [selectedMicrophone, setSelectedMicrophone] = useState<string>("");
  const [availableMicrophones, setAvailableMicrophones] = useState<MediaDeviceInfo[]>([]);
  const [inputText, setInputText] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [isUserSpeaking, setIsUserSpeaking] = useState(false);
  const [isBotSpeaking, setIsBotSpeaking] = useState(false);
  const [isCollapsed, setIsCollapsed] = useState(true);
  
  const client = usePipecatClient();
  const { selectedLanguage, setSelectedLanguage } = useLanguage();
  const transportState = usePipecatClientTransportState();

  const isConnected = transportState === "ready";
  const isConnecting = transportState === "connecting" || transportState === "initializing";
  
  // Listen for user speaking events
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
  
  // Listen for bot speaking events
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

  // Get available microphone devices
  useEffect(() => {
    const getDevices = async () => {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const mics = devices.filter(device => device.kind === 'audioinput');
        setAvailableMicrophones(mics);
        if (mics.length > 0 && !selectedMicrophone) {
          setSelectedMicrophone(mics[0].deviceId);
        }
      } catch (error) {
        console.error("Error getting devices:", error);
      }
    };

    getDevices();
    navigator.mediaDevices.addEventListener('devicechange', getDevices);
    return () => {
      navigator.mediaDevices.removeEventListener('devicechange', getDevices);
    };
  }, [selectedMicrophone]);

  // Apply selected microphone when bot is ready
  useRTVIClientEvent(
    RTVIEvent.BotReady,
    useCallback(() => {
      if (selectedMicrophone && client && client.updateMic) {
        client.updateMic(selectedMicrophone);
      }
    }, [selectedMicrophone, client])
  );


  const availableLanguages = [
    { value: "en", label: "English" },
    { value: "es", label: "Español" },
    { value: "fr", label: "Français" },
    { value: "de", label: "Deutsch" },
  ];

  const handleLanguageChange = (value: string) => {
    setSelectedLanguage(value);
    // Send language preference to the server
    if (client && isConnected) {
      client.sendClientMessage('language-preference', { language: value });
    }
  };

  const handleMicrophoneChange = (value: string) => {
    setSelectedMicrophone(value);
    if (client && client.updateMic && isConnected) {
      client.updateMic(value);
    }
  };

  const handleConnectionToggle = () => {
    if (isConnected || isConnecting) {
      onDisconnect?.();
    } else {
      onConnect?.();
    }
  };

  const handleSendMessage = async () => {
    if (!client || !isConnected || !inputText.trim() || isSending) return;
    
    const message = inputText.trim();
    setInputText("");
    setIsSending(true);
    
    try {
      // Send the message to the bot
      console.log('Sending message to bot:', message);
      client.sendClientMessage('custom-message', { text: message });
      
      // You could also use sendClientRequest to wait for a response:
      // const response = await client.sendClientRequest('custom-message', { text: message }, 5000);
      // console.log('Bot response:', response);
    } catch (error) {
      console.error('Error sending message:', error);
    } finally {
      setIsSending(false);
    }
  };

  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  return (
    <>
    <div className="terminal-box p-4 space-y-4">
      {/* Control Panel Header */}
      <div className="flex items-center justify-between pb-2 border-b border-blue-400 cursor-pointer" onClick={() => setIsCollapsed(!isCollapsed)}>
        <h3 className="text-sm font-bold terminal-text tracking-wider">
          CONTROL INTERFACE
        </h3>
        <span className={`text-blue-400 transition-transform duration-200 ${isCollapsed ? 'rotate-180' : ''}`}>
          ▲
        </span>
      </div>

      {/* Connection Control - Initialize Button */}
      {!isCollapsed && (
      <div className="pb-2">
        <button
          onClick={handleConnectionToggle}
          disabled={isConnecting}
          className={`w-full py-3 terminal-button font-bold tracking-wider ${
            isConnected
              ? "border-red-400 text-red-400 hover:bg-red-400 hover:text-black"
              : isConnecting
              ? "border-yellow-400 text-yellow-400 animate-pulse"
              : "border-blue-400 text-blue-400 hover:bg-blue-400 hover:text-black"
          }`}
        >
          {isConnected ? "◄ DISCONNECT ►" : isConnecting ? "◄ ESTABLISHING LINK... ►" : "◄ INITIALIZE CONNECTION ►"}
        </button>
      </div>
      )}

      {/* Audio Controls - Audio Input and Language */}
      {!isCollapsed && (
      <div className="grid grid-cols-2 gap-4">
        {/* Microphone Selection */}
        <div className="space-y-2">
          <label className="text-xs terminal-text opacity-70 uppercase tracking-wider">
            ► Audio Input
          </label>
          <TerminalDropdown
            value={selectedMicrophone}
            onChange={handleMicrophoneChange}
            options={availableMicrophones.map((mic) => ({
              value: mic.deviceId,
              label: mic.label || `MIC-${mic.deviceId.slice(0, 8)}`
            }))}
            disabled={false}
          />
        </div>

        {/* Language Selection */}
        <div className="space-y-2">
          <label className="text-xs terminal-text opacity-70 uppercase tracking-wider">
            ► Language
          </label>
          <TerminalDropdown
            value={selectedLanguage}
            onChange={handleLanguageChange}
            options={availableLanguages}
            disabled={!isConnected}
          />
        </div>
      </div>
      )}

      {/* Text Input */}
      {!isCollapsed && (
      <div className="space-y-2">
        <label className="text-xs terminal-text opacity-70 uppercase tracking-wider">
          ► Text Command Input
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            onKeyPress={handleKeyPress}
            placeholder={isConnected ? "ENTER TEXT COMMAND..." : "CONNECT TO ENABLE"}
            className="flex-1 terminal-input text-xs uppercase"
            disabled={!isConnected || isSending}
          />
          <button
            onClick={handleSendMessage}
            disabled={!isConnected || !inputText.trim() || isSending}
            className="terminal-button text-xs px-4"
          >
            {isSending ? "SENDING..." : "TRANSMIT"}
          </button>
        </div>
      </div>
      )}
    </div>

    {/* Status Indicators - Always Visible */}
    <div className="terminal-box p-3 mt-4">
      <div className="flex justify-between">
        <div className="flex items-center gap-4 text-xs">
          <div className="flex items-center gap-2">
            <span className={`status-indicator ${isConnected ? 'active' : ''}`}></span>
            <span className="opacity-70">LINK</span>
          </div>
          <div className="flex items-center gap-2">
            <span className={`status-indicator ${isUserSpeaking ? 'active' : ''}`} style={{
              animation: isUserSpeaking ? 'blink-fast 0.3s infinite' : 'none'
            }}></span>
            <span className="opacity-70">AUDIO</span>
          </div>
          <div className="flex items-center gap-2">
            <span className={`status-indicator ${isBotSpeaking ? 'active' : ''}`} style={{
              animation: isBotSpeaking ? 'blink-fast 0.3s infinite' : 'none'
            }}></span>
            <span className="opacity-70">DATA</span>
          </div>
        </div>
        <div className="text-xs opacity-50">
          PROTOCOL: RTVI
        </div>
      </div>
    </div>
    </>
  );
}