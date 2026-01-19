/**
 * Session-aware AudioClientHelper that extends the Pipecat client to support
 * multiple simultaneous conversations with unique session IDs.
 */

import React, { useCallback, useEffect, useState } from 'react';
import { AudioClientHelper } from '@pipecat-ai/voice-ui-kit';

interface SessionAwareAudioHelperProps {
  children: (props: {
    handleConnect?: () => void;
    handleDisconnect?: () => void;
    error?: Error | null;
    sessionId?: string;
    isConnected?: boolean;
  }) => React.ReactNode;
}

/**
 * Custom AudioClientHelper wrapper that automatically includes unique session IDs
 * per device/browser for seamless multi-user support.
 */
export const SessionAwareAudioHelper: React.FC<SessionAwareAudioHelperProps> = ({ children }) => {
  const [error, setError] = useState<Error | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [deviceSessionId, setDeviceSessionId] = useState<string>('');

  // Generate or retrieve device-specific session ID
  useEffect(() => {
    const getDeviceSessionId = () => {
      // Check if we already have a session ID for this device/browser
      let sessionId = localStorage.getItem('deviceSessionId');

      if (!sessionId) {
        // Generate a new unique session ID for this device
        sessionId = `device_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
        localStorage.setItem('deviceSessionId', sessionId);
        console.log(`Generated new device session ID: ${sessionId}`);
      } else {
        console.log(`Using existing device session ID: ${sessionId}`);
      }

      return sessionId;
    };

    setDeviceSessionId(getDeviceSessionId());
  }, []);

  // Create a dynamic connection URL that includes the device session ID
  const createConnectionParams = useCallback(() => {
    if (!deviceSessionId) return { connectionUrl: "/api/offer" };

    // Include session ID as a query parameter
    const url = new URL("/api/offer", window.location.origin);
    url.searchParams.set("session_id", deviceSessionId);

    return {
      connectionUrl: url.pathname + url.search,
    };
  }, [deviceSessionId]);

  return (
    <AudioClientHelper
      transportType="smallwebrtc"
      connectParams={createConnectionParams()}
    >
      {({ handleConnect, handleDisconnect, error: clientError }) => {
        // Enhanced connect handler that includes session information
        const enhancedHandleConnect = useCallback(() => {
          if (!deviceSessionId) {
            setError(new Error('Device session ID not available'));
            return;
          }

          setError(null);
          console.log(`Connecting with device session ID: ${deviceSessionId}`);

          if (handleConnect) {
            handleConnect();
          }
        }, [handleConnect, deviceSessionId]);

        // Enhanced disconnect handler
        const enhancedHandleDisconnect = useCallback(() => {
          setIsConnected(false);
          console.log(`Disconnecting device session: ${deviceSessionId}`);

          if (handleDisconnect) {
            handleDisconnect();
          }
        }, [handleDisconnect, deviceSessionId]);

        // Monitor connection status
        useEffect(() => {
          if (clientError) {
            setError(clientError);
            setIsConnected(false);
          } else if (!clientError && handleConnect) {
            setIsConnected(true);
          }
        }, [clientError, handleConnect]);

        return children({
          handleConnect: enhancedHandleConnect,
          handleDisconnect: enhancedHandleDisconnect,
          error: error || clientError,
          sessionId: deviceSessionId,
          isConnected,
        });
      }}
    </AudioClientHelper>
  );
};