import { useState, useEffect, useCallback } from "react";
import { RTVIEvent } from "@pipecat-ai/client-js";
import { useRTVIClientEvent } from "@pipecat-ai/client-react";

interface SpectrumAnalyzerProps {
  barCount?: number;
}

export function SpectrumAnalyzer({ barCount = 4 }: SpectrumAnalyzerProps) {
  const [isBotSpeaking, setIsBotSpeaking] = useState(false);
  const [barHeights, setBarHeights] = useState<number[]>(new Array(barCount).fill(0));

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

  // Animate bars when bot is speaking
  useEffect(() => {
    let animationFrame: number;
    let interval: NodeJS.Timeout;

    if (isBotSpeaking) {
      const animateBars = () => {
        const newHeights = Array.from({ length: barCount }, () =>
          Math.random() * 0.8 + 0.2 // Between 20% and 100% height
        );
        setBarHeights(newHeights);
      };

      // Update bars every 125ms for slower animation (20% slower)
      interval = setInterval(animateBars, 125);
      animateBars(); // Initial call
    } else {
      // Gradually fade out bars
      const fadeOut = () => {
        setBarHeights(prev =>
          prev.map(height => Math.max(0, height - 0.1))
        );
      };
      interval = setInterval(fadeOut, 50);
    }

    return () => {
      if (animationFrame) cancelAnimationFrame(animationFrame);
      if (interval) clearInterval(interval);
    };
  }, [isBotSpeaking, barCount]);

  return (
    <div className="flex items-end gap-1 h-4">
      {barHeights.map((height, index) => (
        <div
          key={index}
          className={`w-1.5 transition-all duration-75 ease-out ${
            index % 2 === 0 ? 'bg-blue-400' : 'bg-black border border-blue-400'
          }`}
          style={{
            height: `${height * 100}%`,
            opacity: isBotSpeaking ? 1 : 0.3,
            boxShadow: isBotSpeaking && index % 2 === 0 ? '0 0 2px #4ade80' : 'none'
          }}
        />
      ))}
    </div>
  );
}