import { useState, useEffect } from "react";

interface BootMessage {
  id: string;
  text: string;
  timestamp: Date;
}

interface BootSequenceProps {
  onComplete: () => void;
}

export function BootSequence({ onComplete }: BootSequenceProps) {
  const [bootMessages, setBootMessages] = useState<BootMessage[]>([]);
  const [isComplete, setIsComplete] = useState(false);
  const [audioPlayed, setAudioPlayed] = useState(false);
  const [bootInstanceId] = useState(() => Date.now().toString() + Math.random());

  const bootSequence = [
    "JARVIS SYSTEM INITIALIZATION …",
    "Loading core modules … OK",
    "Connecting to knowledge base … OK",
    "Initializing speech recognition … OK",
    "Calibrating voice synthesis … OK",
    "Loading weather services … OK",
    "Calendar integration … OK",
    "Neural language model … ONLINE",
    "All systems operational.",
    "JARVIS READY.",
    "ESTABLISHING COMMUNICATION LINK…"
  ];

  // Try to play sound on any user interaction
  useEffect(() => {
    if (audioPlayed) return;

    const events = ['click', 'keydown', 'touchstart', 'mousedown'];

    const playStartupSound = () => {
      if (audioPlayed) return;

      console.log('🔊 Attempting to play startup sound...');
      const audio = new Audio('/sounds/startup/Joi Startup.mp3');
      audio.volume = 0.5; // Set to 50% volume

      audio.play()
        .then(() => {
          console.log('✓ Startup sound playing!');
          setAudioPlayed(true);
          // Remove all event listeners once successfully playing
          events.forEach(event => {
            document.removeEventListener(event, playStartupSound);
          });
        })
        .catch(() => {
          // Autoplay blocked - this is expected browser behavior
          // Will retry automatically on next user interaction (click/keypress)
        });
    };

    // Try immediately (will likely fail due to autoplay policy)
    playStartupSound();

    // Keep trying on any user interaction until successful
    events.forEach(event => {
      document.addEventListener(event, playStartupSound, { once: false });
    });

    return () => {
      events.forEach(event => {
        document.removeEventListener(event, playStartupSound);
      });
    };
  }, [audioPlayed]);

  useEffect(() => {
    let timeoutId: NodeJS.Timeout;
    let currentIndex = 0;

    const addNextMessage = () => {
      if (currentIndex < bootSequence.length) {
        const newMessage: BootMessage = {
          id: `boot-${bootInstanceId}-${currentIndex}`,
          text: bootSequence[currentIndex],
          timestamp: new Date(),
        };

        setBootMessages(prev => [...prev, newMessage]);
        currentIndex++;

        // Variable delays for different types of messages
        let delay = 150; // Default fast delay

        if (newMessage.text.includes("Loading artifact memory")) {
          delay = 1200; // Slower for the loading line
        } else if (newMessage.text.includes("READY")) {
          delay = 800; // Pause before READY
        } else if (newMessage.text.startsWith("    -")) {
          delay = 100; // Fast for subsystem checks
        } else if (newMessage.text.includes("…")) {
          delay = 300; // Medium for operations
        }

        timeoutId = setTimeout(addNextMessage, delay);
      } else {
        // Boot sequence complete
        setIsComplete(true);
        setTimeout(() => {
          onComplete();
        }, 1500); // Wait a bit before allowing normal operation
      }
    };

    // Start the boot sequence
    timeoutId = setTimeout(addNextMessage, 300);

    return () => {
      clearTimeout(timeoutId);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []); // Only run once on mount - onComplete is stable enough for this use case

  const formatTimestamp = (date: Date) => {
    return date.toLocaleTimeString('en-US', { 
      hour12: true,
      hour: 'numeric',
      minute: '2-digit',
      second: '2-digit'
    }).toUpperCase();
  };

  return (
    <div className="space-y-0">
      {bootMessages.map((message) => (
        <div
          key={message.id}
          className="font-mono text-sm animate-fadeIn"
        >
          <div className="flex text-blue-400">
            <span className="opacity-70">[{formatTimestamp(message.timestamp)}]</span>
            <span className="mx-2"> SYS &gt;</span>
            <span className="flex-1">
              {message.text}
            </span>
          </div>
        </div>
      ))}
      {!isComplete && bootMessages.length > 0 && (
        <div className="font-mono text-sm">
          <div className="flex text-blue-400">
            <span className="opacity-70">[{formatTimestamp(new Date())}]</span>
            <span className="mx-2"> SYS &gt;</span>
            <span className="flex-1">
              <span className="inline-block w-2 h-4 bg-current ml-1 animate-pulse"></span>
            </span>
          </div>
        </div>
      )}
    </div>
  );
}