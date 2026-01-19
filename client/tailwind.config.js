/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
    "./node_modules/@pipecat-ai/voice-ui-kit/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'blue': {
          300: '#44aaff',
          400: '#0088ff',
          500: '#0066cc',
          600: '#004488',
        },
        'amber': {
          400: '#ffb000',
        },
        'cyan': '#00ffff',
      },
      fontFamily: {
        'mono': ['VT323', 'Courier New', 'monospace'],
      },
    },
  },
  plugins: [],
};
