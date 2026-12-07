/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        bg: '#0B1514',
        bg2: '#0E1B19',
        panel: '#102220',
        panel2: '#0C1917',
        line: '#1E332F',
        line2: '#274741',
        ink: '#EAF0EE',
        muted: '#8AA39D',
        faint: '#5C726C',
        mint: {
          DEFAULT: '#43D6A3',
          soft: 'rgba(67,214,163,.13)',
          line: 'rgba(67,214,163,.35)',
        },
        amber: {
          DEFAULT: '#E7A54E',
          soft: 'rgba(231,165,78,.13)',
        },
        sky: {
          DEFAULT: '#6FB7E8',
          soft: 'rgba(111,183,232,.13)',
        },
        red: '#E4685D',
      },
      fontFamily: {
        display: ['"Space Grotesk"', 'sans-serif'],
        body: ['Inter', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      borderRadius: {
        DEFAULT: '14px',
      },
    },
  },
  plugins: [],
};
